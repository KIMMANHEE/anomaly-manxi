"""SAM2 (Segment Anything Model 2) 자동 분할.

선택(optional) 의존성: torch + sam2(facebookresearch) + 체크포인트.
설치되어 있고 체크포인트가 있으면 실제 추론, 아니면 `is_available()=False`로
상위에서 mock fallback 한다. (사용자 RTX3090 PC에서 실제 동작)

환경 변수:
  SAM2_CHECKPOINT  : 체크포인트(.pt) 경로 (필수)
  SAM2_MODEL_CFG   : 모델 config (기본 configs/sam2.1/sam2.1_hiera_l.yaml)
  SAM2_DEVICE      : "cuda" | "cpu" (기본 cuda 가능 시 cuda)
  SAM2_MAX_SIDE    : 추론 전 긴 변을 이 크기로 다운스케일(기본 2048).
                     초고해상도 이미지의 CUDA OOM 방지. 0 이하면 리사이즈 안 함.
"""
from __future__ import annotations

import importlib.util
import os

from PIL import Image

from app.schemas import ModelParameter, Point, SegmentRegion
from app.services.measurements import mask_to_polygon
from app.services.model_params import pget
from app.services import runtime_settings
from app.services.segmentation.base import PALETTE, SegmentationModel

# SAM2 자동 마스크 생성기 노브의 라이브 오버라이드 키 → (cast, SAM2 라이브러리 기본값)
_GEN_KNOBS = {
    "points_per_side": (int, 32),
    "pred_iou_thresh": (float, 0.88),
    "stability_score_thresh": (float, 0.95),
    "min_mask_region_area": (int, 0),
}


def sam2_param_specs() -> list[ModelParameter]:
    """SAM2 분할 라이브 파라미터 스키마(SAM2 및 두 Refiner가 공유)."""
    return [
        ModelParameter(
            id="max_side", label="최대 변 길이", group="SAM2", unit="px",
            default=_DEFAULT_MAX_SIDE, min=512, max=4096, step=128,
            description="추론 전 이미지 긴 변을 이 크기로 다운스케일(0=리사이즈 안 함).",
            effect="↑ 미세 경계 보존·정밀하지만 느리고 VRAM↑ / ↓ 빠르지만 경계 뭉개짐.",
        ),
        ModelParameter(
            id="points_per_side", label="격자 점 밀도", group="SAM2",
            default=32, min=8, max=64, step=4,
            description="자동 분할용 프롬프트 격자 밀도(한 변당 점 개수).",
            effect="↑ 더 많은/작은 영역 검출(느림) / ↓ 큰 영역 위주(빠름).",
        ),
        ModelParameter(
            id="pred_iou_thresh", label="마스크 IoU 임계", group="SAM2",
            default=0.88, min=0.0, max=1.0, step=0.01,
            description="예측 마스크 품질(IoU) 하한.",
            effect="↑ 확실한 마스크만 남아 영역수↓·잡음↓ / ↓ 더 많이 검출되나 거짓 영역↑.",
        ),
        ModelParameter(
            id="stability_score_thresh", label="안정도 임계", group="SAM2",
            default=0.95, min=0.0, max=1.0, step=0.01,
            description="마스크 임계 변화에 대한 경계 안정도 하한.",
            effect="↑ 경계가 안정적인 영역만 / ↓ 불안정 영역도 포함.",
        ),
        ModelParameter(
            id="min_mask_region_area", label="최소 영역 크기", group="SAM2", unit="px",
            default=0, min=0, max=5000, step=50,
            description="이보다 작은 분할 영역/구멍 제거(0=끔).",
            effect="↑ 작은 잡티 제거 / ↓ 작은 구조도 유지.",
        ),
        ModelParameter(
            id="SAM2_CHECKPOINT", label="체크포인트 경로", type="text",
            scope="reload", group="SAM2(재로딩)",
            default=runtime_settings.get("SAM2_CHECKPOINT") or "",
            description="SAM2 체크포인트(.pt) 경로(필수).",
            effect="다른 SAM2 가중치로 교체. 잘못되면 분할이 mock으로 폴백.",
        ),
        ModelParameter(
            id="SAM2_MODEL_CFG", label="모델 CFG", type="text",
            scope="reload", group="SAM2(재로딩)",
            default=runtime_settings.get("SAM2_MODEL_CFG") or "",
            description=f"모델 config(빈 값=기본 {_DEFAULT_CFG}).",
            effect="백본/구성 변경(체크포인트와 호환되어야 함).",
        ),
        ModelParameter(
            id="SAM2_DEVICE", label="디바이스", type="select",
            scope="reload", group="SAM2(재로딩)",
            default=runtime_settings.get("SAM2_DEVICE") or "",
            options=[
                {"label": "자동(기본)", "value": ""},
                {"label": "cuda", "value": "cuda"},
                {"label": "cpu", "value": "cpu"},
            ],
            description="추론 디바이스(빈 값=자동).",
            effect="cuda=빠름(VRAM 필요) / cpu=느리지만 GPU 불필요.",
        ),
    ]

_DEFAULT_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
_DEFAULT_MAX_SIDE = 2048

# (cfg, ckpt, device) → SAM2AutomaticMaskGenerator. 모델을 매 요청 재로딩하지 않도록 캐시.
_GENERATOR_CACHE: dict = {}


def _get_generator(cfg: str, ckpt: str, device: str, gen_kwargs: dict | None = None):
    gen_kwargs = gen_kwargs or {}
    # mask-gen 노브가 다르면 별도 생성기를 캐시(같은 조합 재사용).
    key = (cfg, ckpt, device, tuple(sorted(gen_kwargs.items())))
    gen = _GENERATOR_CACHE.get(key)
    if gen is None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2

        model = build_sam2(cfg, ckpt, device=device, apply_postprocessing=False)
        gen = SAM2AutomaticMaskGenerator(model, **gen_kwargs)
        _GENERATOR_CACHE[key] = gen
    return gen


def sam2_unavailable_reason() -> str | None:
    """SAM2가 미가용인 이유(가용하면 None). SAM2/Refiner 공용."""
    if importlib.util.find_spec("torch") is None:
        return "torch 미설치"
    if importlib.util.find_spec("sam2") is None:
        return "sam2 패키지 미설치"
    ckpt = runtime_settings.get("SAM2_CHECKPOINT")
    if not ckpt:
        return "SAM2_CHECKPOINT 미설정"
    if not os.path.isfile(ckpt):
        return f"체크포인트 파일 없음: {ckpt}"
    return None


def sam2_available() -> bool:
    """SAM2 추론 가능 여부(패키지 import + 체크포인트 존재). SAM2/Refiner 공용."""
    return sam2_unavailable_reason() is None


def generate_sam2_masks(image: Image.Image, max_regions: int, params: dict | None = None):
    """SAM2 자동 분할 → 면적 상위 max_regions개 마스크.

    다운스케일(SAM2_MAX_SIDE)·OOM 재시도·배경 제외·상위 N 선택을 공통 처리해
    SAM2Segmentation과 SAM2RefinerSegmentation이 함께 쓴다.

    반환: (masks, infer_arr, inv_scale, orig_w, orig_h)
      - masks    : SAM2 마스크 dict 리스트(추론 해상도 좌표계).
      - infer_arr: 추론 해상도 RGB ndarray. 정밀화의 guide 이미지로 쓰며 마스크와 좌표계 일치.
      - inv_scale: 추론 좌표 → 원본 픽셀 배율(다운스케일 복원용).
      - orig_w, orig_h: 원본 이미지 크기.
    """
    import numpy as np
    import torch

    ckpt = runtime_settings.get("SAM2_CHECKPOINT")
    cfg = runtime_settings.get("SAM2_MODEL_CFG") or _DEFAULT_CFG
    device = runtime_settings.get("SAM2_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    # 라이브 오버라이드: mask-gen 노브(params에 있는 것만 전달, 없으면 SAM2 기본값)
    gen_kwargs = {}
    for knob, (cast, _default) in _GEN_KNOBS.items():
        v = pget(params, knob, None, cast)
        if v is not None:
            gen_kwargs[knob] = v
    generator = _get_generator(cfg, ckpt, device, gen_kwargs)

    image = image.convert("RGB")
    orig_w, orig_h = image.size

    # 초고해상도 이미지는 추론 전 다운스케일(CUDA OOM 방지). 폴리곤은 원본 좌표로 복원.
    try:
        env_max_side = int(os.environ.get("SAM2_MAX_SIDE", _DEFAULT_MAX_SIDE))
    except ValueError:
        env_max_side = _DEFAULT_MAX_SIDE
    max_side = pget(params, "max_side", env_max_side, int)  # 라이브 오버라이드
    scale = 1.0
    if max_side > 0 and max(orig_w, orig_h) > max_side:
        scale = max_side / max(orig_w, orig_h)
        new_size = (max(1, round(orig_w * scale)), max(1, round(orig_h * scale)))
        infer_image = image.resize(new_size, Image.BILINEAR)
    else:
        infer_image = image

    arr = np.array(infer_image)
    total_px = arr.shape[0] * arr.shape[1]
    try:
        masks = generator.generate(arr)
    except torch.cuda.OutOfMemoryError:
        # 다운스케일했는데도 OOM이면 캐시 비우고 한 번 더 작게 시도
        torch.cuda.empty_cache()
        half = (max(1, arr.shape[1] // 2), max(1, arr.shape[0] // 2))
        infer_image = infer_image.resize(half, Image.BILINEAR)
        scale *= half[0] / arr.shape[1]
        arr = np.array(infer_image)
        total_px = arr.shape[0] * arr.shape[1]
        masks = generator.generate(arr)

    inv = 1.0 / scale  # 추론 좌표 → 원본 픽셀

    # 이미지 거의 전체를 덮는 배경 마스크 제외(개별 ROI 분간을 위해)
    masks = [m for m in masks if m.get("area", 0) < 0.9 * total_px]
    # 면적 상위 max_regions개만 영역으로 사용
    masks.sort(key=lambda m: m.get("area", 0), reverse=True)
    masks = masks[: max(1, int(max_regions))]

    return masks, arr, inv, orig_w, orig_h


class SAM2Segmentation(SegmentationModel):
    id = "sam2"
    label = "SAM2"
    status = "implemented"
    features = (
        "Meta의 Segment Anything Model 2. Hiera ViT 백본 기반 클래스 무관(class-agnostic) "
        "자동 분할(Segment-Everything). 프롬프트 없이 이미지 전체를 영역으로 나눈다."
    )
    use_cases = "검사 이미지를 부품/배경 영역으로 빠르게 자동 분할해 ROI 후보를 얻을 때."
    expected_effects = (
        "GPU에서 빠른 추론과 높은 일반화 성능. 초고해상도는 리사이즈로 미세 에지가 "
        "다소 뭉개질 수 있어, 정밀 경계는 SAM2Refiner로 보완 예정."
    )
    requires = ("torch", "sam2")

    def is_available(self) -> bool:
        return sam2_available()

    def unavailable_reason(self) -> str | None:
        return sam2_unavailable_reason()

    def parameters(self) -> list[ModelParameter]:
        return sam2_param_specs()

    def segment(
        self, image: Image.Image, max_regions: int, params: dict | None = None
    ) -> list[SegmentRegion]:
        import numpy as np

        masks, _arr, inv, orig_w, orig_h = generate_sam2_masks(image, max_regions, params)
        segments: list[SegmentRegion] = []
        for i, m in enumerate(masks):
            poly = mask_to_polygon(np.asarray(m["segmentation"], dtype=bool))
            if len(poly) < 3:
                continue
            segments.append(
                _segment_from_polygon(poly, inv, orig_w, orig_h, len(segments) + 1, i)
            )
        return segments


def _segment_from_polygon(
    poly: list[dict], inv: float, orig_w: int, orig_h: int, seg_id: int, color_idx: int
) -> SegmentRegion:
    """추론 좌표 폴리곤 → 원본 픽셀 복원한 SegmentRegion. SAM2/Refiner 공용."""
    points = [
        Point(x=min(orig_w, round(p["x"] * inv)), y=min(orig_h, round(p["y"] * inv)))
        for p in poly
    ]
    return SegmentRegion(
        id=seg_id,
        name="",
        is_roi=True,
        points=points,
        color=PALETTE[color_idx % len(PALETTE)],
    )
