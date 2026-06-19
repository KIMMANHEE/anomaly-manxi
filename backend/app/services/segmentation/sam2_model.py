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

from app.schemas import Point, SegmentRegion
from app.services.measurements import mask_to_polygon
from app.services.segmentation.base import PALETTE, SegmentationModel

_DEFAULT_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
_DEFAULT_MAX_SIDE = 2048

# (cfg, ckpt, device) → SAM2AutomaticMaskGenerator. 모델을 매 요청 재로딩하지 않도록 캐시.
_GENERATOR_CACHE: dict = {}


def _get_generator(cfg: str, ckpt: str, device: str):
    key = (cfg, ckpt, device)
    gen = _GENERATOR_CACHE.get(key)
    if gen is None:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2

        model = build_sam2(cfg, ckpt, device=device, apply_postprocessing=False)
        gen = SAM2AutomaticMaskGenerator(model)
        _GENERATOR_CACHE[key] = gen
    return gen


def sam2_available() -> bool:
    """SAM2 추론 가능 여부(패키지 import + 체크포인트 존재). SAM2/Refiner 공용."""
    if importlib.util.find_spec("torch") is None:
        return False
    if importlib.util.find_spec("sam2") is None:
        return False
    ckpt = os.environ.get("SAM2_CHECKPOINT")
    return bool(ckpt and os.path.isfile(ckpt))


def generate_sam2_masks(image: Image.Image, max_regions: int):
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

    ckpt = os.environ["SAM2_CHECKPOINT"]
    cfg = os.environ.get("SAM2_MODEL_CFG", _DEFAULT_CFG)
    device = os.environ.get(
        "SAM2_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
    )
    generator = _get_generator(cfg, ckpt, device)

    image = image.convert("RGB")
    orig_w, orig_h = image.size

    # 초고해상도 이미지는 추론 전 다운스케일(CUDA OOM 방지). 폴리곤은 원본 좌표로 복원.
    try:
        max_side = int(os.environ.get("SAM2_MAX_SIDE", _DEFAULT_MAX_SIDE))
    except ValueError:
        max_side = _DEFAULT_MAX_SIDE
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

    def segment(self, image: Image.Image, max_regions: int) -> list[SegmentRegion]:
        import numpy as np

        masks, _arr, inv, orig_w, orig_h = generate_sam2_masks(image, max_regions)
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
