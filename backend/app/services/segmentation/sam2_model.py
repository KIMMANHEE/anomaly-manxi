"""SAM2 (Segment Anything Model 2) 자동 분할.

선택(optional) 의존성: torch + sam2(facebookresearch) + 체크포인트.
설치되어 있고 체크포인트가 있으면 실제 추론, 아니면 `is_available()=False`로
상위에서 mock fallback 한다. (사용자 RTX3090 PC에서 실제 동작)

환경 변수:
  SAM2_CHECKPOINT  : 체크포인트(.pt) 경로 (필수)
  SAM2_MODEL_CFG   : 모델 config (기본 configs/sam2.1/sam2.1_hiera_l.yaml)
  SAM2_DEVICE      : "cuda" | "cpu" (기본 cuda 가능 시 cuda)
"""
from __future__ import annotations

import importlib.util
import os

from PIL import Image

from app.schemas import Point, SegmentRegion
from app.services.measurements import mask_to_polygon
from app.services.segmentation.base import PALETTE, SegmentationModel

_DEFAULT_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"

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
        if importlib.util.find_spec("torch") is None:
            return False
        if importlib.util.find_spec("sam2") is None:
            return False
        ckpt = os.environ.get("SAM2_CHECKPOINT")
        return bool(ckpt and os.path.isfile(ckpt))

    def segment(self, image: Image.Image, max_regions: int) -> list[SegmentRegion]:
        import numpy as np
        import torch

        ckpt = os.environ["SAM2_CHECKPOINT"]
        cfg = os.environ.get("SAM2_MODEL_CFG", _DEFAULT_CFG)
        device = os.environ.get(
            "SAM2_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
        )
        generator = _get_generator(cfg, ckpt, device)

        arr = np.array(image.convert("RGB"))
        total_px = arr.shape[0] * arr.shape[1]
        masks = generator.generate(arr)

        # 이미지 거의 전체를 덮는 배경 마스크 제외(개별 ROI 분간을 위해)
        masks = [m for m in masks if m.get("area", 0) < 0.9 * total_px]
        # 면적 상위 max_regions개만 영역으로 사용
        masks.sort(key=lambda m: m.get("area", 0), reverse=True)
        masks = masks[: max(1, int(max_regions))]

        segments: list[SegmentRegion] = []
        for i, m in enumerate(masks):
            poly = mask_to_polygon(np.asarray(m["segmentation"], dtype=bool))
            if len(poly) < 3:
                continue
            segments.append(
                SegmentRegion(
                    id=len(segments) + 1,
                    name="",
                    is_roi=True,
                    points=[Point(**p) for p in poly],
                    color=PALETTE[i % len(PALETTE)],
                )
            )
        return segments
