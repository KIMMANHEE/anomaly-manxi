"""SAM2Refiner (딥러닝) — SAM2 분할 + SAMRefiner(ICLR'25) 딥러닝 경계 정밀화.

드롭다운에서 택일하는 독립 선택 모델. 내부적으로 "SAM2로 분할 → SAMRefiner로 마스크
경계를 딥러닝 정밀화"를 한 묶음으로 수행한다. 룰베이스 버전(`sam2_refiner`)과 SAM2 추론
로직을 공유하되, 정밀화만 OpenCV 대신 SAMRefiner(SAM v1/HQ-SAM 가이드)를 쓴다.

진짜 SAM2Refiner(Alibaba, ICCV 2025)는 소스 비공개라, 동일 목적의 공개 오픈소스 SAMRefiner를
substitute로 사용한다. SAMRefiner/체크포인트가 설치돼 있지 않으면 룰베이스 정밀화로 폴백한다.
"""
from __future__ import annotations

import logging

from PIL import Image

from app.schemas import SegmentRegion
from app.services.measurements import mask_to_polygon, refine_mask_edges
from app.services.segmentation.base import SegmentationModel
from app.services.segmentation.sam2_model import (
    _segment_from_polygon,
    generate_sam2_masks,
    sam2_available,
)
from app.services.segmentation.samrefiner import run_samrefiner, samrefiner_available

logger = logging.getLogger(__name__)


class SAM2RefinerDLSegmentation(SegmentationModel):
    id = "sam2_refiner_dl"
    label = "SAM2Refiner (딥러닝)"
    status = "implemented"
    features = (
        "SAM2로 분할한 뒤 SAMRefiner(ICLR'25)로 각 마스크 경계를 딥러닝 정밀화한다. SAM v1/HQ-SAM "
        "백본 특징과 측지선 거리 맵으로 거친 마스크를 정교한 경계로 다듬는다(training-free)."
    )
    use_cases = "룰베이스로 부족한 복잡·미세 경계에서 딥러닝 기반의 더 정교한 ROI 경계가 필요할 때."
    expected_effects = (
        "SAM2/룰베이스 대비 경계 정확도 추가 향상. SAM v1을 함께 적재해 메모리·시간 비용은 더 큼. "
        "SAMRefiner 미설치 시 룰베이스 정밀화로 자동 폴백."
    )
    requires = ("torch", "sam2", "segment_anything", "sam_refiner")

    def is_available(self) -> bool:
        # SAM2만 되면 선택 가능. 정밀화는 SAMRefiner 있으면 딥러닝, 없으면 룰베이스로 self-degrade.
        return sam2_available()

    def refinement_note(self) -> str:
        # 설정(의존성+체크포인트) 기준으로 실제 적용될 정밀화 레인을 알려준다.
        # (런타임 추론 실패로 인한 폴백은 드물며 그 경우는 서버 로그로 표면화된다.)
        if samrefiner_available():
            return "SAMRefiner 딥러닝 정밀화 적용"
        return "SAMRefiner 미설치 → 룰베이스 정밀화로 폴백"

    def segment(self, image: Image.Image, max_regions: int) -> list[SegmentRegion]:
        import numpy as np

        masks, infer_arr, inv, orig_w, orig_h = generate_sam2_masks(image, max_regions)
        init = [np.asarray(m["segmentation"], dtype=bool) for m in masks]

        if samrefiner_available():
            try:
                refined = run_samrefiner(infer_arr, init)
            except Exception:  # 딥러닝 정밀화 실패 → 룰베이스 폴백(원인은 로그)
                logger.exception("SAMRefiner 정밀화 실패 → 룰베이스 폴백")
                refined = [refine_mask_edges(m, infer_arr) for m in init]
        else:
            logger.warning("SAMRefiner 미설치 → 룰베이스 정밀화로 폴백(sam2_refiner_dl)")
            refined = [refine_mask_edges(m, infer_arr) for m in init]

        segments: list[SegmentRegion] = []
        for i, mask in enumerate(refined):
            poly = mask_to_polygon(mask)
            if len(poly) < 3:
                continue
            segments.append(
                _segment_from_polygon(poly, inv, orig_w, orig_h, len(segments) + 1, i)
            )
        return segments
