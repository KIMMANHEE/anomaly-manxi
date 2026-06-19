"""SAM2Refiner — SAM2 자동 분할 + 룰베이스 경계 정밀화.

드롭다운에서 SAM2와 택일하는 독립 선택 모델이다. 내부적으로 "SAM2로 분할 →
각 마스크를 원본 이미지 에지에 스냅하는 룰베이스 정밀화"를 한 묶음으로 수행해
SAM2보다 정밀한 경계의 ROI를 돌려준다.

정밀화는 추가 딥러닝 모델·체크포인트 없이 OpenCV(가이디드 필터/모폴로지)로 한다.
SAM2 추론 자체는 SAM2Segmentation과 동일한 의존성(torch+sam2+체크포인트)이 필요하며,
추론 로직(`generate_sam2_masks`)과 가용성 체크(`sam2_available`)를 공유한다.

(향후 옵션) SAMRefiner(SAM v1) 같은 딥러닝 정밀화 레인은 별도 단계에서 추가 검토.
"""
from __future__ import annotations

from PIL import Image

from app.schemas import SegmentRegion
from app.services.measurements import mask_to_polygon, refine_mask_edges
from app.services.segmentation.base import SegmentationModel
from app.services.segmentation.sam2_model import (
    _segment_from_polygon,
    generate_sam2_masks,
    sam2_available,
)


class SAM2RefinerSegmentation(SegmentationModel):
    id = "sam2_refiner"
    label = "SAM2Refiner (룰베이스)"
    status = "implemented"
    features = (
        "SAM2로 분할한 뒤 각 마스크 경계를 원본 이미지 에지에 스냅(가이디드 필터·"
        "모폴로지)하는 룰베이스 정밀화. 추가 모델·체크포인트 없이 SAM2 결과의 경계를 다듬는다."
    )
    use_cases = "초고해상도·미세 구조(가는 와이어, 미세 결함)에서 SAM2보다 정밀한 경계가 필요할 때."
    expected_effects = (
        "SAM2의 256×256 보간으로 뭉개진 경계를 실제 에지에 정렬해 경계 정확도 향상. "
        "정밀화 단계만큼 SAM2보다 소폭 느릴 수 있음."
    )
    requires = ("torch", "sam2")

    def is_available(self) -> bool:
        # 정밀화(cv2)는 있으면 적용·없으면 폴백이라 가용성 게이트는 SAM2와 동일.
        return sam2_available()

    def segment(self, image: Image.Image, max_regions: int) -> list[SegmentRegion]:
        import numpy as np

        masks, infer_arr, inv, orig_w, orig_h = generate_sam2_masks(image, max_regions)
        segments: list[SegmentRegion] = []
        for i, m in enumerate(masks):
            mask = np.asarray(m["segmentation"], dtype=bool)
            refined = refine_mask_edges(mask, infer_arr)  # 원본 에지에 경계 스냅
            poly = mask_to_polygon(refined)
            if len(poly) < 3:
                continue
            segments.append(
                _segment_from_polygon(poly, inv, orig_w, orig_h, len(segments) + 1, i)
            )
        return segments
