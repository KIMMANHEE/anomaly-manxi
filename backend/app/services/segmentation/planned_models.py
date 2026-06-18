"""아직 구현되지 않은(planned) 모델들 — 메타데이터만 등록.

레지스트리/드롭다운/채팅 설명에는 노출되지만 `is_available()=False`라
선택 시 mock fallback + "구현 예정" 안내가 나간다. 구현 순서: SAM2Refiner → SAM3/EdgeSAM.
실제 구현 시 이 클래스를 전용 모듈(`sam2refiner_model.py` 등)로 옮겨 채운다.
"""
from __future__ import annotations

from PIL import Image

from app.schemas import SegmentRegion
from app.services.segmentation.base import SegmentationModel


class _PlannedModel(SegmentationModel):
    status = "planned"

    def is_available(self) -> bool:
        return False

    def segment(self, image: Image.Image, max_regions: int) -> list[SegmentRegion]:
        raise NotImplementedError(f"{self.id} 모델은 아직 구현되지 않았습니다.")


class SAM2RefinerSegmentation(_PlannedModel):
    id = "sam2_refiner"
    label = "SAM2Refiner"
    features = (
        "SAM2 출력을 글로벌-로컬 크롭 정렬·마스크 정제로 다듬어 미세 에지를 복원하는 "
        "고해상도 특화 정밀화 모델(ICCV 2025)."
    )
    use_cases = "초고해상도·미세 구조(가는 와이어, 미세 결함)에서 정밀한 경계가 필요할 때."
    expected_effects = "SAM2 대비 경계 정확도 향상. 다음 구현 단계 대상."
    requires = ("torch", "sam2")


class SAM3Segmentation(_PlannedModel):
    id = "sam3"
    label = "SAM3"
    features = (
        "텍스트 구절·예시로 개념을 지정하는 Promptable Concept Segmentation(PCS). "
        "검출(What)과 위치(Where)를 분리해 가양성을 줄인다."
    )
    use_cases = "'전극', 'Tab'처럼 이름(개념)으로 특정 영역만 분할하고 싶을 때."
    expected_effects = "개념 기반 선택적 분할. 향후 구현 예정."
    requires = ("torch", "sam3")


class EdgeSAMSegmentation(_PlannedModel):
    id = "edge_sam"
    label = "EdgeSAM"
    features = "RepViT 기반 경량 모델. 모바일/엣지에서 초고속 추론(프롬프트-인-더-루프 증류)."
    use_cases = "저전력·실시간 엣지 디바이스 배포가 필요할 때."
    expected_effects = "매우 빠른 추론·작은 메모리. 정밀도는 일부 양보. 향후 구현 예정."
    requires = ("edge_sam",)
