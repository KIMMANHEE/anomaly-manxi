"""아직 구현되지 않은(planned) 검출 모델 — 메타데이터만 등록.

레지스트리/드롭다운/설명에는 노출되지만 `is_available()=False`라 선택 시 mock fallback +
"구현 예정" 안내가 나간다. 순차 로드맵(기획서 §9.3): EfficientAD(구현) → Dinomaly2 → DLVP-CLIP(pending).
실제 구현 시 이 클래스를 전용 모듈(`efficientad_model.py`처럼)로 옮겨 채운다.
"""
from __future__ import annotations

from PIL import Image

from app.schemas import DetectResponse, Roi
from app.services.detection.base import DetectionModel


class _PlannedDetection(DetectionModel):
    status = "planned"

    def is_available(self) -> bool:
        return False

    def detect(
        self, image: Image.Image, roi: Roi, params: dict | None = None
    ) -> DetectResponse:
        raise NotImplementedError(f"{self.id} 모델은 아직 구현되지 않았습니다.")


class Dinomaly2Detection(_PlannedDetection):
    id = "dinomaly2"
    label = "Dinomaly2"
    features = (
        "DINOv2(ViT) 기반 재구성 이상탐지. 다품목을 단일 모델로 통합(MCU), "
        "품목당 8장 few-shot로 거의 SOTA, 고해상도(positive scaling) 지원."
    )
    use_cases = "다품목을 모델 하나로 운용하거나 품목별 정상 이미지가 매우 적을 때(few-shot)."
    expected_effects = "최상위 검출력·다품목 단일 모델. EfficientAD 검증 후 2순위 구현 예정."
    requires = ("torch", "dinomaly2")


class DlvpClipDetection(_PlannedDetection):
    id = "dlvp_clip"
    label = "DLVP-CLIP"
    features = "CLIP 기반 zero-shot(무학습) 이상탐지. 정상 학습 없이 즉시 동작."
    use_cases = "미등록 신규 품목 즉시 대응(콜드스타트)·학습 데이터가 거의 없을 때 폴백."
    expected_effects = "무학습 콜드스타트 대응. 픽셀 정밀도는 낮음. pending(지시 시 구현)."
    requires = ("torch", "open_clip")
