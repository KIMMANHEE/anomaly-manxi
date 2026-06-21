"""Mock 검출 모델 — 기존 `services/mock_detection.run_detection`을 레지스트리에 이식.

GPU/딥러닝 없이 ROI 안에 합성 결함(가우시안 블롭)을 만들어 히트맵·측정값을 생성한다.
실제 검출력은 없고, UI/워크플로우/측정·표시 경로 검증용이다.
"""
from __future__ import annotations

from PIL import Image

from app.schemas import DetectResponse, Roi
from app.services.detection.base import DetectionModel
from app.services.mock_detection import run_detection as _mock_run


class MockDetection(DetectionModel):
    id = "mock"
    label = "Mock (개발용)"
    status = "implemented"
    features = "딥러닝 모델 없이 numpy로 생성하는 가짜 검출(개발/테스트용)."
    use_cases = "GPU가 없는 개발 환경에서 UI·측정·표시 워크플로우 확인."
    expected_effects = "실제 검출력 없음. 실제 검출은 EfficientAD 등 모델을 설치하세요."

    def is_available(self) -> bool:
        return True

    def detect(
        self, image: Image.Image, roi: Roi, params: dict | None = None
    ) -> DetectResponse:
        return _mock_run(image, roi)
