"""결함 검출 모델 추상 인터페이스.

세그멘테이션(`segmentation/base.py`)과 대칭. 새 검출 엔진을 추가하려면
`DetectionModel`을 상속해 `is_available`/`detect`를 구현하고 `registry.py`에 등록한다.

ROI는 **검출 입력이 아니라 측정·보고 범위**다(기획서 §9.2). 실제 엔진은 전체(정렬) 이미지에
검출을 수행하고 ROI 마스크와 교집합해 보고 대상 결함만 측정한다. mock은 개발용이라 ROI 안에
합성 결함을 만든다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from app.schemas import DetectModelInfo, DetectResponse, ModelParameter, Roi


class DetectionModel(ABC):
    """결함 검출 모델 공통 인터페이스."""

    id: str = "base"
    label: str = "Base"
    status: str = "planned"           # "implemented" | "planned"
    features: str = ""
    use_cases: str = ""
    expected_effects: str = ""
    requires: tuple[str, ...] = ()

    @abstractmethod
    def is_available(self) -> bool:
        """현재 환경에서 추론 가능한지(의존성/체크포인트 설치 여부)."""

    @abstractmethod
    def detect(
        self, image: Image.Image, roi: Roi, params: dict | None = None
    ) -> DetectResponse:
        """이미지에서 결함을 검출. ROI는 측정·보고 범위, params=라이브 튜닝 오버라이드.

        반환 `DetectResponse`의 `note`/`model`/`model_label`/`fallback`은 오케스트레이터
        (`run_detection`)가 채우므로 여기서는 비워 둬도 된다.
        """

    def parameters(self) -> list[ModelParameter]:
        """이 모델의 튜닝 파라미터 스키마(없으면 빈 리스트)."""
        return []

    def unavailable_reason(self) -> str | None:
        """미가용 사유(가용하면 None). 구체 모델이 오버라이드해 원인을 표면화한다."""
        if self.is_available():
            return None
        return (
            "구현 예정입니다."
            if self.status == "planned"
            else "필요한 라이브러리/체크포인트가 없습니다."
        )

    def info(self) -> DetectModelInfo:
        return DetectModelInfo(
            id=self.id,
            label=self.label,
            status=self.status,  # type: ignore[arg-type]
            available=self.is_available(),
            features=self.features,
            use_cases=self.use_cases,
            expected_effects=self.expected_effects,
            parameters=self.parameters(),
            unavailable_reason=self.unavailable_reason(),
        )
