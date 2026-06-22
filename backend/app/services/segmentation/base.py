"""세그멘테이션 모델 추상 인터페이스 + 공통 유틸.

새 모델을 추가하려면 `SegmentationModel`을 상속해 `is_available`/`segment`를
구현하고 `registry.py`에 등록하면 된다(향후 모델 확장 지점).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from app.schemas import ModelParameter, SegmentModelInfo, SegmentRegion

# 영역별 표시 색상 팔레트(인덱스 순환)
PALETTE = [
    "#38bdf8",  # sky
    "#f97316",  # orange
    "#a855f7",  # violet
    "#22c55e",  # green
    "#eab308",  # yellow
    "#ec4899",  # pink
    "#14b8a6",  # teal
    "#f43f5e",  # rose
]


class SegmentationModel(ABC):
    """ROI 자동 분할 모델 공통 인터페이스."""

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
    def segment(
        self, image: Image.Image, max_regions: int, params: dict | None = None
    ) -> list[SegmentRegion]:
        """이미지를 최대 max_regions개의 영역으로 분할. params=라이브 튜닝 오버라이드."""

    def parameters(self) -> list[ModelParameter]:
        """이 모델의 튜닝 파라미터 스키마(없으면 빈 리스트)."""
        return []

    def refinement_note(self) -> str | None:
        """현재 환경에서 실제로 적용되는 정밀화 레인을 한 줄로 설명(없으면 None).

        모델이 내부적으로 선택 의존성에 따라 동작이 달라질 때, 사용자가 로그를 보지 않고도
        결과 note에서 무엇이 적용됐는지 알 수 있게 한다(예: 딥러닝 정밀화 vs 룰베이스 폴백).
        """
        return None

    def comparison_report(self) -> str | None:
        """직전 분할에 대한 추가 진단 리포트(여러 줄 가능, 없으면 None).

        예: 딥러닝 정밀화 모델이 룰베이스 대비 영역별 IoU/픽셀차를 함께 보고해, 사용자가 모델을
        바꿔가며 분할할 때 채팅에서 바로 효과를 수치로 확인하게 한다.
        """
        return None

    def unavailable_reason(self) -> str | None:
        """미가용 사유(가용하면 None). 구체 모델이 오버라이드해 원인을 표면화한다."""
        if self.is_available():
            return None
        return (
            "구현 예정입니다."
            if self.status == "planned"
            else "필요한 라이브러리/체크포인트가 없습니다."
        )

    def info(self) -> SegmentModelInfo:
        return SegmentModelInfo(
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
