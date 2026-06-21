"""ROI 자동 분할 — 모델 레지스트리 + 채팅 명령 파싱.

여러 세그멘테이션 모델(SAM2/SAM2Refiner/SAM3/EdgeSAM/mock)을 교체 선택할 수 있다.
요청 모델이 현재 환경에서 unavailable이면 mock으로 fallback 한다.
"""
from __future__ import annotations

import logging

from PIL import Image

from app.schemas import SegmentModelInfo, SegmentRegion, SegmentResponse
from app.services.segmentation.commands import parse_segment_command
from app.services.segmentation.mock_model import MockSegmentation, mock_segments
from app.services.segmentation.registry import (
    DEFAULT_MODEL,
    get_model,
    list_model_infos,
)

logger = logging.getLogger(__name__)

__all__ = [
    "parse_segment_command",
    "list_model_infos",
    "run_segmentation",
    "auto_segment",
    "mock_segments",
    "DEFAULT_MODEL",
]


def run_segmentation(
    image: Image.Image,
    model_id: str | None,
    max_regions: int = 10,
    params: dict | None = None,
) -> SegmentResponse:
    """선택 모델로 분할. unavailable이면 mock fallback. params=라이브 튜닝 오버라이드."""
    model = get_model(model_id)
    if model.is_available():
        try:
            segments = model.segment(image, max_regions, params)
        except Exception as exc:  # 추론 실패 → mock fallback + 원인 표면화
            logger.exception("%s 분할 실패", model.id)
            return _mock_fallback(
                image, max_regions, model.label, f"{model.label} 오류: {exc}"
            )
        if not segments:
            return SegmentResponse(
                segments=[],
                note=(
                    f"{model.label} 모델이 영역을 찾지 못했습니다. "
                    "'영역 수'를 늘리거나 다른 이미지를 시도하세요."
                ),
                model=model.id,
                model_label=model.label,
                fallback=False,
            )
        note = f"{model.label} 모델로 {len(segments)}개 영역을 분할했습니다."
        detail = model.refinement_note()  # 실제 적용된 정밀화 레인(있으면)
        if detail:
            note = f"{note} ({detail})"
        report = model.comparison_report()  # 룰베이스 대비 IoU 비교 등(있으면)
        if report:
            note = f"{note}\n\n{report}"
        return SegmentResponse(
            segments=segments,
            note=note,
            model=model.id,
            model_label=model.label,
            fallback=False,
        )
    # unavailable → mock
    reason = (
        "구현 예정 모델입니다."
        if model.status == "planned"
        else "필요한 라이브러리/체크포인트가 설치되지 않았습니다."
    )
    return _mock_fallback(image, max_regions, model.label, reason)


def _mock_fallback(
    image: Image.Image, max_regions: int, label: str, reason: str
) -> SegmentResponse:
    mock = MockSegmentation()
    segments = mock.segment(image, max_regions)
    return SegmentResponse(
        segments=segments,
        note=(
            f"'{label}'을(를) 사용할 수 없어({reason}) mock 분할로 대체했습니다. "
            "실제 추론은 모델 설치/문제 해결 후 가능합니다."
        ),
        model="mock",
        model_label=mock.label,
        fallback=True,
    )


def auto_segment(image_width: int, image_height: int, max_regions: int = 3) -> list[SegmentRegion]:
    """하위호환: width/height만으로 mock 분할(테스트/레거시)."""
    return mock_segments(image_width, image_height, max_regions)
