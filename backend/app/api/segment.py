"""다중 영역 자동 분할 API (Phase 1 mock)."""
from __future__ import annotations

from fastapi import APIRouter

from app.schemas import SegmentRequest, SegmentResponse
from app.services.segmentation import auto_segment

router = APIRouter()


@router.post("/segment", response_model=SegmentResponse)
def segment(req: SegmentRequest) -> SegmentResponse:
    """검사 이미지 로드 시 영역을 자동 분할한다(Phase 1 mock placeholder)."""
    segments = auto_segment(req.image_width, req.image_height)
    return SegmentResponse(
        segments=segments,
        note="이미지를 자동 분할했습니다. 각 영역의 이름과 ROI 여부를 지정하세요(Phase 1 mock).",
    )
