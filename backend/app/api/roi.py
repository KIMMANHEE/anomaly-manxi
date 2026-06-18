"""ROI 정밀화 API."""
from __future__ import annotations

from fastapi import APIRouter

from app.schemas import (
    RoiAutoRequest,
    RoiAutoResponse,
    RoiRefineRequest,
    RoiRefineResponse,
)
from app.services.roi_refine import auto_roi, refine_roi

router = APIRouter()


@router.post("/roi/refine", response_model=RoiRefineResponse)
def roi_refine(req: RoiRefineRequest) -> RoiRefineResponse:
    refined = refine_roi(req.rough_roi, req.image_width, req.image_height)
    return RoiRefineResponse(
        refined_roi=refined,
        note="딥러닝·룰베이스 보정(Phase 1 stub)으로 ROI를 산출했습니다.",
    )


@router.post("/roi/auto", response_model=RoiAutoResponse)
def roi_auto(req: RoiAutoRequest) -> RoiAutoResponse:
    """검사 이미지 로드 시 VLM이 대략적인 ROI를 자동 설정한다(Phase 1 placeholder)."""
    roi = auto_roi(req.image_width, req.image_height)
    return RoiAutoResponse(
        roi=roi,
        note="이미지를 분석해 대략적인 ROI를 자동 설정했습니다(Phase 1 placeholder).",
    )
