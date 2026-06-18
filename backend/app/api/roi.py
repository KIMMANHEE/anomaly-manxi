"""ROI 정밀화 API."""
from __future__ import annotations

from fastapi import APIRouter

from app.schemas import RoiRefineRequest, RoiRefineResponse
from app.services.roi_refine import refine_roi

router = APIRouter()


@router.post("/roi/refine", response_model=RoiRefineResponse)
def roi_refine(req: RoiRefineRequest) -> RoiRefineResponse:
    refined = refine_roi(req.rough_roi, req.image_width, req.image_height)
    return RoiRefineResponse(
        refined_roi=refined,
        note="딥러닝·룰베이스 보정(Phase 1 stub)으로 ROI를 산출했습니다.",
    )
