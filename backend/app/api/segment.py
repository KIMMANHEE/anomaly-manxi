"""다중 영역 자동 분할 API.

- GET  /api/segment/models : 선택 가능한 모델 목록(+ 가용 여부/설명)
- POST /api/segment         : 이미지 업로드 → 선택 모델로 분할(미가용 시 mock fallback)
"""
from __future__ import annotations

import io
import json

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image

from app.schemas import SegmentModelInfo, SegmentResponse
from app.services.segmentation import list_model_infos, run_segmentation

router = APIRouter()


@router.get("/segment/models", response_model=list[SegmentModelInfo])
def segment_models() -> list[SegmentModelInfo]:
    return list_model_infos()


@router.post("/segment", response_model=SegmentResponse)
async def segment(
    image: UploadFile = File(...),
    model: str = Form("sam2_refiner_dl"),
    max_regions: int = Form(10),
    params: str = Form("{}"),  # 라이브 파라미터 오버라이드(JSON)
) -> SegmentResponse:
    try:
        parsed = json.loads(params or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"잘못된 params: {exc}") from exc
    pil = Image.open(io.BytesIO(await image.read()))
    return run_segmentation(pil, model, max_regions, parsed)
