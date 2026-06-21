"""결함 검출 API.

- GET  /api/detect/models : 선택 가능한 검출 모델 목록(+ 가용 여부/설명)
- POST /api/detect        : 이미지 + ROI → 선택 모델로 검출(미가용 시 mock fallback)

ROI는 검출 입력이 아니라 측정·보고 범위로 쓰인다(기획서 §9.2).
"""
from __future__ import annotations

import io
import json

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.schemas import DetectModelInfo, DetectResponse, Roi
from app.services.detection import DEFAULT_MODEL, list_model_infos, run_detection

router = APIRouter()


@router.get("/detect/models", response_model=list[DetectModelInfo])
def detect_models() -> list[DetectModelInfo]:
    return list_model_infos()


@router.post("/detect", response_model=DetectResponse)
async def detect(
    image: UploadFile = File(...),
    roi: str = Form(...),
    model: str = Form(DEFAULT_MODEL),
    params: str = Form("{}"),  # 라이브 파라미터 오버라이드(JSON)
) -> DetectResponse:
    try:
        parsed_roi = Roi.model_validate_json(roi)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"잘못된 ROI: {exc}") from exc
    try:
        parsed_params = json.loads(params or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"잘못된 params: {exc}") from exc

    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw))
        pil.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail="이미지를 열 수 없습니다.") from exc

    return run_detection(pil, parsed_roi, model, parsed_params)
