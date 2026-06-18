"""결함 검출 API.

이미지 바이트(multipart) + ROI(JSON 문자열)를 받아 mock 검출 결과를 반환한다.
"""
from __future__ import annotations

import io

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.schemas import DetectResponse, Roi
from app.services.mock_detection import run_detection

router = APIRouter()


@router.post("/detect", response_model=DetectResponse)
async def detect(
    image: UploadFile = File(...),
    roi: str = Form(...),
) -> DetectResponse:
    try:
        parsed_roi = Roi.model_validate_json(roi)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"잘못된 ROI: {exc}") from exc

    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw))
        pil.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail="이미지를 열 수 없습니다.") from exc

    return run_detection(pil, parsed_roi)
