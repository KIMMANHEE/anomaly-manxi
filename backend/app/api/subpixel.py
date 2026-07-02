"""Subpixel 연산 API — 2×2 커널 기반 인접 픽셀 관계 수치화 → 히트맵.

- GET  /api/subpixel/ops : 연산 종류 목록(id/label) — 프론트 드롭박스용
- POST /api/subpixel     : 이미지 + op + min/max(%) → 그레이스케일 연산 후
                           [min%, max%] 창으로 정규화한 jet 히트맵 PNG(data URL) 반환

검사 이미지를 좌측 하단 뷰어에 연산 결과(히트맵)로 보여주기 위한 엔드포인트.
슬라이더(min/max %)를 바꾸면 프론트가 이 엔드포인트를 재호출한다(float 정밀 재계산).
"""
from __future__ import annotations

import base64
import io
import time

import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.services import subpixel

router = APIRouter()


@router.get("/subpixel/ops")
def subpixel_ops() -> dict:
    return {"ops": [{"id": op, "label": label} for op, label in subpixel.OPS], "default": subpixel.DEFAULT_OP}


@router.post("/subpixel")
async def run_subpixel(
    image: UploadFile = File(...),
    op: str = Form(subpixel.DEFAULT_OP),
    min_pct: float = Form(0.0),   # 색 스케일 하한(값 범위의 %)
    max_pct: float = Form(100.0),  # 색 스케일 상한(값 범위의 %)
) -> dict:
    raw = await image.read()
    try:
        pil = Image.open(io.BytesIO(raw))
        pil.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail="이미지를 열 수 없습니다.") from exc

    gray = np.asarray(pil.convert("L"))  # (H, W) uint8
    t0 = time.perf_counter()
    try:
        rgb, vmin, vmax = subpixel.render_heatmap(gray, op, min_pct, max_pct)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    h, w = gray.shape
    return {
        "data_url": data_url,
        "width": int(w),
        "height": int(h),
        "op": op,
        "min_pct": min_pct,
        "max_pct": max_pct,
        "vmin": round(vmin, 3),
        "vmax": round(vmax, 3),
        "elapsed_ms": elapsed_ms,
    }
