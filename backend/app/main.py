"""FastAPI 진입점.

개발 시에는 Vite dev 서버(5173)가 `/api`를 8000으로 프록시한다.
프로덕션에서는 `frontend/dist`를 빌드해 `app/static`에 두면 여기서 정적 서빙한다.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import chat, detect, roi, segment, settings, subpixel, train

app = FastAPI(title="anomaly-manxi", version="0.1.0")

# 개발용 CORS (Vite dev 서버)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/api", tags=["chat"])
app.include_router(roi.router, prefix="/api", tags=["roi"])
app.include_router(segment.router, prefix="/api", tags=["segment"])
app.include_router(detect.router, prefix="/api", tags=["detect"])
app.include_router(settings.router, prefix="/api", tags=["settings"])
app.include_router(subpixel.router, prefix="/api", tags=["subpixel"])
app.include_router(train.router, prefix="/api", tags=["train"])


@app.get("/api/health")
def health() -> dict:
    from app.services.detection import DEFAULT_MODEL
    from app.services.detection.registry import get_model

    default = get_model(DEFAULT_MODEL)
    # 기본 검출 엔진이 현재 환경에서 실제 동작 가능한지(아니면 mock 폴백)
    detection = default.id if default.is_available() else "mock"
    return {"status": "ok", "phase": 3, "detection": detection}


# 프로덕션 정적 서빙 (빌드 산출물이 있을 때만)
_static_dir = Path(__file__).parent / "static"
if _static_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")
