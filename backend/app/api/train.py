"""학습 콘솔 API — EfficientAD enrollment를 UI에서 운용.

- 데이터셋 경로 조회·미리보기(서버 디스크, 베이스 밖 접근 차단)
- 학습 시작/상태/일시정지/재개/정지
- 완료 모델을 검출에 적용(`EFFICIENTAD_MODEL_PATH` 설정)

학습 자체는 `app.services.training`(백그라운드 스레드)이 수행. torch 없는 dev에선 start가 미가용 사유로 거부.
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from app.schemas import TrainStartRequest
from app.services import runtime_settings
from app.services.detection import list_model_infos as list_detect_infos
from app.services.segmentation import list_model_infos as list_segment_infos
from app.services.training import manager

router = APIRouter()

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_THUMB_MAX = 12


def _root() -> Path:
    """데이터셋 조회 베이스(기본: backend/). 베이스 밖 경로는 거부."""
    return Path(os.environ.get("TRAIN_DATASET_ROOT") or Path(__file__).resolve().parents[2]).resolve()


def _safe(rel: str | None) -> Path:
    root = _root()
    p = (root / (rel or "")).resolve()
    if p != root and root not in p.parents:
        raise HTTPException(status_code=400, detail="허용된 베이스 경로 밖입니다.")
    return p


def _thumb(path: Path) -> str | None:
    try:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        img.thumbnail((64, 64))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return None


@router.get("/train/datasets")
def list_datasets(path: str = Query("datasets")) -> dict:
    """베이스 하위 폴더·이미지 개수 + 샘플 썸네일(미리보기). path는 베이스 기준 상대."""
    p = _safe(path)
    if not p.is_dir():
        return {"path": path, "exists": False, "dirs": [], "image_count": 0, "thumbnails": []}
    dirs, images = [], []
    for entry in sorted(p.iterdir(), key=lambda e: e.name):
        if entry.is_dir():
            dirs.append(entry.name)
        elif entry.suffix.lower() in _IMG_EXTS:
            images.append(entry)
    thumbs = [t for t in (_thumb(f) for f in images[:_THUMB_MAX]) if t]
    return {
        "path": path,
        "exists": True,
        "dirs": dirs,
        "image_count": len(images),
        "thumbnails": thumbs,
    }


@router.post("/train/start")
def start_training(body: TrainStartRequest) -> dict:
    params = body.model_dump()
    try:
        manager.start(params)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return manager.status()


@router.get("/train/status")
def train_status() -> dict:
    return manager.status()


@router.post("/train/pause")
def train_pause() -> dict:
    manager.pause()
    return manager.status()


@router.post("/train/resume")
def train_resume() -> dict:
    manager.resume()
    return manager.status()


@router.post("/train/stop")
def train_stop() -> dict:
    manager.stop()
    return manager.status()


@router.post("/train/apply")
def train_apply() -> dict:
    """완료된 학습 산출물을 해당 엔진 경로로 적용.

    - efficient_ad → 검출 모델 경로(EFFICIENTAD_MODEL_PATH)
    - sam2_refiner → 분할 정밀화 체크포인트(SAM2REFINER_TRAINED_CHECKPOINT)
    """
    if not manager.out_path:
        raise HTTPException(status_code=400, detail="적용할 완료된 모델이 없습니다.")
    if not os.path.isfile(manager.out_path):
        raise HTTPException(status_code=400, detail=f"산출물 파일이 없습니다: {manager.out_path}")
    if manager.engine == "sam2_refiner":
        values = runtime_settings.set_overrides({"SAM2REFINER_TRAINED_CHECKPOINT": manager.out_path})
    else:
        values = runtime_settings.set_overrides({"EFFICIENTAD_MODEL_PATH": manager.out_path})
    return {
        "applied": manager.out_path,
        "engine": manager.engine,
        "values": values,
        "detect_models": list_detect_infos(),
        "segment_models": list_segment_infos(),
    }
