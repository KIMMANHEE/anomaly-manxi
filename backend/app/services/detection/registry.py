"""검출 모델 레지스트리 (세그멘테이션 registry와 대칭).

새 모델 추가 = 클래스 작성 후 `_MODELS`에 인스턴스 등록 한 줄. 끝.
드롭다운 노출 순서 = 등록 순서(순차 로드맵: EfficientAD → Dinomaly2 → DLVP-CLIP → mock).
"""
from __future__ import annotations

from app.schemas import DetectModelInfo
from app.services.detection.base import DetectionModel
from app.services.detection.dlvp_clip_model import DlvpClipDetection
from app.services.detection.efficientad_model import EfficientAdDetection
from app.services.detection.mock_model import MockDetection
from app.services.detection.planned_models import Dinomaly2Detection

_MODELS: dict[str, DetectionModel] = {
    m.id: m
    for m in (
        EfficientAdDetection(),
        DlvpClipDetection(),
        Dinomaly2Detection(),
        MockDetection(),
    )
}

# 기본값은 1순위 엔진(EfficientAD). 미가용 환경(dev)에선 run_detection이 mock으로 폴백한다.
DEFAULT_MODEL = "efficient_ad"


def get_model(model_id: str | None) -> DetectionModel:
    """모델 인스턴스 반환(없는 id는 mock)."""
    return _MODELS.get(model_id or DEFAULT_MODEL, _MODELS["mock"])


def list_model_infos() -> list[DetectModelInfo]:
    return [m.info() for m in _MODELS.values()]


def known_model_ids() -> set[str]:
    return set(_MODELS.keys())
