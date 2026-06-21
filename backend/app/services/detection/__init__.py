"""결함 검출 — 모델 레지스트리 + 오케스트레이터.

여러 검출 엔진(EfficientAD/Dinomaly2/DLVP-CLIP/mock)을 교체 선택할 수 있다.
요청 모델이 현재 환경에서 unavailable이면 mock으로 fallback 한다(세그멘테이션과 동일).
"""
from __future__ import annotations

import logging

from PIL import Image

from app.schemas import DetectResponse, Roi
from app.services.detection.mock_model import MockDetection
from app.services.detection.registry import (
    DEFAULT_MODEL,
    get_model,
    known_model_ids,
    list_model_infos,
)

logger = logging.getLogger(__name__)

__all__ = [
    "run_detection",
    "list_model_infos",
    "known_model_ids",
    "DEFAULT_MODEL",
]


def run_detection(
    image: Image.Image,
    roi: Roi,
    model_id: str | None = None,
    params: dict | None = None,
) -> DetectResponse:
    """선택 모델로 검출. unavailable/추론 실패면 mock fallback. params=라이브 튜닝 오버라이드."""
    model = get_model(model_id)
    if model.is_available():
        try:
            resp = model.detect(image, roi, params)
        except Exception as exc:  # 추론 실패 → mock fallback + 원인 표면화
            logger.exception("%s 검출 실패", model.id)
            return _mock_fallback(image, roi, model.label, f"{model.label} 오류: {exc}")
        note = f"{model.label} 모델로 {len(resp.defects)}개 결함을 검출했습니다."
        return resp.model_copy(
            update={
                "note": note,
                "model": model.id,
                "model_label": model.label,
                "fallback": False,
            }
        )
    # unavailable → mock
    reason = (
        "구현 예정 모델입니다."
        if model.status == "planned"
        else "필요한 라이브러리/체크포인트가 설치되지 않았습니다."
    )
    return _mock_fallback(image, roi, model.label, reason)


def _mock_fallback(
    image: Image.Image, roi: Roi, label: str, reason: str
) -> DetectResponse:
    mock = MockDetection()
    resp = mock.detect(image, roi)
    return resp.model_copy(
        update={
            "note": (
                f"'{label}'을(를) 사용할 수 없어({reason}) mock 검출로 대체했습니다. "
                "실제 추론은 모델 설치/학습 후 가능합니다."
            ),
            "model": mock.id,
            "model_label": mock.label,
            "fallback": True,
        }
    )
