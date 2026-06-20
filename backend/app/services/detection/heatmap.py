"""히트맵 합성/인코딩 유틸 — 검출 엔진 공용.

원본 흑백을 어둡게 깔고, 0~1 이상 점수맵을 jet 컬러맵으로 오버레이해 PNG data URL로 인코딩한다.
mock과 동일한 시각화라 mock↔실제 엔진 결과가 같은 형식으로 표시된다.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from app.services.mock_detection import _jet


def encode_heatmap(rgb_arr: np.ndarray, score: np.ndarray) -> str:
    """(H, W, 3) 원본 + (H, W) 0~1 점수 → PNG data URL(base64).

    mock_detection의 합성 로직과 동일: 흑백 base(40%) + jet 오버레이(점수 가중 알파).
    """
    gray = rgb_arr.mean(axis=2)
    base = np.stack([gray, gray, gray], axis=-1) * 0.4
    heat = _jet(score).astype(float)
    alpha = np.clip(score, 0, 1)[..., None]
    composite = base * (1 - alpha) + heat * alpha
    img = Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
