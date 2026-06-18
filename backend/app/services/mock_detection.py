"""Mock anomaly detection.

Phase 1: 실제 모델 없이, 확정된 ROI 안에 합성 결함(가우시안 블롭)을 만들어
히트맵과 측정값을 생성한다. ROI bbox로부터 시드를 만들어 **결정론적**으로 동작한다.
Phase 3에서 이 모듈을 실제 PyTorch 추론으로 교체한다 (`run_detection` 시그니처 유지).
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

from app.schemas import (
    Defect,
    DefectMeasurements,
    DetectResponse,
    Point,
    Roi,
    RoiShape,
)
from app.services.measurements import measure_mask

# 결함 type 후보 (mock)
_DEFECT_TYPES = ["scratch", "dent", "crack", "stain", "contamination"]


def _roi_bbox(roi: Roi, w: int, h: int) -> tuple[int, int, int, int]:
    """ROI를 이미지 픽셀 기준 정수 bbox (x, y, bw, bh)로 변환·클램프."""
    if roi.shape == RoiShape.polygon and roi.points:
        xs = [p.x for p in roi.points]
        ys = [p.y for p in roi.points]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    else:
        x0, y0, x1, y1 = roi.x, roi.y, roi.x + roi.width, roi.y + roi.height
    x0 = max(0, int(math.floor(x0)))
    y0 = max(0, int(math.floor(y0)))
    x1 = min(w, int(math.ceil(x1)))
    y1 = min(h, int(math.ceil(y1)))
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


def _roi_mask(roi: Roi, w: int, h: int) -> np.ndarray:
    """ROI 내부 boolean 마스크 (H, W). polygon은 even-odd 점-내부 판정."""
    mask = np.zeros((h, w), dtype=bool)
    if roi.shape == RoiShape.polygon and len(roi.points) >= 3:
        xs = np.arange(w)
        ys = np.arange(h)
        gx, gy = np.meshgrid(xs, ys)
        inside = np.zeros((h, w), dtype=bool)
        pts = roi.points
        n = len(pts)
        j = n - 1
        for i in range(n):
            xi, yi = pts[i].x, pts[i].y
            xj, yj = pts[j].x, pts[j].y
            cond = ((yi > gy) != (yj > gy)) & (
                gx < (xj - xi) * (gy - yi) / ((yj - yi) + 1e-9) + xi
            )
            inside ^= cond
            j = i
        mask = inside
    else:
        x, y, bw, bh = _roi_bbox(roi, w, h)
        mask[y : y + bh, x : x + bw] = True
    return mask


def _jet(norm: np.ndarray) -> np.ndarray:
    """0..1 스칼라 맵을 RGB(0..255) jet 컬러맵으로 변환. (H, W) -> (H, W, 3)."""
    v = np.clip(norm, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def run_detection(image: Image.Image, roi: Roi) -> DetectResponse:
    rgb = image.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb).astype(float)

    bx, by, bw, bh = _roi_bbox(roi, w, h)
    region_mask = _roi_mask(roi, w, h)

    # bbox 기반 결정론적 시드
    seed = (bx * 73856093) ^ (by * 19349663) ^ (bw * 83492791) ^ (bh * 2654435761)
    rng = np.random.default_rng(seed & 0xFFFFFFFF)

    yy, xx = np.mgrid[0:h, 0:w]
    score = np.zeros((h, w), dtype=float)

    n_defects = int(rng.integers(1, 3))  # 1~2개
    blob_masks: list[np.ndarray] = []
    blob_types: list[str] = []
    blob_conf: list[float] = []

    for _ in range(n_defects):
        cx = bx + rng.uniform(0.2, 0.8) * bw
        cy = by + rng.uniform(0.2, 0.8) * bh
        sigma = max(3.0, min(bw, bh) * float(rng.uniform(0.06, 0.16)))
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)))
        score += g
        blob_mask = (g > 0.5) & region_mask
        if blob_mask.any():
            blob_masks.append(blob_mask)
            blob_types.append(str(rng.choice(_DEFECT_TYPES)))
            blob_conf.append(float(round(rng.uniform(0.72, 0.98), 3)))

    # ROI 밖은 0
    score *= region_mask
    smax = score.max()
    if smax > 0:
        score /= smax

    # ---- 히트맵 합성: 원본 흑백을 어둡게 깔고 jet 오버레이 ----
    gray = arr.mean(axis=2)
    base = np.stack([gray, gray, gray], axis=-1) * 0.4
    heat = _jet(score).astype(float)
    alpha = np.clip(score, 0, 1)[..., None]
    composite = base * (1 - alpha) + heat * alpha
    heatmap_img = Image.fromarray(np.clip(composite, 0, 255).astype(np.uint8))

    buf = io.BytesIO()
    heatmap_img.save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    # ---- 결함 측정 ----
    defects: list[Defect] = []
    for i, m in enumerate(blob_masks):
        meas = measure_mask(m)
        defects.append(
            Defect(
                id=i + 1,
                type=blob_types[i],
                confidence=blob_conf[i],
                measurements=DefectMeasurements(
                    width=meas["width"],
                    height=meas["height"],
                    length=meas["length"],
                    area=meas["area"],
                    diameter=meas["diameter"],
                    perimeter=meas["perimeter"],
                    roundness=meas["roundness"],
                    pixel_positions=[Point(**p) for p in meas["pixel_positions"]],
                ),
            )
        )

    return DetectResponse(
        heatmap_data_url=data_url,
        heatmap_width=w,
        heatmap_height=h,
        defects=defects,
    )
