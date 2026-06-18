"""결함 측정 계산.

Phase 1에서는 외부 의존성(OpenCV) 없이 numpy만으로 boolean 마스크에서
측정값을 계산한다. Phase 3에서 동일한 인터페이스를 cv2 contour 기반 구현으로
교체할 수 있다 (`measure_mask` 시그니처 유지).

roundness(원형도, 사용자가 말한 "lotus") = 4*pi*area / perimeter^2.
"""
from __future__ import annotations

import math

import numpy as np


def perimeter_of_mask(mask: np.ndarray) -> tuple[float, np.ndarray]:
    """경계 픽셀 수로 둘레를 근사하고, 경계 픽셀 좌표((row, col) 배열)를 반환.

    경계 픽셀 = 마스크 내부이면서 4-이웃 중 하나라도 외부(또는 영상 밖)인 픽셀.
    """
    m = mask.astype(bool)
    if not m.any():
        return 0.0, np.empty((0, 2), dtype=int)

    padded = np.pad(m, 1, mode="constant", constant_values=False)
    up = padded[:-2, 1:-1]
    down = padded[2:, 1:-1]
    left = padded[1:-1, :-2]
    right = padded[1:-1, 2:]
    interior = up & down & left & right  # 4-이웃이 모두 내부
    boundary = m & ~interior

    coords = np.argwhere(boundary)  # (N, 2) -> (row, col)
    return float(coords.shape[0]), coords


def measure_mask(mask: np.ndarray, max_positions: int = 200) -> dict:
    """boolean/0-1 마스크에서 결함 측정값을 계산한다.

    반환 키: width, height, length, area, diameter, perimeter, roundness,
    pixel_positions(list[{"x", "y"}]).
    좌표계는 x=col, y=row (이미지 픽셀 기준).
    """
    m = mask.astype(bool)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return {
            "width": 0.0, "height": 0.0, "length": 0.0, "area": 0.0,
            "diameter": 0.0, "perimeter": 0.0, "roundness": 0.0,
            "pixel_positions": [],
        }

    area = float(xs.size)

    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    width = float(x_max - x_min + 1)
    height = float(y_max - y_min + 1)

    perimeter, boundary = perimeter_of_mask(m)

    # 등가 원 지름
    diameter = 2.0 * math.sqrt(area / math.pi)

    # 원형도(roundness): 4*pi*area / perimeter^2, [0, 1]로 클램프
    if perimeter > 0:
        roundness = (4.0 * math.pi * area) / (perimeter * perimeter)
    else:
        roundness = 0.0
    roundness = max(0.0, min(1.0, roundness))

    # 주축(major axis) 길이: 좌표 공분산의 최대 고유값 기반 등가 타원 추정
    coords = np.column_stack((xs, ys)).astype(float)
    coords -= coords.mean(axis=0, keepdims=True)
    if coords.shape[0] >= 2:
        cov = np.cov(coords, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)
        lam_max = float(max(eigvals.max(), 0.0))
        length = 4.0 * math.sqrt(lam_max)  # 등가 타원 장축 길이 근사
    else:
        length = 1.0
    length = max(length, max(width, height) * 0.0)  # 음수 방지

    # 대표 픽셀 좌표(경계에서 균등 샘플링)
    if boundary.shape[0] > 0:
        step = max(1, boundary.shape[0] // max_positions)
        sampled = boundary[::step][:max_positions]
        pixel_positions = [{"x": int(c), "y": int(r)} for r, c in sampled]
    else:
        pixel_positions = []

    return {
        "width": width,
        "height": height,
        "length": float(length),
        "area": area,
        "diameter": float(diameter),
        "perimeter": float(perimeter),
        "roundness": float(roundness),
        "pixel_positions": pixel_positions,
    }
