"""결함 측정 계산.

Phase 1에서는 외부 의존성(OpenCV) 없이 numpy만으로 boolean 마스크에서
측정값을 계산한다. Phase 3에서 동일한 인터페이스를 cv2 contour 기반 구현으로
교체할 수 있다 (`measure_mask` 시그니처 유지).

측정 항목: width, height, length, area, diameter, perimeter, pixel_positions.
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


def _polygon_angle_sort(mask: np.ndarray, max_points: int) -> list[dict]:
    """numpy fallback: 경계점을 무게중심 각도순으로 정렬(볼록 마스크에 적합)."""
    _, boundary = perimeter_of_mask(mask)
    if boundary.shape[0] == 0:
        return []
    cy = boundary[:, 0].mean()
    cx = boundary[:, 1].mean()
    angles = np.arctan2(boundary[:, 0] - cy, boundary[:, 1] - cx)
    ordered = boundary[np.argsort(angles)]
    step = max(1, ordered.shape[0] // max_points)
    sampled = ordered[::step][:max_points]
    return [{"x": int(c), "y": int(r)} for r, c in sampled]


def mask_to_polygon(mask: np.ndarray, max_points: int = 80) -> list[dict]:
    """boolean 마스크의 외곽 윤곽을 순서가 보장된 폴리곤으로 반환.

    SAM2 등 세그멘테이션 마스크 → ROI 폴리곤(`SegmentRegion.points`) 변환에 쓴다.
    cv2가 있으면 `findContours`로 가장 큰 외곽선을 뽑아 `approxPolyDP`로 단순화(오목 형상도
    올바른 순서). cv2가 없거나 윤곽이 없으면 무게중심 각도정렬로 폴백한다.
    반환: [{"x": int, "y": int}, …] (x=col, y=row). 경계가 없으면 [].
    """
    m = np.ascontiguousarray(mask.astype(np.uint8))
    if m.sum() == 0:
        return []

    try:
        import cv2

        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return _polygon_angle_sort(m.astype(bool), max_points)
        # 가장 큰 외곽선 선택
        c = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        # 둘레의 0.5% 정도로 단순화(너무 적은 점 방지)
        approx = cv2.approxPolyDP(c, max(1.0, 0.005 * peri), True)
        pts = approx.reshape(-1, 2)  # (N, 2) -> (x=col, y=row)
        if pts.shape[0] < 3:
            pts = c.reshape(-1, 2)
        # 점이 너무 많으면 균등 다운샘플
        if pts.shape[0] > max_points:
            step = pts.shape[0] // max_points
            pts = pts[::step][:max_points]
        return [{"x": int(x), "y": int(y)} for x, y in pts]
    except Exception:
        # cv2 미설치/오류 → numpy 각도정렬 폴백
        return _polygon_angle_sort(m.astype(bool), max_points)


def measure_mask(mask: np.ndarray, max_positions: int = 200) -> dict:
    """boolean/0-1 마스크에서 결함 측정값을 계산한다.

    반환 키: width, height, length, area, diameter, perimeter,
    pixel_positions(list[{"x", "y"}]).
    좌표계는 x=col, y=row (이미지 픽셀 기준).
    """
    m = mask.astype(bool)
    ys, xs = np.nonzero(m)
    if xs.size == 0:
        return {
            "width": 0.0, "height": 0.0, "length": 0.0, "area": 0.0,
            "diameter": 0.0, "perimeter": 0.0,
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

    # 대표 픽셀 좌표(경계점을 윤곽선 순서로 정렬 후 균등 샘플링).
    # np.argwhere는 래스터(행 우선) 순서라 닫힌 윤곽선으로 이으면 지그재그가 된다.
    # mock 결함은 볼록한 가우시안 블롭이므로 무게중심 기준 각도로 정렬하면
    # 깔끔한 외곽선 순서가 된다(Phase 3에서 cv2.findContours로 교체).
    if boundary.shape[0] > 0:
        cy = boundary[:, 0].mean()
        cx = boundary[:, 1].mean()
        angles = np.arctan2(boundary[:, 0] - cy, boundary[:, 1] - cx)
        ordered = boundary[np.argsort(angles)]
        step = max(1, ordered.shape[0] // max_positions)
        sampled = ordered[::step][:max_positions]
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
        "pixel_positions": pixel_positions,
    }
