import math

import numpy as np

from app.services.measurements import (
    mask_to_polygon,
    measure_mask,
    perimeter_of_mask,
    refine_mask_edges,
)


def test_mask_to_polygon_square():
    m = np.zeros((60, 60), dtype=bool)
    m[20:40, 30:50] = True  # bbox: x(col) 30..49, y(row) 20..39
    poly = mask_to_polygon(m)
    assert len(poly) >= 3
    xs = [p["x"] for p in poly]
    ys = [p["y"] for p in poly]
    assert min(xs) >= 30 and max(xs) <= 49
    assert min(ys) >= 20 and max(ys) <= 39


def test_mask_to_polygon_empty():
    assert mask_to_polygon(np.zeros((10, 10), dtype=bool)) == []


def test_empty_mask():
    m = np.zeros((50, 50), dtype=bool)
    res = measure_mask(m)
    assert res["area"] == 0.0
    assert res["pixel_positions"] == []


def test_filled_square_measurements():
    m = np.zeros((100, 100), dtype=bool)
    m[20:40, 30:50] = True  # 20x20 정사각형
    res = measure_mask(m)
    assert res["area"] == 400.0
    assert res["width"] == 20.0
    assert res["height"] == 20.0
    # 등가 원 지름 = 2*sqrt(area/pi)
    assert math.isclose(res["diameter"], 2 * math.sqrt(400 / math.pi), rel_tol=1e-6)
    # 둘레 픽셀(테두리) = 20*4 - 4 = 76
    assert res["perimeter"] == 76.0
    # 'lotus'(roundness)는 측정 항목에서 제외됨
    assert "roundness" not in res


def test_disk_diameter_matches_area():
    """원형 마스크의 등가 지름이 면적과 일관적인지 확인."""
    h = w = 201
    yy, xx = np.mgrid[0:h, 0:w]
    r = 60
    disk = (xx - 100) ** 2 + (yy - 100) ** 2 <= r * r
    res = measure_mask(disk)
    assert math.isclose(res["diameter"], 2 * math.sqrt(res["area"] / math.pi), rel_tol=1e-6)
    # 등가 지름은 실제 지름(2r)에 근접
    assert abs(res["diameter"] - 2 * r) < 4


def test_pixel_positions_ordered_as_contour():
    """원형 마스크의 경계점이 무게중심 기준 각도 순서로 정렬되는지 확인.

    윤곽선 순서면 연속한 두 점이 각도상 단조 증가하므로, 인접 점 사이의
    화면상 거리가 래스터 순서보다 작아진다(지그재그가 없음).
    """
    h = w = 121
    yy, xx = np.mgrid[0:h, 0:w]
    disk = (xx - 60) ** 2 + (yy - 60) ** 2 <= 40 * 40
    res = measure_mask(disk)
    pts = res["pixel_positions"]
    assert len(pts) > 8
    cx = sum(p["x"] for p in pts) / len(pts)
    cy = sum(p["y"] for p in pts) / len(pts)
    angles = [math.atan2(p["y"] - cy, p["x"] - cx) for p in pts]
    # 각도가 (마지막→처음 wrap 1회를 제외하고) 단조 증가해야 한다
    wraps = sum(1 for a, b in zip(angles, angles[1:]) if b < a)
    assert wraps <= 1


def test_refine_mask_edges_preserves_shape_and_type():
    """SAM2Refiner 정밀화: 동일 shape·boolean 반환, 잡음 있어도 사각형 유지.

    cv2 미설치(개발 컨테이너)면 입력 마스크를 그대로 반환하고, 설치돼 있으면
    정밀화 결과를 반환한다. 어느 경로든 크래시 없이 유효한 마스크여야 한다.
    """
    rng = np.random.default_rng(0)
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True
    # 경계 근처 잡음(일부 픽셀 뒤집기)
    noise = rng.random((64, 64)) < 0.03
    noisy = mask ^ noise
    guide = np.zeros((64, 64, 3), dtype=np.uint8)
    guide[16:48, 16:48] = 200

    out = refine_mask_edges(noisy, guide)
    assert out.shape == mask.shape
    assert out.dtype == bool
    assert out.any()  # 비어버리지 않음
    # 중심부는 전경으로 유지(정밀화/폴백 어느 경로든)
    assert out[32, 32]


def test_refine_mask_edges_empty():
    empty = np.zeros((20, 20), dtype=bool)
    out = refine_mask_edges(empty, np.zeros((20, 20, 3), dtype=np.uint8))
    assert out.shape == empty.shape
    assert not out.any()


def test_perimeter_coords_shape():
    m = np.zeros((30, 30), dtype=bool)
    m[5:15, 5:15] = True
    per, coords = perimeter_of_mask(m)
    assert per == coords.shape[0]
    assert coords.shape[1] == 2
