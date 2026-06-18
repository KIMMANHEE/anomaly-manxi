import math

import numpy as np

from app.services.measurements import measure_mask, perimeter_of_mask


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


def test_disk_roundness_near_one():
    """원형에 가까운 마스크는 roundness가 1에 근접해야 한다."""
    h = w = 201
    yy, xx = np.mgrid[0:h, 0:w]
    r = 60
    disk = (xx - 100) ** 2 + (yy - 100) ** 2 <= r * r
    res = measure_mask(disk)
    assert 0.7 <= res["roundness"] <= 1.0
    assert res["roundness"] > 0.7


def test_roundness_in_range_for_square():
    m = np.zeros((80, 80), dtype=bool)
    m[10:50, 10:50] = True
    res = measure_mask(m)
    assert 0.0 <= res["roundness"] <= 1.0


def test_perimeter_coords_shape():
    m = np.zeros((30, 30), dtype=bool)
    m[5:15, 5:15] = True
    per, coords = perimeter_of_mask(m)
    assert per == coords.shape[0]
    assert coords.shape[1] == 2
