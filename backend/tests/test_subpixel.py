"""Subpixel 연산(/api/subpixel) 테스트 — numpy만 필요(torch 무관, dev에서 동작)."""
from __future__ import annotations

import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services import subpixel

client = TestClient(app)


def _png(w=40, h=30) -> bytes:
    arr = (np.random.default_rng(0).random((h, w, 3)) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_ops_listing():
    body = client.get("/api/subpixel/ops").json()
    ids = [o["id"] for o in body["ops"]]
    assert ids == ["dxdy", "dx", "dy", "roberts", "bilinear"]
    assert body["default"] == "dxdy"


def test_each_op_returns_same_size_heatmap():
    for op in ("dxdy", "dx", "dy", "roberts", "bilinear"):
        r = client.post(
            "/api/subpixel",
            files={"image": ("t.png", _png(40, 30), "image/png")},
            data={"op": op},
        )
        assert r.status_code == 200, op
        body = r.json()
        assert body["width"] == 40 and body["height"] == 30  # 원본 크기 유지
        assert body["data_url"].startswith("data:image/png;base64,")
        assert "vmin" in body and "vmax" in body


def test_heatmap_is_rgb():
    # 히트맵은 컬러(RGB) PNG여야 한다.
    r = client.post("/api/subpixel", files={"image": ("t.png", _png(), "image/png")}, data={"op": "dxdy"})
    data_url = r.json()["data_url"]
    raw = __import__("base64").b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(raw))
    assert img.mode == "RGB"


def test_minmax_window_changes_output():
    png = _png(50, 50)
    full = client.post("/api/subpixel", files={"image": ("t.png", png, "image/png")}, data={"op": "roberts", "min_pct": 0, "max_pct": 100}).json()
    windowed = client.post("/api/subpixel", files={"image": ("t.png", png, "image/png")}, data={"op": "roberts", "min_pct": 20, "max_pct": 60}).json()
    # 창을 좁히면 히트맵(색 매핑)이 달라진다.
    assert full["data_url"] != windowed["data_url"]


def test_unknown_op_is_422():
    r = client.post("/api/subpixel", files={"image": ("t.png", _png(), "image/png")}, data={"op": "nope"})
    assert r.status_code == 422


def test_compute_raw_shapes_are_scalar():
    gray = (np.random.default_rng(1).random((20, 25)) * 255).astype("uint8")
    for op in ("dxdy", "dx", "dy", "roberts", "bilinear"):
        out = subpixel.compute_raw(gray, op)
        assert out.shape == (20, 25)  # 모두 단일 스칼라 필드
        assert out.dtype == np.float32


def test_render_heatmap_rgb_and_range():
    gray = (np.random.default_rng(2).random((16, 16)) * 255).astype("uint8")
    rgb, vmin, vmax = subpixel.render_heatmap(gray, "dxdy", 10, 90)
    assert rgb.shape == (16, 16, 3) and rgb.dtype == np.uint8
    assert vmax >= vmin


def test_dxdy_matches_manual():
    gray = np.array([[0, 10], [20, 40]], dtype=np.uint8)
    dx, dy = subpixel.compute_dxdy(gray)
    assert dx[0, 0] == 10 and dx[1, 0] == 20
    assert dx[0, 1] == dx[0, 0] and dx[1, 1] == dx[1, 0]
    assert dy[0, 0] == 20 and dy[0, 1] == 30
    assert dy[1, 0] == dy[0, 0] and dy[1, 1] == dy[0, 1]
