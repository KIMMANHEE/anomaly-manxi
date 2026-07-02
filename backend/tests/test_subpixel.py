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


def test_each_op_returns_same_size_png():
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


def test_unknown_op_is_422():
    r = client.post(
        "/api/subpixel",
        files={"image": ("t.png", _png(), "image/png")},
        data={"op": "nope"},
    )
    assert r.status_code == 422


def test_compute_shapes_and_channels():
    gray = (np.random.default_rng(1).random((20, 25)) * 255).astype("uint8")
    assert subpixel.compute(gray, "dxdy").shape == (20, 25, 3)  # RGB 합성
    for op in ("dx", "dy", "roberts", "bilinear"):
        assert subpixel.compute(gray, op).shape == (20, 25)  # 그레이스케일


def test_dxdy_matches_manual():
    gray = np.array([[0, 10], [20, 40]], dtype=np.uint8)
    dx, dy = subpixel.compute_dxdy(gray)
    # dx[:, :-1] = 열 차분; 마지막 열은 복제
    assert dx[0, 0] == 10 and dx[1, 0] == 20
    assert dx[0, 1] == dx[0, 0] and dx[1, 1] == dx[1, 0]
    # dy[:-1, :] = 행 차분; 마지막 행은 복제
    assert dy[0, 0] == 20 and dy[0, 1] == 30
    assert dy[1, 0] == dy[0, 0] and dy[1, 1] == dy[0, 1]
