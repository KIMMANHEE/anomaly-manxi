import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _png_bytes(w=256, h=256) -> bytes:
    arr = (np.random.default_rng(0).random((h, w, 3)) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["detection"] == "mock"


def test_chat_await_region_no_roi():
    r = client.post("/api/chat", json={"message": "검사하고 싶어", "stage": "await_region"})
    assert r.status_code == 200
    assert r.json()["next_stage"] == "await_region"


def test_chat_proposes_roi_from_rough():
    payload = {
        "message": "여기 검사해줘",
        "stage": "await_region",
        "image_width": 1000,
        "image_height": 800,
        "rough_roi": {"shape": "rect", "x": 100, "y": 100, "width": 200, "height": 200},
    }
    r = client.post("/api/chat", json=payload)
    body = r.json()
    assert body["next_stage"] == "await_confirm"
    assert body["proposed_roi"] is not None


def test_roi_refine_clamps():
    payload = {
        "rough_roi": {"shape": "rect", "x": 10, "y": 10, "width": 100, "height": 100},
        "image_width": 500,
        "image_height": 500,
    }
    r = client.post("/api/roi/refine", json=payload)
    assert r.status_code == 200
    refined = r.json()["refined_roi"]
    assert refined["width"] <= 100
    assert refined["x"] >= 10


def test_roi_auto_returns_centered_box():
    r = client.post("/api/roi/auto", json={"image_width": 1000, "image_height": 800})
    assert r.status_code == 200
    roi = r.json()["roi"]
    assert roi["shape"] == "rect"
    # 중앙 ~70% 영역 (15% 마진)
    assert roi["x"] == 150
    assert roi["y"] == 120
    assert roi["width"] == 700
    assert roi["height"] == 560


def test_chat_adjusts_roi_from_prompt():
    payload = {
        "message": "오른쪽으로 옮기고 더 넓게",
        "stage": "await_region",
        "image_width": 1000,
        "image_height": 800,
        "rough_roi": {"shape": "rect", "x": 100, "y": 100, "width": 200, "height": 200},
    }
    r = client.post("/api/chat", json=payload)
    body = r.json()
    # 조정 의도는 await_region을 유지하고 조정된 ROI를 제안한다
    assert body["next_stage"] == "await_region"
    proposed = body["proposed_roi"]
    assert proposed is not None
    # 오른쪽 이동 → x 증가, 확대 → width 증가
    assert proposed["x"] > 100
    assert proposed["width"] > 200


def test_segment_returns_regions():
    r = client.post("/api/segment", json={"image_width": 1200, "image_height": 600})
    assert r.status_code == 200
    segs = r.json()["segments"]
    assert len(segs) >= 2
    assert segs[0]["is_roi"] is True
    assert len(segs[0]["points"]) >= 8


def test_chat_returns_segment_op():
    r = client.post(
        "/api/chat",
        json={"message": "2번 영역을 'tab'으로 이름 변경", "stage": "await_region"},
    )
    body = r.json()
    assert body["segment_op"] is not None
    assert body["segment_op"]["op"] == "rename"
    assert body["segment_op"]["target_id"] == 2
    assert body["segment_op"]["name"] == "tab"


def test_detect_returns_heatmap_and_defects():
    roi = {"shape": "rect", "x": 50, "y": 50, "width": 150, "height": 150}
    files = {"image": ("test.png", _png_bytes(), "image/png")}
    data = {"roi": json.dumps(roi)}
    r = client.post("/api/detect", files=files, data=data)
    assert r.status_code == 200
    body = r.json()
    assert body["heatmap_data_url"].startswith("data:image/png;base64,")
    assert body["heatmap_width"] == 256
    assert isinstance(body["defects"], list)
    if body["defects"]:
        d = body["defects"][0]
        for key in ("width", "height", "length", "area", "diameter"):
            assert key in d["measurements"]
        assert "roundness" not in d["measurements"]
