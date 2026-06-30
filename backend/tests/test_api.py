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


def test_segment_models_list():
    r = client.get("/api/segment/models")
    assert r.status_code == 200
    models = r.json()
    ids = {m["id"] for m in models}
    # 현재 등록 모델은 메인 실엔진 + mock 둘뿐(단독 SAM2·룰 Refiner·SAM3·EdgeSAM 제거)
    assert ids == {"sam2_refiner_dl", "mock"}
    dl = next(m for m in models if m["id"] == "sam2_refiner_dl")
    # 이 환경엔 torch/sam2 미설치 → 사용 불가
    assert dl["available"] is False
    assert dl["status"] == "implemented"
    assert next(m for m in models if m["id"] == "mock")["available"] is True


def test_segment_returns_regions_with_max_and_fallback():
    files = {"image": ("test.png", _png_bytes(400, 300), "image/png")}
    r = client.post(
        "/api/segment", files=files, data={"model": "sam2_refiner_dl", "max_regions": 5}
    )
    assert r.status_code == 200
    body = r.json()
    # SAM2 백본 미설치 → mock fallback
    assert body["fallback"] is True
    assert body["model"] == "mock"
    segs = body["segments"]
    assert len(segs) == 5            # max_regions 반영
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


def test_chat_resegment_and_set_model():
    r = client.post("/api/chat", json={"message": "영역 8개로 나눠줘", "stage": "await_region"})
    op = r.json()["segment_op"]
    assert op["op"] == "resegment"
    assert op["max_regions"] == 8

    r2 = client.post("/api/chat", json={"message": "SAM2로 분할해줘", "stage": "await_region"})
    op2 = r2.json()["segment_op"]
    assert op2["op"] == "set_model"
    assert op2["model"] == "sam2_refiner_dl"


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


def test_detect_models_list():
    r = client.get("/api/detect/models")
    assert r.status_code == 200
    models = r.json()
    ids = {m["id"] for m in models}
    assert {"efficient_ad", "dinomaly2", "dlvp_clip", "mock"}.issubset(ids)
    eff = next(m for m in models if m["id"] == "efficient_ad")
    # 이 환경엔 torch/anomalib/체크포인트 미설치 → 사용 불가
    assert eff["available"] is False
    assert eff["status"] == "implemented"
    assert next(m for m in models if m["id"] == "dinomaly2")["status"] == "planned"
    assert next(m for m in models if m["id"] == "mock")["available"] is True


def test_models_expose_parameter_schema():
    seg = client.get("/api/segment/models").json()
    dl = next(m for m in seg if m["id"] == "sam2_refiner_dl")
    # SAM2 백본 파라미터(공용)가 딥러닝 리파이너 스키마에 그대로 노출된다.
    assert any(p["id"] == "pred_iou_thresh" for p in dl["parameters"])
    det = client.get("/api/detect/models").json()
    eff = next(m for m in det if m["id"] == "efficient_ad")
    ids = {p["id"] for p in eff["parameters"]}
    assert {"threshold", "min_component_size"}.issubset(ids)


def test_detect_accepts_params_field():
    roi = {"shape": "rect", "x": 50, "y": 50, "width": 150, "height": 150}
    files = {"image": ("test.png", _png_bytes(), "image/png")}
    data = {"roi": json.dumps(roi), "model": "mock", "params": json.dumps({"threshold": 0.3})}
    r = client.post("/api/detect", files=files, data=data)
    assert r.status_code == 200
    assert r.json()["heatmap_data_url"].startswith("data:image/png;base64,")


def test_detect_falls_back_to_mock_in_dev():
    roi = {"shape": "rect", "x": 50, "y": 50, "width": 150, "height": 150}
    files = {"image": ("test.png", _png_bytes(), "image/png")}
    # efficient_ad 미설치 → mock 폴백
    data = {"roi": json.dumps(roi), "model": "efficient_ad"}
    r = client.post("/api/detect", files=files, data=data)
    assert r.status_code == 200
    body = r.json()
    assert body["fallback"] is True
    assert body["model"] == "mock"
    assert body["heatmap_data_url"].startswith("data:image/png;base64,")
