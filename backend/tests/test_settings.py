"""재로딩 설정(runtime_settings) + /api/settings 테스트."""
import json

from fastapi.testclient import TestClient

from app.main import app
from app.services import runtime_settings
from app.services.segmentation import get_model as get_seg_model

client = TestClient(app)


def test_get_priority(monkeypatch):
    # override > env > default
    monkeypatch.delenv("SAM2_DEVICE", raising=False)
    assert runtime_settings.get("SAM2_DEVICE", "cpu") == "cpu"  # default
    monkeypatch.setenv("SAM2_DEVICE", "cuda")
    assert runtime_settings.get("SAM2_DEVICE", "cpu") == "cuda"  # env
    runtime_settings._OVERRIDES["SAM2_DEVICE"] = "cpu"
    try:
        assert runtime_settings.get("SAM2_DEVICE") == "cpu"  # override wins
    finally:
        runtime_settings._OVERRIDES.pop("SAM2_DEVICE", None)


def test_set_overrides_persists_and_flushes(monkeypatch, tmp_path):
    f = tmp_path / "rs.json"
    monkeypatch.setenv("RUNTIME_SETTINGS_PATH", str(f))
    from app.services.segmentation.sam2_model import _GENERATOR_CACHE

    _GENERATOR_CACHE[("dummy",)] = object()
    try:
        runtime_settings.set_overrides({"SAM2_DEVICE": "cpu", "BOGUS_KEY": "x"})
        assert runtime_settings.get("SAM2_DEVICE") == "cpu"
        saved = json.loads(f.read_text())
        assert saved["SAM2_DEVICE"] == "cpu"
        assert "BOGUS_KEY" not in saved  # RELOAD_KEYS 외 키는 거부
        assert _GENERATOR_CACHE == {}  # 적용 시 캐시 플러시
    finally:
        runtime_settings.set_overrides({"SAM2_DEVICE": ""})  # 해제(env로 복귀)
        assert "SAM2_DEVICE" not in runtime_settings._OVERRIDES


def test_settings_endpoints(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNTIME_SETTINGS_PATH", str(tmp_path / "rs.json"))
    r = client.get("/api/settings")
    assert r.status_code == 200
    body = r.json()
    assert "SAM2_DEVICE" in body["values"]
    assert any(m["id"] == "efficient_ad" for m in body["detect_models"])

    r2 = client.post("/api/settings", json={"values": {"EFFICIENTAD_DEVICE": "cpu"}})
    assert r2.status_code == 200
    assert r2.json()["values"]["EFFICIENTAD_DEVICE"] == "cpu"
    # cleanup
    client.post("/api/settings", json={"values": {"EFFICIENTAD_DEVICE": ""}})


def test_dlvp_clip_reload_keys_present():
    assert {"DLVP_CLIP_DEVICE", "DLVP_CLIP_MODEL"}.issubset(set(runtime_settings.RELOAD_KEYS))


def test_train_keys_present_and_persist_without_flush(monkeypatch, tmp_path):
    assert {"EFFICIENTAD_MODEL_SIZE", "EFFICIENTAD_ITERATIONS", "EFFICIENTAD_QUANTILE_A"}.issubset(
        set(runtime_settings.TRAIN_KEYS)
    )
    monkeypatch.setenv("RUNTIME_SETTINGS_PATH", str(tmp_path / "rs.json"))
    from app.services.segmentation.sam2_model import _GENERATOR_CACHE

    _GENERATOR_CACHE[("dummy",)] = object()
    try:
        # 학습 키만 바꾸면 저장되되 추론 캐시는 플러시하지 않는다(reload와 구분)
        runtime_settings.set_overrides({"EFFICIENTAD_ITERATIONS": "5000"})
        assert runtime_settings.get("EFFICIENTAD_ITERATIONS") == "5000"
        assert _GENERATOR_CACHE != {}
        # GET /api/settings 값에 학습 키도 포함된다
        assert "EFFICIENTAD_ITERATIONS" in runtime_settings.current()
    finally:
        runtime_settings.set_overrides({"EFFICIENTAD_ITERATIONS": ""})
        _GENERATOR_CACHE.clear()


def test_models_expose_reload_params():
    # SAM2 백본의 재로딩 파라미터가 딥러닝 리파이너 스키마에 그대로 노출된다.
    reload_ids = {
        p.id for p in get_seg_model("sam2_refiner_dl").parameters() if p.scope == "reload"
    }
    assert {"SAM2_CHECKPOINT", "SAM2_MODEL_CFG", "SAM2_DEVICE"}.issubset(reload_ids)
    # 모든 파라미터는 의미·기대효과 보유(UI 표시)
    for p in get_seg_model("sam2_refiner_dl").parameters():
        assert p.description and p.effect
