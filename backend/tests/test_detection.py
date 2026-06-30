"""검출 레지스트리 단위 테스트 (dev: torch/anomalib 미설치 환경).

세그멘테이션 레지스트리 테스트와 대칭. 실제 EfficientAD 추론은 GPU PC + 학습 산출물 필요라
여기서는 레지스트리 구성·게이팅·mock 폴백만 검증한다.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from app.schemas import Roi, RoiShape
from app.services.detection import known_model_ids, run_detection
from app.services.detection import efficientad_model as eff
from app.services.detection.efficientad_model import efficientad_available
from app.services.detection.registry import DEFAULT_MODEL, get_model


def _img(w=128, h=128) -> Image.Image:
    arr = (np.random.default_rng(0).random((h, w, 3)) * 255).astype("uint8")
    return Image.fromarray(arr)


def _roi() -> Roi:
    return Roi(shape=RoiShape.rect, x=20, y=20, width=80, height=80)


def test_registry_contains_expected_models():
    ids = known_model_ids()
    assert {"efficient_ad", "dinomaly2", "dlvp_clip", "mock"}.issubset(ids)
    assert DEFAULT_MODEL == "efficient_ad"


def test_detect_response_has_diagnostics_field():
    # dev(미설치) → mock 폴백: 진단은 실엔진(EfficientAD)만 채우므로 None
    resp = run_detection(_img(), _roi(), "efficient_ad")
    assert resp.fallback is True
    assert resp.diagnostics is None
    # 스키마 자체는 진단 필드를 가진다(실엔진이 채울 자리)
    assert "diagnostics" in type(resp).model_fields


def test_dlvp_clip_registered_and_gated():
    # dev(미설치): dlvp_clip 은 레지스트리에 있으나 미가용 → 선택 시 mock 폴백
    m = get_model("dlvp_clip")
    assert m.id == "dlvp_clip" and m.status == "implemented"
    assert m.is_available() is False
    assert m.unavailable_reason()  # torch/open_clip 미설치 사유
    resp = run_detection(_img(), _roi(), "dlvp_clip")
    assert resp.fallback is True and resp.model == "mock"


def test_dlvp_clip_exposes_object_name_param():
    params = get_model("dlvp_clip").parameters()
    ids = {p.id for p in params}
    assert "object_name" in ids and "threshold" in ids
    # 재로딩 파라미터(디바이스/모델)도 노출
    assert {"DLVP_CLIP_DEVICE", "DLVP_CLIP_MODEL"} & ids
    for p in params:
        assert p.description and p.effect


def test_efficientad_unavailable_reason_branches(monkeypatch, tmp_path):
    import importlib.util as iu

    # torch 미설치
    monkeypatch.setattr(iu, "find_spec", lambda name: None)
    assert eff.efficientad_unavailable_reason() == "torch 미설치"

    # raw 재구성: 추론에 anomalib 불필요 → torch만 있으면 다음 단계(경로)로 넘어간다
    # torch 있음 / 경로 미설정
    monkeypatch.setattr(iu, "find_spec", lambda name: object())
    monkeypatch.setattr(eff.runtime_settings, "get", lambda k, d=None: None)
    assert eff.efficientad_unavailable_reason() == "EFFICIENTAD_MODEL_PATH 미설정"

    # 경로 있으나 파일 없음
    monkeypatch.setattr(eff.runtime_settings, "get", lambda k, d=None: "/nope/x.pt")
    assert "체크포인트 파일 없음" in eff.efficientad_unavailable_reason()

    # 파일 존재 → 가용(None)
    f = tmp_path / "battery_tab.pt"
    f.write_text("x")
    monkeypatch.setattr(eff.runtime_settings, "get", lambda k, d=None: str(f))
    assert eff.efficientad_unavailable_reason() is None
    assert eff.efficientad_available() is True


def test_model_info_exposes_unavailable_reason():
    # dev(미설치 환경): efficient_ad 는 사유가 있고, mock 은 가용이라 None
    eff_info = get_model("efficient_ad").info()
    assert eff_info.available is False
    assert eff_info.unavailable_reason  # 비어있지 않은 사유 문자열
    mock_info = get_model("mock").info()
    assert mock_info.available is True
    assert mock_info.unavailable_reason is None


def test_efficientad_unavailable_in_dev():
    # torch/anomalib/체크포인트 없음 → import 없이 False 반환(크래시 없음)
    assert efficientad_available() is False
    assert get_model("efficient_ad").is_available() is False


def test_unknown_model_resolves_to_mock():
    assert get_model("does_not_exist").id == "mock"
    assert get_model(None).id == "efficient_ad"  # 기본값


def test_efficientad_falls_back_to_mock_in_dev():
    resp = run_detection(_img(), _roi(), "efficient_ad")
    assert resp.fallback is True
    assert resp.model == "mock"
    assert resp.heatmap_data_url.startswith("data:image/png;base64,")


def test_planned_model_falls_back_with_reason():
    resp = run_detection(_img(), _roi(), "dinomaly2")
    assert resp.fallback is True
    assert resp.model == "mock"
    assert "구현 예정" in resp.note


def test_mock_model_runs_directly():
    resp = run_detection(_img(), _roi(), "mock")
    assert resp.fallback is False
    assert resp.model == "mock"
    assert resp.heatmap_width == 128


def test_efficientad_exposes_parameters():
    eff = get_model("efficient_ad")
    specs = eff.parameters()
    ids = {p.id for p in specs}
    assert {"threshold", "min_component_size"}.issubset(ids)
    # 각 파라미터는 의미·기대효과를 갖는다(UI 표시용)
    for p in specs:
        assert p.description and p.effect
    # info()에도 그대로 노출
    assert ids.issubset({p.id for p in eff.info().parameters})


def test_detection_accepts_params_without_error():
    # dev에선 efficient_ad 미가용 → mock 폴백이지만 params 전달이 깨지지 않아야 함
    resp = run_detection(_img(), _roi(), "efficient_ad", {"threshold": 0.3})
    assert resp.fallback is True
    assert resp.model == "mock"


def test_mock_has_no_parameters():
    assert get_model("mock").parameters() == []


def test_efficientad_exposes_scoped_params():
    # raw 재구성: 검사(live)/학습(train)/재로딩(reload) 3 scope를 모두 노출
    specs = get_model("efficient_ad").parameters()
    by_scope: dict[str, set[str]] = {}
    for p in specs:
        by_scope.setdefault(p.scope, set()).add(p.id)
    assert {"threshold", "min_component_size", "map_weight"}.issubset(by_scope.get("live", set()))
    assert {"EFFICIENTAD_MODEL_SIZE", "EFFICIENTAD_IMAGE_SIZE", "EFFICIENTAD_ITERATIONS"}.issubset(
        by_scope.get("train", set())
    )
    assert {"EFFICIENTAD_MODEL_PATH", "EFFICIENTAD_DEVICE"}.issubset(by_scope.get("reload", set()))
    for p in specs:
        assert p.description and p.effect


def test_efficientad_package_imports_without_torch():
    # 패키지 __init__·io는 torch를 최상단 import하지 않아 dev에서 안전해야 한다
    import app.services.detection.efficientad as pkg  # noqa: F401
    from app.services.detection.efficientad import io

    assert io.FORMAT.startswith("anomaly-manxi/efficientad-raw")


def test_shared_helpers_promoted_to_common():
    # DLVP-CLIP/EfficientAD 공유 헬퍼가 common으로 승격돼 import·동작한다.
    import importlib.util as iu

    import pytest

    from app.services.detection.common import (
        connected_components,
        measure_components,
        normalize_for_display,
    )

    # normalize_for_display는 numpy만 의존 → 항상 검증
    assert normalize_for_display(np.zeros((4, 4))).max() == 0.0

    # 연결요소 라벨링은 cv2/scipy 중 하나 필요(dev엔 없을 수 있음) → 없으면 skip
    if iu.find_spec("cv2") is None and iu.find_spec("scipy") is None:
        pytest.skip("cv2/scipy 미설치(dev) → 연결요소 경로 생략")
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:6, 2:6] = True
    disp = normalize_for_display(np.ones((16, 16)))
    defects, found, kept = measure_components(mask, disp, 1)
    assert found == 1 and kept == 1 and len(defects) == 1
    _, n = connected_components(mask)
    assert n == 1
