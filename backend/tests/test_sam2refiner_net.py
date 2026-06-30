"""학습형 SAM2Refiner(재구성) — dev(torch 미설치) 안전성 + 통합 게이트 테스트.

GPU 의존 코드(modules/net/sam2_features)는 지연 import라 여기선 다루지 않는다. 검증 포인트는
"torch 없는 dev에서 import만으로 크래시 없음 + 미가용 게이트 + 폴백 체인 + 파라미터/설정 노출".
"""
from app.services import runtime_settings
from app.services.segmentation.registry import get_model
from app.services.segmentation.sam2refiner_net import (
    trained_available,
    trained_unavailable_reason,
)
from app.services.segmentation.sam2refiner_net.io import FORMAT


def test_trained_gate_unavailable_in_dev():
    # dev엔 torch 없음 → 미가용, 크래시 없이 사유 문자열 반환.
    assert trained_available() is False
    reason = trained_unavailable_reason()
    assert reason is not None and "torch" in reason


def test_format_tag():
    assert FORMAT.startswith("anomaly-manxi/sam2refiner-trained")


def test_run_trained_importable_without_torch():
    # __init__가 무거운 torch 모듈을 지연 import → import 자체는 dev에서도 성공해야 한다.
    from app.services.segmentation.sam2refiner_net import run_trained_sam2refiner

    assert callable(run_trained_sam2refiner)


def test_model_exposes_trained_params():
    ids = {p.id for p in get_model("sam2_refiner").parameters()}
    assert {"trained_threshold", "SAM2REFINER_TRAINED_CHECKPOINT", "SAM2REFINER_TRAINED_DEVICE"} <= ids


def test_trained_reload_keys_registered():
    assert "SAM2REFINER_TRAINED_CHECKPOINT" in runtime_settings.RELOAD_KEYS
    assert "SAM2REFINER_TRAINED_DEVICE" in runtime_settings.RELOAD_KEYS


def test_refinement_note_fallback_in_dev():
    # 학습형·SAMRefiner 모두 미설치(dev) → note는 룰베이스 폴백을 명시.
    note = get_model("sam2_refiner").refinement_note()
    assert "폴백" in note


def test_flush_caches_clears_net_cache_safely():
    # 새 _NET_CACHE 플러시가 dev에서 예외 없이 동작.
    runtime_settings.flush_caches()
