"""재로딩 파라미터(체크포인트·디바이스 등) 서버 런타임 설정.

라이브 파라미터(요청마다)와 달리, 체크포인트/디바이스/model_type 같은 무거운 항목은 바꾸면 모델을
재적재해야 한다. 이를 UI에서 바꿔 적용(`set_overrides`)하면 해당 캐시를 비워 다음 추론 때 재적재되고,
설정은 JSON 파일에 저장돼 서버 재시작 후에도 유지된다.

모델 코드는 `os.environ.get(KEY)` 대신 `runtime_settings.get(KEY, default)`로 읽는다:
override(파일) → env → default 우선순위. (override가 빈 문자열이면 "해제"로 보고 env로 폴백.)
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

# UI에서 바꿀 수 있는 재로딩 키(= env 이름). 이 집합 외 키는 거부한다.
RELOAD_KEYS: tuple[str, ...] = (
    "SAM2_CHECKPOINT",
    "SAM2_MODEL_CFG",
    "SAM2_DEVICE",
    "SAMREFINER_SAM_CHECKPOINT",
    "SAMREFINER_MODEL_TYPE",
    "SAMREFINER_DEVICE",
    "SAMREFINER_USE_HQ",
    "SAM2REFINER_TRAINED_CHECKPOINT",
    "SAM2REFINER_TRAINED_DEVICE",
    "EFFICIENTAD_MODEL_PATH",
    "EFFICIENTAD_DEVICE",
    "DLVP_CLIP_DEVICE",
    "DLVP_CLIP_MODEL",
)

# 학습(enrollment) 파라미터 키. UI에서 설정하면 저장되고 **다음 학습 스크립트가 읽는다**.
# 추론에 즉시 영향을 주지 않으므로 변경 시 모델 캐시를 플러시하지 않는다(reload와 구분).
TRAIN_KEYS: tuple[str, ...] = (
    "EFFICIENTAD_MODEL_SIZE",
    "EFFICIENTAD_IMAGE_SIZE",
    "EFFICIENTAD_ITERATIONS",
    "EFFICIENTAD_LR",
    "EFFICIENTAD_QUANTILE_A",
    "EFFICIENTAD_QUANTILE_B",
    "EFFICIENTAD_PADDING",
    "EFFICIENTAD_PAD_MAPS",
)

# 파일에 영속되는 전체 키(재로딩 + 학습).
_PERSIST_KEYS: tuple[str, ...] = RELOAD_KEYS + TRAIN_KEYS

_DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "runtime_settings.json")


def _settings_path() -> str:
    return os.environ.get("RUNTIME_SETTINGS_PATH", _DEFAULT_PATH)


def _load() -> dict[str, str]:
    try:
        with open(_settings_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        # 영속 키(재로딩+학습)·문자열만 수용(파일 손상/외부 편집 방어)
        return {k: str(v) for k, v in data.items() if k in _PERSIST_KEYS and v is not None}
    except FileNotFoundError:
        return {}
    except (ValueError, OSError) as exc:
        logger.warning("runtime_settings 로드 실패(%s) → 빈 설정", exc)
        return {}


_OVERRIDES: dict[str, str] = _load()


def _save() -> None:
    try:
        with open(_settings_path(), "w", encoding="utf-8") as fh:
            json.dump(_OVERRIDES, fh, ensure_ascii=False, indent=2)
    except OSError as exc:
        logger.warning("runtime_settings 저장 실패(%s) → 메모리만 유지", exc)


def get(key: str, default: str | None = None) -> str | None:
    """override(빈 문자열 제외) → env → default."""
    val = _OVERRIDES.get(key)
    if val:  # 빈 문자열은 "해제"로 간주
        return val
    return os.environ.get(key, default)


def current() -> dict[str, str | None]:
    """모든 영속 키(재로딩+학습)의 effective 값(GET /api/settings용)."""
    return {key: get(key) for key in _PERSIST_KEYS}


def set_overrides(values: dict[str, object]) -> dict[str, str | None]:
    """재로딩/학습 키를 갱신 → 파일 저장. **재로딩 키가 바뀐 경우에만** 캐시 플러시."""
    reload_changed = False
    for key, raw in values.items():
        if key not in _PERSIST_KEYS:
            continue
        text = "" if raw is None else str(raw)
        if text == "":
            _OVERRIDES.pop(key, None)  # 해제 → env 기본으로 복귀
        else:
            _OVERRIDES[key] = text
        if key in RELOAD_KEYS:
            reload_changed = True
    _save()
    if reload_changed:  # 학습 키만 바뀌면 추론 모델 재적재 불필요
        flush_caches()
    return current()


def flush_caches() -> None:
    """모델 캐시를 비워 다음 추론 때 재적재되게 한다(지연 import로 순환 회피)."""
    try:
        from app.services.segmentation.sam2_model import _GENERATOR_CACHE

        _GENERATOR_CACHE.clear()
    except Exception:  # noqa: BLE001 - 캐시 비우기는 best-effort
        pass
    try:
        from app.services.segmentation.samrefiner import _SAM_CACHE

        _SAM_CACHE.clear()
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.services.segmentation.sam2refiner_net.infer import _NET_CACHE

        _NET_CACHE.clear()
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.services.detection.efficientad_model import _INFERENCER_CACHE

        _INFERENCER_CACHE.clear()
    except Exception:  # noqa: BLE001
        pass
    try:
        from app.services.detection.dlvp_clip_model import _MODEL_CACHE

        _MODEL_CACHE.clear()
    except Exception:  # noqa: BLE001
        pass
