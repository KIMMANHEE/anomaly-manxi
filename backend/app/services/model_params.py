"""모델 라이브 파라미터 헬퍼.

요청으로 들어온 `params` dict에서 값을 꺼내 타입 변환하고, 없거나 잘못되면 기본값으로 폴백한다.
모델별 `segment()/detect()`가 env/하드코딩 대신 이 헬퍼로 라이브 오버라이드를 적용한다.
"""
from __future__ import annotations

from typing import Any, Callable


def pget(params: dict | None, key: str, default: Any, cast: Callable[[Any], Any]) -> Any:
    """params[key]를 cast로 변환해 반환. 없거나/None/변환실패면 default."""
    if not params or key not in params or params[key] is None:
        return default
    try:
        return cast(params[key])
    except (TypeError, ValueError):
        return default
