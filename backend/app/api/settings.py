"""재로딩 설정 API — 체크포인트·디바이스 등 무거운 파라미터를 UI에서 교체.

POST 시 `runtime_settings`가 설정을 파일에 저장하고 모델 캐시를 비우므로, 다음 추론 때 새 설정으로
재적재된다. 응답에 갱신된 모델 가용성을 함께 실어 프런트가 드롭다운/available 상태를 갱신한다.
"""
from __future__ import annotations

from fastapi import APIRouter

from app.schemas import SettingsResponse, SettingsUpdate
from app.services import runtime_settings
from app.services.detection import list_model_infos as list_detect_infos
from app.services.segmentation import list_model_infos as list_segment_infos

router = APIRouter()


def _response(values: dict[str, str | None]) -> SettingsResponse:
    return SettingsResponse(
        values=values,
        segment_models=list_segment_infos(),
        detect_models=list_detect_infos(),
    )


@router.get("/settings", response_model=SettingsResponse)
def get_settings() -> SettingsResponse:
    return _response(runtime_settings.current())


@router.post("/settings", response_model=SettingsResponse)
def update_settings(body: SettingsUpdate) -> SettingsResponse:
    values = runtime_settings.set_overrides(dict(body.values))
    return _response(values)
