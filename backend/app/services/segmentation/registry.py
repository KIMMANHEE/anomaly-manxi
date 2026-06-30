"""세그멘테이션 모델 레지스트리.

새 모델 추가 = 클래스 작성 후 `_MODELS`에 인스턴스 등록 한 줄. 끝.

현재는 메인 실엔진 `SAM2Refiner(딥러닝)`(내부적으로 SAM2 백본으로 분할 → SAMRefiner
딥러닝 정밀화)과 폴백용 mock만 등록한다. (단독 SAM2·룰베이스 Refiner·SAM3·EdgeSAM은 제거)
"""
from __future__ import annotations

from app.schemas import SegmentModelInfo
from app.services.segmentation.base import SegmentationModel
from app.services.segmentation.mock_model import MockSegmentation
from app.services.segmentation.sam2refiner_dl_model import SAM2RefinerDLSegmentation

# 드롭다운 노출 순서 = 등록 순서
_MODELS: dict[str, SegmentationModel] = {
    m.id: m
    for m in (
        SAM2RefinerDLSegmentation(),
        MockSegmentation(),
    )
}

DEFAULT_MODEL = "sam2_refiner_dl"


def get_model(model_id: str | None) -> SegmentationModel:
    """모델 인스턴스 반환(없는 id는 mock)."""
    return _MODELS.get(model_id or DEFAULT_MODEL, _MODELS["mock"])


def list_model_infos() -> list[SegmentModelInfo]:
    return [m.info() for m in _MODELS.values()]


def known_model_ids() -> set[str]:
    return set(_MODELS.keys())
