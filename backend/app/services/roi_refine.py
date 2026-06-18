"""ROI 정밀화.

Phase 1: 대략 박스를 살짝 다듬는 stub (가운데로 약간 수축 + 이미지 경계 클램프).
Phase 2: 여기에 **딥러닝 + 룰베이스 image processing**(에지/윤곽 기반 영역 보정 등)을
넣어 실제 ROI를 산출한다. 시그니처(`refine_roi`)는 유지한다.
"""
from __future__ import annotations

from app.schemas import Roi, RoiShape


def refine_roi(rough: Roi, image_width: int, image_height: int) -> Roi:
    if rough.shape == RoiShape.polygon and rough.points:
        # polygon은 현재 그대로 통과 (Phase 2에서 스냅/보정)
        return rough

    # rect: 5% 안쪽으로 수축해 "보정된 듯한" 결과를 만들고 경계 클램프
    pad_x = rough.width * 0.05
    pad_y = rough.height * 0.05
    x = max(0.0, rough.x + pad_x)
    y = max(0.0, rough.y + pad_y)
    w = max(1.0, rough.width - 2 * pad_x)
    h = max(1.0, rough.height - 2 * pad_y)
    if x + w > image_width:
        w = max(1.0, image_width - x)
    if y + h > image_height:
        h = max(1.0, image_height - y)
    return Roi(shape=RoiShape.rect, x=x, y=y, width=w, height=h)
