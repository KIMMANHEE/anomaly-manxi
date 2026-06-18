"""ROI 정밀화.

Phase 1: 대략 박스를 살짝 다듬는 stub (가운데로 약간 수축 + 이미지 경계 클램프).
Phase 2: 여기에 **딥러닝 + 룰베이스 image processing**(에지/윤곽 기반 영역 보정 등)을
넣어 실제 ROI를 산출한다. 시그니처(`refine_roi`)는 유지한다.
"""
from __future__ import annotations

from app.schemas import Point, Roi, RoiShape

# 프롬프트 기반 ROI 조정 키워드 (Phase 1 룰베이스, Phase 2에서 VLM로 확장)
_ADJUST_KEYWORDS = (
    "위", "아래", "왼쪽", "오른쪽", "좌", "우", "상", "하",
    "넓게", "크게", "확대", "키워", "좁게", "작게", "축소", "줄여",
    "이동", "옮", "조정",
)


def auto_roi(image_width: int, image_height: int) -> Roi:
    """검사 이미지 로드 시 VLM이 대략적인 ROI를 자동 설정 — Phase 1 placeholder.

    Phase 2: 여기에서 VLM(이미지 이해)으로 검사 대상 영역을 추정한다.
    지금은 이미지 중앙 약 70% 영역을 사각형 ROI로 반환한다.
    """
    margin = 0.15
    x = image_width * margin
    y = image_height * margin
    w = max(1.0, image_width * (1 - 2 * margin))
    h = max(1.0, image_height * (1 - 2 * margin))
    return Roi(shape=RoiShape.rect, x=x, y=y, width=w, height=h)


def has_adjust_intent(message: str) -> bool:
    """채팅 메시지가 ROI 조정 의도를 담고 있는지(룰베이스) 판단."""
    return any(k in message for k in _ADJUST_KEYWORDS)


def _clamp_rect(x: float, y: float, w: float, h: float, iw: int, ih: int) -> Roi:
    w = max(1.0, min(w, float(iw)))
    h = max(1.0, min(h, float(ih)))
    x = min(max(0.0, x), max(0.0, iw - w))
    y = min(max(0.0, y), max(0.0, ih - h))
    return Roi(shape=RoiShape.rect, x=x, y=y, width=w, height=h)


def adjust_roi(roi: Roi, message: str, image_width: int, image_height: int) -> Roi:
    """채팅 프롬프트(룰베이스)로 ROI를 이동/확대/축소한다 — Phase 1 placeholder.

    Phase 2: VLM + 룰베이스 image processing으로 자연어 지시를 정밀 반영한다.
    """
    move_x = 0.0
    move_y = 0.0
    scale = 1.0
    if any(k in message for k in ("위", "상", "up")):
        move_y -= 0.1
    if any(k in message for k in ("아래", "하", "down")):
        move_y += 0.1
    if any(k in message for k in ("왼", "좌", "left")):
        move_x -= 0.1
    if any(k in message for k in ("오른", "우", "right")):
        move_x += 0.1
    if any(k in message for k in ("넓게", "크게", "확대", "키워")):
        scale *= 1.2
    if any(k in message for k in ("좁게", "작게", "축소", "줄여")):
        scale /= 1.2

    if roi.shape == RoiShape.polygon and roi.points:
        cx = sum(p.x for p in roi.points) / len(roi.points)
        cy = sum(p.y for p in roi.points) / len(roi.points)
        dx = move_x * image_width
        dy = move_y * image_height
        pts = [
            Point(
                x=min(max(0.0, cx + (p.x - cx) * scale + dx), float(image_width)),
                y=min(max(0.0, cy + (p.y - cy) * scale + dy), float(image_height)),
            )
            for p in roi.points
        ]
        return Roi(shape=RoiShape.polygon, points=pts)

    # rect: 중심 기준 스케일 + 평행이동
    cx = roi.x + roi.width / 2
    cy = roi.y + roi.height / 2
    w = roi.width * scale
    h = roi.height * scale
    cx += move_x * image_width
    cy += move_y * image_height
    return _clamp_rect(cx - w / 2, cy - h / 2, w, h, image_width, image_height)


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
