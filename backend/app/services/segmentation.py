"""다중 영역 자동 분할 + 채팅 명령 파싱.

Phase 1: 실제 모델(GPU) 없이 numpy만으로 이미지를 N개의 폴리곤 영역으로
나누는 **mock 세그멘테이션**이다. 이미지 로드 시 각 영역이 서로 다른 색으로
ROI 뷰어에 인덱스 숫자로 표시되고, 사용자가 이름/ROI여부를 부여한다.

Phase 3: `auto_segment`를 고해상도 class-agnostic SegEvery 추론으로 교체한다.
(후보: MGD-SAM2 / HRSAM++ / Lite-SAM(AutoPPN) / MobileSAMv2)
SegEvery 마스크 → 윤곽(contour) → `SegmentRegion`. 시그니처는 유지한다.
채팅 명령 파싱(`parse_segment_command`)도 Phase 2에서 LLM/도구호출로 교체한다.
"""
from __future__ import annotations

import math
import re

from app.schemas import Point, SegmentOp, SegmentRegion

# 영역별 표시 색상 팔레트(인덱스 순환)
_PALETTE = [
    "#38bdf8",  # sky
    "#f97316",  # orange
    "#a855f7",  # violet
    "#22c55e",  # green
    "#eab308",  # yellow
    "#ec4899",  # pink
    "#14b8a6",  # teal
]


def _ellipse_polygon(cx: float, cy: float, rx: float, ry: float, n: int = 28) -> list[Point]:
    """중심/반지름으로 타원 폴리곤(닫힌 윤곽)을 생성한다."""
    pts: list[Point] = []
    for i in range(n):
        t = 2 * math.pi * i / n
        pts.append(Point(x=cx + rx * math.cos(t), y=cy + ry * math.sin(t)))
    return pts


def auto_segment(image_width: int, image_height: int) -> list[SegmentRegion]:
    """이미지를 mock으로 여러 영역(타원 폴리곤)으로 분할한다 — Phase 1 placeholder.

    실제 모델 교체 지점: 고해상도 입력 → SegEvery 마스크 → 윤곽 → SegmentRegion.
    지금은 가로로 배치된 3개 영역을 결정적으로 생성한다(배터리 전극 예시 형태).
    """
    w = float(image_width)
    h = float(image_height)
    cy = h * 0.5
    ry = h * 0.30
    # 가로 1/4, 1/2, 3/4 지점에 3개 영역
    centers = [0.25, 0.5, 0.75]
    rx = w * 0.12
    segments: list[SegmentRegion] = []
    for i, fx in enumerate(centers):
        segments.append(
            SegmentRegion(
                id=i + 1,
                name="",
                is_roi=True,
                points=_ellipse_polygon(w * fx, cy, rx, ry),
                color=_PALETTE[i % len(_PALETTE)],
            )
        )
    return segments


# --------------------------------------------------------------------------- #
# 채팅 명령 파싱 (룰베이스 placeholder)
# --------------------------------------------------------------------------- #
_NUM_RE = re.compile(r"(\d+)\s*번")
_PX_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:px|픽셀)")
# "tab", 'tab', “tab” 등 따옴표로 감싼 이름
_NAME_RE = re.compile(r"['\"“”‘’](.+?)['\"“”‘’]")


def parse_segment_command(message: str) -> SegmentOp | None:
    """채팅 메시지에서 세그먼트 조작 명령을 추출한다(없으면 None).

    지원 예시:
      - "1번 영역을 왼쪽으로 3px 키워줘"        → adjust
      - "2번을 위로 5px 이동"                    → adjust
      - "1번 영역을 'tab'이라는 이름으로 변경"   → rename
      - "3번 영역은 ROI가 아니고 background야"   → reclassify(is_roi=False)
      - "2번은 ROI야"                            → reclassify(is_roi=True)
    """
    m = _NUM_RE.search(message)
    if not m:
        return None
    target_id = int(m.group(1))
    text = message

    # 1) 이름 변경: 따옴표로 감싼 이름 + (이름/명칭/변경/바꿔) 키워드
    name_m = _NAME_RE.search(text)
    if name_m and any(k in text for k in ["이름", "명칭", "변경", "바꿔", "rename"]):
        return SegmentOp(target_id=target_id, op="rename", name=name_m.group(1).strip())

    # 2) 재분류: background / ROI 여부
    if any(k in text for k in ["background", "배경", "ROI가 아니", "roi가 아니", "ROI 아니"]):
        return SegmentOp(target_id=target_id, op="reclassify", is_roi=False)
    if re.search(r"ro[i]\s*(?:야|이야|맞|로)", text, re.IGNORECASE) or "ROI로" in text:
        return SegmentOp(target_id=target_id, op="reclassify", is_roi=True)

    # 3) 이동/크기 조정
    has_dir = any(k in text for k in ["왼쪽", "오른쪽", "위", "아래", "좌", "우"])
    has_size = any(k in text for k in ["키워", "크게", "확대", "넓", "줄여", "작게", "축소"])
    if has_dir or has_size:
        px_m = _PX_RE.search(text)
        px = float(px_m.group(1)) if px_m else 5.0
        dx = 0.0
        dy = 0.0
        scale = 1.0
        if "키워" in text or "크게" in text or "확대" in text or "넓" in text:
            # 방향이 함께 오면 그 방향으로 px만큼 확장(=중심이동+스케일 근사), 아니면 전체 확대
            scale = 1.0 + (px / 100.0)
        if "줄여" in text or "작게" in text or "축소" in text:
            scale = max(0.1, 1.0 - (px / 100.0))
        if "왼쪽" in text or "좌" in text:
            dx = -px
        if "오른쪽" in text or "우" in text:
            dx = px
        if "위" in text:
            dy = -px
        if "아래" in text:
            dy = px
        return SegmentOp(target_id=target_id, op="adjust", dx=dx, dy=dy, scale=scale)

    return None
