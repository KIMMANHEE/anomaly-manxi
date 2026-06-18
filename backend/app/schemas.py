"""Pydantic 스키마 — 프론트엔드 ↔ 백엔드 데이터 계약.

ROI 좌표는 모두 '원본 이미지 픽셀' 기준이다 (뷰어 줌/팬과 무관).
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# 공통 기하 타입
# --------------------------------------------------------------------------- #
class Point(BaseModel):
    x: float
    y: float


class RoiShape(str, Enum):
    rect = "rect"
    polygon = "polygon"


class Roi(BaseModel):
    """검사 영역. rect면 (x, y, width, height), polygon이면 points 사용."""

    shape: RoiShape = RoiShape.rect
    x: float = 0
    y: float = 0
    width: float = 0
    height: float = 0
    points: list[Point] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# /api/chat
# --------------------------------------------------------------------------- #
ChatStage = Literal["await_region", "roi_proposed", "await_confirm", "detected"]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    stage: ChatStage = "await_region"
    image_width: int | None = None
    image_height: int | None = None
    # 사용자가 ROI 뷰어에 그려둔 대략 박스(있으면 refine에 사용)
    rough_roi: Roi | None = None


class ChatResponse(BaseModel):
    reply: str
    next_stage: ChatStage
    # 어시스턴트가 제안하는 ROI(있을 때만)
    proposed_roi: Roi | None = None
    # 채팅으로 지시한 세그먼트 조작(있을 때만) — 프런트가 해당 세그먼트에 적용
    segment_op: "SegmentOp | None" = None


# --------------------------------------------------------------------------- #
# /api/roi/refine
# --------------------------------------------------------------------------- #
class RoiRefineRequest(BaseModel):
    rough_roi: Roi
    image_width: int
    image_height: int


class RoiRefineResponse(BaseModel):
    refined_roi: Roi
    note: str


# --------------------------------------------------------------------------- #
# /api/roi/auto  (검사 이미지 로드 시 VLM 자동 ROI — Phase 1 placeholder)
# --------------------------------------------------------------------------- #
class RoiAutoRequest(BaseModel):
    image_width: int
    image_height: int


class RoiAutoResponse(BaseModel):
    roi: Roi
    note: str


# --------------------------------------------------------------------------- #
# /api/segment  (검사 이미지 로드 시 다중 영역 자동 분할 — Phase 1 mock)
# --------------------------------------------------------------------------- #
class SegmentRegion(BaseModel):
    """자동 분할된 한 영역. 이름/ROI여부는 사용자가 부여한다."""

    id: int                       # 인덱스 (1,2,3…)
    name: str = ""                # 사용자 지정 이름(초기엔 빈 값 → 인덱스로 표시)
    is_roi: bool = True           # True=ROI, False=Background(not ROI)
    points: list[Point] = Field(default_factory=list)  # 영역 윤곽(이미지 픽셀)
    color: str = "#38bdf8"        # 표시 색상


class SegmentRequest(BaseModel):
    image_width: int
    image_height: int


class SegmentResponse(BaseModel):
    segments: list[SegmentRegion]
    note: str


# 채팅으로 지시한 세그먼트 조작 명령(룰베이스 파싱 결과)
class SegmentOp(BaseModel):
    target_id: int
    op: Literal["adjust", "rename", "reclassify"]
    dx: float = 0.0               # adjust: 평행이동(px)
    dy: float = 0.0
    scale: float = 1.0            # adjust: 중심 기준 스케일
    name: str | None = None       # rename
    is_roi: bool | None = None    # reclassify


# --------------------------------------------------------------------------- #
# /api/detect
# --------------------------------------------------------------------------- #
class DefectMeasurements(BaseModel):
    width: float
    height: float
    length: float
    area: float
    diameter: float
    perimeter: float
    pixel_positions: list[Point]


class Defect(BaseModel):
    id: int
    type: str
    confidence: float
    measurements: DefectMeasurements


class DetectResponse(BaseModel):
    # 히트맵 PNG (data URL, base64)
    heatmap_data_url: str
    heatmap_width: int
    heatmap_height: int
    defects: list[Defect]


# ChatResponse가 뒤에 정의된 SegmentOp를 forward ref로 참조하므로 재구성
ChatResponse.model_rebuild()
