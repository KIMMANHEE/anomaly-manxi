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
