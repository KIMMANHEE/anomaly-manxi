"""Pydantic 스키마 — 프론트엔드 ↔ 백엔드 데이터 계약.

ROI 좌표는 모두 '원본 이미지 픽셀' 기준이다 (뷰어 줌/팬과 무관).
"""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


# 모델 튜닝 파라미터 1개의 스키마(프런트가 그대로 컨트롤로 렌더 — 단일 소스)
class ModelParameter(BaseModel):
    id: str                       # params dict 키
    label: str                    # 표시 이름
    type: Literal["number", "select", "checkbox", "text"] = "number"
    # live=요청마다 / reload=설정 저장+재적재 / train=다음 학습(enrollment)에 적용
    scope: Literal["live", "reload", "train"] = "live"
    group: str = ""               # UI 그룹(예: "SAM2", "정밀화", "EfficientAD")
    default: float | int | str | bool | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    options: list[dict] = Field(default_factory=list)  # select용 [{label, value}]
    unit: str = ""                # 표시 단위(px 등)
    description: str = ""         # 무엇인지
    effect: str = ""             # 바꾸면 어떻게 되는지(기대효과)


# 세그멘테이션 모델 메타데이터(드롭다운 + 채팅 설명용)
class SegmentModelInfo(BaseModel):
    id: str                       # "sam2_refiner", "mock"
    label: str                    # 표시 이름
    status: Literal["implemented", "planned"]  # 실제 구현 여부
    available: bool               # 현재 환경에서 추론 가능(의존성+체크포인트)
    features: str                 # 특징
    use_cases: str                # 어떤 때 사용
    expected_effects: str         # 기대 효과
    parameters: list[ModelParameter] = Field(default_factory=list)  # 튜닝 파라미터 스키마
    unavailable_reason: str | None = None  # 미가용 사유(available=True면 None)


class SegmentResponse(BaseModel):
    # model/model_label 필드명이 pydantic 보호 네임스페이스(model_)와 겹치는 경고 방지
    model_config = ConfigDict(protected_namespaces=())

    segments: list[SegmentRegion]
    note: str
    model: str = "mock"           # 실제 사용된 모델 id
    model_label: str = "Mock"
    fallback: bool = False        # 요청 모델이 unavailable이라 mock으로 대체됐는지


# 채팅으로 지시한 세그먼트 조작 명령(룰베이스 파싱 결과)
class SegmentOp(BaseModel):
    # 영역 조작(adjust/rename/reclassify)은 target_id 사용,
    # 분할 파라미터(resegment/set_model)는 전역이라 target_id=0
    target_id: int = 0
    op: Literal["adjust", "rename", "reclassify", "resegment", "set_model"]
    dx: float = 0.0               # adjust: 평행이동(px)
    dy: float = 0.0
    scale: float = 1.0            # adjust: 중심 기준 스케일
    name: str | None = None       # rename
    is_roi: bool | None = None    # reclassify
    max_regions: int | None = None  # resegment: 분할 영역 수
    model: str | None = None      # set_model: 모델 id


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


# 검출 모델 메타데이터(드롭다운 + 채팅 설명용) — SegmentModelInfo와 대칭
class DetectModelInfo(BaseModel):
    id: str                       # "efficient_ad", "dinomaly2", "dlvp_clip", "mock"
    label: str                    # 표시 이름
    status: Literal["implemented", "planned"]  # 실제 구현 여부
    available: bool               # 현재 환경에서 추론 가능(의존성+체크포인트)
    features: str                 # 특징
    use_cases: str                # 어떤 때 사용
    expected_effects: str         # 기대 효과
    parameters: list[ModelParameter] = Field(default_factory=list)  # 튜닝 파라미터 스키마
    unavailable_reason: str | None = None  # 미가용 사유(available=True면 None)


class DetectDiagnostics(BaseModel):
    """검출 판정 진단 — "히트맵은 빨간데 결함 0건"이 어느 단계에서 갈렸는지 수치로 표면화.

    히트맵(표시)은 anomaly_map의 이미지별 min-max 정규화라 항상 빨갛게 보이지만, 판정은
    pred_mask(보정) 또는 임계 → ROI 교집합 → 연결요소(최소 크기)로 별개로 이뤄진다.
    """
    mask_source: str = ""              # "pred_mask"(보정) | "threshold"(폴백)
    threshold: float | None = None     # threshold 폴백일 때 사용한 값
    flagged_px: int = 0                # 모델이 이상으로 표시한 픽셀(ROI 전, 전체 이미지)
    roi_px: int = 0                    # ROI 마스크 픽셀 수
    report_px: int = 0                 # ROI ∩ 이상 픽셀 수
    components_found: int = 0          # 연결요소 총 개수
    components_kept: int = 0           # 최소 크기 통과(= 보고된 결함 수)
    amap_max: float | None = None      # raw anomaly_map 최대(절대 스케일; min-max 전)
    amap_mean: float | None = None
    image_px: int = 0                  # 이미지 전체 픽셀(w*h)


class DetectResponse(BaseModel):
    # model_* 필드가 pydantic 보호 네임스페이스와 겹치는 경고 방지(SegmentResponse와 동일)
    model_config = ConfigDict(protected_namespaces=())

    # 히트맵 PNG (data URL, base64)
    heatmap_data_url: str
    heatmap_width: int
    heatmap_height: int
    defects: list[Defect]
    note: str = ""                # 사용 모델/폴백 안내
    model: str = "mock"           # 실제 사용된 검출 모델 id
    model_label: str = "Mock"
    fallback: bool = False        # 요청 모델이 unavailable이라 mock으로 대체됐는지
    diagnostics: DetectDiagnostics | None = None  # 검출 판정 진단(EfficientAD 등 실엔진만)


# 재로딩 설정(체크포인트·디바이스 등) — GET/POST /api/settings
class SettingsUpdate(BaseModel):
    values: dict[str, str]            # 재로딩 키 → 새 값(빈 문자열=해제)


class SettingsResponse(BaseModel):
    values: dict[str, str | None]     # 재로딩 키별 effective 값
    segment_models: list[SegmentModelInfo]  # 적용 후 갱신된 가용성
    detect_models: list[DetectModelInfo]


# --------------------------------------------------------------------------- #
# /api/train — 학습 콘솔(EfficientAD enrollment를 UI에서 운용)
# --------------------------------------------------------------------------- #
class TrainStartRequest(BaseModel):
    """학습 시작 파라미터. 경로는 서버(데이터셋 베이스) 기준 상대/절대.

    `engine`으로 학습 엔진을 고른다:
    - "efficient_ad"(기본): 이상탐지 enrollment(정상 이미지 → teacher/student/AE).
    - "sam2_refiner": 분할 정밀화 학습(HQSeg-44K 등 이미지/GT마스크 쌍 → MR 모듈).
    필드는 엔진별로 사용하는 것만 채우면 되며, 검증은 매니저(`start`)가 엔진에 맞춰 수행한다.
    """

    model_config = ConfigDict(protected_namespaces=())  # model_size 등 model_ 접두 허용

    engine: Literal["efficient_ad", "sam2_refiner"] = "efficient_ad"
    out: str                              # 저장할 우리 .pt 경로(공통)
    device: str | None = None             # cuda|cpu|None(자동, 공통)

    # --- EfficientAD(이상탐지) 전용 ---
    normal_dir: str = ""                  # 정상 이미지(학습) 폴더
    val_normal_dir: str | None = None     # 정상 이미지(검증·캘리브레이션)
    imagenet_dir: str = "datasets/imagenette2/train"  # penalty용 ImageNette
    teacher_dir: str | None = "models/efficientad_pretrained_weights"  # 사전학습 teacher(.pth) 폴더
    model_size: Literal["small", "medium"] = "small"
    image_size: int = 256
    iterations: int = 70000
    lr: float = 1e-4
    weight_decay: float = 1e-5
    quantile_a: float = 0.9
    quantile_b: float = 0.995
    padding: bool = False
    pad_maps: bool = True

    # --- SAM2Refiner(분할 정밀화) 전용 ---
    image_dir: str = ""                   # 학습 이미지 폴더
    mask_dir: str = ""                    # GT 마스크 폴더(같은 stem)
    modules: str = "MR"                   # 활성 모듈(쉼표): 현재 MR(LA/PR은 Phase 2/3)
    epochs: int = 20
    sam2_lr: float = 1e-3                 # SAM2Refiner 학습률(EfficientAD lr과 분리)
    accum: int = 8                        # grad accumulation(유효 배치)
    init_from: str | None = None          # 사전학습 .pt에서 이어 학습(파인튜닝)
    max_pairs: int | None = None          # 디버그: 학습 쌍 상한
    log_every: int = 50                   # loss 로그 주기(step)


# ChatResponse가 뒤에 정의된 SegmentOp를 forward ref로 참조하므로 재구성
ChatResponse.model_rebuild()
