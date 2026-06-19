"""채팅 명령 → 세그먼트 조작(SegmentOp) 파싱 (룰베이스 placeholder).

Phase 2에서 LLM/함수호출로 교체한다. 지원:
  - 영역 조작: adjust(이동/크기) / rename(이름) / reclassify(ROI여부)
  - 분할 파라미터: resegment(영역 수) / set_model(모델 변경)
"""
from __future__ import annotations

import re

from app.schemas import SegmentOp

_NUM_RE = re.compile(r"(\d+)\s*번")
_COUNT_RE = re.compile(r"(\d+)\s*개")
_PX_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:px|픽셀)")
_NAME_RE = re.compile(r"['\"“”‘’](.+?)['\"“”‘’]")

# 모델 키워드 → 모델 id (더 구체적인 sam2_refiner_dl/sam2_refiner를 sam2보다 먼저 검사)
_MODEL_KEYWORDS = [
    (
        "sam2_refiner_dl",
        (
            "sam2refiner_dl",
            "딥러닝 리파이너",
            "리파이너 딥러닝",
            "딥러닝 refiner",
            "refiner 딥러닝",
            "deep refiner",
            "딥러닝 정밀화",
        ),
    ),
    ("sam2_refiner", ("sam2refiner", "sam2 refiner", "refiner", "리파이너")),
    ("sam3", ("sam3",)),
    ("edge_sam", ("edgesam", "edge sam", "엣지sam", "엣지")),
    ("mock", ("mock", "목업")),
    ("sam2", ("sam2",)),
]


def _match_model(low: str) -> str | None:
    for model_id, kws in _MODEL_KEYWORDS:
        if any(k in low for k in kws):
            return model_id
    return None


def parse_segment_command(message: str) -> SegmentOp | None:
    text = message
    low = message.lower()

    # 1) 모델 변경: "SAM2로 분할/바꿔/변경/사용"
    if any(k in text for k in ["모델", "분할", "바꿔", "변경", "사용", "써줘", "쓰자"]):
        model_id = _match_model(low)
        if model_id is not None:
            return SegmentOp(op="set_model", model=model_id)

    # 2) 영역 수 변경: "영역 8개로 / 5개로 나눠/분할/만들어"
    count_m = _COUNT_RE.search(text)
    if count_m and any(
        k in text for k in ["영역", "분할", "나눠", "나누", "만들", "조각", "개로"]
    ):
        return SegmentOp(op="resegment", max_regions=int(count_m.group(1)))

    # 3) 이하 "N번" 영역 조작
    m = _NUM_RE.search(text)
    if not m:
        return None
    target_id = int(m.group(1))

    # 3a) 이름 변경
    name_m = _NAME_RE.search(text)
    if name_m and any(k in text for k in ["이름", "명칭", "변경", "바꿔", "rename"]):
        return SegmentOp(target_id=target_id, op="rename", name=name_m.group(1).strip())

    # 3b) 재분류(ROI / background)
    if any(k in text for k in ["background", "배경", "ROI가 아니", "roi가 아니", "ROI 아니"]):
        return SegmentOp(target_id=target_id, op="reclassify", is_roi=False)
    if re.search(r"ro[i]\s*(?:야|이야|맞|로)", text, re.IGNORECASE) or "ROI로" in text:
        return SegmentOp(target_id=target_id, op="reclassify", is_roi=True)

    # 3c) 이동/크기 조정
    has_dir = any(k in text for k in ["왼쪽", "오른쪽", "위", "아래", "좌", "우"])
    has_size = any(k in text for k in ["키워", "크게", "확대", "넓", "줄여", "작게", "축소"])
    if has_dir or has_size:
        px_m = _PX_RE.search(text)
        px = float(px_m.group(1)) if px_m else 5.0
        dx = dy = 0.0
        scale = 1.0
        if any(k in text for k in ["키워", "크게", "확대", "넓"]):
            scale = 1.0 + (px / 100.0)
        if any(k in text for k in ["줄여", "작게", "축소"]):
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
