"""SAMRefiner (ICLR 2025, linyq2117/samrefiner) 연동 — 딥러닝 마스크 경계 정밀화.

SAM2가 만든 거친(coarse) 마스크를 SAM v1 / HQ-SAM 백본 특징으로 가이드해 정밀한 경계로
다듬는다(training-free). 진짜 "SAM2Refiner(Alibaba, ICCV 2025)"는 소스 비공개라, 동일 목적의
공개 오픈소스인 SAMRefiner를 substitute로 쓴다(추후 Alibaba 코드 공개 시 교체).

선택(optional) 의존성: torch + segment_anything(SAM v1) + sam_refiner(저장소 클론) +
FastGeodis + scipy + 체크포인트(sam_vit_h_4b8939.pth). 설치 안 되어 있으면 상위(모델)에서
룰베이스 정밀화로 폴백한다.

환경 변수:
  SAMREFINER_SAM_CHECKPOINT : SAM v1 체크포인트(.pth) 경로 (필수)
  SAMREFINER_MODEL_TYPE     : vit_h | vit_l | vit_b (기본 vit_h). 메모리 부족 시 낮춘다.
  SAMREFINER_DEVICE         : "cuda" | "cpu" (기본 SAM2_DEVICE 또는 cuda 가능 시 cuda)
  SAMREFINER_USE_HQ         : "1"이면 HQ-SAM 사용(use_samhq=True; timm==0.6.13 필요)
  SAMREFINER_ITERS          : 정밀화 반복 수 (기본 5)
  SAMREFINER_STRENGTH       : 정밀화 강도 (기본 30)
  SAMREFINER_GAMMA          : 측지선 감마 (기본 4.0)
"""
from __future__ import annotations

import importlib.util
import logging
import os
import tempfile

import numpy as np
from PIL import Image

from app.services import runtime_settings

logger = logging.getLogger(__name__)

# (ckpt, model_type, device) → SAM v1 모델. 매 요청 재로딩 방지 캐시.
_SAM_CACHE: dict = {}


def samrefiner_available() -> bool:
    """SAMRefiner 딥러닝 정밀화 가능 여부(패키지 import + 체크포인트 존재)."""
    if importlib.util.find_spec("torch") is None:
        return False
    if importlib.util.find_spec("segment_anything") is None:
        return False
    if importlib.util.find_spec("sam_refiner") is None:
        return False
    ckpt = runtime_settings.get("SAMREFINER_SAM_CHECKPOINT")
    return bool(ckpt and os.path.isfile(ckpt))


def _get_sam_model(ckpt: str, model_type: str, device: str):
    key = (ckpt, model_type, device)
    sam = _SAM_CACHE.get(key)
    if sam is None:
        from segment_anything import sam_model_registry

        sam = sam_model_registry[model_type](checkpoint=ckpt)
        sam.to(device=device)
        _SAM_CACHE[key] = sam
    return sam


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def run_samrefiner(
    infer_arr: np.ndarray,
    init_masks: list[np.ndarray],
    iters: int | None = None,
    strength: int | None = None,
    gamma: float | None = None,
) -> list[np.ndarray]:
    """SAM2 거친 마스크들을 SAMRefiner로 정밀화한다.

    infer_arr  : 추론 해상도 RGB ndarray(SAM2가 본 이미지와 동일 좌표계).
    init_masks : boolean 마스크 리스트(infer_arr 좌표계).
    반환       : 정밀화된 boolean 마스크 리스트(동일 좌표계·순서).

    sam_refiner는 image_path(파일 경로)를 받으므로 infer_arr를 임시 PNG로 저장해 넘긴다.
    추론 반환은 (refined_masks, iou, masks_copy) 튜플이라 [0]을 사용한다.
    """
    import torch
    from sam_refiner import sam_refiner

    ckpt = runtime_settings.get("SAMREFINER_SAM_CHECKPOINT")
    model_type = runtime_settings.get("SAMREFINER_MODEL_TYPE") or "vit_h"
    device = (
        runtime_settings.get("SAMREFINER_DEVICE")
        or runtime_settings.get("SAM2_DEVICE")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_hq = (runtime_settings.get("SAMREFINER_USE_HQ") or "") in ("1", "true", "True")
    sam = _get_sam_model(ckpt, model_type, device)

    coarse = [np.ascontiguousarray(m.astype(np.uint8)) for m in init_masks]

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as fh:
            tmp_path = fh.name
        Image.fromarray(infer_arr[..., :3].astype(np.uint8)).save(tmp_path)

        out = sam_refiner(
            tmp_path,
            coarse,
            sam,
            use_samhq=use_hq,
            iters=iters if iters is not None else _env_int("SAMREFINER_ITERS", 5),
            strength=(
                strength if strength is not None else _env_int("SAMREFINER_STRENGTH", 30)
            ),
            gamma=gamma if gamma is not None else _env_float("SAMREFINER_GAMMA", 4.0),
        )
    finally:
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    refined = out[0] if isinstance(out, tuple) else out
    refined = np.asarray(refined)
    # (N, H, W) 또는 단일 (H, W) → bool 마스크 리스트로 정규화
    if refined.ndim == 2:
        refined = refined[None, ...]
    return [np.asarray(r).astype(bool) for r in refined]
