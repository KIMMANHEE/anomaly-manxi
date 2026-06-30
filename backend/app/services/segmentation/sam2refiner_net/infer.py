"""통합 진입점 — `run_trained_sam2refiner(infer_arr, init_masks)`.

`sam2refiner_model.segment()`가 기존 `run_samrefiner`(substitute) 자리에 우선 호출하는 함수.
계약(현 워크플로우 유지): infer 해상도 RGB + N개 coarse bool 마스크 → 같은 순서/개수의 정제 bool 마스크.

내부: 학습된 `SAM2RefinerNet`을 (SAM2 ckpt, trained ckpt, device)별로 캐시하고, 각 coarse 마스크를
프롬프트로 refine → 1024² 로짓 → infer 해상도로 리샘플 → 임계 → bool. torch는 함수 내부 import.
"""
from __future__ import annotations

import logging

import numpy as np

from app.services import runtime_settings

logger = logging.getLogger(__name__)

# (sam2_ckpt, trained_ckpt, device) → (net, meta). 매 요청 재적재 방지.
_NET_CACHE: dict = {}


def _device() -> str:
    dev = runtime_settings.get("SAM2REFINER_TRAINED_DEVICE") or runtime_settings.get("SAM2_DEVICE")
    if dev:
        return dev
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _get_net():
    from app.services.segmentation.sam2refiner_net.io import load_sam2refiner

    sam2_ckpt = runtime_settings.get("SAM2_CHECKPOINT")
    trained_ckpt = runtime_settings.get("SAM2REFINER_TRAINED_CHECKPOINT")
    device = _device()
    key = (sam2_ckpt, trained_ckpt, device)
    cached = _NET_CACHE.get(key)
    if cached is None:
        net, meta = load_sam2refiner(trained_ckpt, device=device)
        cached = (net, meta)
        _NET_CACHE[key] = cached
    return cached


def run_trained_sam2refiner(
    infer_arr: np.ndarray,
    init_masks: list[np.ndarray],
    threshold: float = 0.5,
) -> list[np.ndarray]:
    """N개 coarse 마스크를 학습형 SAM2Refiner로 정제(infer 해상도 bool, 같은 순서/개수)."""
    import torch

    net, _meta = _get_net()
    h, w = infer_arr.shape[:2]
    refined: list[np.ndarray] = []
    with torch.no_grad():
        for mask in init_masks:
            logits = net.refine(infer_arr, np.asarray(mask, dtype=bool))  # (1,1,1024,1024)
            prob = torch.sigmoid(logits)
            prob = torch.nn.functional.interpolate(
                prob, size=(h, w), mode="bilinear", align_corners=False
            )
            refined.append((prob[0, 0] >= threshold).cpu().numpy().astype(bool))
    return refined
