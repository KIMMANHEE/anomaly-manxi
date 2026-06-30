"""학습된 SAM2Refiner 네트워크의 단일 `.pt` 저장/로드 + dev-safe 가용성 게이트.

한 파일에 **활성 모듈 구성 + 학습 가중치**를 담아 추론이 torch + SAM2 백본 + 이 파일만으로
자족하도록 한다(EfficientAD io.py와 동일 철학):
  {format, active_modules, sam2_model_cfg, image_size, state_dict}
SAM2 백본 가중치는 별도 SAM2 체크포인트(`SAM2_CHECKPOINT`)에서 적재하므로 여기엔 **학습 모듈
(LA/PR/MR) 가중치만** 담는다(포터블하면서 용량 작게).

torch/sam2는 함수 내부에서만 import한다(dev 환경 보호). 게이트 함수는 importlib만 써서 torch 없이도 동작.
"""
from __future__ import annotations

import importlib.util
import os

from app.services import runtime_settings

FORMAT = "anomaly-manxi/sam2refiner-trained/v1"


def trained_unavailable_reason() -> str | None:
    """학습형 SAM2Refiner 추론 미가용 사유(가용하면 None). torch import 없이 판정.

    체크는 단계적: torch → sam2 패키지 → SAM2 체크포인트(백본) → 학습 가중치(.pt).
    하나라도 빠지면 상위(`sam2refiner_model`)에서 기존 SAMRefiner/룰베이스 레인으로 폴백한다.
    """
    if importlib.util.find_spec("torch") is None:
        return "torch 미설치"
    if importlib.util.find_spec("sam2") is None:
        return "sam2 패키지 미설치"
    sam2_ckpt = runtime_settings.get("SAM2_CHECKPOINT")
    if not sam2_ckpt or not os.path.isfile(sam2_ckpt):
        return "SAM2 백본 체크포인트(SAM2_CHECKPOINT) 없음"
    trained = runtime_settings.get("SAM2REFINER_TRAINED_CHECKPOINT")
    if not trained:
        return "학습 가중치(SAM2REFINER_TRAINED_CHECKPOINT) 미설정"
    if not os.path.isfile(trained):
        return f"학습 가중치 파일 없음: {trained}"
    return None


def trained_available() -> bool:
    """학습형 SAM2Refiner 추론 가능 여부(패키지 + SAM2 체크포인트 + 학습 .pt)."""
    return trained_unavailable_reason() is None


def save_sam2refiner(net, path: str, image_size: tuple[int, int]) -> None:
    """학습된 `SAM2RefinerNet`의 **학습 모듈 가중치만** 단일 `.pt`로 저장(SAM2 백본 제외)."""
    import torch

    payload = {
        "format": FORMAT,
        "active_modules": list(net.active_modules),
        "sam2_model_cfg": net.sam2_model_cfg,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "state_dict": net.trainable_state_dict(),
    }
    torch.save(payload, path)


def load_sam2refiner(path: str, device: str = "cpu"):
    """단일 `.pt` → (net(eval), meta). 활성 모듈 구성은 파일을 따른다(SAM2 백본은 별도 적재)."""
    import torch

    from app.services.segmentation.sam2refiner_net.net import SAM2RefinerNet

    payload = torch.load(path, map_location=device, weights_only=False)
    fmt = payload.get("format", "")
    if not str(fmt).startswith("anomaly-manxi/sam2refiner-trained"):
        raise ValueError(f"지원하지 않는 SAM2Refiner 가중치 포맷: {fmt!r} (학습 재구성 .pt 필요)")

    net = SAM2RefinerNet(
        active_modules=list(payload.get("active_modules", ["MR"])),
        sam2_model_cfg=payload.get("sam2_model_cfg"),
        device=device,
    )
    net.load_trainable_state_dict(payload["state_dict"])
    net = net.to(device).eval()
    meta = {
        "active_modules": list(payload.get("active_modules", ["MR"])),
        "sam2_model_cfg": payload.get("sam2_model_cfg"),
        "image_size": tuple(payload.get("image_size", (1024, 1024))),
    }
    return net, meta


def read_meta(path: str) -> dict:
    """가중치를 GPU에 올리지 않고 메타만 읽는다(가용성/표시용)."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "format": payload.get("format", ""),
        "active_modules": list(payload.get("active_modules", [])),
        "sam2_model_cfg": payload.get("sam2_model_cfg"),
        "image_size": tuple(payload.get("image_size", (1024, 1024))),
    }
