"""우리 단일 `.pt` 포맷 저장/로드 — anomalib 산출물 대신 자체 포맷.

한 파일에 **모든 것**을 담아 추론이 torch + 이 파일만으로 자족하도록 한다:
  {format, model_size, teacher_out_channels, padding, pad_maps, image_size, state_dict}
`state_dict`에는 teacher·student·AE 가중치 + 캘리브레이션 buffer(mean/std·4 분위수)가 모두 포함된다
(teacher도 함께 저장 → 추론 시 별도 teacher 다운로드 불필요, 품목 모델이 완전 포터블).

torch는 함수 내부에서만 import한다(dev 환경 보호).
"""
from __future__ import annotations

FORMAT = "anomaly-manxi/efficientad-raw/v1"


def save_efficientad(net, path: str, image_size: tuple[int, int]) -> None:
    """학습된 `EfficientAdNet`을 단일 `.pt`로 저장."""
    import torch

    payload = {
        "format": FORMAT,
        "model_size": net.model_size,
        "teacher_out_channels": net.teacher_out_channels,
        "padding": net.padding,
        "pad_maps": net.pad_maps,
        "image_size": [int(image_size[0]), int(image_size[1])],
        "state_dict": net.state_dict(),
    }
    torch.save(payload, path)


def load_efficientad(path: str, device: str = "cpu"):
    """단일 `.pt` → (net(eval), meta dict). 구조값(model_size·padding·image_size)은 파일을 따른다."""
    import torch

    from .model import EfficientAdNet

    payload = torch.load(path, map_location=device, weights_only=False)
    fmt = payload.get("format", "")
    if not str(fmt).startswith("anomaly-manxi/efficientad-raw"):
        raise ValueError(f"지원하지 않는 EfficientAD 가중치 포맷: {fmt!r} (raw 재구성 .pt 필요)")

    net = EfficientAdNet(
        teacher_out_channels=int(payload["teacher_out_channels"]),
        model_size=str(payload["model_size"]),
        padding=bool(payload["padding"]),
        pad_maps=bool(payload["pad_maps"]),
    )
    net.load_state_dict(payload["state_dict"])
    net = net.to(device).eval()
    meta = {
        "model_size": payload["model_size"],
        "padding": payload["padding"],
        "pad_maps": payload["pad_maps"],
        "image_size": tuple(payload.get("image_size", (256, 256))),
    }
    return net, meta


def read_meta(path: str) -> dict:
    """가중치 본체를 GPU에 올리지 않고 메타데이터만 읽는다(가용성/표시용)."""
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "format": payload.get("format", ""),
        "model_size": payload.get("model_size"),
        "padding": payload.get("padding"),
        "pad_maps": payload.get("pad_maps"),
        "image_size": tuple(payload.get("image_size", (256, 256))),
    }
