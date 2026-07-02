"""2×2 커널 기반 Subpixel 관계 수치화 (subpixel_2x2_kernel_summary.md 구현).

그레이스케일 이미지에 2×2 커널을 stride=1로 슬라이딩하며 인접 픽셀 관계를 수치화한다.
padding 없이 valid하게 계산하면 (H-1)×(W-1)이 되므로, 원본 크기를 유지하기 위해 마지막
행/열을 edge 복제(replicate)로 채운다. 결과는 시각화를 위해 uint8로 정규화한다.

연산 종류(op):
- "dxdy"     : 가로/세로 차분을 컬러 합성(R=dx, G=dy)해 방향별 변화를 한 화면에.
- "dx"       : 가로 방향 밝기 변화량 I(x+1,y)-I(x,y)
- "dy"       : 세로 방향 밝기 변화량 I(x,y+1)-I(x,y)
- "roberts"  : Roberts Cross 대각선 차분 magnitude
- "bilinear" : 2×2 평균 보간값(subpixel 위치의 밝기값 자체)

numpy만 사용(torch 불필요). dev 환경에서도 그대로 동작한다.
"""
from __future__ import annotations

import numpy as np

# 프론트 드롭박스와 공유하는 연산 목록(id/label). 순서 = 표시 순서.
OPS: tuple[tuple[str, str], ...] = (
    ("dxdy", "dx,dy (합성)"),
    ("dx", "dx (가로 차분)"),
    ("dy", "dy (세로 차분)"),
    ("roberts", "Roberts Cross"),
    ("bilinear", "Bilinear subpixel"),
)
_OP_IDS = {op for op, _ in OPS}
DEFAULT_OP = "dxdy"


def compute_dxdy(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dx(x,y)=I(x+1,y)-I(x,y), dy(x,y)=I(x,y+1)-I(x,y). 반환 shape=(H,W), int16."""
    img = img.astype(np.int16)
    dx = np.zeros_like(img, dtype=np.int16)
    dy = np.zeros_like(img, dtype=np.int16)

    dx[:, :-1] = img[:, 1:] - img[:, :-1]
    dx[:, -1] = dx[:, -2]

    dy[:-1, :] = img[1:, :] - img[:-1, :]
    dy[-1, :] = dy[-2, :]

    return dx, dy


def compute_roberts_cross(img: np.ndarray) -> np.ndarray:
    """Roberts Cross magnitude = sqrt(g1²+g2²). 반환 shape=(H,W), float32."""
    img = img.astype(np.float32)
    h, w = img.shape

    g1 = img[1:, 1:] - img[:-1, :-1]
    g2 = img[1:, :-1] - img[:-1, 1:]
    mag = np.sqrt(g1**2 + g2**2)

    out = np.zeros((h, w), dtype=np.float32)
    out[:-1, :-1] = mag
    out[-1, :] = out[-2, :]
    out[:, -1] = out[:, -2]
    return out


def compute_bilinear_subpixel(img: np.ndarray) -> np.ndarray:
    """I_sub = (I(x,y)+I(x+1,y)+I(x,y+1)+I(x+1,y+1))/4. 반환 shape=(H,W), float32."""
    img = img.astype(np.float32)
    h, w = img.shape

    sub = (img[:-1, :-1] + img[1:, :-1] + img[:-1, 1:] + img[1:, 1:]) / 4.0

    out = np.zeros((h, w), dtype=np.float32)
    out[:-1, :-1] = sub
    out[-1, :] = out[-2, :]
    out[:, -1] = out[:, -2]
    return out


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """결과를 8bit 이미지로 min-max 정규화(저장/시각화용)."""
    arr = arr.astype(np.float32)
    amin, amax = float(arr.min()), float(arr.max())
    if amax - amin < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)
    norm = (arr - amin) / (amax - amin) * 255.0
    return norm.astype(np.uint8)


def compute(gray: np.ndarray, op: str) -> np.ndarray:
    """그레이스케일 (H,W) → 연산 결과 uint8 이미지.

    "dxdy"는 (H,W,3) RGB(R=dx, G=dy), 나머지는 (H,W) 그레이스케일을 반환한다.
    """
    if op not in _OP_IDS:
        raise ValueError(f"알 수 없는 연산: {op!r} (가능: {sorted(_OP_IDS)})")
    if gray.ndim != 2:
        raise ValueError(f"그레이스케일 (H,W) 배열이 필요합니다: ndim={gray.ndim}")

    if op == "dxdy":
        dx, dy = compute_dxdy(gray)
        r = normalize_to_uint8(dx)
        g = normalize_to_uint8(dy)
        b = np.zeros_like(r, dtype=np.uint8)
        return np.stack([r, g, b], axis=-1)
    if op == "dx":
        dx, _ = compute_dxdy(gray)
        return normalize_to_uint8(dx)
    if op == "dy":
        _, dy = compute_dxdy(gray)
        return normalize_to_uint8(dy)
    if op == "roberts":
        return normalize_to_uint8(compute_roberts_cross(gray))
    # bilinear
    return normalize_to_uint8(compute_bilinear_subpixel(gray))
