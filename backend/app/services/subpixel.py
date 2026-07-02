"""2×2 커널 기반 Subpixel 관계 수치화 (subpixel_2x2_kernel_summary.md 구현).

그레이스케일 이미지에 2×2 커널을 stride=1로 슬라이딩하며 인접 픽셀 관계를 수치화한다.
padding 없이 valid하게 계산하면 (H-1)×(W-1)이 되므로, 원본 크기를 유지하기 위해 마지막
행/열을 edge 복제(replicate)로 채운다.

표시는 **float 스칼라 필드 → min/max 창(0~100%) 적용 → jet 히트맵(컬러)** 순으로 한다.
슬라이더가 값 범위의 [min%, max%] 구간을 색 스케일 전체로 펼치고, 그 밖은 양끝 색으로 클램프한다.

연산 종류(op) — 모두 단일 스칼라 필드(히트맵 대상):
- "dxdy"     : gradient magnitude √(dx²+dy²)  (방향 무시, 세기)
- "dx"       : 가로 방향 밝기 변화량 I(x+1,y)-I(x,y) (부호 있음)
- "dy"       : 세로 방향 밝기 변화량 I(x,y+1)-I(x,y) (부호 있음)
- "roberts"  : Roberts Cross 대각선 차분 magnitude
- "bilinear" : 2×2 평균 보간값(subpixel 위치의 밝기값 자체)

numpy만 사용(torch 불필요). dev 환경에서도 그대로 동작한다.
"""
from __future__ import annotations

import numpy as np

# 프론트 드롭박스와 공유하는 연산 목록(id/label). 순서 = 표시 순서.
OPS: tuple[tuple[str, str], ...] = (
    ("dxdy", "dx,dy 크기 (√dx²+dy²)"),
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


def compute_raw(gray: np.ndarray, op: str) -> np.ndarray:
    """그레이스케일 (H,W) → 연산 결과 **float32 스칼라 필드** (H,W). 정규화/색상 전.

    "dxdy"는 gradient magnitude √(dx²+dy²)로 단일 스칼라화한다.
    """
    if op not in _OP_IDS:
        raise ValueError(f"알 수 없는 연산: {op!r} (가능: {sorted(_OP_IDS)})")
    if gray.ndim != 2:
        raise ValueError(f"그레이스케일 (H,W) 배열이 필요합니다: ndim={gray.ndim}")

    if op == "dxdy":
        dx, dy = compute_dxdy(gray)
        return np.sqrt(dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2)
    if op == "dx":
        dx, _ = compute_dxdy(gray)
        return dx.astype(np.float32)
    if op == "dy":
        _, dy = compute_dxdy(gray)
        return dy.astype(np.float32)
    if op == "roberts":
        return compute_roberts_cross(gray)
    return compute_bilinear_subpixel(gray)  # bilinear


def _jet(norm: np.ndarray) -> np.ndarray:
    """0..1 스칼라 맵 → RGB(0..255) jet 컬러맵. (H,W) → (H,W,3) uint8."""
    v = np.clip(norm, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def render_heatmap(
    gray: np.ndarray, op: str, min_pct: float = 0.0, max_pct: float = 100.0
) -> tuple[np.ndarray, float, float]:
    """연산 → [min%, max%] 창으로 정규화 → jet 히트맵(RGB uint8) 반환.

    슬라이더(min_pct, max_pct ∈ [0,100])가 값 범위의 하한/상한 %를 지정한다:
    구간 [vmin+min%·span, vmin+max%·span]을 색 스케일 [0,1] 전체로 펼치고, 그 밖은 클램프.
    반환: (RGB (H,W,3) uint8, vmin, vmax) — vmin/vmax는 원본 값 범위(정보 표시용).
    """
    raw = compute_raw(gray, op)
    vmin = float(raw.min())
    vmax = float(raw.max())
    span = vmax - vmin

    lo = max(0.0, min(100.0, float(min_pct)))
    hi = max(0.0, min(100.0, float(max_pct)))
    if hi <= lo:  # 상한이 하한 이하로 오면 아주 얇은 창으로 보정
        hi = min(100.0, lo + 1e-3)

    if span < 1e-6:  # 완전히 평평 → 색 스케일 하단
        return _jet(np.zeros_like(raw)), vmin, vmax

    win_lo = vmin + (lo / 100.0) * span
    win_hi = vmin + (hi / 100.0) * span
    norm = np.clip((raw - win_lo) / (win_hi - win_lo), 0.0, 1.0)
    return _jet(norm), vmin, vmax
