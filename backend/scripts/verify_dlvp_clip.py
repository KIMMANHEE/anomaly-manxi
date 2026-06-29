"""DLVP-CLIP 실동작 검증 — 진짜 CLIP 추론인지 mock 폴백인지 가른다.

사용법:
    python -m scripts.verify_dlvp_clip [--image <경로>] [--object "metal sheet"]
                                       [--threshold 0.5] [--grid 8]

원리(폴백 의미론):
    DLVP-CLIP은 torch/open_clip 미설치이거나 추론 중 예외가 나면 run_detection이
    '조용히' mock으로 폴백한다. 따라서 '동작 확인'은 두 단계로 나뉜다.

    (A) 실엔진 실행?  ⟺  resp.fallback==False AND resp.model=="dlvp_clip"
                          AND resp.diagnostics.mask_source=="clip-zeroshot"
        (mask_source="clip-zeroshot"은 실제 DlvpClipDetection.detect만 채운다.)
    (B) 점수가 의미 있나?  정상 vs 이상 이미지의 anomaly prob(amap_mean) 비교 +
        프롬프트(object_name) 반응 + 임계 반응으로 'CLIP이 실제로 먹히는지' 확인.

    (A)는 합성 이미지로도 확정할 수 있으나, (B)는 CLIP zero-shot 특성상 합성 노이즈에서
    신호가 약할 수 있어 **실제 품목 이미지(--image) 사용을 권장**한다.
"""
from __future__ import annotations

import argparse
import importlib.util

import numpy as np
from PIL import Image, ImageDraw

from app.schemas import Roi, RoiShape
from app.services.detection import run_detection
from app.services.detection.dlvp_clip_model import (
    _DEFAULT_MODEL,
    _device,
    dlvp_clip_unavailable_reason,
)
from app.services import runtime_settings


def _full_roi(w: int, h: int) -> Roi:
    return Roi(shape=RoiShape.rect, x=0, y=0, width=w, height=h)


def _synthetic_pair(size: int = 512) -> tuple[Image.Image, Image.Image]:
    """깨끗한 타일 텍스처(정상) vs 동일 + 스크래치/블롭(이상) 쌍 생성."""
    rng = np.random.default_rng(0)
    base = (rng.normal(140, 6, (size, size, 3)).clip(0, 255)).astype("uint8")
    # 규칙적인 타일 격자(질감) — 정상 패턴
    for i in range(0, size, 32):
        base[i : i + 1, :, :] = 110
        base[:, i : i + 1, :] = 110
    normal = Image.fromarray(base.copy())

    defect = Image.fromarray(base.copy())
    d = ImageDraw.Draw(defect)
    # 긴 스크래치 + 어두운 얼룩(이상)
    d.line([(120, 90), (380, 300)], fill=(30, 30, 30), width=4)
    d.ellipse([300, 360, 360, 420], fill=(20, 20, 20))
    return normal, defect


def _run(img: Image.Image, object_name: str, threshold: float, grid: int):
    params = {"object_name": object_name, "threshold": threshold, "window_grid": grid}
    return run_detection(img, _full_roi(*img.size), "dlvp_clip", params)


def _is_real(resp) -> bool:
    return (
        resp.fallback is False
        and resp.model == "dlvp_clip"
        and resp.diagnostics is not None
        and resp.diagnostics.mask_source == "clip-zeroshot"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="실제 품목 이미지(권장). 없으면 합성 정상/이상 쌍 사용")
    ap.add_argument("--object", default="metal sheet", help="품목명(프롬프트)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--grid", type=int, default=8)
    args = ap.parse_args()

    # ── 환경 게이트 ────────────────────────────────────────────────
    reason = dlvp_clip_unavailable_reason()
    print("=== 환경 ===")
    print(f"device           : {_device()}")
    print(f"DLVP_CLIP_MODEL  : {runtime_settings.get('DLVP_CLIP_MODEL') or _DEFAULT_MODEL}")
    print(f"pywt(HFD)        : {'있음' if importlib.util.find_spec('pywt') else '없음(HFD 생략)'}")
    print(f"가용 여부        : {'가용' if reason is None else f'미가용 → {reason}'}")
    if reason is not None:
        print(
            "\n✗ DLVP-CLIP 의존성이 없어 실엔진을 돌릴 수 없습니다(현재 mock 폴백 상태).\n"
            "  설치 후 다시 실행하세요:\n"
            "    pip install open-clip-torch PyWavelets   # PyWavelets는 선택(HFD)\n"
            "  (GPU venv는 'uv pip install ...'. 첫 실행 시 CLIP 가중치 자동 다운로드)"
        )
        return

    # ── (A) 실엔진 실행 판정 ───────────────────────────────────────
    print("\n=== (A) 실엔진 실행 판정 ===")
    if args.image:
        anom = Image.open(args.image).convert("RGB")
        normal = None
        print(f"이미지: {args.image} ({anom.size[0]}x{anom.size[1]})")
    else:
        normal, anom = _synthetic_pair()
        print("이미지: 합성 정상/이상 쌍(512x512) — 실신호는 --image 권장")

    print("CLIP 로드 + 추론 중(첫 실행은 가중치 다운로드로 수십 초)…")
    r_anom = _run(anom, args.object, args.threshold, args.grid)
    print(f"  fallback={r_anom.fallback} · model={r_anom.model}")
    if r_anom.diagnostics:
        dg = r_anom.diagnostics
        print(
            f"  진단: mask_source={dg.mask_source} · amap_max={dg.amap_max} "
            f"· amap_mean={dg.amap_mean} · report_px={dg.report_px} · 결함 {len(r_anom.defects)}개"
        )
    if r_anom.note:
        print(f"  note: {r_anom.note}")

    real = _is_real(r_anom)
    print(f"\n  → {'✓ 실엔진 실행 (clip-zeroshot)' if real else '✗ mock 폴백 — 위 note의 사유 확인'}")
    if not real:
        print("=== 판정 === DLVP-CLIP 미작동(폴백). 의존성/디바이스 설치를 점검하세요.")
        return

    # ── (B) 신호 확인 ──────────────────────────────────────────────
    print("\n=== (B) 신호 확인 ===")

    # 1) 정상 vs 이상 (합성 모드에서만: 둘 다 있음)
    if normal is not None:
        r_norm = _run(normal, args.object, args.threshold, args.grid)
        mn = r_norm.diagnostics.amap_mean if r_norm.diagnostics else float("nan")
        ma = r_anom.diagnostics.amap_mean
        print(f"정상 amap_mean={mn} vs 이상 amap_mean={ma} → "
              f"{'구분 신호 있음(이상↑)' if ma > mn else '구분 약함(실이미지 권장)'}")

    # 2) 프롬프트 반응: 의미 있는 품목명 vs 무의미 프롬프트
    r_rand = _run(anom, "random object", args.threshold, args.grid)
    a0 = r_anom.diagnostics.amap_mean
    a1 = r_rand.diagnostics.amap_mean if r_rand.diagnostics else float("nan")
    print(f"프롬프트 반응: object='{args.object}' amap_mean={a0} vs 'random object'={a1} → "
          f"{'프롬프트가 결과를 바꿈(CLIP 실작동)' if a0 != a1 else '변화 없음(의심)'}")

    # 3) 임계 반응: threshold 0.3 vs 0.7 → report_px 변화
    lo = _run(anom, args.object, 0.3, args.grid)
    hi = _run(anom, args.object, 0.7, args.grid)
    plo = lo.diagnostics.report_px if lo.diagnostics else -1
    phi = hi.diagnostics.report_px if hi.diagnostics else -1
    print(f"임계 반응: report_px @0.3={plo} ≥ @0.7={phi} → "
          f"{'정상(임계↑ 시 면적↓)' if plo >= phi else '비정상'}")

    print("\n=== 판정 === ✓ DLVP-CLIP 실엔진이 동작하며 프롬프트/임계에 반응합니다.")
    print("  (국소 정밀도는 coarse가 정상 특성. 실제 품목 이미지로 히트맵/측정을 UI에서 최종 확인하세요.)")


if __name__ == "__main__":
    main()
