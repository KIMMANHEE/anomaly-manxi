"""SAM2Refiner 룰베이스 vs 딥러닝 A/B 비교 — 딥러닝 정밀화가 실제로 적용되는지 검증.

사용법:
    python -m scripts.compare_refiners <이미지경로> [--max-regions 10]

원리: SAMRefiner 미설치로 폴백되면 딥러닝 모델은 룰베이스와 '동일한' refine_mask_edges를
쓰므로 마스크가 픽셀 단위로 같아진다. 따라서 두 결과가 동일(IoU=1.000, diff=0)하면
'딥러닝 미작동(폴백)', 조금이라도 다르면 'SAMRefiner 딥러닝 정밀화 작동 중'이다.
(육안으로 구분이 어려운 미세 경계 차이를 수치로 드러내는 것이 목적.)
"""
from __future__ import annotations

import argparse

import numpy as np
from PIL import Image, ImageDraw

from app.services.segmentation import run_segmentation
from app.services.segmentation.samrefiner import samrefiner_available


def _rasterize(regions, size: tuple[int, int]) -> list[np.ndarray]:
    """SegmentRegion 리스트 → bool 마스크 리스트 (원본 픽셀 좌표)."""
    w, h = size
    masks: list[np.ndarray] = []
    for r in regions:
        canvas = Image.new("L", (w, h), 0)
        pts = [(p.x, p.y) for p in r.points]
        if len(pts) >= 3:
            ImageDraw.Draw(canvas).polygon(pts, fill=1)
        masks.append(np.asarray(canvas, dtype=bool))
    return masks


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else int(np.logical_and(a, b).sum()) / union


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--max-regions", type=int, default=10)
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    print(f"이미지: {img.size[0]}x{img.size[1]}")
    print(f"samrefiner_available(): {samrefiner_available()}")

    rule = run_segmentation(img, "sam2_refiner", args.max_regions)
    dl = run_segmentation(img, "sam2_refiner_dl", args.max_regions)
    print(f"룰베이스: {rule.model_label} · fallback={rule.fallback} · 영역 {len(rule.segments)}")
    print(f"딥러닝  : {dl.model_label} · fallback={dl.fallback} · 영역 {len(dl.segments)}")
    if dl.note:
        print(f"딥러닝 note: {dl.note}")

    if rule.fallback or dl.fallback:
        print(
            "\n⚠ SAM2가 미가용이라 mock으로 폴백됐습니다. "
            "GPU PC에서 .venv-gpu + 체크포인트로 실행해야 비교가 의미 있습니다."
        )
        return

    rm = _rasterize(rule.segments, img.size)
    dm = _rasterize(dl.segments, img.size)

    blank = np.zeros((img.size[1], img.size[0]), dtype=bool)
    rule_any = np.any(rm, axis=0) if rm else blank
    dl_any = np.any(dm, axis=0) if dm else blank
    diff_px = int(np.logical_xor(rule_any, dl_any).sum())
    overall = _iou(rule_any, dl_any)

    n = min(len(rm), len(dm))
    ious = [_iou(rm[i], dm[i]) for i in range(n)]
    print("\n영역별 IoU(룰베이스 vs 딥러닝):")
    for i, v in enumerate(ious, 1):
        print(f"  영역 {i}: IoU={v:.4f}")
    if len(rm) != len(dm):
        print(f"  (영역 수 불일치: 룰베이스 {len(rm)} vs 딥러닝 {len(dm)})")
    mean_iou = sum(ious) / len(ious) if ious else 1.0
    print(f"\n평균 IoU: {mean_iou:.4f} · 전체 합집합 IoU: {overall:.4f} · 다른 픽셀: {diff_px:,}")

    identical = len(rm) == len(dm) and diff_px == 0
    print("\n=== 판정 ===")
    if identical:
        print("두 결과가 픽셀 단위로 동일 ⇒ 딥러닝 미작동(룰베이스로 폴백 중).")
        print("→ samrefiner_available()와 SAMREFINER_SAM_CHECKPOINT/`from sam_refiner import sam_refiner` 경로를 점검하세요.")
    else:
        print("두 결과가 다름 ⇒ SAMRefiner 딥러닝 정밀화가 실제로 적용되고 있습니다.")


if __name__ == "__main__":
    main()
