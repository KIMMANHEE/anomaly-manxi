"""SAM2Refiner(딥러닝) 정밀화 작동 검증 — 딥러닝 정밀화가 실제로 적용되는지 확인.

사용법:
    python -m scripts.compare_refiners <이미지경로> [--max-regions 10]

원리: `sam2_refiner_dl` 모델은 분할 후 SAMRefiner 딥러닝 정밀화를 적용하고, 미설치/오류면
동일 목적의 룰베이스(OpenCV) 정밀화로 폴백한다. 딥러닝이 실제로 적용되면 모델이 채팅 note에
"룰베이스 vs 딥러닝" 영역별 IoU 비교(`comparison_report`)를 함께 싣는다. 이 스크립트는
그 note/refinement 레인을 출력해 폴백 여부를 한눈에 판정한다(육안 구분이 어려운 차이를 수치화).
"""
from __future__ import annotations

import argparse

from PIL import Image

from app.services.segmentation import run_segmentation
from app.services.segmentation.registry import get_model
from app.services.segmentation.samrefiner import samrefiner_available


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--max-regions", type=int, default=10)
    args = ap.parse_args()

    img = Image.open(args.image).convert("RGB")
    print(f"이미지: {img.size[0]}x{img.size[1]}")
    print(f"samrefiner_available(): {samrefiner_available()}")

    dl = run_segmentation(img, "sam2_refiner_dl", args.max_regions)
    print(f"딥러닝: {dl.model_label} · fallback={dl.fallback} · 영역 {len(dl.segments)}")

    if dl.fallback:
        print(
            "\n⚠ SAM2가 미가용이라 mock으로 폴백됐습니다. "
            "GPU PC에서 .venv-gpu + SAM2 체크포인트로 실행해야 검증이 의미 있습니다."
        )
        return

    # 직전 segment()에서 실제로 적용된 정밀화 레인 + (딥러닝 적용 시) 룰베이스 대비 IoU 비교
    model = get_model("sam2_refiner_dl")
    print(f"\n정밀화 레인: {model.refinement_note()}")
    report = model.comparison_report()
    if report:
        print(report)

    print("\n=== 판정 ===")
    if samrefiner_available() and report:
        print("SAMRefiner 딥러닝 정밀화가 실제로 적용되고 있습니다(룰베이스 대비 IoU 비교 출력됨).")
    else:
        print("딥러닝 미작동(룰베이스 정밀화로 폴백 중).")
        print("→ samrefiner_available()와 SAMREFINER_SAM_CHECKPOINT / `from sam_refiner import sam_refiner` 경로를 점검하세요.")


if __name__ == "__main__":
    main()
