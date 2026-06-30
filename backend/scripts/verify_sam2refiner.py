"""학습형 SAM2Refiner(재구성) 동작 검증 — 게이트·forward shape·소규모 오버핏.

사용법:
    python -m scripts.verify_sam2refiner                 # 환경 게이트만(어디서나)
    python -m scripts.verify_sam2refiner --image a.png --mask a_gt.png   # GPU PC: forward/오버핏

dev(torch 미설치)에서는 게이트 사유만 출력하고 정상 종료(크래시 없음).
"""
from __future__ import annotations

import argparse

from app.services.segmentation.sam2refiner_net.io import trained_unavailable_reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="검증 이미지(GPU PC)")
    ap.add_argument("--mask", default=None, help="GT 마스크(있으면 1-step 오버핏 손실 확인)")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    reason = trained_unavailable_reason()
    print(f"trained_unavailable_reason(): {reason}")
    if reason is not None:
        if "torch" in reason or "sam2" in reason:
            print("→ dev 환경(미설치)으로 보입니다. GPU PC(.venv-gpu)에서 SAM2 + 학습 .pt로 검증하세요.")
        else:
            print("→ SAM2 백본/학습 가중치 경로(SAM2_CHECKPOINT / SAM2REFINER_TRAINED_CHECKPOINT)를 확인하세요.")
        return

    # 여기부터는 가용 환경(GPU PC). forward shape + 소규모 오버핏.
    import cv2
    import numpy as np
    import torch

    from app.services import runtime_settings
    from app.services.segmentation.sam2refiner_net.io import load_sam2refiner

    device = runtime_settings.get("SAM2REFINER_TRAINED_DEVICE") or "cuda"
    ckpt = runtime_settings.get("SAM2REFINER_TRAINED_CHECKPOINT")
    net, meta = load_sam2refiner(ckpt, device=device)
    print(f"활성 모듈: {meta['active_modules']} · device={device}")

    if not args.image:
        print("이미지 미지정 → 게이트/로드만 확인 완료. --image로 forward 검증 가능.")
        return

    rgb = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    coarse = np.zeros(rgb.shape[:2], dtype=bool)
    coarse[rgb.shape[0] // 4 : rgb.shape[0] * 3 // 4, rgb.shape[1] // 4 : rgb.shape[1] * 3 // 4] = True
    with torch.no_grad():
        logits = net.refine(rgb, coarse)
    print(f"forward OK · logits shape={tuple(logits.shape)} (기대 1×1×1024×1024)")

    if args.mask:
        from app.services.segmentation.sam2refiner_net.train import _bce_dice

        gt = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE) > 127
        gt_t = torch.from_numpy(gt.astype(np.float32)).to(device).view(1, 1, *gt.shape)
        opt = torch.optim.AdamW(net.trainable_parameters(), lr=1e-3)
        for i in range(args.steps):
            logits, aux = net.refine(rgb, coarse, return_aux=True)
            gt_full = torch.nn.functional.interpolate(gt_t, size=logits.shape[-2:], mode="nearest")
            loss = _bce_dice(logits, gt_full)
            opt.zero_grad(); loss.backward(); opt.step()
            if i % 5 == 0:
                print(f"  overfit step {i}: loss={float(loss):.4f}")
        print("→ loss가 감소하면 학습 파이프라인 정상.")


if __name__ == "__main__":
    main()
