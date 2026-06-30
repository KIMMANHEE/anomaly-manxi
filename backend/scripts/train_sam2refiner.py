"""SAM2Refiner(재구성) 학습 CLI — HQSeg-44K 사전학습 / 자체 품목 파인튜닝.

사용법(GPU PC, .venv-gpu):
    # 사전학습(HQSeg-44K)
    python -m scripts.train_sam2refiner \
        --image-dir datasets/HQSeg44K/images --mask-dir datasets/HQSeg44K/masks \
        --out models/sam2refiner_pretrain.pt --epochs 20

    # 자체 품목 파인튜닝(사전학습에서 이어서)
    python -m scripts.train_sam2refiner \
        --image-dir datasets/item/images --mask-dir datasets/item/masks \
        --out models/sam2refiner_item.pt --init-from models/sam2refiner_pretrain.pt --epochs 10

SAM2 백본 체크포인트는 환경변수(SAM2_CHECKPOINT/SAM2_MODEL_CFG) 또는 runtime_settings로 지정.
학습 후 검출에 적용하려면 SAM2REFINER_TRAINED_CHECKPOINT를 산출물 경로로 설정(UI 재로딩 설정 또는 env).
"""
from __future__ import annotations

import argparse
import logging

from app.services.segmentation.sam2refiner_net.train import train_sam2refiner


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-dir", required=True, help="학습 이미지 폴더")
    ap.add_argument("--mask-dir", required=True, help="GT 마스크 폴더(같은 stem)")
    ap.add_argument("--out", required=True, help="저장할 .pt 경로")
    ap.add_argument("--modules", default="MR", help="활성 모듈(쉼표): 현재 MR (LA/PR은 Phase 2/3)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=8, help="grad accumulation(유효 배치)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--init-from", default=None, help="사전학습 .pt에서 이어 학습(파인튜닝)")
    ap.add_argument("--max-pairs", type=int, default=None, help="디버그: 학습 쌍 상한")
    ap.add_argument("--log-every", type=int, default=50, help="loss 로그 주기(step). 본 학습은 500 권장")
    args = ap.parse_args()

    out = train_sam2refiner(
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        out=args.out,
        active_modules=[m.strip() for m in args.modules.split(",") if m.strip()],
        epochs=args.epochs,
        lr=args.lr,
        accum=args.accum,
        device=args.device,
        init_from=args.init_from,
        max_pairs=args.max_pairs,
        log_every=args.log_every,
    )
    print(f"✓ 저장: {out}")


if __name__ == "__main__":
    main()
