"""학습형 SAM2Refiner(재구성) 동작 검증.

모드:
  (기본)   환경 게이트만 출력 — 어디서나(dev 포함) 안전.
  --smoke  **학습 .pt 없이** SAM2 백본 feature 연결 + MR forward shape 검증(GPU PC, SAM2 설치 필요).
           → Phase 1 코드가 형 PC의 sam2 버전과 맞는지 '학습 전에' 확인하는 핵심 도구.
  --image+--mask  학습 .pt가 있으면 1-step 오버핏 손실 감소 확인.

사용 예:
    python -m scripts.verify_sam2refiner                          # 게이트만
    python -m scripts.verify_sam2refiner --smoke --image a.png    # SAM2 feature/MR forward 검증
    python -m scripts.verify_sam2refiner --image a.png --mask g.png  # 학습 .pt 오버핏

dev(torch/sam2 미설치)에서는 사유만 출력하고 정상 종료(크래시 없음).
"""
from __future__ import annotations

import argparse

from app.services.segmentation.sam2refiner_net.io import trained_unavailable_reason


def _run_smoke(image_path: str | None) -> None:
    """학습 .pt 없이 SAM2 백본 feature + MR forward shape를 단계별로 검증."""
    from app.services.segmentation.sam2_model import sam2_available, sam2_unavailable_reason

    if not sam2_available():
        print(f"✗ SAM2 미가용: {sam2_unavailable_reason()}")
        print("  → GPU PC(.venv-gpu)에서 SAM2_CHECKPOINT/SAM2_MODEL_CFG를 설정하고 다시 실행하세요.")
        return

    import numpy as np
    import torch

    from app.services import runtime_settings
    from app.services.segmentation.sam2refiner_net.net import SAM2RefinerNet

    device = runtime_settings.get("SAM2REFINER_TRAINED_DEVICE") or runtime_settings.get(
        "SAM2_DEVICE"
    ) or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} · cfg={runtime_settings.get('SAM2_MODEL_CFG')}")

    # 입력 이미지(없으면 합성)
    if image_path:
        import cv2

        raw = cv2.imread(image_path)
        if raw is None:
            print(f"✗ 이미지를 읽지 못함: {image_path}")
            print("  → 경로를 확인하세요(backend/에서 실행 시 레포 루트 파일은 '../이름.bmp' 또는 절대경로).")
            return
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    else:
        rgb = (np.random.default_rng(0).random((600, 700, 3)) * 255).astype(np.uint8)
        print("이미지 미지정 → 합성 600×700 사용(--image로 실제 품목 권장)")
    h, w = rgb.shape[:2]
    coarse = np.zeros((h, w), dtype=bool)
    coarse[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4] = True  # 중앙 박스 coarse 프롬프트
    print(f"입력 {w}×{h} · coarse 마스크 픽셀 {int(coarse.sum())}")

    net = SAM2RefinerNet(active_modules=["MR"], device=device)

    # 1) SAM2 multi-scale feature
    try:
        net.backbone.set_image(rgb)
        f = net.backbone.feats
        print("✓ set_image OK")
        print(f"    image_embed   {tuple(f['image_embed'].shape)}")
        for i, hr in enumerate(f["high_res_feats"]):
            print(f"    high_res[{i}]  {tuple(hr.shape)}  (기대 256²/128²)")
    except Exception as exc:  # noqa: BLE001
        print(f"✗ set_image 실패: {type(exc).__name__}: {exc}")
        print("  → sam2_features.set_image의 _prepare_backbone_features 정리 로직을 sam2 버전에 맞춰 조정 필요.")
        raise

    # 2) coarse-mask 프롬프트 디코딩
    try:
        obj, low = net.backbone.decode_with_mask(coarse)
        print(f"✓ decode_with_mask OK · obj_embed {tuple(obj.shape)} · low_res_mask {tuple(low.shape)}")
    except Exception as exc:  # noqa: BLE001
        print(f"✗ decode_with_mask 실패: {type(exc).__name__}: {exc}")
        print("  → sam_prompt_encoder/sam_mask_decoder 시그니처를 sam2 버전에 맞춰 조정 필요.")
        raise

    # 3) MR forward (1024² 로짓)
    try:
        with torch.no_grad():
            logits = net.refine(rgb, coarse)
        print(f"✓ MR forward OK · logits {tuple(logits.shape)} (기대 1×1×1024×1024)")
        print(f"    module_channels={net.module_channels}")
        print("\n=== 판정 ===\n✓ Phase 1 코드가 설치된 sam2와 정상 연결됨. 이제 학습으로 진행 가능합니다.")
    except Exception as exc:  # noqa: BLE001
        print(f"✗ MR forward 실패: {type(exc).__name__}: {exc}")
        print("  → modules.MaskRefinement의 채널/해상도 정합을 위 feature shape에 맞춰 조정 필요.")
        raise


def _run_overfit(image_path: str, mask_path: str, steps: int) -> None:
    """학습 .pt가 있을 때 1-step 오버핏으로 학습 파이프라인 정상 확인."""
    import cv2
    import numpy as np
    import torch

    from app.services import runtime_settings
    from app.services.segmentation.sam2refiner_net.io import load_sam2refiner
    from app.services.segmentation.sam2refiner_net.train import _bce_dice

    device = runtime_settings.get("SAM2REFINER_TRAINED_DEVICE") or "cuda"
    net, meta = load_sam2refiner(runtime_settings.get("SAM2REFINER_TRAINED_CHECKPOINT"), device=device)
    print(f"활성 모듈: {meta['active_modules']} · device={device}")
    raw, raw_m = cv2.imread(image_path), cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw is None or raw_m is None:
        print(f"✗ 이미지/마스크를 읽지 못함: image={image_path} mask={mask_path} (경로 확인)")
        return
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    gt = raw_m > 127
    h, w = rgb.shape[:2]
    coarse = np.zeros((h, w), dtype=bool)
    coarse[h // 4 : h * 3 // 4, w // 4 : w * 3 // 4] = True
    gt_t = torch.from_numpy(gt.astype(np.float32)).to(device).view(1, 1, *gt.shape)
    opt = torch.optim.AdamW(net.trainable_parameters(), lr=1e-3)
    for i in range(steps):
        logits, _aux = net.refine(rgb, coarse, return_aux=True)
        gt_full = torch.nn.functional.interpolate(gt_t, size=logits.shape[-2:], mode="nearest")
        loss = _bce_dice(logits, gt_full)
        opt.zero_grad(); loss.backward(); opt.step()
        if i % 5 == 0:
            print(f"  overfit step {i}: loss={float(loss):.4f}")
    print("→ loss가 감소하면 학습 파이프라인 정상.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="학습 .pt 없이 SAM2 feature/MR forward 검증")
    ap.add_argument("--image", default=None, help="검증 이미지(GPU PC)")
    ap.add_argument("--mask", default=None, help="GT 마스크(학습 .pt 오버핏 손실 확인)")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    if args.smoke:
        _run_smoke(args.image)
        return

    reason = trained_unavailable_reason()
    print(f"trained_unavailable_reason(): {reason}")
    if reason is not None:
        if "torch" in reason or "sam2" in reason:
            print("→ dev 환경(미설치)으로 보입니다. GPU PC(.venv-gpu)에서 검증하세요.")
        elif "학습 가중치" in reason:
            print("→ 아직 학습 전입니다. 학습 코드 검증은 `--smoke`로 하세요(학습 .pt 불필요).")
        else:
            print("→ SAM2_CHECKPOINT 경로를 확인하세요.")
        return

    if args.image and args.mask:
        _run_overfit(args.image, args.mask, args.steps)
    else:
        print("학습 .pt 가용. forward 검증은 `--smoke`, 오버핏은 `--image a.png --mask g.png`.")


if __name__ == "__main__":
    main()
