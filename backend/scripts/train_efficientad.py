"""EfficientAD 품목 학습(enrollment) — raw torch 재구현(anomalib Engine 비의존, GPU PC 전용).

품목별 **정상 이미지 폴더**로 student/AE를 학습하고(teacher는 사전학습 가중치 로드·동결), 검증
정상셋에서 분위수 캘리브레이션을 산출해 **우리 단일 `.pt`**로 저장한다. 산출물 경로를
`EFFICIENTAD_MODEL_PATH`로 지정하면 백엔드 `efficient_ad`가 활성화된다(미설치/미학습이면 mock 폴백).

사전 준비(GPU PC):
    python3 -m venv .venv-gpu && . .venv-gpu/bin/activate
    pip install torch torchvision        # CUDA 버전에 맞게(https://pytorch.org)
    # teacher 가중치: --teacher-dir 로 pretrained_teacher_{small|medium}.pth 경로를 주거나,
    #               anomalib 설치 시 자동 다운로드(pip install anomalib)

데이터 폴더 구조(예):
    datasets/<품목>/
      train/good/        ← 정상 이미지(학습)                    → --normal-dir
      validation/good/   ← 정상 이미지(검증, 분위수 캘리브레이션) → --normal-test-dir(권장)

사용:
    python3 scripts/train_efficientad.py \
        --normal-dir datasets/<품목>/train/good \
        --normal-test-dir datasets/<품목>/validation/good \
        --out models/<품목>.pt \
        [--imagenet-dir datasets/imagenette] [--model-size small] [--iterations 70000]
        [--teacher-dir /path/to/pretrained_teacher_dir]

주의(논문/참조 구현):
- batch_size = **1 고정**(코드 강제). 전처리에 **Normalize 금지**(ImageNet 정규화는 모델 forward 내부 1회).
- `imagenet_dir`은 penalty loss용 ImageNette. anomalib 설치 시 자동 다운로드.
- 학습/추론 구조값(model_size·image_size·padding·pad_maps)은 `.pt`에 저장되어 추론 때 그대로 쓰인다.
"""
from __future__ import annotations

import argparse
import logging
import sys


def _env_default(key: str, fallback):
    """UI 학습 파라미터(추후 settings 영속) 또는 env를 기본값으로 사용."""
    try:
        from app.services import runtime_settings

        v = runtime_settings.get(key)
        return v if v not in (None, "") else fallback
    except Exception:  # noqa: BLE001
        return fallback


def main() -> int:
    # 진행 로그(logger.info: step별 loss·캘리브레이션 등)를 콘솔에 표시한다.
    # 없으면 long-run(70k) 학습이 출력 없이 도는 것처럼 보인다.
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="EfficientAD 품목 학습(enrollment) — raw torch")
    ap.add_argument("--normal-dir", required=True, help="정상 이미지 폴더(학습)")
    ap.add_argument("--out", required=True, help="저장할 우리 단일 .pt 경로")
    ap.add_argument("--normal-test-dir", default=None, help="정상 이미지 폴더(검증·분위수 캘리브레이션). 미지정 시 학습셋 재사용")
    ap.add_argument("--imagenet-dir", default="./datasets/imagenette", help="penalty loss용 ImageNette 경로")
    ap.add_argument("--teacher-dir", default=None, help="pretrained_teacher_{small|medium}.pth 가 있는 폴더(미지정 시 anomalib 자동 다운로드)")
    ap.add_argument("--model-size", default=str(_env_default("EFFICIENTAD_MODEL_SIZE", "small")), choices=["small", "medium"])
    ap.add_argument("--image-size", type=int, default=int(_env_default("EFFICIENTAD_IMAGE_SIZE", 256)))
    ap.add_argument("--iterations", type=int, default=int(_env_default("EFFICIENTAD_ITERATIONS", 70000)))
    ap.add_argument("--lr", type=float, default=float(_env_default("EFFICIENTAD_LR", 1e-4)))
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--quantile-a", type=float, default=float(_env_default("EFFICIENTAD_QUANTILE_A", 0.9)))
    ap.add_argument("--quantile-b", type=float, default=float(_env_default("EFFICIENTAD_QUANTILE_B", 0.995)))
    ap.add_argument(
        "--padding", action="store_true",
        default=str(_env_default("EFFICIENTAD_PADDING", "")) in ("1", "true", "True"),
        help="conv padding 사용(기본 off — 참조 구현 권장값)",
    )
    ap.add_argument(
        "--no-pad-maps", action="store_true",
        default=str(_env_default("EFFICIENTAD_PAD_MAPS", "1")) not in ("1", "true", "True"),
        help="pad_maps 끄기(기본 on — 참조 구현 권장값)",
    )
    ap.add_argument("--device", default=None, help="cuda|cpu (기본 자동)")
    args = ap.parse_args()

    try:
        from app.services.detection.efficientad.train import train_efficientad
    except ImportError as exc:
        print(
            f"torch/torchvision가 필요합니다(GPU PC에서 설치). 원인: {exc}",
            file=sys.stderr,
        )
        return 2

    try:
        out = train_efficientad(
            normal_dir=args.normal_dir,
            val_normal_dir=args.normal_test_dir,
            imagenet_dir=args.imagenet_dir,
            out=args.out,
            model_size=args.model_size,
            image_size=args.image_size,
            iterations=args.iterations,
            lr=args.lr,
            weight_decay=args.weight_decay,
            padding=args.padding,
            pad_maps=not args.no_pad_maps,
            quantile_a=args.quantile_a,
            quantile_b=args.quantile_b,
            teacher_dir=args.teacher_dir,
            device=args.device,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"학습 실패: {exc}", file=sys.stderr)
        return 1

    print(f"[train] 완료 → {out}")
    print(f"[train] export EFFICIENTAD_MODEL_PATH={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
