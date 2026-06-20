"""EfficientAD 품목 학습(enrollment) 스크립트 — anomalib v2.x (GPU PC 전용).

품목별 **정상 이미지 폴더**로 EfficientAD 모델 1개(OCOM)를 학습하고, 추론에 쓸 torch 산출물
(model.pt)로 export 한다. 산출물 경로를 `EFFICIENTAD_MODEL_PATH`로 지정하면 백엔드의
`efficient_ad` 검출 모델이 활성화된다(미설치/미학습이면 mock 폴백).

사전 준비(사용자 GPU PC, python3):
    python3 -m venv .venv-gpu && . .venv-gpu/bin/activate
    pip install torch torchvision   # CUDA 버전에 맞게(https://pytorch.org)
    pip install anomalib            # v2.x

데이터 폴더 구조(예):
    datasets/<품목>/
      train/good/        ← 정상 이미지(학습)            → --normal-dir
      validation/good/   ← 정상 이미지(검증, 임계 캘리브레이션) → --normal-test-dir(선택)
      validation/bad/    ← 결함 이미지(있으면 평가용)    → --abnormal-dir(선택)

사용:
    python3 scripts/train_efficientad.py \
        --normal-dir datasets/<품목>/train/good \
        --out models/<품목>.pt \
        [--normal-test-dir datasets/<품목>/validation/good] \
        [--abnormal-dir datasets/<품목>/validation/bad] \
        [--imagenet-dir datasets/imagenette] [--model-size s] [--epochs 70]

주의(기획서 §9.6 / PDF):
- batch_size는 학습·추론 모두 **1로 고정**(아니면 Shape Mismatch로 중단).
- 전처리에 **Normalize 추가 금지**(EfficientAD가 on_train_start에서 자체 채널 mean/std 계산).
- `num_workers=0`(멀티프로세싱 데드락 방지).
- `imagenet_dir`은 penalty loss용 ImageNette 경로. 없으면 anomalib가 자동 다운로드(네트워크 필요).
- 정상이 매우 적으면(<100장) PatchCore, (<10장) Dinomaly2가 더 적합할 수 있다(§9.3).
"""
from __future__ import annotations

import argparse
import inspect
import shutil
import sys
from pathlib import Path


def _filtered_kwargs(target, **kwargs) -> dict:
    """설치된 anomalib 버전의 시그니처가 실제로 받는 인자만 남긴다(버전 내성)."""
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs  # **kwargs를 받으면 그대로
    return {k: v for k, v in kwargs.items() if k in params}


def main() -> int:
    ap = argparse.ArgumentParser(description="EfficientAD 품목 학습(enrollment) — anomalib v2.x")
    ap.add_argument("--normal-dir", required=True, help="정상 이미지 폴더(학습)")
    ap.add_argument("--out", required=True, help="export할 torch 산출물 경로(model.pt)")
    ap.add_argument("--normal-test-dir", default=None, help="정상 이미지 폴더(검증, 임계 캘리브레이션)")
    ap.add_argument("--abnormal-dir", default=None, help="결함 이미지 폴더(선택, 평가용)")
    ap.add_argument("--imagenet-dir", default="./datasets/imagenette", help="penalty loss용 ImageNette 경로")
    ap.add_argument("--model-size", default="s", choices=["s", "m"], help="EfficientAD 크기(s/m)")
    ap.add_argument("--epochs", type=int, default=70, help="최대 epoch 수")
    ap.add_argument("--image-size", type=int, default=256, help="입력 정사각 해상도")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    args = ap.parse_args()

    try:
        from anomalib.data import Folder
        from anomalib.engine import Engine
        from anomalib.models import EfficientAd
    except ImportError as exc:  # 안내 메시지로 명확히 실패
        print(
            "anomalib/torch가 설치되지 않았습니다. GPU PC에서 'pip install anomalib torch'"
            f" 후 다시 실행하세요. (원인: {exc})",
            file=sys.stderr,
        )
        return 2

    normal_dir = Path(args.normal_dir)
    if not normal_dir.is_dir():
        print(f"정상 이미지 폴더가 없습니다: {normal_dir}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # 데이터모듈 — batch=1·num_workers=0 고정, image_size·normal_test_dir·abnormal_dir은
    # 설치된 버전이 받는 인자만 전달(시그니처 필터).
    folder_kwargs = _filtered_kwargs(
        Folder,
        name=out.stem,
        root=str(normal_dir.parent),
        normal_dir=normal_dir.name,
        abnormal_dir=(Path(args.abnormal_dir).name if args.abnormal_dir else None),
        normal_test_dir=(Path(args.normal_test_dir).name if args.normal_test_dir else None),
        image_size=(args.image_size, args.image_size),
        train_batch_size=1,
        eval_batch_size=1,
        num_workers=0,
    )
    datamodule = Folder(**folder_kwargs)

    # anomalib v2.x의 EfficientAdModelSize 값은 "small"/"medium" → CLI 약어를 매핑.
    model_size = {"s": "small", "m": "medium"}.get(args.model_size, args.model_size)
    model_kwargs = _filtered_kwargs(
        EfficientAd,
        imagenet_dir=args.imagenet_dir,
        model_size=model_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    model = EfficientAd(**model_kwargs)

    engine_kwargs = _filtered_kwargs(
        Engine,
        max_epochs=args.epochs,
        default_root_dir=str(out.parent / "anomalib_runs"),
        accelerator="auto",
        devices=1,
    )
    engine = Engine(**engine_kwargs)

    print(f"[train] EfficientAD({args.model_size}) 학습 시작 — 정상: {normal_dir}")
    engine.fit(model=model, datamodule=datamodule)

    # 추론(TorchInferencer)에서 로드 가능한 torch 산출물로 export.
    exported = engine.export(
        model=model,
        export_type="torch",
        export_root=str(out.parent),
    )
    # export 반환 경로가 있으면 --out으로 복사해 EFFICIENTAD_MODEL_PATH를 단순화.
    if exported and Path(exported).is_file():
        if Path(exported).resolve() != out.resolve():
            shutil.copy(str(exported), str(out))
        print(f"[train] 완료 → {out}  (export 원본: {exported})")
    else:
        print(
            f"[train] 완료. export_root={out.parent} 아래 생성된 torch model.pt를 "
            f"'{out}'로 두고 EFFICIENTAD_MODEL_PATH로 지정하세요."
        )
    print(f"[train] export EFFICIENTAD_MODEL_PATH={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
