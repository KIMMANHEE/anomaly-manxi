"""EfficientAD 품목 학습(enrollment) 스크립트 — anomalib 기반 (GPU PC 전용).

품목별 **정상 이미지 폴더**로 EfficientAD 모델 1개(OCOM)를 학습하고, 추론에 쓸 수 있는
torch 산출물로 export 한다. 산출물 경로를 `EFFICIENTAD_MODEL_PATH`로 지정하면 백엔드의
`efficient_ad` 검출 모델이 활성화된다(미설치/미학습이면 mock 폴백).

사전 준비(사용자 GPU PC):
    pip install torch torchvision   # CUDA 버전에 맞게
    pip install anomalib

사용:
    python scripts/train_efficientad.py \
        --normal-dir /data/<품목>/normal \
        --out models/<품목>.pt \
        [--abnormal-dir /data/<품목>/defect]   # 임계값 보정용(선택)

주의:
- anomalib 버전(1.x/2.x)에 따라 API 시그니처가 달라질 수 있다. 본 스크립트는 고수준 Engine
  API(v1+) 기준이며, 환경에 맞게 일부 인자를 조정해야 할 수 있다.
- EfficientAD는 ImageNet 사전학습 가중치를 처음 1회 자동 내려받는다(네트워크 필요).
- 정상 이미지가 매우 적으면(<10장) EfficientAD보다 Dinomaly2(few-shot)가 적합할 수 있다(기획서 §9.3).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="EfficientAD 품목 학습(enrollment)")
    ap.add_argument("--normal-dir", required=True, help="품목 정상 이미지 폴더")
    ap.add_argument("--abnormal-dir", default=None, help="결함 이미지 폴더(선택, 임계값 보정)")
    ap.add_argument("--out", required=True, help="export할 학습 산출물 경로(.pt)")
    ap.add_argument("--epochs", type=int, default=20, help="최대 epoch 수")
    ap.add_argument("--image-size", type=int, default=256, help="입력 정사각 해상도")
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

    # 정상 이미지로 구성한 데이터모듈(결함 폴더는 있으면 검증/임계값 보정에 사용).
    datamodule = Folder(
        name=out.stem,
        root=str(normal_dir.parent),
        normal_dir=str(normal_dir.name),
        abnormal_dir=(str(Path(args.abnormal_dir).name) if args.abnormal_dir else None),
        # EfficientAD는 학습 배치 크기 1을 권장한다.
        train_batch_size=1,
        eval_batch_size=1,
    )

    model = EfficientAd()
    engine = Engine(max_epochs=args.epochs)

    print(f"[train] EfficientAD 학습 시작 — 정상: {normal_dir}")
    engine.fit(model=model, datamodule=datamodule)

    # 추론(TorchInferencer)에서 로드 가능한 torch 산출물로 export.
    export_root = out.parent
    engine.export(model=model, export_type="torch", export_root=str(export_root))
    print(
        f"[train] 완료. export_root={export_root} 아래 생성된 torch 가중치를 "
        f"'{out}'로 두고 EFFICIENTAD_MODEL_PATH로 지정하세요."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
