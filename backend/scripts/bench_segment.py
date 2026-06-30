"""세그멘테이션 성능 벤치마크(사용자 GPU PC용).

사용법:
    python -m scripts.bench_segment <이미지경로> [--model sam2_refiner_dl] [--max-regions 10] [--runs 3]

출력: 모델 가용 여부, 영역 수, 추론 소요시간(ms, 평균/최소), (CUDA 시) GPU 메모리.
SAM2 미설치 시 mock으로 fallback 되어 워크플로우만 측정된다.
"""
from __future__ import annotations

import argparse
import time

from PIL import Image

from app.services.segmentation import run_segmentation
from app.services.segmentation.registry import get_model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="sam2_refiner_dl")
    ap.add_argument("--max-regions", type=int, default=10)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    model = get_model(args.model)
    print(f"모델: {model.label} ({model.id}) · available={model.is_available()}")

    img = Image.open(args.image)
    print(f"이미지: {img.size[0]}x{img.size[1]}")

    times: list[float] = []
    res = None
    for i in range(args.runs):
        t0 = time.perf_counter()
        res = run_segmentation(img, args.model, args.max_regions)
        dt = (time.perf_counter() - t0) * 1000.0
        times.append(dt)
        print(f"  run {i + 1}: {dt:8.1f} ms")

    assert res is not None
    print(f"영역 수: {len(res.segments)} · fallback={res.fallback} · 사용모델={res.model_label}")
    print(f"평균: {sum(times) / len(times):.1f} ms · 최소: {min(times):.1f} ms")

    try:
        import torch

        if torch.cuda.is_available():
            mem = torch.cuda.max_memory_allocated() / (1024**2)
            print(f"GPU 최대 메모리: {mem:.0f} MB")
    except Exception:
        pass


if __name__ == "__main__":
    main()
