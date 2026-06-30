"""HQSeg-44K(sam-hq-training) → 학습용 평면 (images/ , masks/) 정리.

압축 해제한 HQSeg-44K는 데이터셋마다 폴더 규칙이 다르다(DIS5K: im/gt, ThinObject5K: images_train/
masks_train, HRSOD: images/masks_max255, cascade_psp: 평면 jpg+png …). 또 데이터셋 간 파일명이
겹칠 수 있다(ecssd/0001 vs MSRA_10K/0001). 이 스크립트는 **데이터셋별로** 이미지↔마스크를 stem으로
짝지어(같은 데이터셋 안에서만, 가장 가까운 마스크 선택) 충돌 없는 평면 폴더로 정리한다.

규칙: HQSeg-44K는 이미지=.jpg/.jpeg, 마스크=.png. 출력은 `<ds>__<stem>` 으로 데이터셋 접두를 붙여
충돌을 없앤다. 기본은 심볼릭 링크(--copy면 복사). torch 불필요(어디서나 실행 가능).

사용:
    python -m scripts.prepare_hqseg \
        --data-root datasets/HQSeg44K_raw/data --out datasets/HQSeg44K
    → datasets/HQSeg44K/images/*.jpg , datasets/HQSeg44K/masks/*.png (stem 동일)
    학습: --image-dir datasets/HQSeg44K/images --mask-dir datasets/HQSeg44K/masks
"""
from __future__ import annotations

import argparse
import os
import shutil
from collections import defaultdict
from glob import glob

_IMG_EXT = (".jpg", ".jpeg")
_MASK_EXT = (".png",)


def _stem(p: str) -> str:
    return os.path.splitext(os.path.basename(p))[0]


def _common_prefix_len(a: str, b: str) -> int:
    pa, pb = a.split(os.sep), b.split(os.sep)
    n = 0
    for x, y in zip(pa, pb):
        if x != y:
            break
        n += 1
    return n


def _link(src: str, dst: str, copy: bool) -> None:
    if os.path.lexists(dst):
        return
    src_abs = os.path.abspath(src)
    if copy:
        shutil.copy2(src_abs, dst)
    else:
        os.symlink(src_abs, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="압축 해제된 HQSeg-44K 루트(…/data)")
    ap.add_argument("--out", required=True, help="정리 출력 폴더(images/·masks/ 생성)")
    ap.add_argument("--copy", action="store_true", help="심볼릭 링크 대신 복사")
    args = ap.parse_args()

    img_out = os.path.join(args.out, "images")
    mask_out = os.path.join(args.out, "masks")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(mask_out, exist_ok=True)

    datasets = sorted(
        d for d in os.listdir(args.data_root)
        if os.path.isdir(os.path.join(args.data_root, d))
    )
    total = 0
    print(f"데이터셋 {len(datasets)}개: {', '.join(datasets)}")
    for ds in datasets:
        ds_root = os.path.join(args.data_root, ds)
        # 데이터셋 안에서만 png 인덱스(stem→경로들) — 데이터셋 간 충돌 차단
        png_by_stem: dict[str, list[str]] = defaultdict(list)
        for mp in glob(os.path.join(ds_root, "**", "*"), recursive=True):
            if mp.lower().endswith(_MASK_EXT):
                png_by_stem[_stem(mp)].append(mp)

        n = 0
        for ip in sorted(glob(os.path.join(ds_root, "**", "*"), recursive=True)):
            if not ip.lower().endswith(_IMG_EXT):
                continue
            cands = png_by_stem.get(_stem(ip))
            if not cands:
                continue
            # 같은 stem 마스크가 여럿이면 이미지와 경로가 가장 가까운(같은 split의 gt) 마스크 선택
            best = max(cands, key=lambda m: _common_prefix_len(os.path.dirname(ip), os.path.dirname(m)))
            name = f"{ds}__{_stem(ip)}"
            _link(ip, os.path.join(img_out, name + os.path.splitext(ip)[1].lower()), args.copy)
            _link(best, os.path.join(mask_out, name + ".png"), args.copy)
            n += 1
        print(f"  {ds:24} {n:6d} pairs")
        total += n

    print(f"\n✓ 총 {total} pairs → {args.out}")
    print(f"  학습: python -m scripts.train_sam2refiner --image-dir {img_out} --mask-dir {mask_out} "
          "--out models/sam2refiner_hqseg.pt --epochs 20")
    if total == 0:
        print("  ⚠ 0 pairs — --data-root 경로(…/data) 또는 이미지=.jpg/마스크=.png 규칙을 확인하세요.")


if __name__ == "__main__":
    main()
