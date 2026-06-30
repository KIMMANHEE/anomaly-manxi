"""SAM2 보조 GT 마스크 라벨링 — 학습용 정밀 마스크를 빠르게 제작.

SAM2Refiner 학습의 GT는 '정제 목표가 되는 **정밀한** 객체/ROI 경계'여야 한다(자동분할보다 정밀).
SAM2 인터랙티브(박스/클릭 프롬프트)로 좋은 마스크를 뽑고, 필요하면 이미지 편집기로 손본다.

두 모드:
  1) 박스(비GUI, 안정) — 단일 이미지 + 박스 좌표로 마스크 1장 생성. 파이프라인 확인용 권장 시작점.
     python -m scripts.annotate_masks --image a.png --box "x,y,w,h" --out-dir datasets/item/masks
  2) 클릭(GUI, 폴더) — matplotlib 창에서 +클릭(전경)/우클릭(배경)으로 마스크를 다듬어 저장.
     python -m scripts.annotate_masks --image-dir datasets/item/images --out-dir datasets/item/masks
     좌클릭=전경 / 우클릭=배경 / u=실행취소 / s=저장 / n=건너뜀 / q=종료

출력: out-dir/<stem>.png (0/255 1채널 마스크) + out-dir/preview/<stem>.png (확인용 오버레이).
SAM2 미설치(dev)면 사유만 출력하고 종료. SAM2_CHECKPOINT/SAM2_MODEL_CFG 환경변수 필요.
"""
from __future__ import annotations

import argparse
import os
from glob import glob

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def _build_predictor(device: str):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from app.services import runtime_settings

    cfg = runtime_settings.get("SAM2_MODEL_CFG") or "configs/sam2.1/sam2.1_hiera_l.yaml"
    ckpt = runtime_settings.get("SAM2_CHECKPOINT")
    model = build_sam2(cfg, ckpt, device=device, apply_postprocessing=False)
    return SAM2ImagePredictor(model)


def _save_mask(mask, image_rgb, out_dir: str, stem: str) -> str:
    """bool 마스크를 0/255 PNG로 저장 + 오버레이 미리보기 저장. 반환: 마스크 경로."""
    import cv2
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    mpath = os.path.join(out_dir, stem + ".png")
    cv2.imwrite(mpath, (np.asarray(mask, dtype=bool).astype(np.uint8) * 255))

    prev_dir = os.path.join(out_dir, "preview")
    os.makedirs(prev_dir, exist_ok=True)
    overlay = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR).copy()
    cont, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, cont, -1, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(prev_dir, stem + ".png"), overlay)
    return mpath


def _predict_box(predictor, rgb, box):
    import numpy as np

    x, y, w, h = box
    predictor.set_image(rgb)
    # multimask로 3개 후보를 받아 예측 IoU(score)가 가장 높은 마스크 선택(단일 출력보다 품질↑).
    masks, scores, _ = predictor.predict(
        box=np.array([x, y, x + w, y + h]), multimask_output=True
    )
    best = int(np.argmax(scores))
    return np.asarray(masks[best], dtype=bool)


def _run_box(image_path: str, box_str: str, out_dir: str, device: str) -> None:
    import cv2

    raw = cv2.imread(image_path)
    if raw is None:
        print(f"✗ 이미지를 읽지 못함: {image_path} (경로 확인)")
        return
    rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
    try:
        box = [int(float(v)) for v in box_str.split(",")]
        assert len(box) == 4
    except Exception:
        print(f"✗ --box 형식 오류: {box_str!r} → 'x,y,w,h' 형식이어야 합니다.")
        return
    predictor = _build_predictor(device)
    mask = _predict_box(predictor, rgb, box)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    mpath = _save_mask(mask, rgb, out_dir, stem)
    print(f"✓ 저장: {mpath} (마스크 픽셀 {int(mask.sum())})")
    print(f"  미리보기: {os.path.join(out_dir, 'preview', stem + '.png')} — 경계 확인 후 부족하면 박스 조정/편집기 보정.")


def _run_box_dir(image_dir: str, box_str: str, out_dir: str, device: str) -> None:
    """같은 박스를 폴더 전체에 일괄 적용(카메라 고정·객체 위치 일정할 때 빠름)."""
    import cv2

    try:
        box = [int(float(v)) for v in box_str.split(",")]
        assert len(box) == 4
    except Exception:
        print(f"✗ --box 형식 오류: {box_str!r} → 'x,y,w,h' 형식이어야 합니다.")
        return
    images = [p for p in sorted(glob(os.path.join(image_dir, "*"))) if p.lower().endswith(_IMG_EXT)]
    if not images:
        print(f"✗ 이미지 없음: {image_dir}")
        return
    import statistics

    predictor = _build_predictor(device)
    areas: list[tuple[str, int]] = []  # (stem, mask px) — QA용
    for ip in images:
        stem = os.path.splitext(os.path.basename(ip))[0]
        raw = cv2.imread(ip)
        if raw is None:
            print(f"  - 스킵(읽기 실패): {ip}")
            continue
        rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        mask = _predict_box(predictor, rgb, box)
        _save_mask(mask, rgb, out_dir, stem)
        areas.append((stem, int(mask.sum())))
    print(f"✓ {len(areas)}/{len(images)}장 마스크 생성 → {out_dir}")

    # QA: 객체가 박스 밖으로 움직였거나 SAM2가 엉뚱한 조각을 잡으면 마스크가 비거나 매우 작다.
    # 빈 마스크 또는 중앙값의 30% 미만을 '의심'으로 표시해 개별 재작업 대상을 알려준다.
    vals = [a for _, a in areas if a > 0]
    med = statistics.median(vals) if vals else 0
    suspicious = [s for s, a in areas if a == 0 or (med and a < 0.3 * med)]
    if suspicious:
        print(f"  ⚠ 의심 {len(suspicious)}장(빈/과소 마스크 — 객체가 박스를 벗어났을 수 있음):")
        print("    " + ", ".join(suspicious[:30]) + (" …" if len(suspicious) > 30 else ""))
        print("    → 박스를 더 키우거나, 이들만 클릭 모드(--image-dir만)/편집기로 보정하세요.")
    print(f"  미리보기 폴더({os.path.join(out_dir, 'preview')})에서 경계를 확인하세요.")


def _run_interactive(image_dir: str, out_dir: str, device: str) -> None:
    import matplotlib

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        print(f"✗ matplotlib 로드 실패: {exc}. 박스 모드(--image --box)를 사용하세요.")
        return
    import cv2
    import numpy as np

    predictor = _build_predictor(device)
    images = [p for p in sorted(glob(os.path.join(image_dir, "*"))) if p.lower().endswith(_IMG_EXT)]
    if not images:
        print(f"✗ 이미지 없음: {image_dir}")
        return
    print(f"이미지 {len(images)}장 · 좌클릭=전경 / 우클릭=배경 / u=취소 / s=저장 / n=건너뜀 / q=종료")

    state = {"idx": 0, "pts": [], "labels": [], "mask": None, "rgb": None}

    def load(idx: int) -> bool:
        while idx < len(images):
            stem = os.path.splitext(os.path.basename(images[idx]))[0]
            if os.path.isfile(os.path.join(out_dir, stem + ".png")):
                idx += 1  # 이미 라벨된 건 건너뜀
                continue
            raw = cv2.imread(images[idx])
            if raw is None:
                idx += 1
                continue
            state.update(idx=idx, pts=[], labels=[], mask=None,
                         rgb=cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
            predictor.set_image(state["rgb"])
            return True
        return False

    fig, ax = plt.subplots(figsize=(10, 8))

    def redraw():
        ax.clear()
        ax.imshow(state["rgb"])
        if state["mask"] is not None:
            ax.imshow(np.ma.masked_where(~state["mask"], state["mask"]), alpha=0.45, cmap="autumn")
        for (px, py), lb in zip(state["pts"], state["labels"]):
            ax.plot(px, py, "go" if lb == 1 else "rx", markersize=10, markeredgewidth=2)
        stem = os.path.splitext(os.path.basename(images[state["idx"]]))[0]
        ax.set_title(f"[{state['idx']+1}/{len(images)}] {stem}  (s=저장 n=건너뜀 q=종료)")
        ax.axis("off")
        fig.canvas.draw_idle()

    def predict():
        if not state["pts"]:
            state["mask"] = None
            return
        masks, scores, _ = predictor.predict(
            point_coords=np.array(state["pts"]),
            point_labels=np.array(state["labels"]),
            multimask_output=True,
        )
        best = int(np.argmax(scores))
        state["mask"] = np.asarray(masks[best], dtype=bool)

    def on_click(event):
        if event.inaxes != ax or event.xdata is None:
            return
        state["pts"].append([float(event.xdata), float(event.ydata)])
        state["labels"].append(1 if event.button == 1 else 0)  # 좌=전경, 그 외=배경
        predict(); redraw()

    def on_key(event):
        if event.key == "u" and state["pts"]:
            state["pts"].pop(); state["labels"].pop(); predict(); redraw()
        elif event.key == "s":
            if state["mask"] is None:
                print("  (전경 클릭을 먼저 하세요)"); return
            stem = os.path.splitext(os.path.basename(images[state["idx"]]))[0]
            _save_mask(state["mask"], state["rgb"], out_dir, stem)
            print(f"  ✓ 저장: {stem}.png")
            advance()
        elif event.key == "n":
            advance()
        elif event.key == "q":
            plt.close(fig)

    def advance():
        if load(state["idx"] + 1):
            redraw()
        else:
            print("끝났습니다."); plt.close(fig)

    if not load(0):
        print("라벨할 이미지가 없습니다(모두 라벨됨).")
        return
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    plt.show()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="박스 모드: 단일 이미지")
    ap.add_argument("--box", default=None, help="박스 모드: 'x,y,w,h'")
    ap.add_argument("--image-dir", default=None, help="클릭 모드: 이미지 폴더")
    ap.add_argument("--out-dir", required=True, help="마스크 저장 폴더")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    from app.services.segmentation.sam2_model import sam2_available, sam2_unavailable_reason

    if not sam2_available():
        print(f"✗ SAM2 미가용: {sam2_unavailable_reason()}")
        print("  → GPU PC(.venv-gpu)에서 SAM2_CHECKPOINT/SAM2_MODEL_CFG 설정 후 실행하세요.")
        return

    import torch

    from app.services import runtime_settings

    device = args.device or runtime_settings.get("SAM2_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if args.image_dir and args.box:
        _run_box_dir(args.image_dir, args.box, args.out_dir, device)  # 폴더 일괄 박스
    elif args.image and args.box:
        _run_box(args.image, args.box, args.out_dir, device)          # 단일 박스
    elif args.image_dir:
        _run_interactive(args.image_dir, args.out_dir, device)        # 폴더 클릭
    else:
        print("사용법:")
        print("  단일 박스   : --image a.png --box 'x,y,w,h' --out-dir <dir>")
        print("  폴더 일괄박스: --image-dir <dir> --box 'x,y,w,h' --out-dir <dir>  (객체 위치 일정할 때)")
        print("  폴더 클릭   : --image-dir <dir> --out-dir <dir>")


if __name__ == "__main__":
    main()
