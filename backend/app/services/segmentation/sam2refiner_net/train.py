"""SAM2Refiner 학습 루프 — HQSeg-44K 사전학습 → 자체 품목 파인튜닝.

논문 §3.3 재현: SAM2 동결, 학습 모듈(Phase 1: MR)만 학습. Loss = BCE+Dice(최종) + 0.3·Σ(BCE+Dice)
(중간 supervision, 식 3). 프롬프트는 GT를 열화한 **coarse mask**로 합성(논문의 coarse-mask 입력 학습).

단일 RTX3090 가정: 이미지 1장씩 처리(SAM2 set_image) + grad accumulation으로 유효 배치 구성.
torch는 함수 내부 import(dev 보호). ★ 데이터셋 경로/마스크 규약은 GPU PC에서 확정.
"""
from __future__ import annotations

import logging
import os
from glob import glob

logger = logging.getLogger(__name__)

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


_MASK_EXT = (".png", ".tif", ".tiff", ".bmp")  # 마스크는 보통 PNG(무손실). jpg는 이미지로 간주.


def _list_pairs(image_dir: str, mask_dir: str) -> list[tuple[str, str]]:
    """image_dir/mask_dir에서 같은 stem의 (이미지, 마스크) 쌍을 **재귀 탐색**으로 모은다.

    HQSeg-44K처럼 6개 데이터셋이 중첩 폴더(im/gt 등)로 들어있어도 동작하도록, mask_dir를 재귀로
    훑어 stem→마스크 경로 인덱스를 만든 뒤 이미지와 stem으로 매칭한다(같은 root를 양쪽에 줘도 됨).
    stem 충돌 시 먼저 발견된 마스크 사용(경고는 호출부 카운트로 충분).
    """
    mask_index: dict[str, str] = {}
    for mp in glob(os.path.join(mask_dir, "**", "*"), recursive=True):
        if mp.lower().endswith(_MASK_EXT):
            mask_index.setdefault(os.path.splitext(os.path.basename(mp))[0], mp)

    pairs: list[tuple[str, str]] = []
    for ip in sorted(glob(os.path.join(image_dir, "**", "*"), recursive=True)):
        if not ip.lower().endswith(_IMG_EXT):
            continue
        mp = mask_index.get(os.path.splitext(os.path.basename(ip))[0])
        if mp and os.path.abspath(mp) != os.path.abspath(ip):
            pairs.append((ip, mp))
    return pairs


def _synth_coarse(gt: "np.ndarray", rng) -> "np.ndarray":  # noqa: F821
    """GT 마스크를 열화해 coarse 프롬프트 생성(다운스케일 + 랜덤 dilate/erode).

    논문이 coarse-mask 프롬프트로 학습하므로, 정제 대상이 될 거친 마스크를 합성한다.
    """
    import cv2
    import numpy as np

    m = gt.astype(np.uint8)
    h, w = m.shape
    s = rng.choice([4, 8, 16])  # 다운스케일 강도
    small = cv2.resize(m, (max(1, w // s), max(1, h // s)), interpolation=cv2.INTER_NEAREST)
    coarse = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    k = int(rng.choice([3, 5, 7]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if rng.random() < 0.5:
        coarse = cv2.dilate(coarse, kernel)
    else:
        coarse = cv2.erode(coarse, kernel)
    return coarse.astype(bool)


def _bce_dice(logits, target):
    """BCE + Dice (HQ-SAM 방식). logits/target: (1,1,H,W)."""
    import torch
    import torch.nn.functional as F

    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum()
    dice = 1 - (2 * inter + 1) / (prob.sum() + target.sum() + 1)
    return bce + dice


def train_sam2refiner(
    image_dir: str,
    mask_dir: str,
    out: str,
    active_modules: list[str] | None = None,
    epochs: int = 20,
    lr: float = 1e-3,
    accum: int = 8,
    device: str | None = None,
    init_from: str | None = None,
    image_size: tuple[int, int] = (1024, 1024),
    lambda_aux: float = 0.3,
    on_step=None,
    on_phase=None,
    on_total=None,
    should_pause=None,
    should_stop=None,
    max_pairs: int | None = None,
    log_every: int = 50,
) -> str:
    """학습 모듈(Phase1: MR)을 학습하고 단일 .pt로 저장. 반환: out 경로.

    init_from: 사전학습 .pt에서 이어 학습(파인튜닝). active_modules 기본 ["MR"].

    선택 훅(학습 콘솔/UI 운용용 — CLI는 None이라 영향 없음):
    - `on_step(step, loss: float, epoch)` : step별 진행 보고(지표 그래프/표).
    - `on_phase(name: str)`               : 단계 전환("preparing"|"training"|"saving").
    - `on_total(total: int)`              : 총 스텝 수(epochs×쌍 수) 통보(쌍 집계 후 1회).
    - `should_pause() -> bool`            : True면 대기(일시정지). 협조적.
    - `should_stop() -> bool`             : True면 학습 루프 중단(현재까지로 저장).
    """
    import time

    import cv2
    import numpy as np
    import torch

    from app.services import runtime_settings
    from app.services.segmentation.sam2refiner_net.io import load_sam2refiner, save_sam2refiner
    from app.services.segmentation.sam2refiner_net.net import SAM2RefinerNet

    active_modules = active_modules or ["MR"]
    device = device or runtime_settings.get("SAM2REFINER_TRAINED_DEVICE") or runtime_settings.get(
        "SAM2_DEVICE"
    ) or ("cuda" if torch.cuda.is_available() else "cpu")

    if on_phase:
        on_phase("preparing")
    pairs = _list_pairs(image_dir, mask_dir)
    if max_pairs:
        pairs = pairs[:max_pairs]
    if not pairs:
        raise RuntimeError(f"학습 쌍을 찾지 못함: image_dir={image_dir} mask_dir={mask_dir}")
    if on_total:
        on_total(len(pairs) * epochs)
    logger.info("학습 쌍 %d개 · device=%s · modules=%s", len(pairs), device, active_modules)

    if init_from and os.path.isfile(init_from):
        net, _meta = load_sam2refiner(init_from, device=device)  # 파인튜닝
        logger.info("사전학습 가중치에서 이어 학습: %s", init_from)
    else:
        net = SAM2RefinerNet(active_modules=active_modules, device=device)
        # 모듈은 첫 forward에서 채널 추론 후 생성됨

    rng = np.random.default_rng(0)
    step = 0
    loss_ema: float | None = None  # 노이즈 완화용 지수이동평균(추세 가시화)
    opt = None  # 첫 forward로 모듈 생성된 뒤 옵티마이저 구성
    if on_phase:
        on_phase("training")
    for epoch in range(epochs):
        order = rng.permutation(len(pairs))
        opt_accum = 0
        for idx in order:
            if should_stop and should_stop():
                logger.info("중지 요청 → 학습 종료")
                if on_phase:
                    on_phase("saving")
                save_sam2refiner(net, out, image_size)
                return out
            # 일시정지: stop이 오기 전까지 협조적으로 대기.
            while should_pause and should_pause():
                if should_stop and should_stop():
                    break
                time.sleep(0.2)
            ip, mp = pairs[idx]
            rgb = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
            gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127
            if rgb is None or gt is None:
                continue
            coarse = _synth_coarse(gt, rng)

            logits, aux = net.refine(rgb, coarse, return_aux=True)  # (1,1,1024,1024)
            if opt is None:  # 모듈이 막 생성됨 → 옵티마이저 구성
                opt = torch.optim.AdamW(net.trainable_parameters(), lr=lr)

            gt_t = torch.from_numpy(gt.astype(np.float32)).to(device).view(1, 1, *gt.shape)
            gt_full = torch.nn.functional.interpolate(
                gt_t, size=logits.shape[-2:], mode="nearest"
            )
            loss = _bce_dice(logits, gt_full)
            for a in aux:  # 중간 supervision(각 decoder block)
                gt_a = torch.nn.functional.interpolate(gt_t, size=a.shape[-2:], mode="nearest")
                loss = loss + lambda_aux * _bce_dice(a, gt_a)

            (loss / accum).backward()
            opt_accum += 1
            if opt_accum >= accum:
                opt.step()
                opt.zero_grad()
                opt_accum = 0

            step += 1
            lval = float(loss.detach().cpu())
            loss_ema = lval if loss_ema is None else 0.9 * loss_ema + 0.1 * lval
            if on_step and step % 20 == 0:
                on_step(step, lval, epoch)
            if step % log_every == 0:
                # EMA가 줄면 학습 정상(개별 loss는 이미지마다 들쭉날쭉).
                logger.info("epoch %d step %d loss %.4f (ema %.4f)", epoch, step, lval, loss_ema)

        if opt is not None and opt_accum > 0:  # epoch 끝 잔여 grad flush
            opt.step()
            opt.zero_grad()

        # 에폭마다 체크포인트 저장(긴 학습이 중간에 끊겨도 직전 에폭까지 보존 + --init-from으로 재개).
        save_sam2refiner(net, out, image_size)
        logger.info("epoch %d 완료 → 체크포인트 저장: %s", epoch, out)

    if on_phase:
        on_phase("saving")
    save_sam2refiner(net, out, image_size)
    logger.info("학습 완료 → 저장: %s", out)
    return out
