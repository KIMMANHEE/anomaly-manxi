"""EfficientAD raw 학습(enrollment) 루프 — anomalib Engine 없이 순수 torch.

품목 정상 이미지로 student/AE를 학습하고(teacher는 사전학습 가중치 로드·동결), 검증 정상셋에서
분위수 캘리브레이션을 산출한 뒤 **우리 단일 `.pt`**로 저장한다. GPU PC에서 실행.

teacher 가중치 출처(택1):
- `--teacher-dir`(또는 env `EFFICIENTAD_TEACHER_DIR`)에 `pretrained_teacher_{small|medium}.pth`.
- 미지정 시 anomalib이 설치돼 있으면 공식 배포 가중치를 자동 다운로드(편의용, 선택 의존).
우리 PDN 모듈은 anomalib teacher와 **레이어 이름이 동일**해 state_dict가 그대로 로드된다.

torch는 함수 내부에서만 import한다(dev 보호). 이 모듈은 학습 스크립트에서만 불린다.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(root: str) -> list[str]:
    paths: list[str] = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if Path(f).suffix.lower() in _IMG_EXTS:
                paths.append(os.path.join(dirpath, f))
    return sorted(paths)


def _make_image_dataset(root: str, image_size: tuple[int, int]):
    """정사각 resize + ToTensor(0~1) 데이터셋. ImageNet 정규화는 모델 forward 내부(이중정규화 금지)."""
    import numpy as np
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    files = _list_images(root)
    if not files:
        raise FileNotFoundError(f"이미지가 없습니다: {root}")
    h, w = int(image_size[0]), int(image_size[1])

    class _DS(Dataset):
        def __len__(self) -> int:
            return len(files)

        def __getitem__(self, idx: int):
            img = Image.open(files[idx]).convert("RGB").resize((w, h), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            return torch.from_numpy(arr).permute(2, 0, 1)

    return _DS()


def resolve_teacher_state_dict(model_size: str, teacher_dir: str | None, device: str):
    """사전학습 teacher state_dict 로드. teacher_dir 우선, 없으면 anomalib 자동 다운로드."""
    import torch

    fname = f"pretrained_teacher_{model_size}.pth"
    teacher_dir = teacher_dir or os.environ.get("EFFICIENTAD_TEACHER_DIR")
    if teacher_dir:
        p = Path(teacher_dir) / fname
        if not p.is_file():  # 디렉터리만 줬을 수도 / 하위 폴더일 수도
            cands = list(Path(teacher_dir).rglob(fname))
            if not cands:
                raise FileNotFoundError(f"teacher 가중치 없음: {p}")
            p = cands[0]
        logger.info("teacher 가중치 로드: %s", p)
        return torch.load(p, map_location=device, weights_only=True)

    # anomalib 자동 다운로드(편의)
    try:
        from anomalib.data.utils import DownloadInfo, download_and_extract
        from anomalib.utils.path import get_pretrained_weights_dir
    except ImportError as exc:  # noqa: F841
        raise RuntimeError(
            "teacher 가중치를 찾을 수 없습니다. --teacher-dir로 pretrained_teacher_*.pth 경로를 주거나 "
            "anomalib을 설치해 자동 다운로드를 쓰세요(pip install anomalib)."
        ) from None
    info = DownloadInfo(
        name="efficientad_pretrained_weights.zip",
        url="https://github.com/open-edge-platform/anomalib/releases/download/"
        "efficientad_pretrained_weights/efficientad_pretrained_weights.zip",
        hashsum="c09aeaa2b33f244b3261a5efdaeae8f8284a949470a4c5a526c61275fe62684a",
    )
    wdir = get_pretrained_weights_dir()
    if not (wdir / "efficientad_pretrained_weights").is_dir():
        download_and_extract(wdir, info)
    p = wdir / "efficientad_pretrained_weights" / fname
    logger.info("teacher 가중치 로드: %s", p)
    return torch.load(p, map_location=device, weights_only=True)


def _teacher_channel_mean_std(net, loader, device):
    """train 정상셋에서 teacher 출력의 채널별 mean/std 스트리밍 산출 → (1,C,1,1)."""
    import torch

    n = ch_sum = ch_sq = None
    with torch.no_grad():
        for batch in loader:
            y = net.teacher(batch.to(device))
            if n is None:
                c = y.shape[1]
                n = torch.zeros((c,), dtype=torch.int64, device=device)
                ch_sum = torch.zeros((c,), dtype=torch.float32, device=device)
                ch_sq = torch.zeros((c,), dtype=torch.float32, device=device)
            n += y[:, 0].numel()
            ch_sum += torch.sum(y, dim=[0, 2, 3])
            ch_sq += torch.sum(y**2, dim=[0, 2, 3])
    mean = (ch_sum / n).float()
    std = torch.sqrt((ch_sq / n) - mean**2).float()
    return mean[None, :, None, None], std[None, :, None, None]


def _map_norm_quantiles(net, loader, device, qa: float, qb: float):
    """검증 정상셋에서 local/global 맵의 분위수 4개(qa/qb × st/ae) 산출."""
    import torch

    from .model import reduce_tensor_elems

    maps_st, maps_ae = [], []
    with torch.no_grad():
        for batch in loader:
            for img in batch:
                m_st, m_ae = net.get_maps(img.unsqueeze(0).to(device), normalize=False)
                maps_st.append(m_st)
                maps_ae.append(m_ae)
    flat_st = reduce_tensor_elems(torch.cat(maps_st))
    flat_ae = reduce_tensor_elems(torch.cat(maps_ae))
    return {
        "qa_st": torch.quantile(flat_st, qa),
        "qb_st": torch.quantile(flat_st, qb),
        "qa_ae": torch.quantile(flat_ae, qa),
        "qb_ae": torch.quantile(flat_ae, qb),
    }


def train_efficientad(
    *,
    normal_dir: str,
    val_normal_dir: str | None,
    imagenet_dir: str,
    out: str,
    model_size: str = "small",
    image_size: int = 256,
    iterations: int = 70000,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    padding: bool = False,
    pad_maps: bool = True,
    quantile_a: float = 0.9,
    quantile_b: float = 0.995,
    teacher_dir: str | None = None,
    device: str | None = None,
    on_step=None,
    on_phase=None,
    should_pause=None,
    should_stop=None,
) -> str:
    """raw EfficientAD 학습 → 우리 단일 `.pt` 저장. 산출물 경로를 반환.

    선택 훅(학습 콘솔/UI 운용용 — CLI는 None이라 영향 없음):
    - `on_step(step, losses: dict, lr)`  : step별 진행 보고(지표 그래프/표).
    - `on_phase(name: str)`              : 단계 전환("teacher_stats"|"training"|"calibration"|"saving").
    - `should_pause() -> bool`           : True면 매 step 대기(일시정지). 협조적.
    - `should_stop() -> bool`            : True면 학습 루프 중단(현재까지로 캘리브레이션·저장).
    """
    import time

    import torch
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    from torchvision.transforms.v2 import CenterCrop, Compose, RandomGrayscale, Resize, ToTensor

    from .io import save_efficientad
    from .model import EfficientAdNet

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    img_size = (image_size, image_size)

    net = EfficientAdNet(model_size=model_size, padding=padding, pad_maps=pad_maps).to(device)
    net.teacher.load_state_dict(resolve_teacher_state_dict(model_size, teacher_dir, device))
    net.teacher.eval()

    # 데이터: 정상(학습)·정상(검증)·ImageNette(penalty, batch=1·무한 반복)
    train_ds = _make_image_dataset(normal_dir, img_size)
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(
        _make_image_dataset(val_normal_dir or normal_dir, img_size),
        batch_size=1, shuffle=False, num_workers=0,
    )
    penalty_tf = Compose([
        Resize((image_size * 2, image_size * 2)),
        RandomGrayscale(p=0.3),
        CenterCrop((image_size, image_size)),
        ToTensor(),
    ])
    penalty_loader = DataLoader(
        ImageFolder(imagenet_dir, transform=penalty_tf),
        batch_size=1, shuffle=True, num_workers=0,
    )

    def _phase(name: str) -> None:
        if on_phase:
            on_phase(name)

    # teacher 채널 mean/std(학습 전, 1회)
    _phase("teacher_stats")
    logger.info("[train] teacher 채널 mean/std 산출 중(train 정상셋)…")
    mean, std = _teacher_channel_mean_std(net, train_loader, device)
    net.mean.copy_(mean)
    net.std.copy_(std)

    opt = torch.optim.Adam(
        list(net.student.parameters()) + list(net.ae.parameters()),
        lr=lr, weight_decay=weight_decay,
    )
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=int(0.95 * iterations), gamma=0.1)

    def _infinite(loader):
        while True:
            yield from loader

    train_it = _infinite(train_loader)
    penalty_it = _infinite(penalty_loader)

    _phase("training")
    logger.info("[train] 학습 시작: %d steps (device=%s, size=%s)", iterations, device, model_size)
    net.train()
    stopped_at: int | None = None
    for step in range(iterations):
        if should_stop and should_stop():
            stopped_at = step
            logger.info("[train] 중단 요청 — step %d에서 정지(현재까지로 캘리브레이션·저장)", step)
            break
        # 협조적 일시정지: stop 요청이 오면 빠져나간다
        while should_pause and should_pause():
            if should_stop and should_stop():
                break
            time.sleep(0.2)
        batch = next(train_it).to(device)
        penalty = next(penalty_it)[0].to(device)
        loss_st, loss_ae, loss_stae = net(batch, penalty)
        loss = loss_st + loss_ae + loss_stae
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if on_step:
            on_step(
                step,
                {
                    "loss": float(loss.item()),
                    "st": float(loss_st.item()),
                    "ae": float(loss_ae.item()),
                    "stae": float(loss_stae.item()),
                },
                float(sched.get_last_lr()[0]),
            )
        if step % 200 == 0:
            logger.info(
                "[train] step %d/%d loss=%.4f (st=%.4f ae=%.4f stae=%.4f)",
                step, iterations, loss.item(), loss_st.item(), loss_ae.item(), loss_stae.item(),
            )

    # 분위수 캘리브레이션(검증 정상셋)
    _phase("calibration")
    logger.info("[train] 분위수 캘리브레이션 중(검증 정상셋, a=%.3f b=%.3f)…", quantile_a, quantile_b)
    net.eval()
    q = _map_norm_quantiles(net, val_loader, device, quantile_a, quantile_b)
    net.qa_st.copy_(q["qa_st"])
    net.qb_st.copy_(q["qb_st"])
    net.qa_ae.copy_(q["qa_ae"])
    net.qb_ae.copy_(q["qb_ae"])

    _phase("saving")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    save_efficientad(net, out, img_size)
    tail = f"(중단: step {stopped_at})" if stopped_at is not None else ""
    logger.info("[train] 완료 → %s %s", out, tail)
    return out
