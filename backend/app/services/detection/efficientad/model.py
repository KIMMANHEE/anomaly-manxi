"""EfficientAD 모델 코어 — anomalib 없는 순수 torch 재구현.

teacher–student(PDN) + autoencoder 이중 분기. anomalib `EfficientAdModel`을 참조해 동일한
수치(채널·padding·손실 분위수 0.999·맵 정규화 0.1 선형변환)로 재현하되, anomalib 의존을 제거하고
우리가 구조·forward·손실·캘리브레이션을 직접 소유한다(자유도·확장성).

설계 메모:
- **ImageNet 정규화는 PDN/AE forward 내부에서 1회** 적용한다(`imagenet_norm_batch`). 데이터 전처리
  쪽에서 또 Normalize 하면 이중정규화 버그가 된다 → 학습/추론 전처리는 Resize·ToTensor만.
- teacher는 **사전학습 가중치를 로드해 동결**(`.eval()` + no_grad). student/AE만 학습.
- student 출력 채널 = **2×teacher_out_channels**(앞 절반 = ST 매칭, 뒤 절반 = AE 예측).
- 추론 anomaly map = **0.5·map_st + 0.5·map_stae**(분위수 정규화·입력 해상도 업샘플 후), 이미지 점수 = max.

이 모듈은 torch를 최상단에서 import하므로 **반드시 지연 로드**(엔진의 detect/학습 스크립트 안에서만 import)
한다 — dev(GPU 없음) 환경에서 레지스트리/서버 기동이 깨지지 않도록.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

# 모델 크기 식별자(문자열). anomalib EfficientAdModelSize와 동일 의미.
SIZE_SMALL = "small"
SIZE_MEDIUM = "medium"

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def imagenet_norm_batch(x: torch.Tensor) -> torch.Tensor:
    """배치를 ImageNet 채널 평균/표준편차로 정규화((N,C,H,W))."""
    mean = torch.tensor(_IMAGENET_MEAN, device=x.device)[None, :, None, None]
    std = torch.tensor(_IMAGENET_STD, device=x.device)[None, :, None, None]
    return (x - mean) / std


def reduce_tensor_elems(tensor: torch.Tensor, m: int = 2**24) -> torch.Tensor:
    """`torch.quantile`의 2^24 원소 한계를 피하려 평탄화 후 최대 m개로 랜덤 서브샘플."""
    tensor = torch.flatten(tensor)
    if len(tensor) > m:
        perm = torch.randperm(len(tensor), device=tensor.device)
        tensor = tensor[perm[:m]]
    return tensor


class SmallPDN(nn.Module):
    """PDN-S — conv 4층, 수용영역 33×33, 출력 out_channels."""

    def __init__(self, out_channels: int, padding: bool = False) -> None:
        super().__init__()
        p = 1 if padding else 0
        self.conv1 = nn.Conv2d(3, 128, kernel_size=4, stride=1, padding=3 * p)
        self.conv2 = nn.Conv2d(128, 256, kernel_size=4, stride=1, padding=3 * p)
        self.conv3 = nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1 * p)
        self.conv4 = nn.Conv2d(256, out_channels, kernel_size=4, stride=1, padding=0)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * p)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = imagenet_norm_batch(x)
        x = F.relu(self.conv1(x))
        x = self.avgpool1(x)
        x = F.relu(self.conv2(x))
        x = self.avgpool2(x)
        x = F.relu(self.conv3(x))
        return self.conv4(x)


class MediumPDN(nn.Module):
    """PDN-M — conv 6층(채널↑ + 1×1 conv 2개), 수용영역 33×33, 출력 out_channels."""

    def __init__(self, out_channels: int, padding: bool = False) -> None:
        super().__init__()
        p = 1 if padding else 0
        self.conv1 = nn.Conv2d(3, 256, kernel_size=4, stride=1, padding=3 * p)
        self.conv2 = nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=3 * p)
        self.conv3 = nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0)
        self.conv4 = nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1 * p)
        self.conv5 = nn.Conv2d(512, out_channels, kernel_size=4, stride=1, padding=0)
        self.conv6 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
        self.avgpool1 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * p)
        self.avgpool2 = nn.AvgPool2d(kernel_size=2, stride=2, padding=1 * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = imagenet_norm_batch(x)
        x = F.relu(self.conv1(x))
        x = self.avgpool1(x)
        x = F.relu(self.conv2(x))
        x = self.avgpool2(x)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.relu(self.conv5(x))
        return self.conv6(x)


def _make_pdn(model_size: str, out_channels: int, padding: bool) -> nn.Module:
    if model_size == SIZE_MEDIUM:
        return MediumPDN(out_channels=out_channels, padding=padding)
    if model_size == SIZE_SMALL:
        return SmallPDN(out_channels=out_channels, padding=padding)
    raise ValueError(f"Unknown model size: {model_size!r} (small|medium)")


class _Encoder(nn.Module):
    """AE 인코더 — stride-2 conv 6층(3→32→32→64→64→64→64)."""

    def __init__(self) -> None:
        super().__init__()
        self.enconv1 = nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1)
        self.enconv2 = nn.Conv2d(32, 32, kernel_size=4, stride=2, padding=1)
        self.enconv3 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.enconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1)
        self.enconv6 = nn.Conv2d(64, 64, kernel_size=8, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.enconv1(x))
        x = F.relu(self.enconv2(x))
        x = F.relu(self.enconv3(x))
        x = F.relu(self.enconv4(x))
        x = F.relu(self.enconv5(x))
        return self.enconv6(x)


class _Decoder(nn.Module):
    """AE 디코더 — bilinear 업샘플 + conv 8층 + Dropout. 출력 (N, out_channels, H/4, W/4)."""

    def __init__(self, out_channels: int, padding: bool) -> None:
        super().__init__()
        self.padding = padding
        self.deconv1 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv2 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv3 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv4 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv5 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv6 = nn.Conv2d(64, 64, kernel_size=4, stride=1, padding=2)
        self.deconv7 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.deconv8 = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
        self.dropout1 = nn.Dropout(p=0.2)
        self.dropout2 = nn.Dropout(p=0.2)
        self.dropout3 = nn.Dropout(p=0.2)
        self.dropout4 = nn.Dropout(p=0.2)
        self.dropout5 = nn.Dropout(p=0.2)
        self.dropout6 = nn.Dropout(p=0.2)

    def forward(self, x: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        h, w = int(image_size[0]), int(image_size[1])
        last = (
            math.ceil(h / 4) if self.padding else math.ceil(h / 4) - 8,
            math.ceil(w / 4) if self.padding else math.ceil(w / 4) - 8,
        )
        x = F.interpolate(x, size=(h // 64 - 1, w // 64 - 1), mode="bilinear")
        x = F.relu(self.deconv1(x))
        x = self.dropout1(x)
        x = F.interpolate(x, size=(h // 32, w // 32), mode="bilinear")
        x = F.relu(self.deconv2(x))
        x = self.dropout2(x)
        x = F.interpolate(x, size=(h // 16 - 1, w // 16 - 1), mode="bilinear")
        x = F.relu(self.deconv3(x))
        x = self.dropout3(x)
        x = F.interpolate(x, size=(h // 8, w // 8), mode="bilinear")
        x = F.relu(self.deconv4(x))
        x = self.dropout4(x)
        x = F.interpolate(x, size=(h // 4 - 1, w // 4 - 1), mode="bilinear")
        x = F.relu(self.deconv5(x))
        x = self.dropout5(x)
        x = F.interpolate(x, size=(h // 2 - 1, w // 2 - 1), mode="bilinear")
        x = F.relu(self.deconv6(x))
        x = self.dropout6(x)
        x = F.interpolate(x, size=last, mode="bilinear")
        x = F.relu(self.deconv7(x))
        return self.deconv8(x)


class _AutoEncoder(nn.Module):
    def __init__(self, out_channels: int, padding: bool) -> None:
        super().__init__()
        self.encoder = _Encoder()
        self.decoder = _Decoder(out_channels, padding)

    def forward(self, x: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        x = imagenet_norm_batch(x)
        x = self.encoder(x)
        return self.decoder(x, image_size)


def _choose_random_aug_image(image: torch.Tensor) -> torch.Tensor:
    """밝기/대비/채도 중 하나를 U(0.8,1.2) 계수로 적용(AE 입력 augmentation)."""
    from torchvision.transforms import functional as TF

    fns = [TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation]
    coeff = float(torch.empty(1).uniform_(0.8, 1.2).item())
    idx = int(torch.randint(0, len(fns), (1,)).item())
    return fns[idx](image, coeff)


class EfficientAdNet(nn.Module):
    """EfficientAD 본체(raw) — teacher(동결)+student+AE, 이중 분기 이상맵.

    학습 모드 forward → (loss_st, loss_ae, loss_stae). 추론 모드 forward → (anomaly_map, pred_score).
    teacher 채널 mean/std와 캘리브레이션 분위수(qa/qb × st/ae)는 buffer로 보관·저장된다.
    """

    def __init__(
        self,
        teacher_out_channels: int = 384,
        model_size: str = SIZE_SMALL,
        padding: bool = False,
        pad_maps: bool = True,
    ) -> None:
        super().__init__()
        self.teacher_out_channels = teacher_out_channels
        self.model_size = model_size
        self.padding = padding
        self.pad_maps = pad_maps

        self.teacher = _make_pdn(model_size, teacher_out_channels, padding).eval()
        self.student = _make_pdn(model_size, teacher_out_channels * 2, padding)
        self.ae = _AutoEncoder(out_channels=teacher_out_channels, padding=padding)

        # 캘리브레이션 상수(학습 후 채움). buffer라 state_dict에 저장됨.
        self.register_buffer("mean", torch.zeros((1, teacher_out_channels, 1, 1)))
        self.register_buffer("std", torch.zeros((1, teacher_out_channels, 1, 1)))
        self.register_buffer("qa_st", torch.tensor(0.0))
        self.register_buffer("qb_st", torch.tensor(0.0))
        self.register_buffer("qa_ae", torch.tensor(0.0))
        self.register_buffer("qb_ae", torch.tensor(0.0))

    # ---- 상태 점검 ---------------------------------------------------------
    @property
    def mean_std_set(self) -> bool:
        return bool(self.mean.abs().sum() + self.std.abs().sum() != 0)

    @property
    def quantiles_set(self) -> bool:
        return bool(
            self.qa_st.abs() + self.qb_st.abs() + self.qa_ae.abs() + self.qb_ae.abs() != 0
        )

    # ---- 공통 연산 ---------------------------------------------------------
    def _student_teacher_distance(self, batch: torch.Tensor):
        with torch.no_grad():
            t = self.teacher(batch)
            if self.mean_std_set:
                t = (t - self.mean) / self.std
        s = self.student(batch)
        dist = torch.pow(t - s[:, : self.teacher_out_channels], 2)
        return s, dist

    def compute_losses(self, batch: torch.Tensor, batch_penalty: torch.Tensor):
        """학습 손실: (loss_st = hard + penalty, loss_ae, loss_stae)."""
        _, dist_st = self._student_teacher_distance(batch)
        dist_flat = reduce_tensor_elems(dist_st)
        d_hard = torch.quantile(dist_flat, 0.999)
        loss_hard = torch.mean(dist_flat[dist_flat >= d_hard])
        s_penalty = self.student(batch_penalty)[:, : self.teacher_out_channels]
        loss_penalty = torch.mean(s_penalty**2)
        loss_st = loss_hard + loss_penalty

        aug = _choose_random_aug_image(batch)
        ae_aug = self.ae(aug, batch.shape[-2:])
        with torch.no_grad():
            t_aug = self.teacher(aug)
            if self.mean_std_set:
                t_aug = (t_aug - self.mean) / self.std
        s_ae_aug = self.student(aug)[:, self.teacher_out_channels :]
        loss_ae = torch.mean(torch.pow(t_aug - ae_aug, 2))
        loss_stae = torch.mean(torch.pow(ae_aug - s_ae_aug, 2))
        return loss_st, loss_ae, loss_stae

    def compute_maps(self, batch: torch.Tensor, student_out: torch.Tensor, dist_st: torch.Tensor, normalize: bool):
        image_size = batch.shape[-2:]
        with torch.no_grad():
            ae_out = self.ae(batch, image_size)
            map_st = torch.mean(dist_st, dim=1, keepdim=True)
            map_stae = torch.mean(
                (ae_out - student_out[:, self.teacher_out_channels :]) ** 2, dim=1, keepdim=True
            )
        if self.pad_maps:
            map_st = F.pad(map_st, (4, 4, 4, 4))
            map_stae = F.pad(map_stae, (4, 4, 4, 4))
        map_st = F.interpolate(map_st, size=image_size, mode="bilinear")
        map_stae = F.interpolate(map_stae, size=image_size, mode="bilinear")
        if normalize and self.quantiles_set:
            map_st = 0.1 * (map_st - self.qa_st) / (self.qb_st - self.qa_st)
            map_stae = 0.1 * (map_stae - self.qa_ae) / (self.qb_ae - self.qa_ae)
        return map_st, map_stae

    def get_maps(self, batch: torch.Tensor, normalize: bool = False):
        """캘리브레이션용: (map_st, map_stae) 반환(업샘플 후, 정규화 선택)."""
        s, dist = self._student_teacher_distance(batch)
        return self.compute_maps(batch, s, dist, normalize)

    def forward(self, batch: torch.Tensor, batch_penalty: torch.Tensor | None = None):
        s, dist = self._student_teacher_distance(batch)
        if self.training:
            return self.compute_losses(batch, batch_penalty)
        map_st, map_stae = self.compute_maps(batch, s, dist, normalize=True)
        anomaly_map = 0.5 * map_st + 0.5 * map_stae
        pred_score = torch.amax(anomaly_map, dim=(-2, -1))
        return anomaly_map, pred_score
