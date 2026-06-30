"""SAM2Refiner 학습 모듈 — LA / PR / MR (raw torch).

논문 §3.2 재현. Phase 1은 **MR(Mask Refinement)** 만 활성화한다(우리 자동-마스크 정제에 가장 직접
유효하고 가장 자기완결적). LA/PR은 Phase 2/3에서 채운다(여기선 인터페이스/골격만 둔다).

참조: HQ-SAM(SysCV/sam-hq) decoder fusion, RFB(GOATmessi8/RFBNet). 채널 수는 생성 시 인자로 받아
백본 변형(hiera_l/b+)에 맞춘다. ★ 정확한 shape 정합은 GPU PC에서 검증.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_bn_act(cin: int, cout: int, k: int = 3, s: int = 1, p: int | None = None) -> nn.Sequential:
    p = (k // 2) if p is None else p
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, s, p, bias=False),
        nn.BatchNorm2d(cout),
        nn.GELU(),
    )


# --------------------------------------------------------------------------- #
# MR — Mask Refinement (Phase 1 ✓)
# 논문 §3.2.3: object embedding + SAM2 multi-scale feature(256/128/64)를 UNet-like로 융합,
# transposed conv ×2로 1024² mask feature 생성, 입력 저수준 feature 가산 후 conv로 최종 분할맵.
# --------------------------------------------------------------------------- #
class MaskRefinement(nn.Module):
    """SAM2 multi-scale feature + **prompt-조건화 마스크**를 UNet 융합해 고해상도(1024²) 마스크 생성.

    in_channels: (feat256_c, feat128_c, feat64_c) — 백본에서 실제 채널을 받아 맞춘다.
    prompt_c   : SAM2 mask decoder의 prompt-조건화 low-res 마스크 채널(보통 1). 이게 있어야
                 coarse 마스크 프롬프트가 출력에 반영된다(없으면 MR이 프롬프트를 무시 → N영역 붕괴).
    중간 supervision(논문 식 3)을 위해 각 decoder block의 보조 로짓도 함께 반환한다.
    """

    def __init__(
        self,
        feat256_c: int,
        feat128_c: int,
        feat64_c: int,
        prompt_c: int = 1,
        mid: int = 64,
    ):
        super().__init__()
        # 64²(image_embed) → 128² → 256² → 512² → 1024² 로 단계적 업샘플하며 skip 융합
        self.reduce64 = _conv_bn_act(feat64_c, mid)
        self.reduce128 = _conv_bn_act(feat128_c, mid)
        self.reduce256 = _conv_bn_act(feat256_c, mid)
        self.reduce_prompt = _conv_bn_act(prompt_c, mid)  # prompt-조건화 마스크(256²)

        # decoder block: upsample(transposed conv) + skip concat + conv
        self.up64_128 = nn.ConvTranspose2d(mid, mid, 2, 2)
        self.dec128 = _conv_bn_act(mid * 2, mid)
        self.up128_256 = nn.ConvTranspose2d(mid, mid, 2, 2)
        self.dec256 = _conv_bn_act(mid * 3, mid)  # +reduce256 +reduce_prompt
        self.up256_512 = nn.ConvTranspose2d(mid, mid, 2, 2)
        self.dec512 = _conv_bn_act(mid, mid)
        self.up512_1024 = nn.ConvTranspose2d(mid, mid, 2, 2)
        self.dec1024 = _conv_bn_act(mid, mid)

        # 입력 저수준 feature(원본 이미지에서) 가산 경로
        self.lowlevel = nn.Sequential(_conv_bn_act(3, mid), _conv_bn_act(mid, mid))
        self.final = nn.Conv2d(mid, 1, 1)

        # 중간 supervision용 보조 헤드(decoder block 3개) — 논문 식 3
        self.aux128 = nn.Conv2d(mid, 1, 1)
        self.aux256 = nn.Conv2d(mid, 1, 1)
        self.aux512 = nn.Conv2d(mid, 1, 1)

    def forward(
        self,
        prompt_mask: torch.Tensor,    # (B, prompt_c, 256, 256) — SAM2 prompt-조건화 마스크
        feat256: torch.Tensor,        # (B, feat256_c, 256, 256)
        feat128: torch.Tensor,        # (B, feat128_c, 128, 128)
        feat64: torch.Tensor,         # (B, feat64_c, 64, 64)
        image: torch.Tensor,          # (B, 3, 1024, 1024) — 저수준 가산용
    ):
        x = self.reduce64(feat64)                       # 64²
        x = self.up64_128(x)                            # 128²
        x = self.dec128(torch.cat([x, self.reduce128(feat128)], 1))
        a128 = self.aux128(x)
        x = self.up128_256(x)                           # 256²
        x = self.dec256(torch.cat([x, self.reduce256(feat256), self.reduce_prompt(prompt_mask)], 1))
        a256 = self.aux256(x)
        x = self.up256_512(x)                           # 512²
        x = self.dec512(x)
        a512 = self.aux512(x)
        x = self.up512_1024(x)                          # 1024²
        x = self.dec1024(x)
        low = self.lowlevel(F.interpolate(image, size=x.shape[-2:], mode="bilinear", align_corners=False))
        x = x + low
        logits = self.final(x)                          # (B,1,1024,1024)
        aux = [a128, a256, a512]
        return logits, aux


# --------------------------------------------------------------------------- #
# RFB — Receptive Field Block (PR 보조, ECCV'18 ref[21] 변형). PR에서 사용.
# --------------------------------------------------------------------------- #
class RFB(nn.Module):
    """멀티브랜치(1×n + n×1, n=3/5/7) conv로 다중 수용영역 → object embedding 디테일 강화."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        inter = max(cout // 4, 8)
        self.branch0 = _conv_bn_act(cin, inter, 1)
        self.branches = nn.ModuleList()
        for n in (3, 5, 7):
            self.branches.append(
                nn.Sequential(
                    _conv_bn_act(cin, inter, 1),
                    _conv_bn_act(inter, inter, k=1),  # placeholder; 1×n+n×1은 아래 conv2d로
                    nn.Conv2d(inter, inter, (1, n), padding=(0, n // 2), bias=False),
                    nn.Conv2d(inter, inter, (n, 1), padding=(n // 2, 0), bias=False),
                )
            )
        self.fuse = nn.Conv2d(inter * 4, cout, 1)
        self.shortcut = nn.Conv2d(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [self.branch0(x)] + [b(x) for b in self.branches]
        return F.gelu(self.fuse(torch.cat(outs, 1)) + self.shortcut(x))


# --------------------------------------------------------------------------- #
# LA — Localization Augment (Phase 2). PR — Prompt Retargeting (Phase 3).
# 골격만 두고 Phase 2/3에서 채운다. 활성화 전 호출되면 명확히 알린다.
# --------------------------------------------------------------------------- #
class LocalizationAugment(nn.Module):
    """[Phase 2] 4분할 sub-image cross-attention으로 global feature 정밀화(논문 §3.2.1)."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, *args, **kwargs):  # pragma: no cover - Phase 2
        raise NotImplementedError("LA(Localization Augment)는 Phase 2에서 구현 예정입니다.")


class PromptRetargeting(nn.Module):
    """[Phase 3] RFB + 3채널 dense prompt + retargeting으로 프롬프트 민감도 강화(논문 §3.2.2)."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, *args, **kwargs):  # pragma: no cover - Phase 3
        raise NotImplementedError("PR(Prompt Retargeting)은 Phase 3에서 구현 예정입니다.")
