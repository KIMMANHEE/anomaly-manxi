"""SAM2RefinerNet — FROZEN SAM2 백본 + 학습 모듈(Phase 1: MR) 조립.

`refine(rgb, coarse_mask)` → 고해상도(1024²) 마스크 로짓. SAM2 백본은 동결(상수 feature 제공),
학습/저장 대상은 활성 모듈(MR/…)뿐이다. 모듈 채널은 백본 feature에서 추론하되, 저장 시
`module_channels`로 함께 보관해 로드 시 forward 없이 모듈을 재구성할 수 있게 한다.

torch/sam2는 이 모듈 상단에서 import(지연 import 경로로만 로드).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.services import runtime_settings
from app.services.segmentation.sam2refiner_net.modules import MaskRefinement
from app.services.segmentation.sam2refiner_net.sam2_features import SAM2Backbone


class SAM2RefinerNet(nn.Module):
    def __init__(
        self,
        active_modules: list[str] | None = None,
        sam2_model_cfg: str | None = None,
        device: str = "cuda",
        module_channels: dict | None = None,
    ):
        super().__init__()
        self.active_modules = active_modules or ["MR"]
        self.device = device
        self.sam2_model_cfg = sam2_model_cfg or runtime_settings.get("SAM2_MODEL_CFG")
        self.backbone = SAM2Backbone(cfg=self.sam2_model_cfg, device=device)
        self.module_channels = module_channels
        self.mr: MaskRefinement | None = None
        if module_channels is not None:
            self._build_modules(module_channels)

    # --- 모듈 (재)구성 ---------------------------------------------------- #
    def _build_modules(self, ch: dict) -> None:
        if "MR" in self.active_modules:
            self.mr = MaskRefinement(
                feat256_c=int(ch["feat256_c"]),
                feat128_c=int(ch["feat128_c"]),
                feat64_c=int(ch["feat64_c"]),
                prompt_c=int(ch.get("prompt_c", 1)),
            ).to(self.device)
        self.module_channels = ch

    def _ensure_modules(self, prompt_mask, feat256, feat128, feat64) -> None:
        if self.mr is not None:
            return
        self._build_modules(
            {
                "prompt_c": prompt_mask.shape[1],
                "feat256_c": feat256.shape[1],
                "feat128_c": feat128.shape[1],
                "feat64_c": feat64.shape[1],
            }
        )

    # --- forward / refine ------------------------------------------------- #
    def refine(self, rgb: np.ndarray, coarse_mask: np.ndarray, return_aux: bool = False):
        """RGB(H,W,3) + coarse bool mask → 1024² 마스크 로짓(학습/추론 공용).

        SAM2 백본 부분은 no_grad(동결 상수), MR은 grad 흐름(학습 대상).
        coarse 마스크는 SAM2 mask decoder를 거쳐 **prompt-조건화 마스크**가 되고, 이게 MR의 입력이
        되어 출력이 프롬프트에 반응한다(N개 마스크가 각자 다른 결과로 정제됨).
        """
        self.backbone.set_image(rgb)
        _obj, prompt_mask = self.backbone.decode_with_mask(coarse_mask)  # prompt_mask: (1,1,256,256)
        feats = self.backbone.feats
        feat256, feat128 = feats["high_res_feats"]  # (256², 128²)
        feat64 = feats["image_embed"]               # 64²
        self._ensure_modules(prompt_mask, feat256, feat128, feat64)

        image_1024 = self._image_1024(rgb)
        logits, aux = self.mr(prompt_mask, feat256, feat128, feat64, image_1024)
        return (logits, aux) if return_aux else logits

    def _image_1024(self, rgb: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(rgb[..., :3])).float().to(self.device)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        return F.interpolate(t, size=(1024, 1024), mode="bilinear", align_corners=False)

    # --- 학습 모듈만 저장/로드 (SAM2 백본 제외) --------------------------- #
    def trainable_modules(self) -> dict[str, nn.Module]:
        mods: dict[str, nn.Module] = {}
        if self.mr is not None:
            mods["mr"] = self.mr
        return mods

    def trainable_parameters(self):
        for m in self.trainable_modules().values():
            yield from m.parameters()

    def trainable_state_dict(self) -> dict:
        sd = {"module_channels": self.module_channels}
        for name, mod in self.trainable_modules().items():
            sd[name] = mod.state_dict()
        return sd

    def load_trainable_state_dict(self, sd: dict) -> None:
        ch = sd.get("module_channels")
        if ch is not None and self.mr is None:
            self._build_modules(ch)
        if self.mr is not None and "mr" in sd:
            self.mr.load_state_dict(sd["mr"])
