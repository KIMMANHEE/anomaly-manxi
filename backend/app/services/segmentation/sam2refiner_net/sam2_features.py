"""SAM2 백본 래퍼 — FROZEN SAM2에서 multi-scale feature + 프롬프트 디코딩을 노출.

논문 SAM2Refiner는 SAM2 파라미터를 **동결**한 채, encoder의 계층적(multi-scale) feature와
mask decoder의 object embedding을 가져와 학습 모듈(LA/PR/MR)에 먹인다. 우리 앱은 SAM2를
`SAM2AutomaticMaskGenerator`(segment-everything)로만 써 왔으므로 중간 feature가 노출되지 않는다.
이 래퍼가 그 간극을 메운다.

설계 메모(★ GPU PC에서 설치된 sam2 버전에 맞춰 검증/미세조정 필요):
- SAM2 `build_sam2`로 모델을 만들고 `image_encoder`/`sam_prompt_encoder`/`sam_mask_decoder`
  서브모듈을 직접 사용한다(HQ-SAM2·SAM2 training 코드와 동일한 접근).
- `set_image()` 후 multi-scale feature를 캐시: image_embed(64²) + high_res_feats(256²·128²).
- `decode_with_mask(coarse_mask)`로 coarse mask를 dense 프롬프트로 인코딩 → mask decoder →
  upscaled object embedding(256²) + low-res mask logits를 돌려준다. MR은 이 둘 + multi-scale을 융합.

torch/sam2는 이 모듈 상단에서 import한다(이 파일 자체가 지연 import 경로로만 로드됨 — `infer.py` 내부).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from app.services import runtime_settings

_DEFAULT_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


class SAM2Backbone:
    """FROZEN SAM2 백본 + multi-scale feature/프롬프트 디코딩 노출.

    한 (cfg, ckpt, device) 조합당 1회 build 후 재사용(상위에서 캐시). 모든 SAM2 파라미터는
    `requires_grad=False`로 동결한다(학습은 LA/PR/MR 모듈만).
    """

    def __init__(self, cfg: str | None = None, ckpt: str | None = None, device: str = "cuda"):
        from sam2.build_sam import build_sam2

        self.device = device
        self.cfg = cfg or runtime_settings.get("SAM2_MODEL_CFG") or _DEFAULT_CFG
        self.ckpt = ckpt or runtime_settings.get("SAM2_CHECKPOINT")
        self.model = build_sam2(self.cfg, self.ckpt, device=device, apply_postprocessing=False)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        # SAM2 입력 해상도(보통 1024). 모델 속성에서 읽되 없으면 1024.
        self.input_size = int(getattr(self.model, "image_size", 1024))
        self._feats: dict | None = None  # set_image 후 캐시

    # --- 이미지 인코딩 (multi-scale feature) ------------------------------- #
    @torch.no_grad()
    def set_image(self, rgb: np.ndarray) -> None:
        """RGB ndarray(H,W,3)를 SAM2 입력 해상도로 정규화·인코딩하고 multi-scale feature를 캐시.

        반환 캐시:
          image_embed   : (1, C0, 64, 64)     — 최저해상도 임베딩(mask decoder 입력)
          high_res_feats: [(1,C1,256,256), (1,C2,128,128)]  — stride 4/8 고해상도 feature(MR 융합용)
        """
        img = self._preprocess(rgb)  # (1,3,S,S)
        backbone_out = self.model.forward_image(img)
        # SAM2 forward_image → dict(backbone_fpn=[...], vision_pos_enc=[...]).
        # _prepare_backbone_features로 디코더가 쓰는 형태(가장 낮은 해상도 + high-res 2개)를 정리.
        _, vision_feats, _, feat_sizes = self.model._prepare_backbone_features(backbone_out)
        # vision_feats: 낮은→높은 stride 순서의 (HW, B, C) 토큰열. 디코더 규약에 맞춰 복원.
        feats = [
            feat.permute(1, 2, 0).view(feat.size(1), -1, *size)
            for feat, size in zip(vision_feats[::-1], feat_sizes[::-1])
        ]
        # feats[0]=최저해상도(64²) 임베딩, feats[1:]=고해상도(128²,256²). 규약상 역순 정리.
        image_embed = feats[0]
        high_res_feats = feats[1:][::-1]  # [256², 128²] 순으로
        self._feats = {"image_embed": image_embed, "high_res_feats": high_res_feats}

    def _preprocess(self, rgb: np.ndarray) -> torch.Tensor:
        """RGB(H,W,3) uint8 → (1,3,S,S) 정규화 텐서(ImageNet mean/std, SAM2 규약)."""
        S = self.input_size
        t = torch.from_numpy(np.ascontiguousarray(rgb[..., :3])).float().to(self.device)
        t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
        t = F.interpolate(t, size=(S, S), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        return (t - mean) / std

    # --- coarse mask 프롬프트 디코딩 -------------------------------------- #
    @torch.no_grad()
    def decode_with_mask(self, coarse_mask: np.ndarray):
        """coarse bool 마스크를 dense 프롬프트로 SAM2 mask decoder에 태워 object embedding을 얻는다.

        반환:
          obj_embed  : (1, C, 256, 256)  — 디코더 output_upscaling 후의 객체 임베딩(MR 입력)
          mask_logits: (1, 1, 256, 256)  — SAM2가 1차로 정제한 low-res 마스크 로짓
        ★ SAM2 버전별 mask decoder 시그니처 차이 → GPU PC에서 검증/조정.
        """
        assert self._feats is not None, "set_image()를 먼저 호출하세요."
        # coarse mask → (1,1,256,256) 로짓 스케일 프롬프트(SAM2 mask_input 규약: 256² low-res)
        m = torch.from_numpy(np.ascontiguousarray(coarse_mask.astype(np.float32)))
        m = m.to(self.device).unsqueeze(0).unsqueeze(0)
        m = F.interpolate(m, size=(256, 256), mode="bilinear", align_corners=False)
        mask_input = (m * 20.0) - 10.0  # {0,1}→로짓 스케일(대략 ±10)

        sparse, dense = self.model.sam_prompt_encoder(
            points=None, boxes=None, masks=mask_input
        )
        out = self.model.sam_mask_decoder(
            image_embeddings=self._feats["image_embed"],
            image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=False,
            high_res_features=self._feats["high_res_feats"],
        )
        # SAM2 mask decoder는 (low_res_masks, iou, sam_tokens, object_score, ...) 형태를 반환.
        # low_res_masks(1,1,256,256)는 **coarse 프롬프트로 조건화된** SAM2 1차 정제 마스크 →
        # MR의 핵심 입력(이게 있어야 출력이 프롬프트에 반응). Phase 1은 이 값을 사용한다.
        low_res_masks = out[0]
        # obj_embed proxy(256² high-res feature) — Phase 1 MR은 미사용, Phase 3 PR 모듈용으로 함께 반환.
        obj_embed = self._feats["high_res_feats"][0]
        return obj_embed, low_res_masks

    @property
    def feats(self) -> dict:
        assert self._feats is not None, "set_image()를 먼저 호출하세요."
        return self._feats
