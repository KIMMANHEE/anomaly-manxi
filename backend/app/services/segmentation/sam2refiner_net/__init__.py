"""진짜 SAM2Refiner(Alibaba, ICCV 2025) raw 재구현 — 학습형 정밀화 네트워크.

논문: "Towards Fine-grained Interactive Segmentation in Images and Videos"
(arXiv 2502.09660). FROZEN SAM2 백본 위에 학습 가능한 3모듈을 얹는다:
  - LA(Localization Augment)   : 4분할 sub-image cross-attention으로 global feature 정밀화  [Phase 2]
  - PR(Prompt Retargeting)     : RFB + 3채널 dense prompt로 프롬프트 민감도 강화           [Phase 3]
  - MR(Mask Refinement)        : SAM2 multi-scale feature UNet 융합 → 1024² 고해상도 마스크  [Phase 1 ✓]

공식 코드·가중치가 비공개라 논문 서술 + HQ-SAM(SysCV/sam-hq) 참조로 재구현하고, HQSeg-44K
사전학습 → 자체 품목 파인튜닝으로 **직접 학습**한다(학습 가중치를 단일 .pt로 저장).

이 패키지의 무거운 torch/sam2 모듈(modules/net/sam2_features)은 **지연 import**한다. 앱 로드 시점에
import되는 것은 dev-safe 게이트(`trained_unavailable_reason`)와 통합 함수(`run_trained_sam2refiner`,
호출 시 내부에서 torch import)뿐이라, torch 미설치 dev 환경에서도 import만으로 크래시하지 않는다.
"""
from __future__ import annotations

from app.services.segmentation.sam2refiner_net.io import (
    FORMAT,
    trained_available,
    trained_unavailable_reason,
)
from app.services.segmentation.sam2refiner_net.infer import run_trained_sam2refiner

__all__ = [
    "FORMAT",
    "trained_available",
    "trained_unavailable_reason",
    "run_trained_sam2refiner",
]
