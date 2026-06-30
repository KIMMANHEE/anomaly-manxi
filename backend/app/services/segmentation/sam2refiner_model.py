"""SAM2Refiner — SAM2 분할 + 학습형/딥러닝 경계 정밀화.

드롭다운에서 선택하는 메인 세그멘테이션 모델(현재 mock 외 유일한 실엔진). "SAM2로 거친 마스크
분할 → 각 마스크 경계를 정밀화"를 한 묶음으로 수행하되, 정밀화는 **3단 폴백 레인**으로 자동 선택된다:

  1) **학습형 SAM2Refiner(재구성)** — 진짜 SAM2Refiner(Alibaba, ICCV'25, arXiv 2502.09660)의 학습
     모듈(LA/PR/MR)을 raw torch로 재구현·직접 학습한 가중치. `SAM2REFINER_TRAINED_CHECKPOINT`가 있으면 최우선.
  2) **SAMRefiner(substitute, 딥러닝)** — 공개 오픈소스(linyq2117/samrefiner) training-free 정밀화.
  3) **룰베이스(OpenCV 가이디드 필터)** — 추가 모델 없이 항상 동작하는 최종 폴백.

상위 레인이 미설치/런타임 오류면 다음 레인으로 self-degrade해 항상 결과를 낸다.
"""
from __future__ import annotations

import logging

from PIL import Image

from app.schemas import ModelParameter, SegmentRegion
from app.services.measurements import mask_to_polygon, refine_mask_edges
from app.services.model_params import pget
from app.services import runtime_settings
from app.services.segmentation.base import SegmentationModel
from app.services.segmentation.sam2_model import (
    _segment_from_polygon,
    generate_sam2_masks,
    sam2_available,
    sam2_param_specs,
    sam2_unavailable_reason,
)
from app.services.segmentation.samrefiner import run_samrefiner, samrefiner_available
from app.services.segmentation.sam2refiner_net import (
    run_trained_sam2refiner,
    trained_available,
)


def guided_param_specs() -> list[ModelParameter]:
    """룰베이스 가이디드 필터 정밀화 파라미터(SAMRefiner 미설치 시 폴백 정밀화에 사용)."""
    return [
        ModelParameter(
            id="guided_radius", label="가이디드 반경", group="정밀화(룰 폴백)",
            default=8, min=1, max=20, step=1,
            description="가이디드 필터 커널 반경(원본 에지로 경계 스냅).",
            effect="↑ 더 넓게 에지에 맞춰 매끈 / ↓ 국소적·원래 마스크에 가깝게.",
        ),
        ModelParameter(
            id="guided_eps", label="가이디드 eps", group="정밀화(룰 폴백)",
            default=0.001, min=0.0001, max=0.1, step=0.0001,
            description="가이디드 필터 평활 강도(eps).",
            effect="↑ 더 매끄럽지만 디테일 손실 / ↓ 에지 디테일 보존, 잡음 민감.",
        ),
    ]


def _trained_param_specs() -> list[ModelParameter]:
    """학습형 SAM2Refiner(재구성) 레인 파라미터 — 최우선 정밀화."""
    return [
        ModelParameter(
            id="trained_threshold", label="학습형 임계", group="정밀화(학습형)",
            default=0.5, min=0.05, max=0.95, step=0.05,
            description="학습형 SAM2Refiner 마스크 확률 임계(sigmoid 후).",
            effect="↑ 확실한 영역만(작아짐) / ↓ 더 넓게 포함.",
        ),
        ModelParameter(
            id="SAM2REFINER_TRAINED_CHECKPOINT", label="학습 가중치(.pt)", type="text",
            scope="reload", group="학습형 SAM2Refiner(재로딩)",
            default=runtime_settings.get("SAM2REFINER_TRAINED_CHECKPOINT") or "",
            description="우리가 학습한 SAM2Refiner 가중치(.pt) 경로. 있으면 최우선 정밀화 레인.",
            effect="설정 시 학습형 정밀화 사용 / 비우면 SAMRefiner→룰베이스로 폴백.",
        ),
        ModelParameter(
            id="SAM2REFINER_TRAINED_DEVICE", label="학습형 디바이스", type="select",
            scope="reload", group="학습형 SAM2Refiner(재로딩)",
            default=runtime_settings.get("SAM2REFINER_TRAINED_DEVICE") or "",
            options=[
                {"label": "자동(SAM2 따름)", "value": ""},
                {"label": "cuda", "value": "cuda"},
                {"label": "cpu", "value": "cpu"},
            ],
            description="추론 디바이스(빈 값=SAM2_DEVICE 또는 자동).",
            effect="cuda=빠름(VRAM 필요) / cpu=느림.",
        ),
    ]


def _samrefiner_param_specs() -> list[ModelParameter]:
    return [
        ModelParameter(
            id="iters", label="정밀화 반복", group="정밀화(딥러닝)",
            default=5, min=1, max=20, step=1,
            description="SAMRefiner 정밀화 반복 횟수.",
            effect="↑ 경계 더 정교하나 느림 / ↓ 빠르나 덜 다듬어짐.",
        ),
        ModelParameter(
            id="strength", label="정밀화 강도", group="정밀화(딥러닝)",
            default=30, min=1, max=100, step=1,
            description="측지선 가이드 정밀화 강도.",
            effect="↑ 원본 에지로 강하게 끌어당김(과교정 위험) / ↓ 보수적.",
        ),
        ModelParameter(
            id="gamma", label="측지선 감마", group="정밀화(딥러닝)",
            default=4.0, min=0.5, max=10.0, step=0.1,
            description="측지선 거리 감마 계수.",
            effect="↑ 에지 대비에 민감(날카로운 경계) / ↓ 부드러운 경계.",
        ),
        ModelParameter(
            id="SAMREFINER_SAM_CHECKPOINT", label="SAM v1 체크포인트", type="text",
            scope="reload", group="SAMRefiner(재로딩)",
            default=runtime_settings.get("SAMREFINER_SAM_CHECKPOINT") or "",
            description="SAM v1 체크포인트(.pth) 경로(예: sam_vit_h_4b8939.pth).",
            effect="없으면 딥러닝 정밀화 불가 → 룰베이스로 폴백.",
        ),
        ModelParameter(
            id="SAMREFINER_MODEL_TYPE", label="SAM 타입", type="select",
            scope="reload", group="SAMRefiner(재로딩)",
            default=runtime_settings.get("SAMREFINER_MODEL_TYPE") or "vit_h",
            options=[
                {"label": "vit_h", "value": "vit_h"},
                {"label": "vit_l", "value": "vit_l"},
                {"label": "vit_b", "value": "vit_b"},
            ],
            description="SAM v1 백본(체크포인트와 일치해야 함).",
            effect="vit_h=정확·무거움 / vit_b=가벼움·메모리↓.",
        ),
        ModelParameter(
            id="SAMREFINER_DEVICE", label="디바이스", type="select",
            scope="reload", group="SAMRefiner(재로딩)",
            default=runtime_settings.get("SAMREFINER_DEVICE") or "",
            options=[
                {"label": "자동(SAM2 따름)", "value": ""},
                {"label": "cuda", "value": "cuda"},
                {"label": "cpu", "value": "cpu"},
            ],
            description="추론 디바이스(빈 값=SAM2_DEVICE 또는 자동).",
            effect="cuda=빠름(VRAM 필요) / cpu=느림.",
        ),
        ModelParameter(
            id="SAMREFINER_USE_HQ", label="HQ-SAM 사용", type="checkbox",
            scope="reload", group="SAMRefiner(재로딩)",
            default=(runtime_settings.get("SAMREFINER_USE_HQ") or "") in ("1", "true", "True"),
            description="HQ-SAM 변형 사용(timm==0.6.13 필요).",
            effect="경계 품질↑ 가능하나 의존성·메모리 요구↑.",
        ),
    ]

logger = logging.getLogger(__name__)


def _compare_lanes(init, refined, infer_arr) -> str | None:
    """딥러닝(refined) vs 룰베이스(같은 SAM2 마스크의 룰베이스 정밀화) 마스크 IoU 비교 문자열.

    추론 해상도 기준의 마스크 단위 비교라, 사용자가 채팅에서 두 정밀화의 실제 차이를 수치로 본다.
    (룰베이스를 한 번 더 계산하지만 OpenCV라 딥러닝 대비 비용은 무시할 수준.)
    """
    import numpy as np

    rule = [refine_mask_edges(m, infer_arr) for m in init]
    n = min(len(rule), len(refined))
    if n == 0:
        return None
    lines = ["영역별 IoU(룰베이스 vs 딥러닝):"]
    ious: list[float] = []
    total_diff = 0
    for i in range(n):
        a = np.asarray(rule[i], dtype=bool)
        b = np.asarray(refined[i], dtype=bool)
        union = int(np.logical_or(a, b).sum())
        iou = 1.0 if union == 0 else int(np.logical_and(a, b).sum()) / union
        ious.append(iou)
        total_diff += int(np.logical_xor(a, b).sum())
        lines.append(f"  영역 {i + 1}: IoU={iou:.4f}")
    lines.append(f"평균 IoU: {sum(ious) / len(ious):.4f} · 다른 픽셀: {total_diff:,}")
    return "\n".join(lines)


class SAM2RefinerSegmentation(SegmentationModel):
    id = "sam2_refiner"
    label = "SAM2Refiner"
    status = "implemented"
    features = (
        "SAM2로 분할한 뒤 SAMRefiner(ICLR'25)로 각 마스크 경계를 딥러닝 정밀화한다. SAM v1/HQ-SAM "
        "백본 특징과 측지선 거리 맵으로 거친 마스크를 정교한 경계로 다듬는다(training-free)."
    )
    use_cases = "룰베이스로 부족한 복잡·미세 경계에서 딥러닝 기반의 더 정교한 ROI 경계가 필요할 때."
    expected_effects = (
        "SAM2/룰베이스 대비 경계 정확도 추가 향상. SAM v1을 함께 적재해 메모리·시간 비용은 더 큼. "
        "SAMRefiner 미설치 시 룰베이스 정밀화로 자동 폴백."
    )
    requires = ("torch", "sam2", "segment_anything", "sam_refiner")

    # 직전 segment() 실행에서 실제로 적용된 정밀화 레인(없으면 설정 기준 예측 사용).
    _last_refinement: str | None = None
    # 직전 segment()의 룰베이스 대비 IoU 비교 리포트(딥러닝 실제 적용 시에만).
    _last_comparison: str | None = None

    def is_available(self) -> bool:
        # SAM2만 되면 선택 가능. 정밀화는 SAMRefiner 있으면 딥러닝, 없으면 룰베이스로 self-degrade.
        return sam2_available()

    def unavailable_reason(self) -> str | None:
        # 가용성은 SAM2 기준(SAMRefiner 미설치는 '미설치'가 아니라 룰베이스 폴백).
        return sam2_unavailable_reason()

    def refinement_note(self) -> str:
        # segment() 직후라면 그때 '실제로' 적용된 레인을 반환(런타임 폴백까지 정확히 표면화).
        # 아직 실행 전이면 설정(의존성+체크포인트) 기준 예측을 반환한다(레인 우선순위대로).
        if self._last_refinement:
            return self._last_refinement
        if trained_available():
            return "학습형 SAM2Refiner(재구성) 정밀화 적용 예정"
        if samrefiner_available():
            return "SAMRefiner(substitute) 딥러닝 정밀화 적용 예정"
        return "딥러닝 정밀화기 미설치 → 룰베이스 정밀화로 폴백"

    def comparison_report(self) -> str | None:
        # 딥러닝이 실제로 적용됐을 때만 룰베이스 대비 IoU 비교를 채팅에 함께 보여준다.
        return self._last_comparison

    def parameters(self) -> list[ModelParameter]:
        # SAM2 분할 + 학습형/딥러닝 정밀화 + (폴백 시) 룰베이스 가이디드 노브.
        return (
            sam2_param_specs()
            + _trained_param_specs()
            + _samrefiner_param_specs()
            + guided_param_specs()
        )

    def segment(
        self, image: Image.Image, max_regions: int, params: dict | None = None
    ) -> list[SegmentRegion]:
        import numpy as np

        masks, infer_arr, inv, orig_w, orig_h = generate_sam2_masks(
            image, max_regions, params
        )
        init = [np.asarray(m["segmentation"], dtype=bool) for m in masks]

        iters = pget(params, "iters", None, int)
        strength = pget(params, "strength", None, int)
        gamma = pget(params, "gamma", None, float)
        radius = pget(params, "guided_radius", None, int)
        eps = pget(params, "guided_eps", None, float)
        threshold = pget(params, "trained_threshold", 0.5, float)

        self._last_comparison = None
        refined = None

        # 레인 1: 학습형 SAM2Refiner(재구성) — 가중치 있으면 최우선
        if trained_available():
            try:
                refined = run_trained_sam2refiner(infer_arr, init, threshold)
                self._last_refinement = "학습형 SAM2Refiner(재구성) 정밀화 적용"
                self._last_comparison = _compare_lanes(init, refined, infer_arr)
            except Exception:  # 학습형 실패 → 다음 레인으로 폴백(원인은 로그)
                logger.exception("학습형 SAM2Refiner 실패 → SAMRefiner/룰베이스 폴백")
                refined = None

        # 레인 2: SAMRefiner(substitute, 딥러닝)
        if refined is None and samrefiner_available():
            try:
                refined = run_samrefiner(infer_arr, init, iters, strength, gamma)
                self._last_refinement = "SAMRefiner(substitute) 딥러닝 정밀화 적용"
                self._last_comparison = _compare_lanes(init, refined, infer_arr)
            except Exception:  # 딥러닝 정밀화 실패 → 룰베이스 폴백(원인은 로그)
                logger.exception("SAMRefiner 정밀화 실패 → 룰베이스 폴백")
                refined = None

        # 레인 3: 룰베이스(OpenCV) — 항상 동작하는 최종 폴백
        if refined is None:
            refined = [refine_mask_edges(m, infer_arr, radius, eps) for m in init]
            deep_existed = trained_available() or samrefiner_available()
            self._last_refinement = (
                "딥러닝 정밀화 런타임 오류 → 룰베이스 정밀화로 폴백(서버 로그 참조)"
                if deep_existed
                else "딥러닝 정밀화기 미설치 → 룰베이스 정밀화로 폴백"
            )

        segments: list[SegmentRegion] = []
        for i, mask in enumerate(refined):
            poly = mask_to_polygon(mask)
            if len(poly) < 3:
                continue
            segments.append(
                _segment_from_polygon(poly, inv, orig_w, orig_h, len(segments) + 1, i)
            )
        return segments
