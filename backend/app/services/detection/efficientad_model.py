"""EfficientAD 검출 모델 (Phase 3a → raw 재구성) — anomalib 없는 순수 torch 백엔드.

모델 본체(teacher–student PDN + autoencoder)를 anomalib 의존 없이 raw torch로 재구현했다
(`detection/efficientad/` 패키지). **품목당 모델 1개(OCOM)** 라 품목별 정상 이미지로 미리
학습(enrollment)한 단일 `.pt`(우리 포맷)을 불러와 추론한다. 학습은 `scripts/train_efficientad.py`.

설계 원칙(기획서 §9.6):
- ROI는 검출 입력이 아니라 **측정·보고 범위**다. 전체(정렬) 이미지에 추론해 이상맵을 얻고,
  ROI 마스크와 교집합한 영역만 결함으로 측정한다.
- 추론 이상맵 = **분위수 캘리브레이션된 local·global 맵을 가중 결합**(map_weight, 기본 0.5/0.5) 후
  입력 해상도로 업샘플. 히트맵·마스킹용 표시 정규화(min-max)는 별도(`common.normalize_for_display`).
- torch/학습 산출물이 없으면 `is_available()=False` → 오케스트레이터가 mock으로 폴백
  (SAM2와 동일한 graceful degradation). dev(GPU 없음)에서 import만으로 크래시하지 않는다(지연 import).
- 결함 `type`은 placeholder("anomaly"). type 분류 모듈은 추후 단계(기획서 §9.4).

환경변수/재로딩 설정:
- `EFFICIENTAD_MODEL_PATH` (필수): 학습 산출물 경로(우리 단일 `.pt`).
- `EFFICIENTAD_DEVICE` (선택): 추론 디바이스(기본: cuda 가능 시 cuda).
- `EFFICIENTAD_THRESHOLD` (선택, 기본 0.5): 표시 정규화(0~1) 기준 결함 임계(라이브 `threshold` 기본값).
"""
from __future__ import annotations

import importlib.util
import logging
import os

import numpy as np
from PIL import Image

from app.schemas import DetectDiagnostics, DetectResponse, ModelParameter, Roi
from app.services.detection.base import DetectionModel
from app.services.detection.common import measure_components, normalize_for_display
from app.services.detection.heatmap import encode_heatmap
from app.services.model_params import pget
from app.services import runtime_settings
# ROI 마스크는 mock과 동일 유틸 재사용(중복 구현 방지)
from app.services.mock_detection import _roi_mask

logger = logging.getLogger(__name__)

# (model_path, device) -> (net, meta). 매 요청 재로딩 방지. runtime_settings.flush_caches가 비운다.
_INFERENCER_CACHE: dict[tuple[str, str], object] = {}


def efficientad_unavailable_reason() -> str | None:
    """EfficientAD가 미가용인 이유(가용하면 None). UI/런처에서 원인 표면화에 사용.

    raw 재구성: 추론에 **anomalib 불필요**(우리 torch 코어). torch + 학습 산출물(.pt)만 있으면 된다.
    """
    if importlib.util.find_spec("torch") is None:
        return "torch 미설치"
    path = runtime_settings.get("EFFICIENTAD_MODEL_PATH")
    if not path:
        return "EFFICIENTAD_MODEL_PATH 미설정"
    if not os.path.isfile(path):
        return f"체크포인트 파일 없음: {path}"
    return None


def efficientad_available() -> bool:
    """EfficientAD 추론 가능 여부(torch import + 학습 산출물 존재)."""
    return efficientad_unavailable_reason() is None


def _device() -> str:
    dev = runtime_settings.get("EFFICIENTAD_DEVICE")
    if dev:
        return dev
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _get_model(path: str, device: str):
    """우리 `.pt`를 로드해 (net, meta) 캐시 반환. 첫 호출 시 가중치 적재."""
    key = (path, device)
    cached = _INFERENCER_CACHE.get(key)
    if cached is not None:
        return cached
    from app.services.detection.efficientad.io import load_efficientad

    net, meta = load_efficientad(path, device)
    _INFERENCER_CACHE[key] = (net, meta)
    return net, meta


def _to_input_tensor(rgb: Image.Image, image_size: tuple[int, int], device: str):
    """PIL RGB → (1,3,H,W) float[0,1] 텐서. ImageNet 정규화는 모델 forward 내부에서 1회(이중정규화 금지)."""
    import torch

    h, w = int(image_size[0]), int(image_size[1])
    small = rgb.resize((w, h), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0  # (H,W,3)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


class EfficientAdDetection(DetectionModel):
    id = "efficient_ad"
    label = "EfficientAD"
    status = "implemented"
    features = (
        "student-teacher + autoencoder 경량 CNN(raw torch, anomalib 비의존). 품목당 모델 1개(OCOM)로 "
        "정상 학습 후 ms급 추론·픽셀 단위 이상맵."
    )
    use_cases = "품목별 정상 이미지를 확보해 빠르고 정밀한 결함 검출이 필요할 때."
    expected_effects = (
        "압도적 추론 속도와 정밀 마스크. 품목별 정상 학습 필요(미설치/미학습 시 mock 폴백)."
    )
    requires = ("torch",)

    def is_available(self) -> bool:
        return efficientad_available()

    def unavailable_reason(self) -> str | None:
        return efficientad_unavailable_reason()

    def parameters(self) -> list[ModelParameter]:
        return [
            # ── 검사(라이브): 요청마다 즉시 반영 ──────────────────────────────
            ModelParameter(
                id="threshold", label="이상맵 임계", group="EfficientAD",
                default=0.5, min=0.0, max=1.0, step=0.01,
                description="표시 정규화(0~1) 기준 결함 임계. 이보다 높은 영역을 결함 후보로.",
                effect="↑ 확실한 결함만 검출(놓침↑) / ↓ 더 민감(오탐↑).",
            ),
            ModelParameter(
                id="min_component_size", label="최소 결함 크기", group="EfficientAD",
                unit="px", default=4, min=0, max=500, step=1,
                description="이보다 작은 연결요소(픽셀 수)는 잡음으로 버린다.",
                effect="↑ 작은 점결함 무시(잡음↓) / ↓ 미세 결함도 보고.",
            ),
            ModelParameter(
                id="map_weight", label="local↔global 비중", group="EfficientAD",
                default=0.5, min=0.0, max=1.0, step=0.05,
                description="국소(student-teacher)맵과 전역(autoencoder)맵의 결합 비중(1=국소만).",
                effect="↑ 긁힘·균열 등 구조 결함 강조 / ↓ 오조립·배치 등 전역 결함 강조.",
            ),
            # ── 학습(enrollment): 다음 학습 실행 때 적용(값 저장) ─────────────
            ModelParameter(
                id="EFFICIENTAD_MODEL_SIZE", label="모델 크기", type="select",
                scope="train", group="EfficientAD(학습)",
                default=runtime_settings.get("EFFICIENTAD_MODEL_SIZE") or "small",
                options=[{"label": "PDN-S (기본·빠름)", "value": "small"},
                         {"label": "PDN-M (정밀·무거움)", "value": "medium"}],
                description="다음 학습에 쓸 백본 크기. 학습·추론이 같아야 해 .pt에 저장되고 추론 땐 파일값 고정.",
                effect="medium=정확도↑·추론↓. 기본 small 권장.",
            ),
            ModelParameter(
                id="EFFICIENTAD_IMAGE_SIZE", label="입력 해상도", type="number",
                scope="train", group="EfficientAD(학습)", unit="px",
                default=int(runtime_settings.get("EFFICIENTAD_IMAGE_SIZE") or 256),
                min=128, max=512, step=32,
                description="다음 학습의 정사각 입력 크기(.pt에 저장·추론 고정).",
                effect="↑ 세밀하지만 느림/메모리↑.",
            ),
            ModelParameter(
                id="EFFICIENTAD_ITERATIONS", label="학습 반복(iteration)", type="number",
                scope="train", group="EfficientAD(학습)",
                default=int(runtime_settings.get("EFFICIENTAD_ITERATIONS") or 70000),
                min=1000, max=200000, step=1000,
                description="다음 학습의 총 스텝 수.",
                effect="↑ 수렴↑(시간↑). 논문 기본 70k.",
            ),
            ModelParameter(
                id="EFFICIENTAD_LR", label="학습률(lr)", type="number",
                scope="train", group="EfficientAD(학습)",
                default=float(runtime_settings.get("EFFICIENTAD_LR") or 1e-4),
                min=1e-6, max=1e-2, step=1e-5,
                description="Adam 학습률(후반 95% 지점에서 ×0.1).",
                effect="너무 크면 발산/불안정.",
            ),
            ModelParameter(
                id="EFFICIENTAD_QUANTILE_A", label="분위수 a", type="number",
                scope="train", group="EfficientAD(학습)",
                default=float(runtime_settings.get("EFFICIENTAD_QUANTILE_A") or 0.9),
                min=0.0, max=1.0, step=0.005,
                description="맵 정규화 하한 분위수(검증 정상셋). q_a→0으로 매핑.",
                effect="기본 0.9 권장(논문값).",
            ),
            ModelParameter(
                id="EFFICIENTAD_QUANTILE_B", label="분위수 b", type="number",
                scope="train", group="EfficientAD(학습)",
                default=float(runtime_settings.get("EFFICIENTAD_QUANTILE_B") or 0.995),
                min=0.0, max=1.0, step=0.001,
                description="맵 정규화 상한 분위수(검증 정상셋). q_b→0.1로 매핑.",
                effect="기본 0.995 권장(논문값).",
            ),
            ModelParameter(
                id="EFFICIENTAD_PADDING", label="conv padding", type="checkbox",
                scope="train", group="EfficientAD(학습)",
                default=str(runtime_settings.get("EFFICIENTAD_PADDING") or "") in ("1", "true", "True"),
                description="⚠ 구조값(학습·추론 동일해야). 기본값(off) 권장 — 바꾸면 정확도 저하/에러 위험.",
                effect="참조 구현 기본은 off(+pad_maps on).",
            ),
            ModelParameter(
                id="EFFICIENTAD_PAD_MAPS", label="pad_maps", type="checkbox",
                scope="train", group="EfficientAD(학습)",
                default=str(runtime_settings.get("EFFICIENTAD_PAD_MAPS") or "1") in ("1", "true", "True"),
                description="⚠ 구조값. 이상맵을 padding=on 케이스 크기에 맞춰 패딩. 기본값(on) 권장.",
                effect="참조 구현 기본은 on.",
            ),
            # ── 재로딩: 적용 시 모델 재적재(전역) ────────────────────────────
            ModelParameter(
                id="EFFICIENTAD_MODEL_PATH", label="모델 경로", type="text",
                scope="reload", group="EfficientAD(재로딩)",
                default=runtime_settings.get("EFFICIENTAD_MODEL_PATH") or "",
                description="학습 산출물(우리 단일 .pt) 경로. 품목별 학습 결과.",
                effect="다른 품목/버전 모델로 교체. 잘못된 경로면 검출이 mock으로 폴백.",
            ),
            ModelParameter(
                id="EFFICIENTAD_DEVICE", label="디바이스", type="select",
                scope="reload", group="EfficientAD(재로딩)",
                default=runtime_settings.get("EFFICIENTAD_DEVICE") or "",
                options=[{"label": "자동(기본)", "value": ""},
                         {"label": "cuda", "value": "cuda"},
                         {"label": "cpu", "value": "cpu"}],
                description="추론 디바이스(빈 값=자동: cuda 가능 시 cuda).",
                effect="cuda=빠름(VRAM 필요) / cpu=느리지만 GPU 불필요.",
            ),
        ]

    def detect(
        self, image: Image.Image, roi: Roi, params: dict | None = None
    ) -> DetectResponse:
        import torch

        rgb = image.convert("RGB")
        w, h = rgb.size

        path = runtime_settings.get("EFFICIENTAD_MODEL_PATH")
        device = _device()
        net, meta = _get_model(path, device)
        image_size = meta["image_size"]  # 구조값: 파일을 따른다(학습=추론 일치)

        x = _to_input_tensor(rgb, image_size, device)
        map_weight = pget(params, "map_weight", 0.5, float)
        with torch.no_grad():
            map_st, map_stae = net.get_maps(x, normalize=True)  # (1,1,Hs,Ws), 캘리브레이션·업샘플됨
            amap_t = map_weight * map_st + (1.0 - map_weight) * map_stae
        amap_small = amap_t[0, 0].detach().cpu().numpy().astype(float)

        # 원본 해상도로 업샘플(측정·히트맵·ROI 좌표계 일치)
        amap = np.asarray(
            Image.fromarray(amap_small.astype(np.float32)).resize((w, h), Image.BILINEAR),
            dtype=float,
        )

        disp = normalize_for_display(amap)
        env_thr = float(os.environ.get("EFFICIENTAD_THRESHOLD", "0.5"))
        thr = pget(params, "threshold", env_thr, float)
        anomaly_mask = disp >= thr

        # ROI = 측정·보고 범위: 전체 검출 결과를 ROI와 교집합
        roi_mask = _roi_mask(roi, w, h)
        report_mask = anomaly_mask & roi_mask

        min_comp = pget(params, "min_component_size", 4, int)
        defects, n_found, n_kept = measure_components(report_mask, disp, min_comp)

        diagnostics = DetectDiagnostics(
            mask_source="calibrated-threshold",
            threshold=thr,
            flagged_px=int(np.asarray(anomaly_mask).sum()),
            roi_px=int(np.asarray(roi_mask).sum()),
            report_px=int(np.asarray(report_mask).sum()),
            components_found=n_found,
            components_kept=n_kept,
            amap_max=round(float(amap.max()), 4),
            amap_mean=round(float(amap.mean()), 4),
            image_px=w * h,
        )

        arr = np.asarray(rgb).astype(float)
        data_url = encode_heatmap(arr, disp)
        return DetectResponse(
            heatmap_data_url=data_url,
            heatmap_width=w,
            heatmap_height=h,
            defects=defects,
            diagnostics=diagnostics,
        )
