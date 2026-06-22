"""EfficientAD 검출 모델 (Phase 3a) — anomalib v2.x · Torch 백엔드.

anomalib의 EfficientAD를 추론 백엔드로 쓴다. **품목당 모델 1개(OCOM)** 라 품목별 정상 이미지로
미리 학습(enrollment)한 산출물을 불러와 추론한다. 학습은 `scripts/train_efficientad.py` 참고.

설계 원칙(기획서 §9.6):
- ROI는 검출 입력이 아니라 **측정·보고 범위**다. 전체(정렬) 이미지에 추론해 이상맵을 얻고,
  ROI 마스크와 교집합한 영역만 결함으로 측정한다.
- 마스크는 **모델이 캘리브레이션한 `pred_mask`를 우선** 사용한다(검증 정상셋의 분위수 정규화로
  local/global 맵을 보정한 결과). `pred_mask`가 없을 때만 `EFFICIENTAD_THRESHOLD`로 anomaly_map을
  임계하는 폴백을 쓴다. anomaly_map은 이미 분위수 정규화돼 있어 **임의 재정규화는 표시(히트맵)용으로만** 한다.
- anomalib/torch/산출물이 없으면 `is_available()=False` → 오케스트레이터가 mock으로 폴백한다
  (SAM2와 동일한 graceful degradation). dev(GPU 없음)에서 import만으로 크래시하지 않는다(지연 import).
- 결함 `type`은 placeholder("anomaly"). type 분류 모듈은 추후 단계(기획서 §9.4).

환경변수:
- `EFFICIENTAD_MODEL_PATH` (필수): anomalib로 export한 torch 산출물 경로(model.pt).
- `EFFICIENTAD_DEVICE` (선택): 추론 디바이스(기본: cuda 가능 시 cuda).
- `EFFICIENTAD_THRESHOLD` (선택, 기본 0.5): **pred_mask가 없을 때만** 쓰는 폴백 임계(표시 정규화 0~1 기준).
"""
from __future__ import annotations

import importlib.util
import logging
import os

import numpy as np
from PIL import Image

from app.schemas import (
    Defect,
    DefectMeasurements,
    DetectDiagnostics,
    DetectResponse,
    ModelParameter,
    Point,
    Roi,
)
from app.services.detection.base import DetectionModel
from app.services.detection.heatmap import encode_heatmap
from app.services.measurements import measure_mask
from app.services.model_params import pget
from app.services import runtime_settings
# ROI 마스크는 mock과 동일 유틸 재사용(중복 구현 방지)
from app.services.mock_detection import _roi_mask

logger = logging.getLogger(__name__)

# (model_path, device) -> anomalib inferencer. 매 요청 재로딩 방지.
_INFERENCER_CACHE: dict[tuple[str, str], object] = {}


def efficientad_unavailable_reason() -> str | None:
    """EfficientAD가 미가용인 이유(가용하면 None). UI/런처에서 원인 표면화에 사용."""
    if importlib.util.find_spec("torch") is None:
        return "torch 미설치"
    if importlib.util.find_spec("anomalib") is None:
        return "anomalib 미설치"
    path = runtime_settings.get("EFFICIENTAD_MODEL_PATH")
    if not path:
        return "EFFICIENTAD_MODEL_PATH 미설정"
    if not os.path.isfile(path):
        return f"체크포인트 파일 없음: {path}"
    return None


def efficientad_available() -> bool:
    """EfficientAD 추론 가능 여부(torch+anomalib import + 학습 산출물 존재)."""
    return efficientad_unavailable_reason() is None


def _device() -> str:
    dev = runtime_settings.get("EFFICIENTAD_DEVICE")
    if dev:
        return dev
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _get_inferencer(path: str, device: str):
    key = (path, device)
    cached = _INFERENCER_CACHE.get(key)
    if cached is not None:
        return cached
    # torch>=2.6은 torch.load 기본이 weights_only=True라, anomalib가 torch 산출물(pickle)을
    # 로드할 때 TRUST_REMOTE_CODE=1을 요구한다. EFFICIENTAD_MODEL_PATH는 운영자가 직접
    # 학습·지정한 신뢰 모델이므로 기본 허용한다(원치 않으면 환경변수로 미리 0 설정 가능).
    os.environ.setdefault("TRUST_REMOTE_CODE", "1")
    from anomalib.deploy import TorchInferencer  # 지연 import (gated)

    # anomalib 버전에 따라 인자명이 다를 수 있어 방어적으로 시도한다.
    try:
        inferencer = TorchInferencer(path=path, device=device)
    except TypeError:
        inferencer = TorchInferencer(path=path)  # device 인자 미지원 버전
    _INFERENCER_CACHE[key] = inferencer
    return inferencer


def _predict(inferencer, rgb: Image.Image):
    """버전별 predict 시그니처 차이를 흡수. 배치 반환이면 첫 항목을 꺼낸다.

    anomalib v2.x의 TorchInferencer.predict는 PIL보다 ndarray가 안전하므로 ndarray를 우선
    시도하고, 시그니처가 다르면 키워드/위치/PIL 순으로 폴백한다(TypeError만 흡수).
    """
    arr = np.asarray(rgb)  # (H, W, 3) uint8
    last_exc: Exception | None = None
    for call in (
        lambda: inferencer.predict(image=arr),
        lambda: inferencer.predict(arr),
        lambda: inferencer.predict(image=rgb),
        lambda: inferencer.predict(rgb),
    ):
        try:
            out = call()
            break
        except TypeError as exc:
            last_exc = exc
            continue
    else:
        raise last_exc if last_exc else RuntimeError("predict 호출 실패")
    # ImageBatch 등 배치형이면 단일 항목 추출
    if getattr(out, "anomaly_map", None) is None and getattr(out, "pred_mask", None) is None:
        try:
            out = out[0]
        except Exception:
            pass
    return out


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _as_hw(arr: np.ndarray, w: int, h: int, *, nearest: bool) -> np.ndarray:
    """(…,H,W) → (h,w)로 정리/리사이즈. nearest=마스크용, bilinear=점수용."""
    arr = np.squeeze(arr)
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[-2], arr.shape[-1])
    if arr.shape != (h, w):
        resample = Image.NEAREST if nearest else Image.BILINEAR
        arr = np.asarray(
            Image.fromarray(arr.astype(np.float32)).resize((w, h), resample),
            dtype=float,
        )
    return arr.astype(float)


def _extract_anomaly_map(predictions, w: int, h: int) -> np.ndarray | None:
    amap = getattr(predictions, "anomaly_map", None)
    if amap is None:
        return None
    return _as_hw(_to_numpy(amap), w, h, nearest=False)


def _extract_pred_mask(predictions, w: int, h: int) -> np.ndarray | None:
    """모델 캘리브레이션 마스크(있으면). 버전별 pred_mask/pred_masks 흡수."""
    pm = getattr(predictions, "pred_mask", None)
    if pm is None:
        pm = getattr(predictions, "pred_masks", None)
    if pm is None:
        return None
    arr = _as_hw(_to_numpy(pm), w, h, nearest=True)
    return arr > 0.5


def _normalize_for_display(amap: np.ndarray) -> np.ndarray:
    """히트맵 표시용 0~1 min-max(마스킹엔 쓰지 않음)."""
    amin, amax = float(amap.min()), float(amap.max())
    if amax > amin:
        return (amap - amin) / (amax - amin)
    return np.zeros_like(amap)


class EfficientAdDetection(DetectionModel):
    id = "efficient_ad"
    label = "EfficientAD"
    status = "implemented"
    features = (
        "student-teacher + autoencoder 경량 CNN(anomalib). 품목당 모델 1개(OCOM)로 "
        "정상 학습 후 ms급 추론·픽셀 단위 이상맵."
    )
    use_cases = "품목별 정상 이미지를 확보해 빠르고 정밀한 결함 검출이 필요할 때."
    expected_effects = (
        "압도적 추론 속도와 정밀 마스크. 품목별 정상 학습 필요(미설치/미학습 시 mock 폴백)."
    )
    requires = ("torch", "anomalib")

    def is_available(self) -> bool:
        return efficientad_available()

    def unavailable_reason(self) -> str | None:
        return efficientad_unavailable_reason()

    def parameters(self) -> list[ModelParameter]:
        return [
            ModelParameter(
                id="threshold", label="이상맵 임계", group="EfficientAD",
                default=0.5, min=0.0, max=1.0, step=0.01,
                description="pred_mask가 없을 때만 쓰는 폴백 임계(정규화 이상맵 0~1).",
                effect="↑ 확실한 결함만 검출(놓침↑) / ↓ 더 민감(오탐↑).",
            ),
            ModelParameter(
                id="min_component_size", label="최소 결함 크기", group="EfficientAD",
                unit="px", default=4, min=0, max=500, step=1,
                description="이보다 작은 연결요소(픽셀 수)는 잡음으로 버린다.",
                effect="↑ 작은 점결함 무시(잡음↓) / ↓ 미세 결함도 보고.",
            ),
            ModelParameter(
                id="EFFICIENTAD_MODEL_PATH", label="모델 경로", type="text",
                scope="reload", group="EfficientAD(재로딩)",
                default=runtime_settings.get("EFFICIENTAD_MODEL_PATH") or "",
                description="anomalib로 export한 torch 산출물(model.pt) 경로. 품목별 학습 결과.",
                effect="다른 품목/버전 모델로 교체. 잘못된 경로면 검출이 mock으로 폴백.",
            ),
            ModelParameter(
                id="EFFICIENTAD_DEVICE", label="디바이스", type="select",
                scope="reload", group="EfficientAD(재로딩)",
                default=runtime_settings.get("EFFICIENTAD_DEVICE") or "",
                options=[
                    {"label": "자동(기본)", "value": ""},
                    {"label": "cuda", "value": "cuda"},
                    {"label": "cpu", "value": "cpu"},
                ],
                description="추론 디바이스(빈 값=자동: cuda 가능 시 cuda).",
                effect="cuda=빠름(VRAM 필요) / cpu=느리지만 GPU 불필요.",
            ),
        ]

    def detect(
        self, image: Image.Image, roi: Roi, params: dict | None = None
    ) -> DetectResponse:
        rgb = image.convert("RGB")
        w, h = rgb.size

        path = runtime_settings.get("EFFICIENTAD_MODEL_PATH")
        inferencer = _get_inferencer(path, _device())
        predictions = _predict(inferencer, rgb)

        amap = _extract_anomaly_map(predictions, w, h)
        pmask = _extract_pred_mask(predictions, w, h)

        # 마스크: 캘리브레이션 pred_mask 우선, 없으면 anomaly_map 임계 폴백
        mask_source = "pred_mask"
        thr: float | None = None
        if pmask is not None:
            anomaly_mask = pmask
        elif amap is not None:
            disp = _normalize_for_display(amap)
            env_thr = float(os.environ.get("EFFICIENTAD_THRESHOLD", "0.5"))
            thr = pget(params, "threshold", env_thr, float)  # 라이브 오버라이드
            anomaly_mask = disp >= thr
            mask_source = "threshold"
            logger.warning(
                "EfficientAD pred_mask 없음 → anomaly_map min-max 임계(%.2f)로 폴백", thr
            )
        else:
            raise ValueError("anomalib 추론 결과에 anomaly_map/pred_mask가 모두 없습니다.")

        # ROI = 측정·보고 범위: 전체 검출 결과를 ROI와 교집합
        roi_mask = _roi_mask(roi, w, h)
        report_mask = anomaly_mask & roi_mask

        # 표시·신뢰도용 점수맵(0~1). anomaly_map 있으면 그걸, 없으면 마스크 자체.
        disp = _normalize_for_display(amap) if amap is not None else anomaly_mask.astype(float)

        min_comp = pget(params, "min_component_size", 4, int)
        defects, n_found, n_kept = self._measure_components(report_mask, disp, min_comp)

        # 진단: "빨간데 0건"이 어느 단계에서 갈렸는지(모델 판정/ROI/최소크기) 수치로 표면화
        diagnostics = DetectDiagnostics(
            mask_source=mask_source,
            threshold=thr,
            flagged_px=int(np.asarray(anomaly_mask).sum()),
            roi_px=int(np.asarray(roi_mask).sum()),
            report_px=int(np.asarray(report_mask).sum()),
            components_found=n_found,
            components_kept=n_kept,
            amap_max=round(float(amap.max()), 4) if amap is not None else None,
            amap_mean=round(float(amap.mean()), 4) if amap is not None else None,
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

    @staticmethod
    def _measure_components(
        report_mask: np.ndarray, score: np.ndarray, min_component_size: int = 4
    ) -> tuple[list[Defect], int, int]:
        """보고 마스크를 연결요소로 나눠 각 결함을 측정.

        반환: (defects, 연결요소 총 개수, 최소 크기 통과 개수). 진단 노출용으로 카운트도 돌려준다.
        """
        if not report_mask.any():
            return [], 0, 0
        labels, n = _connected_components(report_mask)
        defects: list[Defect] = []
        for lab in range(1, n + 1):
            comp = labels == lab
            if comp.sum() < max(1, min_component_size):  # 노이즈 제거
                continue
            meas = measure_mask(comp)
            conf = float(round(float(score[comp].mean()), 3))
            defects.append(
                Defect(
                    id=len(defects) + 1,
                    type="anomaly",  # type 분류는 추후 단계(기획서 §9.4)
                    confidence=conf,
                    measurements=DefectMeasurements(
                        width=meas["width"],
                        height=meas["height"],
                        length=meas["length"],
                        area=meas["area"],
                        diameter=meas["diameter"],
                        perimeter=meas["perimeter"],
                        pixel_positions=[Point(**p) for p in meas["pixel_positions"]],
                    ),
                )
            )
        return defects, int(n), len(defects)


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """연결요소 라벨링. cv2가 있으면 cv2, 없으면 scipy.ndimage 사용."""
    try:
        import cv2

        n, labels = cv2.connectedComponents(mask.astype(np.uint8))
        return labels, n - 1  # 0은 배경
    except Exception:
        from scipy import ndimage

        labels, n = ndimage.label(mask)
        return labels, int(n)
