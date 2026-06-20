"""EfficientAD 검출 모델 (Phase 3a).

anomalib의 EfficientAD를 추론 백엔드로 쓴다. **품목당 모델 1개(OCOM)** 라 품목별 정상 이미지로
미리 학습(enrollment)한 산출물을 불러와 추론한다. 학습은 `scripts/train_efficientad.py` 참고.

설계 원칙(기획서 §9):
- ROI는 검출 입력이 아니라 **측정·보고 범위**다. 전체(정렬) 이미지에 추론해 이상맵을 얻고,
  ROI 마스크와 교집합한 영역만 결함으로 측정한다.
- anomalib/torch/체크포인트가 없으면 `is_available()=False` → 오케스트레이터가 mock으로 폴백한다
  (SAM2와 동일한 graceful degradation). 따라서 dev(GPU 없음)에서도 import만으로 크래시하지 않는다.
- 결함 `type`은 placeholder("anomaly"). type 분류 모듈은 검출 안정화 이후 단계(기획서 §9.4).

환경변수:
- `EFFICIENTAD_MODEL_PATH` (필수): anomalib로 export/저장한 학습 산출물 경로(.pt/.ckpt 등).
- `EFFICIENTAD_DEVICE` (선택, 기본 "cuda" 사용 가능 시): 추론 디바이스.
- `EFFICIENTAD_THRESHOLD` (선택, 기본 0.5): 정규화 이상맵 임계값(0~1). 마스크 산출에 사용.
"""
from __future__ import annotations

import importlib.util
import logging
import os

import numpy as np
from PIL import Image

from app.schemas import Defect, DefectMeasurements, DetectResponse, Point, Roi
from app.services.detection.base import DetectionModel
from app.services.measurements import measure_mask
# ROI 마스크/히트맵 합성은 mock과 동일 유틸 재사용(중복 구현 방지)
from app.services.mock_detection import _jet, _roi_mask
from app.services.detection.heatmap import encode_heatmap

logger = logging.getLogger(__name__)

# (model_path, device) -> anomalib inferencer. 매 요청 재로딩 방지.
_INFERENCER_CACHE: dict[tuple[str, str], object] = {}


def efficientad_available() -> bool:
    """EfficientAD 추론 가능 여부(torch+anomalib import + 학습 산출물 존재)."""
    if importlib.util.find_spec("torch") is None:
        return False
    if importlib.util.find_spec("anomalib") is None:
        return False
    path = os.environ.get("EFFICIENTAD_MODEL_PATH")
    return bool(path and os.path.isfile(path))


def _device() -> str:
    dev = os.environ.get("EFFICIENTAD_DEVICE")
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
    from anomalib.deploy import TorchInferencer  # 지연 import (gated)

    inferencer = TorchInferencer(path=path, device=device)
    _INFERENCER_CACHE[key] = inferencer
    return inferencer


def _to_numpy(x) -> np.ndarray:
    """torch.Tensor/np.ndarray/list → np.ndarray(float)."""
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def _anomaly_map(predictions, w: int, h: int) -> np.ndarray:
    """anomalib 추론 결과에서 (H, W) 이상맵을 뽑아 원본 크기로 0~1 정규화."""
    amap = getattr(predictions, "anomaly_map", None)
    if amap is None:
        raise ValueError("anomalib 추론 결과에 anomaly_map이 없습니다.")
    arr = _to_numpy(amap)
    arr = np.squeeze(arr)  # (1,1,H,W) 등 → (H,W)
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[-2], arr.shape[-1])
    # 원본 해상도로 리사이즈(이상맵이 축소돼 있을 수 있음)
    if arr.shape != (h, w):
        arr = np.asarray(
            Image.fromarray(arr.astype(np.float32)).resize((w, h), Image.BILINEAR),
            dtype=float,
        )
    amin, amax = float(arr.min()), float(arr.max())
    if amax > amin:
        arr = (arr - amin) / (amax - amin)
    else:
        arr = np.zeros_like(arr)
    return arr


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

    def detect(self, image: Image.Image, roi: Roi) -> DetectResponse:
        rgb = image.convert("RGB")
        w, h = rgb.size

        path = os.environ["EFFICIENTAD_MODEL_PATH"]
        inferencer = _get_inferencer(path, _device())
        predictions = inferencer.predict(image=rgb)
        score = _anomaly_map(predictions, w, h)  # (H, W) 0~1, 전체 이미지

        thr = float(os.environ.get("EFFICIENTAD_THRESHOLD", "0.5"))
        anomaly_mask = score >= thr

        # ROI = 측정·보고 범위: 전체 검출 결과를 ROI와 교집합
        report_mask = anomaly_mask & _roi_mask(roi, w, h)

        defects = self._measure_components(report_mask, score)

        # 히트맵: 전체 이미지 이상맵(원본 흑백 위 jet 오버레이)
        arr = np.asarray(rgb).astype(float)
        data_url = encode_heatmap(arr, score)

        return DetectResponse(
            heatmap_data_url=data_url,
            heatmap_width=w,
            heatmap_height=h,
            defects=defects,
        )

    @staticmethod
    def _measure_components(report_mask: np.ndarray, score: np.ndarray) -> list[Defect]:
        """보고 마스크를 연결요소로 나눠 각 결함을 측정."""
        if not report_mask.any():
            return []
        labels, n = _connected_components(report_mask)
        defects: list[Defect] = []
        for lab in range(1, n + 1):
            comp = labels == lab
            if comp.sum() < 4:  # 노이즈 제거
                continue
            meas = measure_mask(comp)
            conf = float(round(score[comp].mean(), 3))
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
        return defects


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
