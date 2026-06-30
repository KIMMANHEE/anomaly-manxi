"""검출 엔진 공용 후처리 — 연결요소·표시 정규화·결함 측정.

EfficientAD/DLVP-CLIP가 공유한다(이전엔 `efficientad_model.py`에 있던 것을 모델 코어 교체와 무관하게
안정적으로 쓰도록 공용 모듈로 승격). numpy만 의존(torch 불필요).
"""
from __future__ import annotations

import numpy as np

from app.schemas import Defect, DefectMeasurements, Point
from app.services.measurements import measure_mask


def normalize_for_display(amap: np.ndarray) -> np.ndarray:
    """히트맵 표시용 0~1 min-max(마스킹엔 쓰지 않음)."""
    amin, amax = float(amap.min()), float(amap.max())
    if amax > amin:
        return (amap - amin) / (amax - amin)
    return np.zeros_like(amap)


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """연결요소 라벨링. cv2가 있으면 cv2, 없으면 scipy.ndimage 사용."""
    try:
        import cv2

        n, labels = cv2.connectedComponents(mask.astype(np.uint8))
        return labels, n - 1  # 0은 배경
    except Exception:  # noqa: BLE001
        from scipy import ndimage

        labels, n = ndimage.label(mask)
        return labels, int(n)


def measure_components(
    report_mask: np.ndarray, score: np.ndarray, min_component_size: int = 4
) -> tuple[list[Defect], int, int]:
    """보고 마스크를 연결요소로 나눠 각 결함을 측정.

    반환: (defects, 연결요소 총 개수, 최소 크기 통과 개수). 진단 노출용으로 카운트도 돌려준다.
    """
    if not report_mask.any():
        return [], 0, 0
    labels, n = connected_components(report_mask)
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
