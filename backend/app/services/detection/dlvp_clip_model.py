"""DLVP-CLIP 검출 (Phase 3c) — CLIP 기반 zero-shot(무학습) 이상탐지 베이스라인.

업로드 PDF("DLVP-CLIP 모델 구현 분석.pdf") 분석 결과 공식 코드/가중치가 공개되지 않아, OpenCLIP
사전학습 CLIP(ViT-L-14-336)으로 **실용 zero-shot 베이스라인**을 구현한다. 정상/이상 텍스트 프롬프트와의
유사도로 이상 점수를 만들고, 공개 API만 쓰는 **윈도우 스코어링**으로 coarse 이상맵을 생성한 뒤
(선택적으로 HFD 고주파로 에지 강조) ROI와 교집합해 결함을 측정한다. EfficientAD와 동일한 후처리
(ROI 교집합 → 연결요소 → measure_mask → heatmap → diagnostics)를 재사용한다.

특징(역할): 품목별 학습이 필요 없어 **미등록 신규 품목에 즉시 대응(콜드스타트 폴백)**. 단 국소 정밀도는
coarse(측정 수치 노이지). SLFS(어텐션 역추적)·MLoP(프롬프트 주입)·patch-token 정밀맵은 후속 증분.

선택(optional) 의존성: torch + open_clip(`open-clip-torch`) + (선택)PyWavelets(`pywt`, HFD용).
미설치 시 상위(run_detection)에서 mock 폴백. 첫 실행 시 CLIP 가중치를 자동 다운로드(네트워크 필요).

환경변수(재로딩): DLVP_CLIP_DEVICE("cuda"|"cpu"|자동), DLVP_CLIP_MODEL(아키텍처, 기본 ViT-L-14-336).
"""
from __future__ import annotations

import importlib.util
import logging

import numpy as np
from PIL import Image

from app.schemas import DetectDiagnostics, DetectResponse, ModelParameter, Roi
from app.services import runtime_settings
from app.services.detection.base import DetectionModel
from app.services.detection.efficientad_model import (
    EfficientAdDetection,
    _normalize_for_display,
)
from app.services.detection.heatmap import encode_heatmap
from app.services.mock_detection import _roi_mask
from app.services.model_params import pget

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "ViT-L-14-336"
_PRETRAINED = "openai"

# (model_name, pretrained, device) → (model, preprocess, tokenizer). 매 요청 재로딩 방지.
_MODEL_CACHE: dict[tuple[str, str, str], tuple] = {}


def dlvp_clip_unavailable_reason() -> str | None:
    """DLVP-CLIP가 미가용인 이유(가용하면 None). pywt는 선택(HFD)이라 게이트에 미포함."""
    if importlib.util.find_spec("torch") is None:
        return "torch 미설치"
    if importlib.util.find_spec("open_clip") is None:
        return "open_clip(open-clip-torch) 미설치"
    return None


def dlvp_clip_available() -> bool:
    return dlvp_clip_unavailable_reason() is None


def _device() -> str:
    dev = runtime_settings.get("DLVP_CLIP_DEVICE")
    if dev:
        return dev
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


def _get_model(device: str):
    """OpenCLIP 모델/전처리/토크나이저 로드(1회 캐시). 첫 호출 시 가중치 다운로드."""
    model_name = runtime_settings.get("DLVP_CLIP_MODEL") or _DEFAULT_MODEL
    key = (model_name, _PRETRAINED, device)
    cached = _MODEL_CACHE.get(key)
    if cached is None:
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=_PRETRAINED
        )
        tokenizer = open_clip.get_tokenizer(model_name)
        model = model.to(device).eval()
        cached = (model, preprocess, tokenizer)
        _MODEL_CACHE[key] = cached
    return cached


def _text_prototypes(model, tokenizer, object_name: str, device: str):
    """정상/이상 텍스트 프롬프트 임베딩(평균·정규화). 품목명은 UI에서 입력."""
    import torch

    normal = [
        f"a photo of a normal {object_name}",
        f"a flawless {object_name} without any defect",
        f"a clean {object_name} in perfect condition",
    ]
    anomaly = [
        f"a photo of a {object_name} with a defect",
        f"a damaged {object_name} with scratches, cracks, or stains",
        f"a {object_name} with a flaw",
    ]
    with torch.no_grad():
        n = model.encode_text(tokenizer(normal).to(device)).float()
        a = model.encode_text(tokenizer(anomaly).to(device)).float()
        n = torch.nn.functional.normalize(n, dim=-1).mean(0, keepdim=True)
        a = torch.nn.functional.normalize(a, dim=-1).mean(0, keepdim=True)
        n = torch.nn.functional.normalize(n, dim=-1)
        a = torch.nn.functional.normalize(a, dim=-1)
    return n, a  # (1, D) each


def _anomaly_prob(feats, n_proto, a_proto, tau: float = 0.07):
    """이미지/윈도우 임베딩 → 이상 확률(정상 vs 이상 softmax). feats:(B,D)."""
    import torch

    f = torch.nn.functional.normalize(feats.float(), dim=-1)
    cos_n = f @ n_proto.T  # (B,1)
    cos_a = f @ a_proto.T  # (B,1)
    logits = torch.cat([cos_n, cos_a], dim=-1) / max(tau, 1e-6)  # (B,2)
    prob = torch.softmax(logits, dim=-1)[:, 1]  # 이상 확률
    return prob  # (B,)


def _hfd_highfreq(gray: np.ndarray) -> np.ndarray | None:
    """2D DWT(db1) 고주파 크기 맵(0~1). pywt 없으면 None."""
    if importlib.util.find_spec("pywt") is None:
        return None
    try:
        import pywt

        _LL, (LH, HL, HH) = pywt.dwt2(gray.astype(np.float32), "db1")
        hi = np.abs(LH) + np.abs(HL) + np.abs(HH)
        hi = hi - hi.min()
        m = float(hi.max())
        return (hi / m) if m > 0 else np.zeros_like(hi)
    except Exception:  # noqa: BLE001
        return None


def _resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(arr.astype(np.float32)).resize((w, h), Image.BILINEAR),
        dtype=float,
    )


class DlvpClipDetection(DetectionModel):
    id = "dlvp_clip"
    label = "DLVP-CLIP"
    status = "implemented"
    features = (
        "CLIP 기반 zero-shot(무학습) 이상탐지. OpenCLIP(ViT-L-14-336)와 정상/이상 텍스트 프롬프트 "
        "유사도로 이상맵을 만든다(윈도우 스코어링 + 선택적 HFD 고주파). 품목별 학습 불필요."
    )
    use_cases = "미등록 신규 품목 즉시 대응(콜드스타트)·정상 학습 데이터가 거의 없을 때."
    expected_effects = (
        "무학습으로 즉시 동작. 국소 정밀도는 coarse(측정 수치 노이지)라 EfficientAD/Dinomaly2 대비 "
        "픽셀 정확도는 낮다. 첫 실행 시 CLIP 가중치 다운로드(네트워크 필요)."
    )
    requires = ("torch", "open_clip")

    def is_available(self) -> bool:
        return dlvp_clip_available()

    def unavailable_reason(self) -> str | None:
        return dlvp_clip_unavailable_reason()

    def parameters(self) -> list[ModelParameter]:
        return [
            ModelParameter(
                id="object_name", label="품목명(프롬프트)", type="text", group="DLVP-CLIP",
                default="object",
                description="텍스트 프롬프트에 들어갈 검사 대상 이름(예: metal sheet, capsule).",
                effect="대상에 맞게 적을수록 정상/이상 구분 정확도↑(zero-shot 핵심).",
            ),
            ModelParameter(
                id="threshold", label="이상맵 임계", group="DLVP-CLIP",
                default=0.5, min=0.0, max=1.0, step=0.01,
                description="이상 확률(0~1) 임계. 이보다 높은 영역을 결함 후보로.",
                effect="↑ 확실한 결함만(놓침↑) / ↓ 더 민감(오탐↑).",
            ),
            ModelParameter(
                id="min_component_size", label="최소 결함 크기", group="DLVP-CLIP",
                unit="px", default=4, min=0, max=500, step=1,
                description="이보다 작은 연결요소는 잡음으로 버린다.",
                effect="↑ 작은 점결함 무시(잡음↓) / ↓ 미세 결함도 보고.",
            ),
            ModelParameter(
                id="window_grid", label="윈도우 격자 수", group="DLVP-CLIP",
                default=8, min=2, max=24, step=1,
                description="이상맵 해상도(격자 N×N). 각 칸을 CLIP으로 점수화.",
                effect="↑ 더 정밀한 국소화(느림) / ↓ 거칠지만 빠름.",
            ),
            ModelParameter(
                id="max_side", label="최대 변 길이", group="DLVP-CLIP", unit="px",
                default=1024, min=256, max=2048, step=128,
                description="추론 전 긴 변 다운스케일(속도/메모리).",
                effect="↑ 느리지만 더 세밀 / ↓ 빠름.",
            ),
            ModelParameter(
                id="use_hfd", label="HFD 고주파 강조", type="checkbox", group="DLVP-CLIP",
                default=True,
                description="웨이블릿(db1) 고주파로 에지/텍스처 결함을 강조(pywt 필요).",
                effect="켜면 미세 크랙/텍스처 민감도↑(pywt 없으면 무시).",
            ),
            ModelParameter(
                id="DLVP_CLIP_DEVICE", label="디바이스", type="select",
                scope="reload", group="DLVP-CLIP(재로딩)",
                default=runtime_settings.get("DLVP_CLIP_DEVICE") or "",
                options=[
                    {"label": "자동(기본)", "value": ""},
                    {"label": "cuda", "value": "cuda"},
                    {"label": "cpu", "value": "cpu"},
                ],
                description="추론 디바이스(빈 값=자동).",
                effect="cuda=빠름(VRAM 필요) / cpu=느림.",
            ),
            ModelParameter(
                id="DLVP_CLIP_MODEL", label="CLIP 아키텍처", type="text",
                scope="reload", group="DLVP-CLIP(재로딩)",
                default=runtime_settings.get("DLVP_CLIP_MODEL") or _DEFAULT_MODEL,
                description="OpenCLIP 모델명(기본 ViT-L-14-336, openai 가중치).",
                effect="작은 모델(ViT-B-32)=빠름·정확도↓ / 큰 모델=정확도↑·느림.",
            ),
        ]

    def detect(
        self, image: Image.Image, roi: Roi, params: dict | None = None
    ) -> DetectResponse:
        import torch

        rgb = image.convert("RGB")
        w, h = rgb.size
        device = _device()
        model, preprocess, tokenizer = _get_model(device)

        object_name = pget(params, "object_name", "object", str) or "object"
        threshold = pget(params, "threshold", 0.5, float)
        grid = max(2, pget(params, "window_grid", 8, int))
        max_side = pget(params, "max_side", 1024, int)
        use_hfd = bool(pget(params, "use_hfd", True, bool))
        min_comp = pget(params, "min_component_size", 4, int)

        # 다운스케일(추론 좌표계). 격자 윈도우는 이 위에서 자른다.
        scale = 1.0
        if max_side > 0 and max(w, h) > max_side:
            scale = max_side / max(w, h)
        dw, dh = max(grid, round(w * scale)), max(grid, round(h * scale))
        small = rgb.resize((dw, dh), Image.BILINEAR)

        n_proto, a_proto = _text_prototypes(model, tokenizer, object_name, device)

        # 격자 윈도우 crop → 한 배치로 인코딩 → 윈도우별 이상 확률 → (grid,grid) 맵
        cell_w, cell_h = dw / grid, dh / grid
        crops = []
        for gy in range(grid):
            for gx in range(grid):
                box = (
                    int(gx * cell_w), int(gy * cell_h),
                    int((gx + 1) * cell_w), int((gy + 1) * cell_h),
                )
                crops.append(preprocess(small.crop(box)))
        batch = torch.stack(crops).to(device)

        probs: list[float] = []
        with torch.no_grad():
            for i in range(0, batch.shape[0], 32):  # 청크로 OOM 방지
                feats = model.encode_image(batch[i : i + 32])
                probs.extend(_anomaly_prob(feats, n_proto, a_proto).cpu().tolist())
        grid_map = np.asarray(probs, dtype=float).reshape(grid, grid)

        # 원본 해상도로 업샘플
        amap = _resize(grid_map, w, h)

        # (선택) HFD 고주파 강조
        if use_hfd:
            gray = np.asarray(small.convert("L"), dtype=float)
            hi = _hfd_highfreq(gray)
            if hi is not None:
                amap = amap * (0.5 + 0.5 * _resize(hi, w, h))

        # ROI = 측정·보고 범위
        roi_mask = _roi_mask(roi, w, h)
        report_mask = (amap >= threshold) & roi_mask

        disp = _normalize_for_display(amap)
        defects, n_found, n_kept = EfficientAdDetection._measure_components(
            report_mask, disp, min_comp
        )

        diagnostics = DetectDiagnostics(
            mask_source="clip-zeroshot",
            threshold=threshold,
            flagged_px=int((amap >= threshold).sum()),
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
