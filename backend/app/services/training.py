"""학습 잡 매니저 — UI(학습 콘솔)에서 학습 엔진을 운용한다.

두 엔진을 지원한다:
- **efficient_ad**: 이상탐지 enrollment(teacher stats → student/AE → calibration).
- **sam2_refiner**: 분할 정밀화(HQSeg-44K 등 이미지/GT마스크 쌍으로 MR 모듈) 학습.

장시간 학습을 **백그라운드 스레드**로 돌리고, 상태/진행/지표를 보관하며 일시정지·재개·정지를
협조적 플래그(`threading.Event`)로 제어한다. 단일 GPU = **동시 1잡**(락). torch는 스레드 안에서만
import해 dev(미설치) 환경에서도 이 모듈 import·상태 조회가 안전하다.

상태 흐름: idle → preparing → running(학습) ↔ paused → (calibrating) → saving → done
            (정지 시 stopped, 예외 시 error)
"""
from __future__ import annotations

import importlib.util
import logging
import threading
import time

logger = logging.getLogger(__name__)

# 지표 그래프용 샘플 점 목표 수(전 구간 균등 다운샘플)
_TARGET_POINTS = 1500

_PHASE_TO_STATE = {
    "teacher_stats": "preparing",
    "preparing": "preparing",
    "training": "running",
    "calibration": "calibrating",
    "saving": "saving",
}
_BUSY_STATES = {"preparing", "running", "paused", "calibrating", "saving"}

# SAM2Refiner 전용 필드(EfficientAD 학습 함수엔 없음) — efficient_ad 실행 시 걸러낸다.
_SAM2_ONLY_KEYS = frozenset(
    {"image_dir", "mask_dir", "modules", "epochs", "sam2_lr", "accum", "init_from", "max_pairs", "log_every"}
)


def training_unavailable_reason() -> str | None:
    """학습 가능 여부(가용하면 None). 추론과 달리 torch만 있으면 시작 가능(데이터·teacher는 시작 시 검증)."""
    if importlib.util.find_spec("torch") is None:
        return "torch 미설치"
    return None


class TrainingManager:
    """단일 학습 잡 매니저(싱글톤)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._pause = threading.Event()
        self._stop = threading.Event()
        self._reset()

    def _reset(self) -> None:
        self.state = "idle"
        self.engine = "efficient_ad"
        self.phase = ""
        self.step = 0
        self.total = 0
        self.metrics: list[dict] = []
        self._stride = 1
        self.out_path: str | None = None
        self.error: str | None = None
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.params_summary: dict = {}
        self._pause.clear()
        self._stop.clear()

    # ---- 제어 ----------------------------------------------------------------
    def start(self, params: dict) -> None:
        """학습 시작. 이미 진행 중이거나 torch 미설치면 RuntimeError."""
        with self._lock:
            if self.state in _BUSY_STATES:
                raise RuntimeError("이미 학습이 진행 중입니다. 정지 후 다시 시작하세요.")
            reason = training_unavailable_reason()
            if reason:
                raise RuntimeError(reason)
            self._reset()
            self.engine = str(params.get("engine") or "efficient_ad")
            if self.engine == "sam2_refiner":
                if not params.get("image_dir") or not params.get("mask_dir"):
                    raise RuntimeError("image_dir / mask_dir 경로는 필수입니다.")
                # total(=epochs×쌍 수)은 쌍을 센 뒤 on_total로 확정한다.
                self.total = 0
                self.params_summary = {
                    "engine": self.engine,
                    **{k: params.get(k) for k in ("image_dir", "mask_dir", "out",
                                                  "modules", "epochs", "sam2_lr", "init_from")},
                }
            else:
                if not params.get("normal_dir"):
                    raise RuntimeError("normal_dir 경로는 필수입니다.")
                self.total = int(params.get("iterations", 0))
                self._stride = max(1, self.total // _TARGET_POINTS)
                self.params_summary = {
                    "engine": self.engine,
                    **{k: params.get(k)
                       for k in ("normal_dir", "val_normal_dir", "out", "model_size",
                                 "image_size", "iterations", "lr")},
                }
            self.state = "preparing"
            self.started_at = time.time()
            self._thread = threading.Thread(target=self._run, args=(params,), daemon=True)
            self._thread.start()

    def pause(self) -> None:
        if self.state == "running":
            self._pause.set()
            self.state = "paused"

    def resume(self) -> None:
        self._pause.clear()
        if self.state == "paused":
            self.state = "running"

    def stop(self) -> None:
        """정지 요청. 학습 루프가 빠져나와 현재까지로 캘리브레이션·저장 후 stopped."""
        self._stop.set()
        self._pause.clear()  # 일시정지 중이어도 stop을 보게 깨운다

    # ---- 잡 본체(스레드) -----------------------------------------------------
    def _run(self, params: dict) -> None:
        try:
            if self.engine == "sam2_refiner":
                out = self._run_sam2refiner(params)
            else:
                out = self._run_efficientad(params)
            self.out_path = out
            self.state = "stopped" if self._stop.is_set() else "done"
        except Exception as exc:  # noqa: BLE001 - 사용자에게 사유 표면화
            logger.exception("학습 실패")
            self.error = str(exc)
            self.state = "error"
        finally:
            self.finished_at = time.time()

    def _run_efficientad(self, params: dict) -> str:
        from app.services.detection.efficientad.train import train_efficientad

        # 엔진 선택/타 엔진 필드는 train_efficientad 시그니처에 없으므로 걸러낸다.
        ea = {k: v for k, v in params.items() if k not in _SAM2_ONLY_KEYS and k != "engine"}
        return train_efficientad(
            **ea,
            on_step=self._on_step,
            on_phase=self._on_phase,
            should_pause=self._pause.is_set,
            should_stop=self._stop.is_set,
        )

    def _run_sam2refiner(self, params: dict) -> str:
        from app.services.segmentation.sam2refiner_net.train import train_sam2refiner

        mods = params.get("modules") or "MR"
        active = [m.strip() for m in mods.split(",") if m.strip()] if isinstance(mods, str) else list(mods)
        return train_sam2refiner(
            image_dir=params["image_dir"],
            mask_dir=params["mask_dir"],
            out=params["out"],
            active_modules=active,
            epochs=int(params.get("epochs", 20)),
            lr=float(params.get("sam2_lr", 1e-3)),
            accum=int(params.get("accum", 8)),
            device=params.get("device") or None,
            init_from=params.get("init_from") or None,
            max_pairs=params.get("max_pairs") or None,
            log_every=int(params.get("log_every", 50)),
            on_step=self._on_step_sam,
            on_phase=self._on_phase,
            on_total=self._on_total,
            should_pause=self._pause.is_set,
            should_stop=self._stop.is_set,
        )

    def _on_phase(self, name: str) -> None:
        self.phase = name
        if name in _PHASE_TO_STATE and self.state != "paused":
            self.state = _PHASE_TO_STATE[name]

    def _on_total(self, total: int) -> None:
        """총 스텝 수를 뒤늦게 확정(SAM2Refiner: epochs×쌍 수를 쌍 집계 후 통보)."""
        self.total = int(total)
        self._stride = max(1, self.total // _TARGET_POINTS)

    def _on_step(self, step: int, losses: dict, lr: float) -> None:
        self.step = step
        if step % self._stride == 0 or step == self.total - 1:
            self.metrics.append({"step": step, "lr": round(lr, 8), **{k: round(v, 5) for k, v in losses.items()}})

    def _on_step_sam(self, step: int, loss: float, epoch: int) -> None:
        """SAM2Refiner 스텝 콜백. EfficientAD와 지표 형태가 다르다({step, loss, epoch})."""
        self.step = step
        if step % self._stride == 0:
            self.metrics.append({"step": step, "epoch": epoch, "loss": round(float(loss), 5)})

    # ---- 조회 ----------------------------------------------------------------
    def status(self) -> dict:
        reason = training_unavailable_reason()
        elapsed = None
        if self.started_at:
            end = self.finished_at or time.time()
            elapsed = round(end - self.started_at, 1)
        return {
            "state": self.state,
            "engine": self.engine,
            "phase": self.phase,
            "step": self.step,
            "total": self.total,
            "progress": round(self.step / self.total, 4) if self.total else 0.0,
            "metrics": self.metrics,
            "out_path": self.out_path,
            "error": self.error,
            "elapsed_sec": elapsed,
            "params": self.params_summary,
            "available": reason is None,
            "unavailable_reason": reason,
        }


# 싱글톤
manager = TrainingManager()
