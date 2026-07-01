import { useEffect, useRef, useState } from "react";
import {
  applyTrainedModel,
  getTrainStatus,
  listDatasets,
  pauseTrain,
  resumeTrain,
  startTrain,
  stopTrain,
  type TrainEngine,
  type TrainMetric,
  type TrainStartParams,
  type TrainStatus,
} from "../lib/api";
import { useAppStore } from "../store/useAppStore";
import { SettingsFormSection } from "./ModelParametersPanel";

const BUSY = new Set(["preparing", "running", "paused", "calibrating", "saving"]);

const ENGINE_LABEL: Record<TrainEngine, string> = {
  efficient_ad: "EfficientAD",
  sam2_refiner: "SAM2Refiner",
};

const EA_DEFAULTS: TrainStartParams = {
  engine: "efficient_ad",
  normal_dir: "datasets/item_test/train/good",
  val_normal_dir: "datasets/item_test/validation/good",
  out: "models/item_test.pt",
  imagenet_dir: "datasets/imagenette2/train",
  teacher_dir: "models/efficientad_pretrained_weights",
  model_size: "small",
  image_size: 256,
  iterations: 70000,
  lr: 1e-4,
  weight_decay: 1e-5,
  quantile_a: 0.9,
  quantile_b: 0.995,
  padding: false,
  pad_maps: true,
  device: "",
};

const SR_DEFAULTS: TrainStartParams = {
  engine: "sam2_refiner",
  image_dir: "datasets/HQSeg44K/images",
  mask_dir: "datasets/HQSeg44K/masks",
  out: "models/sam2refiner_pretrain.pt",
  modules: "MR",
  epochs: 20,
  sam2_lr: 1e-3,
  accum: 8,
  init_from: "",
  device: "",
  log_every: 50,
};

/** loss 추이 경량 SVG 라인차트(의존성 0). 엔진별로 표시 계열이 다르다. */
function LossChart({ metrics, engine }: { metrics: TrainMetric[]; engine: TrainEngine }) {
  const W = 520;
  const H = 150;
  const pad = 6;
  if (metrics.length < 2) {
    return <div className="train-chart-empty">학습이 시작되면 loss 그래프가 표시됩니다.</div>;
  }
  const series: { key: keyof TrainMetric; color: string; label: string }[] =
    engine === "sam2_refiner"
      ? [{ key: "loss", color: "#e2e8f0", label: "loss" }]
      : [
          { key: "loss", color: "#e2e8f0", label: "loss" },
          { key: "st", color: "#38bdf8", label: "st" },
          { key: "ae", color: "#f59e0b", label: "ae" },
          { key: "stae", color: "#34d399", label: "stae" },
        ];
  const vals = metrics.flatMap((m) =>
    series.map((s) => m[s.key] as number | undefined).filter((v): v is number => typeof v === "number"),
  );
  if (vals.length === 0) {
    return <div className="train-chart-empty">학습이 시작되면 loss 그래프가 표시됩니다.</div>;
  }
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo || 1;
  const x = (i: number) => pad + (i / (metrics.length - 1)) * (W - 2 * pad);
  const y = (v: number) => pad + (1 - (v - lo) / span) * (H - 2 * pad);
  return (
    <div>
      <svg className="train-chart" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none">
        {series.map((s) => (
          <polyline
            key={s.key}
            fill="none"
            stroke={s.color}
            strokeWidth={1.2}
            points={metrics
              .map((m, i) => (typeof m[s.key] === "number" ? `${x(i)},${y(m[s.key] as number)}` : ""))
              .filter(Boolean)
              .join(" ")}
          />
        ))}
      </svg>
      <div className="train-legend">
        {series.map((s) => (
          <span key={s.key} style={{ color: s.color }}>● {s.label}</span>
        ))}
        <span className="train-legend-range">
          y: {lo.toFixed(3)}–{hi.toFixed(3)}
        </span>
      </div>
    </div>
  );
}

function Preview({ label, dir }: { label: string; dir: string }) {
  const [info, setInfo] = useState<{ count: number; thumbs: string[]; exists: boolean } | null>(null);
  const [loading, setLoading] = useState(false);
  const check = async () => {
    setLoading(true);
    try {
      const r = await listDatasets(dir);
      setInfo({ count: r.image_count, thumbs: r.thumbnails, exists: r.exists });
    } catch {
      setInfo({ count: 0, thumbs: [], exists: false });
    } finally {
      setLoading(false);
    }
  };
  return (
    <div className="train-preview">
      <button className="tool" disabled={loading || !dir} onClick={check}>
        {label} 미리보기
      </button>
      {info && (
        <span className="train-preview-info">
          {info.exists ? `${info.count}장` : "경로 없음"}
          <span className="train-thumbs">
            {info.thumbs.map((t, i) => (
              <img key={i} src={t} alt="" />
            ))}
          </span>
        </span>
      )}
    </div>
  );
}

export default function TrainingConsole({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [eaForm, setEaForm] = useState<TrainStartParams>(EA_DEFAULTS);
  const [srForm, setSrForm] = useState<TrainStartParams>(SR_DEFAULTS);
  const [tab, setTab] = useState<TrainEngine>("efficient_ad");
  const [status, setStatus] = useState<TrainStatus | null>(null);
  const [msg, setMsg] = useState("");
  const timer = useRef<number | null>(null);

  // EfficientAD의 저장형 학습 파라미터(scope=train) — 파라미터 모달에서 이리로 이동.
  const availableDetectModels = useAppStore((s) => s.availableDetectModels);
  const trainParams =
    availableDetectModels.find((m) => m.id === "efficient_ad")?.parameters.filter((p) => p.scope === "train") ?? [];

  const state = status?.state ?? "idle";
  const busy = BUSY.has(state);
  const available = status?.available ?? false;
  // 학습 중이면 실제 진행 중인 엔진 탭을 고정해 보여준다(폼과 모니터 일치).
  const engine: TrainEngine = busy && status?.engine ? status.engine : tab;
  const form = engine === "sam2_refiner" ? srForm : eaForm;

  const setEa = <K extends keyof TrainStartParams>(k: K, v: TrainStartParams[K]) =>
    setEaForm((f) => ({ ...f, [k]: v }));
  const setSr = <K extends keyof TrainStartParams>(k: K, v: TrainStartParams[K]) =>
    setSrForm((f) => ({ ...f, [k]: v }));

  // 열려 있는 동안 상태 폴링(1.5s)
  useEffect(() => {
    if (!open) return;
    let active = true;
    const poll = async () => {
      try {
        const s = await getTrainStatus();
        if (active) setStatus(s);
      } catch {
        /* 무시 */
      }
    };
    void poll();
    timer.current = window.setInterval(poll, 1500);
    return () => {
      active = false;
      if (timer.current) window.clearInterval(timer.current);
    };
  }, [open]);

  if (!open) return null;

  const onStart = async () => {
    setMsg("");
    if (engine === "sam2_refiner") {
      if (!srForm.image_dir || !srForm.mask_dir || !srForm.out) {
        setMsg("image_dir · mask_dir · out 경로는 필수입니다.");
        return;
      }
    } else if (!eaForm.normal_dir || !eaForm.out) {
      setMsg("normal_dir 와 out 경로는 필수입니다.");
      return;
    }
    try {
      setStatus(await startTrain({ ...form, device: form.device || null }));
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const ctrl = (fn: () => Promise<TrainStatus>) => async () => {
    try {
      setStatus(await fn());
    } catch (e) {
      setMsg((e as Error).message);
    }
  };
  const onApply = async () => {
    try {
      const r = await applyTrainedModel();
      setMsg(`${r.engine === "sam2_refiner" ? "분할 정밀화" : "검출"}에 적용됨: ${r.applied}`);
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const recent = (status?.metrics ?? []).slice(-8).reverse();

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal train-modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="학습 콘솔">
        <div className="modal-head">
          <span>{ENGINE_LABEL[engine]} 학습 콘솔</span>
          <button className="tool" onClick={onClose} aria-label="닫기" title="닫기">✕</button>
        </div>

        {/* 엔진 탭 — 학습 중엔 진행 엔진으로 고정 */}
        <div className="param-tabs" role="tablist">
          {(Object.keys(ENGINE_LABEL) as TrainEngine[]).map((e) => (
            <button
              key={e}
              role="tab"
              aria-selected={engine === e}
              className={engine === e ? "param-tab active" : "param-tab"}
              disabled={busy && status?.engine !== e}
              onClick={() => setTab(e)}
              title={busy ? "학습 중에는 탭을 바꿀 수 없습니다." : ""}
            >
              {ENGINE_LABEL[e]}
            </button>
          ))}
        </div>

        {!available && (
          <div className="train-warn">
            학습 불가: {status?.unavailable_reason ?? "torch 미설치"} — GPU PC(torch 설치)에서 사용하세요.
          </div>
        )}

        <div className="train-body">
          {/* 좌: 데이터·파라미터 */}
          <div className="train-form">
            {engine === "sam2_refiner" ? (
              <>
                <div className="train-section-title">데이터셋 (서버 경로)</div>
                <label>이미지 <input value={srForm.image_dir ?? ""} onChange={(e) => setSr("image_dir", e.target.value)} /></label>
                <Preview label="이미지" dir={srForm.image_dir ?? ""} />
                <label>GT 마스크 <input value={srForm.mask_dir ?? ""} onChange={(e) => setSr("mask_dir", e.target.value)} /></label>
                <Preview label="마스크" dir={srForm.mask_dir ?? ""} />
                <label>이어서 학습(.pt, 선택) <input value={srForm.init_from ?? ""} placeholder="(사전학습 없이 처음부터)" onChange={(e) => setSr("init_from", e.target.value)} /></label>
                <label>저장(.pt) <input value={srForm.out} onChange={(e) => setSr("out", e.target.value)} /></label>

                <div className="train-section-title">파라미터</div>
                <div className="train-grid">
                  <label>modules <input value={srForm.modules ?? "MR"} onChange={(e) => setSr("modules", e.target.value)} /></label>
                  <label>epochs <input type="number" value={srForm.epochs} onChange={(e) => setSr("epochs", Number(e.target.value))} /></label>
                  <label>lr <input type="number" step="0.0001" value={srForm.sam2_lr} onChange={(e) => setSr("sam2_lr", Number(e.target.value))} /></label>
                  <label>accum(유효배치) <input type="number" value={srForm.accum} onChange={(e) => setSr("accum", Number(e.target.value))} /></label>
                  <label>log_every <input type="number" value={srForm.log_every} onChange={(e) => setSr("log_every", Number(e.target.value))} /></label>
                  <label>device
                    <select value={srForm.device ?? ""} onChange={(e) => setSr("device", e.target.value)}>
                      <option value="">자동</option>
                      <option value="cuda">cuda</option>
                      <option value="cpu">cpu</option>
                    </select>
                  </label>
                </div>
                <div className="train-note">
                  MR(정밀화) 모듈을 학습합니다. SAM2 백본은 동결되며, GT 마스크를 열화한 coarse 프롬프트로
                  "거친→정밀" 변환을 배웁니다(HQSeg-44K 사전학습 → 자체 품목 파인튜닝). 완료 후 <b>적용</b>하면
                  분할 정밀화 체크포인트로 등록됩니다.
                </div>
              </>
            ) : (
              <>
                <div className="train-section-title">데이터셋 (서버 경로)</div>
                <label>정상(학습) <input value={eaForm.normal_dir ?? ""} onChange={(e) => setEa("normal_dir", e.target.value)} /></label>
                <Preview label="학습" dir={eaForm.normal_dir ?? ""} />
                <label>정상(검증) <input value={eaForm.val_normal_dir ?? ""} onChange={(e) => setEa("val_normal_dir", e.target.value)} /></label>
                <Preview label="검증" dir={eaForm.val_normal_dir ?? ""} />
                <label>ImageNette <input value={eaForm.imagenet_dir ?? ""} onChange={(e) => setEa("imagenet_dir", e.target.value)} /></label>
                <label>teacher 폴더 <input value={eaForm.teacher_dir ?? ""} onChange={(e) => setEa("teacher_dir", e.target.value)} /></label>
                <label>저장(.pt) <input value={eaForm.out} onChange={(e) => setEa("out", e.target.value)} /></label>

                <div className="train-section-title">파라미터</div>
                <div className="train-grid">
                  <label>model_size
                    <select value={eaForm.model_size} onChange={(e) => setEa("model_size", e.target.value as "small" | "medium")}>
                      <option value="small">small</option>
                      <option value="medium">medium</option>
                    </select>
                  </label>
                  <label>image_size <input type="number" value={eaForm.image_size} onChange={(e) => setEa("image_size", Number(e.target.value))} /></label>
                  <label>iterations <input type="number" value={eaForm.iterations} onChange={(e) => setEa("iterations", Number(e.target.value))} /></label>
                  <label>lr <input type="number" step="0.00001" value={eaForm.lr} onChange={(e) => setEa("lr", Number(e.target.value))} /></label>
                  <label>quantile_a <input type="number" step="0.005" value={eaForm.quantile_a} onChange={(e) => setEa("quantile_a", Number(e.target.value))} /></label>
                  <label>quantile_b <input type="number" step="0.001" value={eaForm.quantile_b} onChange={(e) => setEa("quantile_b", Number(e.target.value))} /></label>
                  <label>device
                    <select value={eaForm.device ?? ""} onChange={(e) => setEa("device", e.target.value)}>
                      <option value="">자동</option>
                      <option value="cuda">cuda</option>
                      <option value="cpu">cpu</option>
                    </select>
                  </label>
                  <label className="train-check"><input type="checkbox" checked={!!eaForm.padding} onChange={(e) => setEa("padding", e.target.checked)} /> padding</label>
                  <label className="train-check"><input type="checkbox" checked={!!eaForm.pad_maps} onChange={(e) => setEa("pad_maps", e.target.checked)} /> pad_maps</label>
                </div>

                {/* 저장형 학습 파라미터(scope=train) — CLI 학습이 읽는 기본값. 위 폼은 이 콘솔의 1회 실행용. */}
                {trainParams.length > 0 && (
                  <SettingsFormSection
                    scope="train"
                    title="학습 파라미터(저장·CLI 기본값)"
                    applyLabel="저장(다음 학습)"
                    note="(전역 · 명령줄 학습이 읽음)"
                    params={trainParams}
                  />
                )}
              </>
            )}
          </div>

          {/* 우: 컨트롤·모니터 */}
          <div className="train-monitor">
            <div className="train-controls">
              <button className="tool primary" disabled={busy || !available} onClick={onStart}>시작</button>
              <button className="tool" disabled={state !== "running"} onClick={ctrl(pauseTrain)}>일시정지</button>
              <button className="tool" disabled={state !== "paused"} onClick={ctrl(resumeTrain)}>재개</button>
              <button className="tool" disabled={!busy} onClick={ctrl(stopTrain)}>정지</button>
              <button className="tool" disabled={!status?.out_path || busy} onClick={onApply}>적용</button>
            </div>

            <div className="train-status">
              <span className={`train-badge st-${state}`}>{state}</span>
              {status?.engine && <span>engine: {ENGINE_LABEL[status.engine]}</span>}
              {status?.phase && <span>phase: {status.phase}</span>}
              {status?.elapsed_sec != null && <span>{status.elapsed_sec}s</span>}
            </div>
            <div className="train-progress">
              <div className="train-bar" style={{ width: `${(status?.progress ?? 0) * 100}%` }} />
            </div>
            <div className="train-stepline">
              step {status?.step ?? 0} / {status?.total ?? 0}
              {status?.out_path && <span> · 산출물: {status.out_path}</span>}
            </div>
            {status?.error && <div className="train-warn">오류: {status.error}</div>}

            <LossChart metrics={status?.metrics ?? []} engine={status?.engine ?? engine} />

            {(status?.engine ?? engine) === "sam2_refiner" ? (
              <table className="train-table">
                <thead><tr><th>step</th><th>epoch</th><th>loss</th></tr></thead>
                <tbody>
                  {recent.map((m) => (
                    <tr key={m.step}>
                      <td>{m.step}</td><td>{m.epoch}</td><td>{m.loss}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <table className="train-table">
                <thead><tr><th>step</th><th>loss</th><th>st</th><th>ae</th><th>stae</th><th>lr</th></tr></thead>
                <tbody>
                  {recent.map((m) => (
                    <tr key={m.step}>
                      <td>{m.step}</td><td>{m.loss}</td><td>{m.st}</td><td>{m.ae}</td><td>{m.stae}</td><td>{m.lr}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        {msg && <div className="train-msg">{msg}</div>}
      </div>
    </div>
  );
}
