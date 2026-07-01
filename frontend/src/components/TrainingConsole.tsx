import { useEffect, useRef, useState } from "react";
import {
  applyTrainedModel,
  getTrainStatus,
  listDatasets,
  pauseTrain,
  resumeTrain,
  startTrain,
  stopTrain,
  type TrainMetric,
  type TrainStartParams,
  type TrainStatus,
} from "../lib/api";
import { useAppStore } from "../store/useAppStore";
import { SettingsFormSection } from "./ModelParametersPanel";

const BUSY = new Set(["preparing", "running", "paused", "calibrating", "saving"]);

const DEFAULTS: TrainStartParams = {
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

/** loss 추이 경량 SVG 라인차트(의존성 0). */
function LossChart({ metrics }: { metrics: TrainMetric[] }) {
  const W = 520;
  const H = 150;
  const pad = 6;
  if (metrics.length < 2) {
    return <div className="train-chart-empty">학습이 시작되면 loss 그래프가 표시됩니다.</div>;
  }
  const series: { key: keyof TrainMetric; color: string; label: string }[] = [
    { key: "loss", color: "#e2e8f0", label: "loss" },
    { key: "st", color: "#38bdf8", label: "st" },
    { key: "ae", color: "#f59e0b", label: "ae" },
    { key: "stae", color: "#34d399", label: "stae" },
  ];
  const vals = metrics.flatMap((m) => series.map((s) => m[s.key] as number));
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
            points={metrics.map((m, i) => `${x(i)},${y(m[s.key] as number)}`).join(" ")}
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
  const [form, setForm] = useState<TrainStartParams>(DEFAULTS);
  const [status, setStatus] = useState<TrainStatus | null>(null);
  const [msg, setMsg] = useState("");
  const timer = useRef<number | null>(null);

  // EfficientAD의 저장형 학습 파라미터(scope=train) — 파라미터 모달에서 이리로 이동.
  const availableDetectModels = useAppStore((s) => s.availableDetectModels);
  const trainParams =
    availableDetectModels.find((m) => m.id === "efficient_ad")?.parameters.filter((p) => p.scope === "train") ?? [];

  const set = <K extends keyof TrainStartParams>(k: K, v: TrainStartParams[K]) =>
    setForm((f) => ({ ...f, [k]: v }));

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

  const state = status?.state ?? "idle";
  const busy = BUSY.has(state);
  const available = status?.available ?? false;

  const onStart = async () => {
    setMsg("");
    if (!form.normal_dir || !form.out) {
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
      setMsg(`검출에 적용됨: ${r.applied}`);
    } catch (e) {
      setMsg((e as Error).message);
    }
  };

  const recent = (status?.metrics ?? []).slice(-8).reverse();

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal train-modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="학습 콘솔">
        <div className="modal-head">
          <span>EfficientAD 학습 콘솔</span>
          <button className="tool" onClick={onClose} aria-label="닫기" title="닫기">✕</button>
        </div>

        {!available && (
          <div className="train-warn">
            학습 불가: {status?.unavailable_reason ?? "torch 미설치"} — GPU PC(torch 설치)에서 사용하세요.
          </div>
        )}

        <div className="train-body">
          {/* 좌: 데이터·파라미터 */}
          <div className="train-form">
            <div className="train-section-title">데이터셋 (서버 경로)</div>
            <label>정상(학습) <input value={form.normal_dir} onChange={(e) => set("normal_dir", e.target.value)} /></label>
            <Preview label="학습" dir={form.normal_dir} />
            <label>정상(검증) <input value={form.val_normal_dir ?? ""} onChange={(e) => set("val_normal_dir", e.target.value)} /></label>
            <Preview label="검증" dir={form.val_normal_dir ?? ""} />
            <label>ImageNette <input value={form.imagenet_dir} onChange={(e) => set("imagenet_dir", e.target.value)} /></label>
            <label>teacher 폴더 <input value={form.teacher_dir ?? ""} onChange={(e) => set("teacher_dir", e.target.value)} /></label>
            <label>저장(.pt) <input value={form.out} onChange={(e) => set("out", e.target.value)} /></label>

            <div className="train-section-title">파라미터</div>
            <div className="train-grid">
              <label>model_size
                <select value={form.model_size} onChange={(e) => set("model_size", e.target.value as "small" | "medium")}>
                  <option value="small">small</option>
                  <option value="medium">medium</option>
                </select>
              </label>
              <label>image_size <input type="number" value={form.image_size} onChange={(e) => set("image_size", Number(e.target.value))} /></label>
              <label>iterations <input type="number" value={form.iterations} onChange={(e) => set("iterations", Number(e.target.value))} /></label>
              <label>lr <input type="number" step="0.00001" value={form.lr} onChange={(e) => set("lr", Number(e.target.value))} /></label>
              <label>quantile_a <input type="number" step="0.005" value={form.quantile_a} onChange={(e) => set("quantile_a", Number(e.target.value))} /></label>
              <label>quantile_b <input type="number" step="0.001" value={form.quantile_b} onChange={(e) => set("quantile_b", Number(e.target.value))} /></label>
              <label>device
                <select value={form.device ?? ""} onChange={(e) => set("device", e.target.value)}>
                  <option value="">자동</option>
                  <option value="cuda">cuda</option>
                  <option value="cpu">cpu</option>
                </select>
              </label>
              <label className="train-check"><input type="checkbox" checked={!!form.padding} onChange={(e) => set("padding", e.target.checked)} /> padding</label>
              <label className="train-check"><input type="checkbox" checked={!!form.pad_maps} onChange={(e) => set("pad_maps", e.target.checked)} /> pad_maps</label>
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
          </div>

          {/* 우: 컨트롤·모니터 */}
          <div className="train-monitor">
            <div className="train-controls">
              <button className="tool primary" disabled={busy || !available} onClick={onStart}>시작</button>
              <button className="tool" disabled={state !== "running"} onClick={ctrl(pauseTrain)}>일시정지</button>
              <button className="tool" disabled={state !== "paused"} onClick={ctrl(resumeTrain)}>재개</button>
              <button className="tool" disabled={!busy} onClick={ctrl(stopTrain)}>정지</button>
              <button className="tool" disabled={!status?.out_path || busy} onClick={onApply}>검출 적용</button>
            </div>

            <div className="train-status">
              <span className={`train-badge st-${state}`}>{state}</span>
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

            <LossChart metrics={status?.metrics ?? []} />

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
          </div>
        </div>

        {msg && <div className="train-msg">{msg}</div>}
      </div>
    </div>
  );
}
