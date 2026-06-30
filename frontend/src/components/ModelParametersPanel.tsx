import { useEffect, useState } from "react";
import { getSettings, postSettings } from "../lib/api";
import { useAppStore } from "../store/useAppStore";
import type { ModelParameter } from "../types";

/** 한 파라미터의 현재 값(오버라이드 → 없으면 기본값). */
function currentValue(
  values: Record<string, unknown>,
  p: ModelParameter,
): number | string | boolean {
  const v = values[p.id];
  if (v !== undefined && v !== null) return v as number | string | boolean;
  return (p.default ?? "") as number | string | boolean;
}

function ParamControl({
  p,
  value,
  disabled,
  onChange,
}: {
  p: ModelParameter;
  value: number | string | boolean;
  disabled: boolean;
  onChange: (v: unknown) => void;
}) {
  if (p.type === "checkbox") {
    return (
      <input
        type="checkbox"
        checked={Boolean(value)}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
    );
  }
  if (p.type === "select") {
    return (
      <select
        className="model-select"
        value={String(value)}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      >
        {p.options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
    );
  }
  if (p.type === "text") {
    return (
      <input
        type="text"
        className="param-text"
        value={String(value)}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      />
    );
  }
  // number: 슬라이더 + 숫자 입력
  return (
    <span className="param-number">
      {p.min != null && p.max != null && (
        <input
          type="range"
          min={p.min}
          max={p.max}
          step={p.step ?? 1}
          value={Number(value)}
          disabled={disabled}
          onChange={(e) => onChange(Number(e.target.value))}
        />
      )}
      <input
        type="number"
        min={p.min ?? undefined}
        max={p.max ?? undefined}
        step={p.step ?? 1}
        value={Number(value)}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {p.unit && <span className="param-unit">{p.unit}</span>}
    </span>
  );
}

function ParamSection({
  title,
  modelLabel,
  params,
  values,
  busy,
  onChange,
  onReset,
}: {
  title: string;
  modelLabel: string;
  params: ModelParameter[];
  values: Record<string, unknown>;
  busy: boolean;
  onChange: (key: string, v: unknown) => void;
  onReset: () => void;
}) {
  return (
    <div className="param-section">
      <div className="param-section-head">
        <span className="param-section-title">
          {title}: <b>{modelLabel}</b>
        </span>
        {params.length > 0 && (
          <button className="tool" disabled={busy} onClick={onReset}>
            기본값 복원
          </button>
        )}
      </div>
      {params.length === 0 ? (
        <div className="param-empty">조정 가능한 파라미터가 없습니다.</div>
      ) : (
        params.map((p) => (
          <div className="param-row" key={p.id}>
            <div className="param-head">
              <span className="param-label">{p.label}</span>
              <ParamControl
                p={p}
                value={currentValue(values, p)}
                disabled={busy}
                onChange={(v) => onChange(p.id, v)}
              />
            </div>
            <div className="param-meta">
              <span className="param-desc">{p.description}</span>
              {p.effect && <span className="param-effect">{p.effect}</span>}
            </div>
          </div>
        ))
      )}
    </div>
  );
}

/** 재로딩 파라미터(문자열 값)용 컨트롤. select/checkbox/text. */
function ReloadControl({
  p,
  value,
  disabled,
  onChange,
}: {
  p: ModelParameter;
  value: string;
  disabled: boolean;
  onChange: (v: string) => void;
}) {
  if (p.type === "checkbox") {
    const checked = ["1", "true", "True"].includes(value);
    return (
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked ? "1" : "")}
      />
    );
  }
  if (p.type === "select") {
    return (
      <select
        className="model-select"
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      >
        {p.options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>
            {o.label}
          </option>
        ))}
      </select>
    );
  }
  return (
    <input
      type="text"
      className="param-text param-text-wide"
      value={value}
      disabled={disabled}
      placeholder="(env 기본)"
      onChange={(e) => onChange(e.target.value)}
    />
  );
}

/** 서버 영속 설정 섹션(scope별) — reload(적용 시 재적재) / train(다음 학습에 적용).
 *  선택 모델에 해당 scope 항목이 없으면 숨김. */
function SettingsSection({
  scope,
  title,
  applyLabel,
  note,
}: {
  scope: "reload" | "train";
  title: string;
  applyLabel: string;
  note?: string;
}) {
  const availableModels = useAppStore((s) => s.availableModels);
  const availableDetectModels = useAppStore((s) => s.availableDetectModels);
  const segModel = useAppStore((s) => s.segModel);
  const detectModel = useAppStore((s) => s.detectModel);
  const setAvailableModels = useAppStore((s) => s.setAvailableModels);
  const setAvailableDetectModels = useAppStore((s) => s.setAvailableDetectModels);

  const [draft, setDraft] = useState<Record<string, string>>({});
  const [loaded, setLoaded] = useState(false);
  const [applying, setApplying] = useState(false);
  const [status, setStatus] = useState("");

  useEffect(() => {
    getSettings()
      .then((s) => {
        const d: Record<string, string> = {};
        for (const [k, v] of Object.entries(s.values)) d[k] = v ?? "";
        setDraft(d);
      })
      .catch(() => {
        /* 설정 조회 실패는 무시(빈 값) */
      })
      .finally(() => setLoaded(true));
  }, []);

  const seg = availableModels.find((m) => m.id === segModel);
  const det = availableDetectModels.find((m) => m.id === detectModel);
  const seen = new Set<string>();
  const params = [...(seg?.parameters ?? []), ...(det?.parameters ?? [])].filter(
    (p) => p.scope === scope && !seen.has(p.id) && seen.add(p.id),
  );
  if (params.length === 0) return null;

  const apply = async () => {
    setApplying(true);
    setStatus("");
    try {
      const resp = await postSettings(draft);
      setAvailableModels(resp.segment_models);
      setAvailableDetectModels(resp.detect_models);
      const d: Record<string, string> = {};
      for (const [k, v] of Object.entries(resp.values)) d[k] = v ?? "";
      setDraft(d);
      setStatus(
        scope === "train"
          ? "저장됨 — 다음 학습(enrollment) 실행 때 적용됩니다."
          : "적용됨 — 다음 분할/검사부터 새 설정으로 재적재됩니다.",
      );
    } catch (e) {
      setStatus(`적용 실패: ${(e as Error).message}`);
    } finally {
      setApplying(false);
    }
  };

  return (
    <div className="param-section">
      <div className="param-section-head">
        <span className="param-section-title">
          {title} {note && <span className="param-warn">{note}</span>}
        </span>
        <button className="tool" disabled={applying || !loaded} onClick={apply}>
          {applyLabel}
        </button>
      </div>
      {params.map((p) => (
        <div className="param-row" key={p.id}>
          <div className="param-head">
            <span className="param-label">{p.label}</span>
            <ReloadControl
              p={p}
              value={draft[p.id] ?? ""}
              disabled={applying}
              onChange={(v) => setDraft((s) => ({ ...s, [p.id]: v }))}
            />
          </div>
          <div className="param-meta">
            <span className="param-desc">{p.description}</span>
            {p.effect && <span className="param-effect">{p.effect}</span>}
          </div>
        </div>
      ))}
      {status && <div className="param-status">{status}</div>}
    </div>
  );
}

/** 선택된 분할/검출 모델의 라이브 파라미터를 보여주고 조정하는 패널. */
export default function ModelParametersPanel() {
  const busy = useAppStore((s) => s.busy);

  const availableModels = useAppStore((s) => s.availableModels);
  const segModel = useAppStore((s) => s.segModel);
  const segModelParams = useAppStore((s) => s.segModelParams);
  const setSegParam = useAppStore((s) => s.setSegParam);
  const resetSegParams = useAppStore((s) => s.resetSegParams);

  const availableDetectModels = useAppStore((s) => s.availableDetectModels);
  const detectModel = useAppStore((s) => s.detectModel);
  const detectModelParams = useAppStore((s) => s.detectModelParams);
  const setDetectParam = useAppStore((s) => s.setDetectParam);
  const resetDetectParams = useAppStore((s) => s.resetDetectParams);

  const seg = availableModels.find((m) => m.id === segModel);
  const det = availableDetectModels.find((m) => m.id === detectModel);
  // 증분 1: 라이브 파라미터만 노출(scope reload는 후속 단계).
  const segParams = (seg?.parameters ?? []).filter((p) => (p.scope ?? "live") === "live");
  const detParams = (det?.parameters ?? []).filter((p) => (p.scope ?? "live") === "live");

  return (
    <div className="params-panel">
      <ParamSection
        title="분할 모델"
        modelLabel={seg?.label ?? segModel}
        params={segParams}
        values={segModelParams[segModel] ?? {}}
        busy={busy}
        onChange={(k, v) => setSegParam(segModel, k, v)}
        onReset={() => resetSegParams(segModel)}
      />
      <ParamSection
        title="검출 모델"
        modelLabel={det?.label ?? detectModel}
        params={detParams}
        values={detectModelParams[detectModel] ?? {}}
        busy={busy}
        onChange={(k, v) => setDetectParam(detectModel, k, v)}
        onReset={() => resetDetectParams(detectModel)}
      />
      <SettingsSection
        scope="train"
        title="학습 파라미터"
        applyLabel="저장(다음 학습)"
        note="(다음 enrollment에 적용 · 전역)"
      />
      <SettingsSection
        scope="reload"
        title="재로딩 설정"
        applyLabel="적용(재적재)"
        note="(적용 시 모델 재적재 · 전역)"
      />
      <div className="params-hint">
        라이브 값은 다음 분할/검사부터 적용됩니다(모델별 저장). 학습 파라미터는 "저장" 후 다음 학습에,
        재로딩 설정은 "적용" 시 전역 반영됩니다.
      </div>
    </div>
  );
}
