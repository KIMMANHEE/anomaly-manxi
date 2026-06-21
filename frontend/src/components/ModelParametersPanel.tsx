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
  const segParams = (seg?.parameters ?? []).filter((p) => p.scope !== "reload");
  const detParams = (det?.parameters ?? []).filter((p) => p.scope !== "reload");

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
      <div className="params-hint">
        값은 다음 분할/검사부터 적용됩니다. (모델별로 저장)
      </div>
    </div>
  );
}
