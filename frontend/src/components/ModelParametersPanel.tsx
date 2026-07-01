import { useEffect, useMemo, useState } from "react";
import { getSettings, postSettings } from "../lib/api";
import { useAppStore } from "../store/useAppStore";
import type { DetectModelInfo, ModelParameter, SegmentModelInfo } from "../types";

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

/** 라이브(요청마다) 파라미터 섹션 — 모델별 store에 저장. */
function LiveSection({
  params,
  values,
  busy,
  onChange,
  onReset,
}: {
  params: ModelParameter[];
  values: Record<string, unknown>;
  busy: boolean;
  onChange: (key: string, v: unknown) => void;
  onReset: () => void;
}) {
  return (
    <div className="param-section">
      <div className="param-section-head">
        <span className="param-section-title">라이브 파라미터 <span className="param-warn">(요청마다 즉시)</span></span>
        {params.length > 0 && (
          <button className="tool" disabled={busy} onClick={onReset}>
            기본값 복원
          </button>
        )}
      </div>
      {params.length === 0 ? (
        <div className="param-empty">조정 가능한 라이브 파라미터가 없습니다.</div>
      ) : (
        params.map((p) => (
          <div className="param-row" key={p.id}>
            <div className="param-head">
              <span className="param-label">{p.label}</span>
              <ParamControl p={p} value={currentValue(values, p)} disabled={busy} onChange={(v) => onChange(p.id, v)} />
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

/** 재로딩(문자열 값)용 컨트롤. */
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
    return <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked ? "1" : "")} />;
  }
  if (p.type === "select") {
    return (
      <select className="model-select" value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {p.options.map((o) => (
          <option key={String(o.value)} value={String(o.value)}>{o.label}</option>
        ))}
      </select>
    );
  }
  return (
    <input type="text" className="param-text param-text-wide" value={value} disabled={disabled}
      placeholder="(env 기본)" onChange={(e) => onChange(e.target.value)} />
  );
}

/**
 * 서버 영속 설정 섹션(scope별) — reload(적용 시 재적재) / train(다음 학습).
 * `params`(해당 scope로 이미 필터된 리스트)를 그대로 렌더한다. 재사용 위해 export.
 */
export function SettingsFormSection({
  scope,
  title,
  applyLabel,
  note,
  params,
}: {
  scope: "reload" | "train";
  title: string;
  applyLabel: string;
  note?: string;
  params: ModelParameter[];
}) {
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
      .catch(() => {})
      .finally(() => setLoaded(true));
  }, []);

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
          ? "저장됨 — 다음 학습 실행 때 적용됩니다."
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
        <span className="param-section-title">{title} {note && <span className="param-warn">{note}</span>}</span>
        <button className="tool" disabled={applying || !loaded} onClick={apply}>{applyLabel}</button>
      </div>
      {params.map((p) => (
        <div className="param-row" key={p.id}>
          <div className="param-head">
            <span className="param-label">{p.label}</span>
            <ReloadControl p={p} value={draft[p.id] ?? ""} disabled={applying} onChange={(v) => setDraft((s) => ({ ...s, [p.id]: v }))} />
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

type Tab = { id: string; label: string; kind: "seg" | "detect"; available: boolean; model: SegmentModelInfo | DetectModelInfo };

/**
 * 모델 파라미터 패널 — **추론용 컨트롤만**(라이브 + 재로딩), 모델별 탭.
 * 학습용(scope=train)은 여기 없고 🎓 학습 모달에 있다.
 */
export default function ModelParametersPanel() {
  const busy = useAppStore((s) => s.busy);
  const availableModels = useAppStore((s) => s.availableModels);
  const availableDetectModels = useAppStore((s) => s.availableDetectModels);
  const segModel = useAppStore((s) => s.segModel);
  const segModelParams = useAppStore((s) => s.segModelParams);
  const setSegParam = useAppStore((s) => s.setSegParam);
  const resetSegParams = useAppStore((s) => s.resetSegParams);
  const detectModelParams = useAppStore((s) => s.detectModelParams);
  const setDetectParam = useAppStore((s) => s.setDetectParam);
  const resetDetectParams = useAppStore((s) => s.resetDetectParams);

  // 실엔진만 탭으로(구현됨 + mock 제외). 분할 → 검출 순.
  const tabs: Tab[] = useMemo(() => {
    const seg = availableModels
      .filter((m) => m.status === "implemented" && m.id !== "mock")
      .map((m) => ({ id: m.id, label: m.label, kind: "seg" as const, available: m.available, model: m }));
    const det = availableDetectModels
      .filter((m) => m.status === "implemented" && m.id !== "mock")
      .map((m) => ({ id: m.id, label: m.label, kind: "detect" as const, available: m.available, model: m }));
    return [...seg, ...det];
  }, [availableModels, availableDetectModels]);

  const [activeId, setActiveId] = useState<string | null>(null);
  // 현재 분할 모델을 기본 탭으로, 없으면 첫 탭.
  const active = tabs.find((t) => t.id === activeId) ?? tabs.find((t) => t.id === segModel) ?? tabs[0] ?? null;

  if (tabs.length === 0) {
    return <div className="params-panel"><div className="param-empty">사용 가능한 실엔진 모델이 없습니다.</div></div>;
  }

  const params = active?.model.parameters ?? [];
  const liveParams = params.filter((p) => (p.scope ?? "live") === "live");
  const reloadParams = params.filter((p) => p.scope === "reload");

  const isSeg = active?.kind === "seg";
  const values = active ? (isSeg ? segModelParams[active.id] : detectModelParams[active.id]) ?? {} : {};

  return (
    <div className="params-panel">
      {/* 모델 탭 */}
      <div className="param-tabs" role="tablist">
        {tabs.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={active?.id === t.id}
            className={active?.id === t.id ? "param-tab active" : "param-tab"}
            onClick={() => setActiveId(t.id)}
            title={t.available ? "" : "미설치 — 설정은 볼 수 있음"}
          >
            {t.label}
            {!t.available && <span className="param-tab-dot" title="미설치">·</span>}
          </button>
        ))}
      </div>

      {active && (
        <>
          <div className="param-tab-kind">{isSeg ? "분할 모델" : "검출 모델"} · <b>{active.label}</b></div>
          <LiveSection
            params={liveParams}
            values={values}
            busy={busy}
            onChange={(k, v) => (isSeg ? setSegParam(active.id, k, v) : setDetectParam(active.id, k, v))}
            onReset={() => (isSeg ? resetSegParams(active.id) : resetDetectParams(active.id))}
          />
          <SettingsFormSection
            scope="reload"
            title="재로딩 설정"
            applyLabel="적용(재적재)"
            note="(체크포인트·디바이스 · 적용 시 재적재)"
            params={reloadParams}
          />
        </>
      )}

      <div className="params-hint">
        추론용 설정입니다. 라이브 값은 다음 분할/검사부터, 재로딩 설정은 "적용" 시 반영됩니다.
        학습용 설정은 🎓 <b>학습</b> 버튼에서 조정하세요.
      </div>
    </div>
  );
}
