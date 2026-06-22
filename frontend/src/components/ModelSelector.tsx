import { useAppStore } from "../store/useAppStore";

/** ROI 세그멘테이션 모델 선택 + 분할 영역 수 설정. */
export default function ModelSelector() {
  const availableModels = useAppStore((s) => s.availableModels);
  const segModel = useAppStore((s) => s.segModel);
  const setSegModel = useAppStore((s) => s.setSegModel);
  const maxRegions = useAppStore((s) => s.maxRegions);
  const setMaxRegions = useAppStore((s) => s.setMaxRegions);
  const pushMessage = useAppStore((s) => s.pushMessage);
  const busy = useAppStore((s) => s.busy);

  const onModelChange = (id: string) => {
    if (id === segModel) return;
    setSegModel(id); // 변경 → RoiViewer가 자동 재분할
    const m = availableModels.find((x) => x.id === id);
    if (!m) return;
    const reason = m.unavailable_reason ? `: ${m.unavailable_reason}` : "";
    const tag = m.available
      ? ""
      : m.status === "planned"
        ? " (구현 예정 — 현재는 mock으로 대체됩니다)"
        : ` (미설치${reason} — 현재는 mock으로 대체됩니다)`;
    pushMessage({
      role: "assistant",
      content:
        `🧩 모델 선택: ${m.label}${tag}\n` +
        `· 특징: ${m.features}\n` +
        `· 사용처: ${m.use_cases}\n` +
        `· 기대효과: ${m.expected_effects}`,
    });
  };

  return (
    <span className="model-selector">
      <select
        className="model-select"
        value={segModel}
        disabled={busy || availableModels.length === 0}
        title="세그멘테이션 모델"
        onChange={(e) => onModelChange(e.target.value)}
      >
        {availableModels.map((m) => (
          <option key={m.id} value={m.id}>
            {m.label}
            {m.status === "planned"
              ? " (예정)"
              : m.available
                ? ""
                : ` (미설치${m.unavailable_reason ? `: ${m.unavailable_reason}` : ""})`}
          </option>
        ))}
      </select>
      <label className="region-count" title="분할 영역 수">
        영역
        <input
          type="number"
          min={1}
          max={50}
          value={maxRegions}
          disabled={busy}
          onChange={(e) => setMaxRegions(Number(e.target.value))}
        />
      </label>
    </span>
  );
}
