import { useAppStore } from "../store/useAppStore";

/** 결함 검출 모델 선택. 미가용(미설치/예정) 모델은 검사 시 mock으로 폴백된다. */
export default function DetectModelSelector() {
  const models = useAppStore((s) => s.availableDetectModels);
  const detectModel = useAppStore((s) => s.detectModel);
  const setDetectModel = useAppStore((s) => s.setDetectModel);
  const pushMessage = useAppStore((s) => s.pushMessage);
  const busy = useAppStore((s) => s.busy);

  const onChange = (id: string) => {
    if (id === detectModel) return;
    setDetectModel(id);
    const m = models.find((x) => x.id === id);
    if (!m) return;
    const reason = m.unavailable_reason ? `: ${m.unavailable_reason}` : "";
    const tag = m.available
      ? ""
      : m.status === "planned"
        ? " (구현 예정 — 검사 시 mock으로 대체됩니다)"
        : ` (미설치${reason} — 검사 시 mock으로 대체됩니다)`;
    pushMessage({
      role: "assistant",
      content:
        `🔍 검출 모델 선택: ${m.label}${tag}\n` +
        `· 특징: ${m.features}\n` +
        `· 사용처: ${m.use_cases}\n` +
        `· 기대효과: ${m.expected_effects}`,
    });
  };

  return (
    <select
      className="model-select"
      value={detectModel}
      disabled={busy || models.length === 0}
      title="검출 모델"
      onChange={(e) => onChange(e.target.value)}
    >
      {models.map((m) => (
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
  );
}
