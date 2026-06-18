import { useEffect, useRef, useState } from "react";
import { postChat } from "../lib/api";
import { useAppStore } from "../store/useAppStore";

export default function ChatPanel() {
  const messages = useAppStore((s) => s.messages);
  const pushMessage = useAppStore((s) => s.pushMessage);
  const stage = useAppStore((s) => s.stage);
  const setStage = useAppStore((s) => s.setStage);
  const busy = useAppStore((s) => s.busy);
  const setBusy = useAppStore((s) => s.setBusy);
  const roi = useAppStore((s) => s.roi);
  const setRoi = useAppStore((s) => s.setRoi);
  const resetSession = useAppStore((s) => s.resetSession);
  const applySegmentOp = useAppStore((s) => s.applySegmentOp);

  const inspectionImages = useAppStore((s) => s.inspectionImages);
  const selectedId = useAppStore((s) => s.selectedInspectionId);
  const selected = inspectionImages.find((i) => i.id === selectedId) ?? null;

  const [text, setText] = useState("");
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight });
  }, [messages, busy]);

  const send = async () => {
    const msg = text.trim();
    if (!msg || busy) return;
    pushMessage({ role: "user", content: msg });
    setText("");
    setBusy(true);
    try {
      const res = await postChat({
        message: msg,
        stage,
        image_width: selected?.width,
        image_height: selected?.height,
        rough_roi: roi,
      });
      pushMessage({ role: "assistant", content: res.reply });
      setStage(res.next_stage);
      if (res.proposed_roi) setRoi(res.proposed_roi);
      if (res.segment_op) applySegmentOp(res.segment_op);
    } catch (err) {
      pushMessage({
        role: "assistant",
        content: `오류가 발생했습니다: ${(err as Error).message}`,
      });
    } finally {
      setBusy(false);
    }
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  const onClear = () => {
    if (busy) return;
    if (
      window.confirm(
        "대화 내용과 ROI·검출 결과를 모두 초기화할까요? (이미지 목록은 유지됩니다)",
      )
    ) {
      resetSession();
    }
  };

  return (
    <div className="chat-panel">
      <div className="panel-title">
        대화
        <span className="toolbar">
          <button className="tool" onClick={onClear} disabled={busy}>
            clear
          </button>
        </span>
      </div>
      <div className="chat-messages" ref={listRef}>
        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.role}`}>
            {m.content}
          </div>
        ))}
        {busy && <div className="bubble assistant typing">…</div>}
      </div>
      <div className="chat-input">
        <textarea
          value={text}
          placeholder="검사할 영역을 설명하거나 질문을 입력하세요 (Enter 전송, Shift+Enter 줄바꿈)"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={onKeyDown}
          rows={2}
        />
        <button onClick={send} disabled={busy || !text.trim()}>
          보내기
        </button>
      </div>
    </div>
  );
}
