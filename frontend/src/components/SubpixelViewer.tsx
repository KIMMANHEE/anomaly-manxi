import { useEffect, useRef, useState } from "react";
import { Image as KonvaImage, Layer, Stage } from "react-konva";
import { computeSubpixel, getSubpixelOps, type SubpixelOp } from "../lib/api";
import { useHtmlImage } from "../lib/useHtmlImage";
import { useSize } from "../lib/useSize";
import { useZoomPan } from "../lib/useZoomPan";
import { useAppStore } from "../store/useAppStore";

/**
 * 좌측 하단 뷰어 — 선택된 **검사 이미지**의 2×2 subpixel 연산 결과를 표시.
 * 검사 이미지 선택/변경 시 즉시 재연산(백엔드). 우측 상단 드롭박스로 연산 종류 선택.
 * (imageId, op)별 결과는 캐시해 재선택 시 재요청하지 않는다.
 */
export default function SubpixelViewer({ title }: { title: string }) {
  const images = useAppStore((s) => s.inspectionImages);
  const selectedId = useAppStore((s) => s.selectedInspectionId);
  const selected = images.find((i) => i.id === selectedId) ?? null;

  const [ops, setOps] = useState<SubpixelOp[]>([]);
  const [op, setOp] = useState<string>("dxdy");
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [elapsed, setElapsed] = useState<number | null>(null);
  const cache = useRef<Map<string, string>>(new Map());

  const { ref: stageWrapRef, size } = useSize();
  const htmlImg = useHtmlImage(resultUrl);
  const { view, reset, onWheel, onDragEnd } = useZoomPan();

  // 연산 목록 로드(1회)
  useEffect(() => {
    getSubpixelOps()
      .then((r) => {
        setOps(r.ops);
        setOp((cur) => (r.ops.some((o) => o.id === cur) ? cur : r.default));
      })
      .catch(() => {});
  }, []);

  // 선택 이미지 또는 연산 변경 시 재연산(캐시 우선)
  useEffect(() => {
    if (!selected) {
      setResultUrl(null);
      setError("");
      setElapsed(null);
      return;
    }
    const key = `${selected.id}:${op}`;
    const cached = cache.current.get(key);
    if (cached) {
      setResultUrl(cached);
      setError("");
      return;
    }
    let active = true;
    setLoading(true);
    setError("");
    computeSubpixel(selected.file, op)
      .then((r) => {
        if (!active) return;
        cache.current.set(key, r.data_url);
        setResultUrl(r.data_url);
        setElapsed(r.elapsed_ms);
      })
      .catch((e) => active && setError((e as Error).message))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [selected, op]);

  // 결과 이미지/뷰포트 변화 시 fit
  useEffect(() => {
    if (htmlImg) {
      reset(htmlImg.width, htmlImg.height, size.width, size.height);
    }
  }, [htmlImg, size.width, size.height, reset]);

  return (
    <div className="viewer-panel">
      <div className="panel-title subpixel-title">
        <span>{title}</span>
        <span className="subpixel-controls">
          {elapsed != null && !loading && <span className="subpixel-elapsed">{elapsed}ms</span>}
          <select
            className="model-select subpixel-op"
            value={op}
            onChange={(e) => setOp(e.target.value)}
            disabled={ops.length === 0}
            title="연산 종류"
          >
            {ops.map((o) => (
              <option key={o.id} value={o.id}>
                {o.label}
              </option>
            ))}
          </select>
        </span>
      </div>
      <div className="stage-wrap" ref={stageWrapRef}>
        {!selected && (
          <div className="drop-hint">검사 이미지(좌측 상단)를 로드하면 연산 결과가 표시됩니다.</div>
        )}
        {selected && loading && <div className="drop-hint">연산 중…</div>}
        {selected && error && <div className="drop-hint subpixel-error">오류: {error}</div>}
        {selected && !loading && !error && htmlImg && size.width > 0 && (
          <Stage
            width={size.width}
            height={size.height}
            draggable
            x={view.x}
            y={view.y}
            scaleX={view.scale}
            scaleY={view.scale}
            onWheel={onWheel}
            onDragEnd={onDragEnd}
          >
            <Layer>
              <KonvaImage image={htmlImg} />
            </Layer>
          </Stage>
        )}
      </div>
    </div>
  );
}
