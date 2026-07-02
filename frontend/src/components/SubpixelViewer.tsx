import { useEffect, useRef, useState } from "react";
import { Image as KonvaImage, Layer, Stage } from "react-konva";
import { computeSubpixel, getSubpixelOps, type SubpixelOp } from "../lib/api";
import { useHtmlImage } from "../lib/useHtmlImage";
import { useSize } from "../lib/useSize";
import { useZoomPan } from "../lib/useZoomPan";
import { useAppStore } from "../store/useAppStore";

/**
 * 좌측 하단 뷰어 — 선택된 **검사 이미지**의 2×2 subpixel 연산 결과를 **jet 히트맵**으로 표시.
 * 우측 상단 드롭박스로 연산 종류(5종) 선택. 하단 min/max(%) 슬라이더로 색 스케일 창을 조절하면
 * 백엔드가 float 정밀로 재계산(디바운스). (imageId, op, min, max)별 결과는 캐시.
 */
export default function SubpixelViewer({ title }: { title: string }) {
  const images = useAppStore((s) => s.inspectionImages);
  const selectedId = useAppStore((s) => s.selectedInspectionId);
  const selected = images.find((i) => i.id === selectedId) ?? null;

  const [ops, setOps] = useState<SubpixelOp[]>([]);
  const [op, setOp] = useState<string>("dxdy");
  const [minPct, setMinPct] = useState(0);
  const [maxPct, setMaxPct] = useState(100);
  const [resultUrl, setResultUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [range, setRange] = useState<{ vmin: number; vmax: number; ms: number } | null>(null);
  const cache = useRef<Map<string, string>>(new Map());
  const debounce = useRef<number | null>(null);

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

  // 선택 이미지 / 연산 / min / max 변경 시 재연산(캐시 우선, 디바운스)
  useEffect(() => {
    if (!selected) {
      setResultUrl(null);
      setError("");
      setRange(null);
      return;
    }
    const key = `${selected.id}:${op}:${minPct}:${maxPct}`;
    const cached = cache.current.get(key);
    if (cached) {
      setResultUrl(cached);
      setError("");
      return;
    }
    if (debounce.current) window.clearTimeout(debounce.current);
    let active = true;
    setLoading(true);
    setError("");
    debounce.current = window.setTimeout(() => {
      computeSubpixel(selected.file, op, minPct, maxPct)
        .then((r) => {
          if (!active) return;
          cache.current.set(key, r.data_url);
          setResultUrl(r.data_url);
          setRange({ vmin: r.vmin, vmax: r.vmax, ms: r.elapsed_ms });
        })
        .catch((e) => active && setError((e as Error).message))
        .finally(() => active && setLoading(false));
    }, 180);
    return () => {
      active = false;
      if (debounce.current) window.clearTimeout(debounce.current);
    };
  }, [selected, op, minPct, maxPct]);

  // 결과 이미지/뷰포트 변화 시 fit
  useEffect(() => {
    if (htmlImg) {
      reset(htmlImg.width, htmlImg.height, size.width, size.height);
    }
  }, [htmlImg, size.width, size.height, reset]);

  // 슬라이더: min은 max보다 작게, max는 min보다 크게 유지(최소 간격 1%)
  const onMin = (v: number) => setMinPct(Math.min(v, maxPct - 1));
  const onMax = (v: number) => setMaxPct(Math.max(v, minPct + 1));

  return (
    <div className="viewer-panel">
      <div className="panel-title subpixel-title">
        <span>{title}</span>
        <span className="subpixel-controls">
          {range && !loading && <span className="subpixel-elapsed">{range.ms}ms</span>}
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
          <div className="drop-hint">검사 이미지(좌측 상단)를 로드하면 연산 히트맵이 표시됩니다.</div>
        )}
        {selected && error && <div className="drop-hint subpixel-error">오류: {error}</div>}
        {selected && !error && htmlImg && size.width > 0 && (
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
        {selected && loading && <div className="subpixel-loading">연산 중…</div>}
      </div>

      {/* min/max 창 슬라이더 + 컬러바 범례 */}
      <div className="subpixel-slider">
        <div className="subpixel-colorbar" aria-hidden />
        <div className="subpixel-slider-row">
          <label>min {minPct}%</label>
          <input
            type="range"
            min={0}
            max={100}
            value={minPct}
            disabled={!selected}
            onChange={(e) => onMin(Number(e.target.value))}
          />
        </div>
        <div className="subpixel-slider-row">
          <label>max {maxPct}%</label>
          <input
            type="range"
            min={0}
            max={100}
            value={maxPct}
            disabled={!selected}
            onChange={(e) => onMax(Number(e.target.value))}
          />
        </div>
        {range && (
          <div className="subpixel-range-info">
            값 범위 {range.vmin} ~ {range.vmax} · 표시 창 {minPct}%–{maxPct}%
          </div>
        )}
      </div>
    </div>
  );
}
