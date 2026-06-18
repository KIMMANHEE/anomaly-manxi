import { useEffect, useState } from "react";
import type Konva from "konva";
import { Image as KonvaImage, Layer, Line, Stage } from "react-konva";
import { useHtmlImage } from "../lib/useHtmlImage";
import { useSize } from "../lib/useSize";
import { useZoomPan } from "../lib/useZoomPan";
import { useAppStore } from "../store/useAppStore";
import type { Defect } from "../types";
import DefectResultTable from "./DefectResultTable";

type ViewMode = "heatmap" | "defect";

const fmt = (n: number, d = 1) => n.toFixed(d);

export default function HeatmapViewer() {
  const detect = useAppStore((s) => s.detect);
  const busy = useAppStore((s) => s.busy);
  const inspectionImages = useAppStore((s) => s.inspectionImages);
  const selectedId = useAppStore((s) => s.selectedInspectionId);
  const selected = inspectionImages.find((i) => i.id === selectedId) ?? null;
  const selectedDefectId = useAppStore((s) => s.selectedDefectId);
  const selectDefect = useAppStore((s) => s.selectDefect);

  const [viewMode, setViewMode] = useState<ViewMode>("heatmap");
  const [hovered, setHovered] = useState<{ defect: Defect; x: number; y: number } | null>(
    null,
  );

  const { ref: wrapRef, size } = useSize();
  // defect 모드는 원본 이미지 위에, heatmap 모드는 히트맵 PNG 위에 그린다
  const heatImg = useHtmlImage(detect?.heatmap_data_url ?? null);
  const origImg = useHtmlImage(selected?.url ?? null);
  const baseImg = viewMode === "defect" ? origImg : heatImg;

  const imgW = detect?.heatmap_width ?? selected?.width ?? 0;
  const imgH = detect?.heatmap_height ?? selected?.height ?? 0;

  const { view, reset, onWheel, onDragEnd } = useZoomPan();
  useEffect(() => {
    if (imgW && imgH) reset(imgW, imgH, size.width, size.height);
  }, [imgW, imgH, size.width, size.height, viewMode, reset]);

  // 검출 결과가 없으면 히트맵 모드로 되돌린다
  useEffect(() => {
    if (!detect) {
      setViewMode("heatmap");
      setHovered(null);
    }
  }, [detect]);

  const onStageMouseMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (!hovered) return;
    const pos = e.target.getStage()?.getPointerPosition();
    if (pos) setHovered((h) => (h ? { ...h, x: pos.x, y: pos.y } : h));
  };

  return (
    <div className="viewer-panel">
      <div className="panel-title">
        {viewMode === "defect" ? "Defect 뷰어" : "히트맵 뷰어"}
        <span className="toolbar">
          <button
            className={viewMode === "heatmap" ? "tool active" : "tool"}
            onClick={() => setViewMode("heatmap")}
          >
            히트맵
          </button>
          <button
            className={viewMode === "defect" ? "tool active" : "tool"}
            onClick={() => setViewMode("defect")}
            disabled={!detect}
          >
            Defect
          </button>
        </span>
      </div>
      <div className="stage-wrap" ref={wrapRef}>
        {busy && !detect && <div className="drop-hint">검사 중…</div>}
        {!busy && !detect && (
          <div className="drop-hint">ROI 확정 후 검사하면 히트맵이 표시됩니다</div>
        )}
        {detect && baseImg && size.width > 0 && (
          <Stage
            width={size.width}
            height={size.height}
            x={view.x}
            y={view.y}
            scaleX={view.scale}
            scaleY={view.scale}
            draggable
            onWheel={onWheel}
            onDragEnd={onDragEnd}
            onMouseMove={onStageMouseMove}
          >
            <Layer>
              <KonvaImage image={baseImg} />
              {viewMode === "defect" &&
                detect.defects.map((d) => {
                  const pts = d.measurements.pixel_positions.flatMap((p) => [p.x, p.y]);
                  if (pts.length < 6) return null;
                  const active = selectedDefectId === d.id || hovered?.defect.id === d.id;
                  return (
                    <Line
                      key={d.id}
                      points={pts}
                      closed
                      stroke={active ? "#f97316" : "#ef4444"}
                      strokeWidth={(active ? 2.5 : 1.5) / view.scale}
                      fill={
                        active ? "rgba(249,115,22,0.30)" : "rgba(239,68,68,0.18)"
                      }
                      onMouseEnter={(e) => {
                        const pos = e.target.getStage()?.getPointerPosition();
                        setHovered({ defect: d, x: pos?.x ?? 0, y: pos?.y ?? 0 });
                      }}
                      onMouseLeave={() =>
                        setHovered((h) => (h?.defect.id === d.id ? null : h))
                      }
                      onClick={() =>
                        selectDefect(selectedDefectId === d.id ? null : d.id)
                      }
                    />
                  );
                })}
            </Layer>
          </Stage>
        )}
        {viewMode === "defect" && hovered && (
          <div
            className="defect-tooltip"
            style={{ left: hovered.x + 12, top: hovered.y + 12 }}
          >
            <div className="defect-tooltip-head">
              #{hovered.defect.id} · {hovered.defect.type} (conf{" "}
              {fmt(hovered.defect.confidence, 2)})
            </div>
            <div className="defect-tooltip-grid">
              <span>width</span><span>{fmt(hovered.defect.measurements.width)}</span>
              <span>height</span><span>{fmt(hovered.defect.measurements.height)}</span>
              <span>length</span><span>{fmt(hovered.defect.measurements.length)}</span>
              <span>area</span><span>{fmt(hovered.defect.measurements.area, 0)}</span>
              <span>diameter</span><span>{fmt(hovered.defect.measurements.diameter)}</span>
              <span>perimeter</span><span>{fmt(hovered.defect.measurements.perimeter)}</span>
            </div>
          </div>
        )}
        {viewMode === "defect" && detect && (
          <div className="viewer-hint">결함 외곽선에 커서를 올리면 측정값이 표시됩니다</div>
        )}
      </div>
      <DefectResultTable />
    </div>
  );
}
