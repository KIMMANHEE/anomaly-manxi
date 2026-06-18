import { useAppStore } from "../store/useAppStore";
import DefectResultTable from "./DefectResultTable";

export default function HeatmapViewer() {
  const detect = useAppStore((s) => s.detect);
  const busy = useAppStore((s) => s.busy);

  return (
    <div className="viewer-panel">
      <div className="panel-title">히트맵 뷰어</div>
      <div className="stage-wrap heatmap">
        {busy && !detect && <div className="drop-hint">검사 중…</div>}
        {!busy && !detect && (
          <div className="drop-hint">ROI 확정 후 검사하면 히트맵이 표시됩니다</div>
        )}
        {detect && (
          <img
            className="heatmap-img"
            src={detect.heatmap_data_url}
            alt="anomaly heatmap"
          />
        )}
      </div>
      <DefectResultTable />
    </div>
  );
}
