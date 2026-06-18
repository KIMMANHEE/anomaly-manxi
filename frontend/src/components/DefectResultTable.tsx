import { useAppStore } from "../store/useAppStore";
import type { Defect } from "../types";

const fmt = (n: number, d = 1) => n.toFixed(d);

function Row({ defect }: { defect: Defect }) {
  const selectDefect = useAppStore((s) => s.selectDefect);
  const selectedDefectId = useAppStore((s) => s.selectedDefectId);
  const m = defect.measurements;
  const active = selectedDefectId === defect.id;
  return (
    <tr
      className={active ? "selected" : ""}
      onClick={() => selectDefect(active ? null : defect.id)}
    >
      <td>{defect.id}</td>
      <td>{defect.type}</td>
      <td>{fmt(defect.confidence, 2)}</td>
      <td>{fmt(m.width)}</td>
      <td>{fmt(m.height)}</td>
      <td>{fmt(m.length)}</td>
      <td>{fmt(m.area, 0)}</td>
      <td>{fmt(m.diameter)}</td>
      <td>{fmt(m.perimeter)}</td>
      <td>{fmt(m.roundness, 3)}</td>
      <td>{m.pixel_positions.length}</td>
    </tr>
  );
}

export default function DefectResultTable() {
  const detect = useAppStore((s) => s.detect);
  const defects = detect?.defects ?? [];

  return (
    <div className="defect-table-wrap">
      <div className="defect-table-title">
        결함 측정값 {defects.length > 0 && <span>({defects.length}건)</span>}
      </div>
      {defects.length === 0 ? (
        <div className="muted small">아직 검출 결과가 없습니다.</div>
      ) : (
        <div className="defect-table-scroll">
          <table className="defect-table">
            <thead>
              <tr>
                <th>#</th>
                <th>type</th>
                <th>conf</th>
                <th>width</th>
                <th>height</th>
                <th>length</th>
                <th>area</th>
                <th>diameter</th>
                <th>perimeter</th>
                <th title="원형도 = 4π·area/perimeter²">roundness</th>
                <th title="윤곽 픽셀 개수">px</th>
              </tr>
            </thead>
            <tbody>
              {defects.map((d) => (
                <Row key={d.id} defect={d} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
