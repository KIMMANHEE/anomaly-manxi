import { useEffect, useRef, useState } from "react";
import {
  Circle,
  Image as KonvaImage,
  Layer,
  Line,
  Stage,
  Text,
} from "react-konva";
import {
  getDetectModels,
  getSegmentModels,
  postDetect,
  postSegment,
} from "../lib/api";
import { useHtmlImage } from "../lib/useHtmlImage";
import { useSize } from "../lib/useSize";
import { useZoomPan } from "../lib/useZoomPan";
import { useAppStore } from "../store/useAppStore";
import {
  ALL_MODEL,
  emptyRoi,
  fullImageRoiSegments,
  type DetectResult,
  type Point,
  type SegmentRegion,
} from "../types";
import ModelSelector from "./ModelSelector";
import DetectModelSelector from "./DetectModelSelector";

type Mode = "select" | "move";

/** "히트맵 빨간데 0건"이 어느 단계에서 갈렸는지 채팅에 한 줄로 진단. */
function diagnoseDetect(r: DetectResult): string {
  const d = r.diagnostics;
  if (!d) return "";
  const lines: string[] = [];
  if (r.defects.length === 0) {
    if (d.flagged_px === 0) {
      lines.push(
        "원인: 모델이 이 이미지를 정상으로 판정했습니다(히트맵의 빨강은 이미지별 상대 대비일 뿐 절대 이상 아님). 학습셋/임계 점검 필요.",
      );
    } else if (d.report_px === 0) {
      lines.push(
        "원인: 모델이 표시한 이상영역이 ROI 밖입니다 → ROI/분할(SAM) 재설정 필요.",
      );
    } else if (d.components_kept === 0) {
      lines.push(
        "원인: ROI 안 이상영역이 최소 결함크기보다 작아 걸러졌습니다 → ⚙ 파라미터의 min_component_size를 낮추세요.",
      );
    }
  }
  const amax = d.amap_max != null ? `, anomaly_map 최대=${d.amap_max}` : "";
  lines.push(
    `진단: 이상 ${d.flagged_px}px(전체) → ROI안 ${d.report_px}px → 영역 ${d.components_found}개(통과 ${d.components_kept}). 판정원천=${d.mask_source}${amax}`,
  );
  return "\n" + lines.join("\n");
}

const centroid = (pts: Point[]): Point => {
  if (pts.length === 0) return { x: 0, y: 0 };
  const cx = pts.reduce((a, p) => a + p.x, 0) / pts.length;
  const cy = pts.reduce((a, p) => a + p.y, 0) / pts.length;
  return { x: cx, y: cy };
};

export default function RoiViewer() {
  const inspectionImages = useAppStore((s) => s.inspectionImages);
  const selectedId = useAppStore((s) => s.selectedInspectionId);
  const selected =
    inspectionImages.find((i) => i.id === selectedId) ?? null;

  const segments = useAppStore((s) => s.segments);
  const setSegments = useAppStore((s) => s.setSegments);
  const selectedSegmentId = useAppStore((s) => s.selectedSegmentId);
  const selectSegment = useAppStore((s) => s.selectSegment);
  const updateSegment = useAppStore((s) => s.updateSegment);
  const segModel = useAppStore((s) => s.segModel);
  const maxRegions = useAppStore((s) => s.maxRegions);
  const setAvailableModels = useAppStore((s) => s.setAvailableModels);
  const detectModel = useAppStore((s) => s.detectModel);
  const setAvailableDetectModels = useAppStore((s) => s.setAvailableDetectModels);
  const segModelParams = useAppStore((s) => s.segModelParams);
  const detectModelParams = useAppStore((s) => s.detectModelParams);
  const roiConfirmed = useAppStore((s) => s.roiConfirmed);
  const setRoiConfirmed = useAppStore((s) => s.setRoiConfirmed);
  const setDetect = useAppStore((s) => s.setDetect);
  const setStage = useAppStore((s) => s.setStage);
  const pushMessage = useAppStore((s) => s.pushMessage);
  const setBusy = useAppStore((s) => s.setBusy);
  const busy = useAppStore((s) => s.busy);

  const htmlImg = useHtmlImage(selected?.url ?? null);
  const { ref: wrapRef, size } = useSize();
  const [mode, setMode] = useState<Mode>("select");

  const { view, reset, onWheel, onDragEnd } = useZoomPan();
  useEffect(() => {
    if (selected) reset(selected.width, selected.height, size.width, size.height);
  }, [selected, size.width, size.height, reset]);

  // 모델 목록 로드 (앱 시작 시 1회)
  useEffect(() => {
    getSegmentModels()
      .then(setAvailableModels)
      .catch(() => {
        /* 목록 로드 실패는 무시(드롭다운만 비어 있음) */
      });
    getDetectModels()
      .then(setAvailableDetectModels)
      .catch(() => {
        /* 검출 모델 목록 로드 실패는 무시 */
      });
  }, [setAvailableModels, setAvailableDetectModels]);

  // 선택 모델/영역 수로 분할 실행
  const runSegment = async (img: typeof selected, model: string, regions: number) => {
    if (!img) return;
    setBusy(true);
    try {
      const res = await postSegment(img.file, {
        model,
        maxRegions: regions,
        params: segModelParams[model],
      });
      setSegments(res.segments);
      pushMessage({
        role: "assistant",
        content:
          `${res.note}\n\n각 영역(색상/번호)을 클릭해 이름을 정하고 ROI/Background를 지정하세요. ` +
          "채팅으로 '1번을 tab으로 변경', '3번은 background야', '영역 6개로', '딥러닝 리파이너로 분할'처럼 지시할 수도 있습니다.",
      });
    } catch (err) {
      // 실패를 조용히 삼키지 않고 사용자/콘솔에 드러낸다
      console.error("segment 실패", err);
      pushMessage({
        role: "assistant",
        content: `분할에 실패했습니다: ${(err as Error).message}. 백엔드 콘솔 로그를 확인하세요.`,
      });
    } finally {
      setBusy(false);
    }
  };

  // 이미지/모델/영역수가 바뀌면 재분할 (확정 전에만). 동일 키 중복 실행 방지.
  const lastSegKey = useRef<string | null>(null);
  useEffect(() => {
    if (!selected || roiConfirmed) return;
    const key = `${selected.id}|${segModel}|${maxRegions}`;
    if (lastSegKey.current === key) return;
    lastSegKey.current = key;
    if (segModel === ALL_MODEL) {
      // ALL: 백엔드 분할 없이 전체 이미지 사각형 ROI를 로컬 생성(모서리 마우스 편집)
      setSegments(fullImageRoiSegments(selected.width, selected.height));
      selectSegment(1); // 모서리 핸들 즉시 표시(선택·편집 모드)
    } else {
      void runSegment(selected, segModel, maxRegions);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selected, segModel, maxRegions, roiConfirmed]);

  if (!selected) {
    return (
      <div className="viewer-panel">
        <div className="panel-title">ROI 뷰어</div>
        <div className="stage-wrap" ref={wrapRef}>
          <div className="drop-hint">좌측 상단에서 검사 이미지를 선택하세요</div>
        </div>
      </div>
    );
  }

  const onVertexDrag = (seg: SegmentRegion, idx: number, x: number, y: number) => {
    const points = seg.points.map((p, i) => (i === idx ? { x, y } : p));
    updateSegment(seg.id, { points });
  };

  const deleteVertex = (seg: SegmentRegion, idx: number) => {
    if (seg.points.length <= 3) return; // 폴리곤 최소 3점 유지
    updateSegment(seg.id, { points: seg.points.filter((_, i) => i !== idx) });
  };

  // ---- 확정 & 검사: is_roi 영역들의 합집합 bbox로 검사 ----
  const confirmAndDetect = async () => {
    const rois = segments.filter((s) => s.is_roi && s.points.length >= 3);
    if (rois.length === 0 || !selected) {
      pushMessage({
        role: "assistant",
        content: "ROI로 지정된 영역이 없습니다. 영역을 ROI로 설정한 뒤 다시 시도하세요.",
      });
      return;
    }
    const xs = rois.flatMap((s) => s.points.map((p) => p.x));
    const ys = rois.flatMap((s) => s.points.map((p) => p.y));
    const x = Math.max(0, Math.min(...xs));
    const y = Math.max(0, Math.min(...ys));
    const roiBox = {
      ...emptyRoi(),
      shape: "rect" as const,
      x,
      y,
      width: Math.min(selected.width, Math.max(...xs)) - x,
      height: Math.min(selected.height, Math.max(...ys)) - y,
    };
    setRoiConfirmed(true);
    setBusy(true);
    try {
      const result = await postDetect(
        selected.file,
        roiBox,
        detectModel,
        detectModelParams[detectModel],
      );
      setDetect(result);
      setStage("detected");
      const n = result.defects.length;
      const fallbackNote = result.fallback && result.note ? `\n(${result.note})` : "";
      pushMessage({
        role: "assistant",
        content:
          (n > 0
            ? `검사 완료: 결함 ${n}건을 검출했습니다. 우측 하단에서 히트맵과 측정값을 확인하세요.`
            : "검사 완료: ROI 내에서 결함을 찾지 못했습니다.") +
          diagnoseDetect(result) +
          fallbackNote,
      });
    } finally {
      setBusy(false);
    }
  };

  const reset_ = () => {
    setSegments([]);
    setDetect(null);
    setStage("await_region");
    setRoiConfirmed(false);
    lastSegKey.current = null; // 동일 키여도 강제 재분할 허용
    if (segModel === ALL_MODEL) {
      setSegments(fullImageRoiSegments(selected.width, selected.height));
      selectSegment(1);
    } else {
      void runSegment(selected, segModel, maxRegions);
    }
  };

  const sel = segments.find((s) => s.id === selectedSegmentId) ?? null;
  const editable = !roiConfirmed && mode === "select";

  return (
    <div className="viewer-panel">
      <div className="panel-title">
        ROI 뷰어
        <span className="toolbar">
          <ModelSelector />
          <button
            className={mode === "select" ? "tool active" : "tool"}
            onClick={() => setMode("select")}
          >
            선택·편집
          </button>
          <button
            className={mode === "move" ? "tool active" : "tool"}
            onClick={() => setMode("move")}
          >
            이동
          </button>
          <button className="tool" onClick={reset_} disabled={busy}>
            재분할
          </button>
          <DetectModelSelector />
          <button
            className="tool primary"
            onClick={confirmAndDetect}
            disabled={busy || roiConfirmed || segments.length === 0}
          >
            확정 &amp; 검사
          </button>
        </span>
      </div>

      <div className="stage-wrap" ref={wrapRef}>
        {htmlImg && size.width > 0 && (
          <Stage
            width={size.width}
            height={size.height}
            x={view.x}
            y={view.y}
            scaleX={view.scale}
            scaleY={view.scale}
            draggable={mode === "move"}
            onWheel={onWheel}
            onDragEnd={onDragEnd}
          >
            <Layer>
              <KonvaImage image={htmlImg} name="bg-image" />
              {segments.map((seg) => {
                const flat = seg.points.flatMap((p) => [p.x, p.y]);
                const active = seg.id === selectedSegmentId;
                return (
                  <Line
                    key={`line-${seg.id}`}
                    points={flat}
                    closed
                    stroke={seg.color}
                    strokeWidth={(active ? 3 : 1.5) / view.scale}
                    dash={seg.is_roi ? undefined : [8 / view.scale, 5 / view.scale]}
                    fill={
                      seg.is_roi
                        ? hexA(seg.color, active ? 0.35 : 0.18)
                        : hexA("#64748b", active ? 0.25 : 0.1)
                    }
                    onClick={() => mode === "select" && selectSegment(seg.id)}
                    onTap={() => mode === "select" && selectSegment(seg.id)}
                    listening={mode === "select"}
                  />
                );
              })}
              {segments.map((seg) => {
                const c = centroid(seg.points);
                const label = seg.name ? `${seg.id}. ${seg.name}` : `${seg.id}`;
                return (
                  <Text
                    key={`label-${seg.id}`}
                    text={seg.is_roi ? label : `${label} (bg)`}
                    x={c.x}
                    y={c.y}
                    offsetX={(label.length * 4) / view.scale}
                    offsetY={7 / view.scale}
                    fontSize={14 / view.scale}
                    fontStyle="bold"
                    fill="#ffffff"
                    stroke="#0f172a"
                    strokeWidth={0.6 / view.scale}
                    listening={false}
                  />
                );
              })}
              {editable &&
                sel &&
                sel.points.map((p, i) => (
                  <Circle
                    key={`v-${i}`}
                    x={p.x}
                    y={p.y}
                    radius={5 / view.scale}
                    fill={sel.color}
                    stroke="#0f172a"
                    strokeWidth={1 / view.scale}
                    draggable
                    onContextMenu={(ev) => {
                      ev.evt.preventDefault();
                      deleteVertex(sel, i);
                    }}
                    onDragMove={(ev) =>
                      onVertexDrag(sel, i, ev.target.x(), ev.target.y())
                    }
                  />
                ))}
            </Layer>
          </Stage>
        )}
        {busy && segments.length === 0 && (
          <div className="drop-hint">자동 분할 중…</div>
        )}
      </div>

      <SegmentList
        segments={segments}
        selectedId={selectedSegmentId}
        editable={!roiConfirmed}
        onSelect={(id) => selectSegment(id)}
        onRename={(id, name) => updateSegment(id, { name })}
        onToggleRoi={(id, is_roi) => updateSegment(id, { is_roi })}
      />
    </div>
  );
}

/** "#rrggbb" + alpha → rgba() 문자열 */
function hexA(hex: string, alpha: number): string {
  const h = hex.replace("#", "");
  const r = parseInt(h.slice(0, 2), 16);
  const g = parseInt(h.slice(2, 4), 16);
  const b = parseInt(h.slice(4, 6), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

interface SegmentListProps {
  segments: SegmentRegion[];
  selectedId: number | null;
  editable: boolean;
  onSelect: (id: number) => void;
  onRename: (id: number, name: string) => void;
  onToggleRoi: (id: number, is_roi: boolean) => void;
}

function SegmentList({
  segments,
  selectedId,
  editable,
  onSelect,
  onRename,
  onToggleRoi,
}: SegmentListProps) {
  if (segments.length === 0) {
    return (
      <div className="roi-status">
        검사 이미지를 올리면 영역이 자동 분할됩니다. 각 영역의 이름과 ROI 여부를 지정하세요.
      </div>
    );
  }
  return (
    <div className="segment-list">
      {segments.map((seg) => (
        <div
          key={seg.id}
          className={`segment-row ${seg.id === selectedId ? "selected" : ""}`}
          onClick={() => onSelect(seg.id)}
        >
          <span className="seg-swatch" style={{ background: seg.color }} />
          <span className="seg-index">{seg.id}</span>
          <input
            className="seg-name"
            value={seg.name}
            placeholder="이름 (예: tab)"
            disabled={!editable}
            onClick={(e) => e.stopPropagation()}
            onChange={(e) => onRename(seg.id, e.target.value)}
          />
          <button
            className={`tool ${seg.is_roi ? "active" : ""}`}
            disabled={!editable}
            onClick={(e) => {
              e.stopPropagation();
              onToggleRoi(seg.id, !seg.is_roi);
            }}
          >
            {seg.is_roi ? "ROI" : "BG"}
          </button>
        </div>
      ))}
    </div>
  );
}
