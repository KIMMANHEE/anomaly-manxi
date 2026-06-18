import { useEffect, useRef, useState } from "react";
import type Konva from "konva";
import {
  Circle,
  Group,
  Image as KonvaImage,
  Layer,
  Line,
  Rect,
  Stage,
  Transformer,
} from "react-konva";
import { postDetect, postRoiRefine } from "../lib/api";
import { fitContain, useHtmlImage } from "../lib/useHtmlImage";
import { useSize } from "../lib/useSize";
import { useAppStore } from "../store/useAppStore";
import { emptyRoi, type Point } from "../types";

type Mode = "rect" | "polygon";

export default function RoiViewer() {
  const inspectionImages = useAppStore((s) => s.inspectionImages);
  const selectedId = useAppStore((s) => s.selectedInspectionId);
  const selected =
    inspectionImages.find((i) => i.id === selectedId) ?? null;

  const roi = useAppStore((s) => s.roi);
  const setRoi = useAppStore((s) => s.setRoi);
  const roiConfirmed = useAppStore((s) => s.roiConfirmed);
  const setRoiConfirmed = useAppStore((s) => s.setRoiConfirmed);
  const setDetect = useAppStore((s) => s.setDetect);
  const setStage = useAppStore((s) => s.setStage);
  const pushMessage = useAppStore((s) => s.pushMessage);
  const setBusy = useAppStore((s) => s.setBusy);
  const busy = useAppStore((s) => s.busy);

  const htmlImg = useHtmlImage(selected?.url ?? null);
  const { ref: wrapRef, size } = useSize();
  const [mode, setMode] = useState<Mode>("rect");
  const [drawing, setDrawing] = useState(false);

  const rectRef = useRef<Konva.Rect | null>(null);
  const trRef = useRef<Konva.Transformer | null>(null);

  const fit = selected
    ? fitContain(selected.width, selected.height, size.width, size.height)
    : { scale: 1, x: 0, y: 0 };

  // 화면 좌표 → 이미지 픽셀 좌표
  const toImage = (sx: number, sy: number): Point => ({
    x: (sx - fit.x) / fit.scale,
    y: (sy - fit.y) / fit.scale,
  });

  // 사각형 ROI에 Transformer 부착 (확정 전, rect 모드)
  useEffect(() => {
    const tr = trRef.current;
    if (!tr) return;
    if (roi?.shape === "rect" && rectRef.current && !roiConfirmed) {
      tr.nodes([rectRef.current]);
    } else {
      tr.nodes([]);
    }
    tr.getLayer()?.batchDraw();
  }, [roi, roiConfirmed, selected, size.width, size.height]);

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

  // ---- 사각형 드로잉 ----
  const onMouseDown = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (roiConfirmed) return;
    const stageNode = e.target.getStage();
    const pos = stageNode?.getPointerPosition();
    if (!pos) return;

    if (mode === "rect") {
      // 빈 곳 클릭 시 새 사각형 시작
      if (e.target === stageNode || e.target.name() === "bg-image") {
        const p = toImage(pos.x, pos.y);
        setRoi({ ...emptyRoi(), shape: "rect", x: p.x, y: p.y, width: 0, height: 0 });
        setDrawing(true);
      }
    } else {
      // 폴리곤: 점 추가
      const p = toImage(pos.x, pos.y);
      const cur = roi?.shape === "polygon" ? roi.points : [];
      setRoi({ ...emptyRoi(), shape: "polygon", points: [...cur, p] });
    }
  };

  const onMouseMove = (e: Konva.KonvaEventObject<MouseEvent>) => {
    if (!drawing || mode !== "rect" || !roi) return;
    const pos = e.target.getStage()?.getPointerPosition();
    if (!pos) return;
    const p = toImage(pos.x, pos.y);
    setRoi({ ...roi, width: p.x - roi.x, height: p.y - roi.y });
  };

  const onMouseUp = () => {
    if (drawing && roi) {
      // 음수 폭/높이 정규화
      const x = roi.width < 0 ? roi.x + roi.width : roi.x;
      const y = roi.height < 0 ? roi.y + roi.height : roi.y;
      setRoi({
        ...roi,
        x,
        y,
        width: Math.abs(roi.width),
        height: Math.abs(roi.height),
      });
    }
    setDrawing(false);
  };

  // ---- Transformer 편집 종료 ----
  const onTransformEnd = () => {
    const node = rectRef.current;
    if (!node || !roi) return;
    const sx = node.scaleX();
    const sy = node.scaleY();
    node.scaleX(1);
    node.scaleY(1);
    setRoi({
      ...roi,
      x: node.x(),
      y: node.y(),
      width: Math.max(1, node.width() * sx),
      height: Math.max(1, node.height() * sy),
    });
  };

  // ---- 액션 ----
  const refine = async () => {
    if (!roi || !selected) return;
    setBusy(true);
    try {
      const res = await postRoiRefine(roi, selected.width, selected.height);
      setRoi(res.refined_roi);
      pushMessage({ role: "assistant", content: res.note });
    } finally {
      setBusy(false);
    }
  };

  const confirmAndDetect = async () => {
    if (!roi || !selected) return;
    setRoiConfirmed(true);
    setBusy(true);
    try {
      const result = await postDetect(selected.file, roi);
      setDetect(result);
      setStage("detected");
      const n = result.defects.length;
      pushMessage({
        role: "assistant",
        content:
          n > 0
            ? `검사 완료: 결함 ${n}건을 검출했습니다. 우측 하단에서 히트맵과 측정값을 확인하세요.`
            : "검사 완료: ROI 내에서 결함을 찾지 못했습니다.",
      });
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    setRoi(null);
    setRoiConfirmed(false);
    setDetect(null);
    setStage("await_region");
  };

  const polyPoints =
    roi?.shape === "polygon"
      ? roi.points.flatMap((p) => [p.x, p.y])
      : [];

  return (
    <div className="viewer-panel">
      <div className="panel-title">
        ROI 뷰어
        <span className="toolbar">
          <button
            className={mode === "rect" ? "tool active" : "tool"}
            disabled={roiConfirmed}
            onClick={() => setMode("rect")}
          >
            사각형
          </button>
          <button
            className={mode === "polygon" ? "tool active" : "tool"}
            disabled={roiConfirmed}
            onClick={() => {
              setMode("polygon");
              setRoi({ ...emptyRoi(), shape: "polygon", points: [] });
            }}
          >
            폴리곤
          </button>
          <button className="tool" onClick={refine} disabled={!roi || busy || roiConfirmed}>
            정밀화
          </button>
          <button
            className="tool primary"
            onClick={confirmAndDetect}
            disabled={!roi || busy || roiConfirmed}
          >
            확정 &amp; 검사
          </button>
          <button className="tool" onClick={reset}>
            초기화
          </button>
        </span>
      </div>
      <div className="stage-wrap" ref={wrapRef}>
        {htmlImg && size.width > 0 && (
          <Stage
            width={size.width}
            height={size.height}
            onMouseDown={onMouseDown}
            onMouseMove={onMouseMove}
            onMouseUp={onMouseUp}
          >
            <Layer>
              <Group x={fit.x} y={fit.y} scaleX={fit.scale} scaleY={fit.scale}>
                <KonvaImage image={htmlImg} name="bg-image" />
                {roi?.shape === "rect" && roi.width !== 0 && (
                  <Rect
                    ref={rectRef}
                    x={roi.x}
                    y={roi.y}
                    width={roi.width}
                    height={roi.height}
                    stroke={roiConfirmed ? "#22c55e" : "#38bdf8"}
                    strokeWidth={2 / fit.scale}
                    dash={roiConfirmed ? undefined : [6 / fit.scale, 4 / fit.scale]}
                    draggable={!roiConfirmed}
                    onDragEnd={onTransformEnd}
                    onTransformEnd={onTransformEnd}
                  />
                )}
                {roi?.shape === "polygon" && polyPoints.length >= 4 && (
                  <Line
                    points={polyPoints}
                    closed
                    stroke={roiConfirmed ? "#22c55e" : "#38bdf8"}
                    strokeWidth={2 / fit.scale}
                    fill="rgba(56,189,248,0.12)"
                  />
                )}
                {roi?.shape === "polygon" &&
                  !roiConfirmed &&
                  roi.points.map((p, i) => (
                    <Circle
                      key={i}
                      x={p.x}
                      y={p.y}
                      radius={5 / fit.scale}
                      fill="#38bdf8"
                      draggable
                      onDragMove={(ev) => {
                        const pts = [...roi.points];
                        pts[i] = { x: ev.target.x(), y: ev.target.y() };
                        setRoi({ ...roi, points: pts });
                      }}
                    />
                  ))}
              </Group>
              {!roiConfirmed && roi?.shape === "rect" && (
                <Transformer
                  ref={trRef}
                  rotateEnabled={false}
                  ignoreStroke
                  boundBoxFunc={(_old, next) => next}
                />
              )}
            </Layer>
          </Stage>
        )}
      </div>
      <div className="roi-status">
        {roi
          ? roiConfirmed
            ? "ROI 확정됨 — 검사 결과를 우측 하단에서 확인하세요."
            : "ROI 편집 중 — 정밀화 후 '확정 & 검사'를 누르세요."
          : mode === "rect"
            ? "이미지 위에서 드래그하여 사각형 ROI를 그리세요."
            : "이미지를 클릭해 폴리곤 꼭짓점을 추가하세요."}
      </div>
    </div>
  );
}
