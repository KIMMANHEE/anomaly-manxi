import { useCallback, useState } from "react";
import type Konva from "konva";
import { fitContain } from "./useHtmlImage";

export interface ZoomView {
  scale: number;
  x: number;
  y: number;
}

/**
 * Konva Stage용 마우스 휠 줌 + 드래그 팬 훅.
 * ImageViewer/RoiViewer/HeatmapViewer가 동일한 줌 동작을 공유한다.
 */
export function useZoomPan() {
  const [view, setView] = useState<ZoomView>({ scale: 1, x: 0, y: 0 });

  /** 이미지/뷰포트 크기에 맞춰 contain 으로 초기화 */
  const reset = useCallback(
    (imgW: number, imgH: number, stageW: number, stageH: number) => {
      setView(fitContain(imgW, imgH, stageW, stageH));
    },
    [],
  );

  /** 커서 위치를 기준으로 휠 줌 in/out */
  const onWheel = useCallback((e: Konva.KonvaEventObject<WheelEvent>) => {
    e.evt.preventDefault();
    const stage = e.target.getStage();
    const pointer = stage?.getPointerPosition();
    if (!pointer) return;
    setView((v) => {
      const mousePoint = {
        x: (pointer.x - v.x) / v.scale,
        y: (pointer.y - v.y) / v.scale,
      };
      const factor = 1.1;
      const newScale = e.evt.deltaY > 0 ? v.scale / factor : v.scale * factor;
      return {
        scale: newScale,
        x: pointer.x - mousePoint.x * newScale,
        y: pointer.y - mousePoint.y * newScale,
      };
    });
  }, []);

  /** Stage 자체 드래그(팬)만 반영 — 내부 도형 드래그는 무시 */
  const onDragEnd = useCallback((e: Konva.KonvaEventObject<DragEvent>) => {
    if (e.target === e.target.getStage()) {
      const t = e.target;
      setView((v) => ({ ...v, x: t.x(), y: t.y() }));
    }
  }, []);

  return { view, setView, reset, onWheel, onDragEnd };
}
