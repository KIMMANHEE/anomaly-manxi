import { useEffect, useState } from "react";
import { Image as KonvaImage, Layer, Stage } from "react-konva";
import { collectImagesFromDrop, toLoadedImages } from "../lib/folderDrop";
import { useHtmlImage } from "../lib/useHtmlImage";
import { useSize } from "../lib/useSize";
import { useZoomPan } from "../lib/useZoomPan";
import { useAppStore, type ImageSlot } from "../store/useAppStore";
import FileListBox from "./FileListBox";

interface Props {
  slot: ImageSlot;
  title: string;
}

export default function ImageViewer({ slot, title }: Props) {
  const images = useAppStore((s) =>
    slot === "inspection" ? s.inspectionImages : s.trainingImages,
  );
  const selectedId = useAppStore((s) =>
    slot === "inspection" ? s.selectedInspectionId : s.selectedTrainingId,
  );
  const addImages = useAppStore((s) => s.addImages);
  const selectImage = useAppStore((s) => s.selectImage);
  const clearImages = useAppStore((s) => s.clearImages);

  const selected = images.find((i) => i.id === selectedId) ?? null;
  const htmlImg = useHtmlImage(selected?.url ?? null);

  const { ref: stageWrapRef, size } = useSize();
  const [dragOver, setDragOver] = useState(false);

  // 이미지/뷰포트 변화 시 fit + 휠 줌/팬
  const { view, reset, onWheel, onDragEnd } = useZoomPan();
  useEffect(() => {
    if (selected) {
      reset(selected.width, selected.height, size.width, size.height);
    }
  }, [selected, size.width, size.height, reset]);

  const onDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const collected = await collectImagesFromDrop(e.dataTransfer);
    if (collected.length === 0) return;
    const loaded = await toLoadedImages(collected);
    addImages(slot, loaded);
  };

  return (
    <div
      className={`viewer-panel ${dragOver ? "drag-over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={onDrop}
    >
      <div className="panel-title">{title}</div>
      <div className="stage-wrap" ref={stageWrapRef}>
        {!selected && (
          <div className="drop-hint">
            이미지 또는 폴더를 여기로 드래그&드롭
          </div>
        )}
        {selected && htmlImg && size.width > 0 && (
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
      <FileListBox
        images={images}
        selectedId={selectedId}
        onSelect={(id) => selectImage(slot, id)}
        onClear={() => clearImages(slot)}
      />
    </div>
  );
}
