import type { LoadedImage } from "../types";

interface Props {
  images: LoadedImage[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  onClear: () => void;
}

export default function FileListBox({
  images,
  selectedId,
  onSelect,
  onClear,
}: Props) {
  return (
    <div className="listbox">
      <div className="listbox-head">
        <span>
          로드: <b>{images.length}</b>개
        </span>
        {images.length > 0 && (
          <button className="link-btn" onClick={onClear}>
            비우기
          </button>
        )}
      </div>
      <ul className="listbox-items">
        {images.length === 0 && <li className="muted">로드된 이미지 없음</li>}
        {images.map((img) => (
          <li
            key={img.id}
            className={img.id === selectedId ? "selected" : ""}
            onClick={() => onSelect(img.id)}
            title={img.path}
          >
            {img.name}
          </li>
        ))}
      </ul>
    </div>
  );
}
