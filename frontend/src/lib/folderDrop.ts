import type { LoadedImage } from "../types";

const IMAGE_EXT = /\.(png|jpe?g|bmp|tiff?|webp|gif)$/i;

let idCounter = 0;
const nextId = () => `img_${Date.now()}_${idCounter++}`;

/** 드롭 이벤트(파일/폴더 혼합)에서 이미지 파일을 모두 수집한다. */
export async function collectImagesFromDrop(
  dt: DataTransfer,
): Promise<{ file: File; path: string }[]> {
  const items = Array.from(dt.items);
  const entrySupported =
    items.length > 0 && typeof items[0].webkitGetAsEntry === "function";

  if (entrySupported) {
    const results: { file: File; path: string }[] = [];
    const entries = items
      .map((it) => it.webkitGetAsEntry())
      .filter((e): e is FileSystemEntry => !!e);
    await Promise.all(entries.map((e) => walkEntry(e, results)));
    return results;
  }

  // 폴더 미지원 환경: 파일만
  return Array.from(dt.files)
    .filter((f) => IMAGE_EXT.test(f.name))
    .map((f) => ({ file: f, path: f.name }));
}

async function walkEntry(
  entry: FileSystemEntry,
  out: { file: File; path: string }[],
): Promise<void> {
  if (entry.isFile) {
    const file = await fileFromEntry(entry as FileSystemFileEntry);
    if (IMAGE_EXT.test(file.name)) {
      out.push({ file, path: entry.fullPath.replace(/^\//, "") });
    }
  } else if (entry.isDirectory) {
    const reader = (entry as FileSystemDirectoryEntry).createReader();
    const children = await readAllEntries(reader);
    await Promise.all(children.map((c) => walkEntry(c, out)));
  }
}

function fileFromEntry(entry: FileSystemFileEntry): Promise<File> {
  return new Promise((resolve, reject) => entry.file(resolve, reject));
}

function readAllEntries(
  reader: FileSystemDirectoryReader,
): Promise<FileSystemEntry[]> {
  // readEntries는 한 번에 일부만 반환하므로 빌 때까지 반복한다.
  return new Promise((resolve, reject) => {
    const all: FileSystemEntry[] = [];
    const readBatch = () => {
      reader.readEntries((batch) => {
        if (batch.length === 0) {
          resolve(all);
        } else {
          all.push(...batch);
          readBatch();
        }
      }, reject);
    };
    readBatch();
  });
}

/** File 목록을 화면 표시용 LoadedImage(치수 포함)로 변환한다. */
export async function toLoadedImages(
  files: { file: File; path: string }[],
): Promise<LoadedImage[]> {
  return Promise.all(
    files.map(async ({ file, path }) => {
      const url = URL.createObjectURL(file);
      const { width, height } = await readImageSize(url);
      return {
        id: nextId(),
        name: file.name,
        path,
        url,
        file,
        width,
        height,
      };
    }),
  );
}

function readImageSize(url: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () =>
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => resolve({ width: 0, height: 0 });
    img.src = url;
  });
}
