import { useEffect, useState } from "react";

/** URL로부터 HTMLImageElement를 로드한다 (Konva 이미지 렌더링용). */
export function useHtmlImage(url: string | null): HTMLImageElement | null {
  const [img, setImg] = useState<HTMLImageElement | null>(null);

  useEffect(() => {
    if (!url) {
      setImg(null);
      return;
    }
    const el = new Image();
    el.crossOrigin = "anonymous";
    let active = true;
    el.onload = () => active && setImg(el);
    el.onerror = () => active && setImg(null);
    el.src = url;
    return () => {
      active = false;
    };
  }, [url]);

  return img;
}

/** 이미지를 stage 크기에 맞추는 scale/offset 계산 (contain). */
export function fitContain(
  imgW: number,
  imgH: number,
  stageW: number,
  stageH: number,
): { scale: number; x: number; y: number } {
  if (!imgW || !imgH || !stageW || !stageH) {
    return { scale: 1, x: 0, y: 0 };
  }
  const scale = Math.min(stageW / imgW, stageH / imgH);
  return {
    scale,
    x: (stageW - imgW * scale) / 2,
    y: (stageH - imgH * scale) / 2,
  };
}
