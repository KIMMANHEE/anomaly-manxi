import { useCallback, useEffect, useState } from "react";

/** 컨테이너 div의 실측 크기를 추적한다 (Konva Stage 크기 지정용).
 *
 * 콜백 ref를 사용해, 관측 대상 엘리먼트가 바뀌어도(예: 같은 컴포넌트가 조건부로 서로 다른
 * div를 렌더링) 항상 '현재 마운트된' 엘리먼트를 ResizeObserver로 다시 관측한다.
 * (RefObject + 1회성 effect는 처음 마운트된 div만 관측해서, div 교체 시 size가 0/이전 값으로
 *  남아 Stage가 안 그려지는 버그가 있었다 — ROI 뷰어의 placeholder↔뷰어 전환.)
 */
export function useSize<T extends HTMLElement = HTMLDivElement>() {
  const [el, setEl] = useState<T | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });

  const ref = useCallback((node: T | null) => setEl(node), []);

  useEffect(() => {
    if (!el) return;
    // ResizeObserver 콜백 전에도 즉시 한 번 측정(초기 깜빡임/0 방지)
    setSize({ width: el.clientWidth, height: el.clientHeight });
    const ro = new ResizeObserver((entries) => {
      const cr = entries[0].contentRect;
      setSize({ width: cr.width, height: cr.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);

  return { ref, size };
}
