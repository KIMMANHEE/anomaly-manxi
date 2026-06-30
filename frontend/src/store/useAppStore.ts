import { create } from "zustand";
import type {
  ChatMessage,
  ChatStage,
  DetectModelInfo,
  DetectResult,
  LoadedImage,
  Roi,
  SegmentModelInfo,
  SegmentOp,
  SegmentRegion,
} from "../types";

export type ImageSlot = "inspection" | "training";

interface AppState {
  // 이미지 목록
  inspectionImages: LoadedImage[];
  trainingImages: LoadedImage[];
  selectedInspectionId: string | null;
  selectedTrainingId: string | null;

  // ROI / 검출
  roi: Roi | null;
  roiConfirmed: boolean;
  detect: DetectResult | null;
  selectedDefectId: number | null;

  // 다중 영역 세그먼트
  segments: SegmentRegion[];
  selectedSegmentId: number | null;

  // 세그멘테이션 모델 선택
  segModel: string;
  maxRegions: number;
  availableModels: SegmentModelInfo[];

  // 검출 모델 선택
  detectModel: string;
  availableDetectModels: DetectModelInfo[];

  // 모델별 라이브 파라미터 오버라이드 (model id → { paramId: value })
  segModelParams: Record<string, Record<string, unknown>>;
  detectModelParams: Record<string, Record<string, unknown>>;

  // 대화
  messages: ChatMessage[];
  stage: ChatStage;
  busy: boolean;

  // actions
  addImages: (slot: ImageSlot, imgs: LoadedImage[]) => void;
  selectImage: (slot: ImageSlot, id: string) => void;
  clearImages: (slot: ImageSlot) => void;

  setRoi: (roi: Roi | null) => void;
  setRoiConfirmed: (v: boolean) => void;
  setDetect: (d: DetectResult | null) => void;
  selectDefect: (id: number | null) => void;

  setSegments: (segs: SegmentRegion[]) => void;
  selectSegment: (id: number | null) => void;
  updateSegment: (id: number, patch: Partial<SegmentRegion>) => void;
  applySegmentOp: (op: SegmentOp) => void;

  setSegModel: (m: string) => void;
  setMaxRegions: (n: number) => void;
  setAvailableModels: (m: SegmentModelInfo[]) => void;
  setDetectModel: (m: string) => void;
  setAvailableDetectModels: (m: DetectModelInfo[]) => void;
  setSegParam: (model: string, key: string, value: unknown) => void;
  setDetectParam: (model: string, key: string, value: unknown) => void;
  resetSegParams: (model: string) => void;
  resetDetectParams: (model: string) => void;

  pushMessage: (m: ChatMessage) => void;
  setStage: (s: ChatStage) => void;
  setBusy: (b: boolean) => void;

  // 대화/ROI/검출 초기화 (이미지 목록은 유지)
  resetSession: () => void;
}

type ParamMap = Record<string, Record<string, unknown>>;

function loadParams(key: string): ParamMap {
  try {
    return JSON.parse(localStorage.getItem(key) || "{}") as ParamMap;
  } catch {
    return {};
  }
}

function saveParams(key: string, val: ParamMap): void {
  try {
    localStorage.setItem(key, JSON.stringify(val));
  } catch {
    /* localStorage 불가(프라이빗 모드 등) → 무시 */
  }
}

const INITIAL_GREETING: ChatMessage = {
  role: "assistant",
  content:
    "안녕하세요. 검사할 이미지를 좌측 상단에 드래그&드롭으로 올린 뒤, 검사할 영역을 알려 주세요. ROI 뷰어에 직접 박스를 그려도 됩니다.",
};

export const useAppStore = create<AppState>((set) => ({
  inspectionImages: [],
  trainingImages: [],
  selectedInspectionId: null,
  selectedTrainingId: null,

  roi: null,
  roiConfirmed: false,
  detect: null,
  selectedDefectId: null,

  segments: [],
  selectedSegmentId: null,

  segModel: "sam2_refiner_dl",
  maxRegions: 10,
  availableModels: [],

  detectModel: "efficient_ad",
  availableDetectModels: [],

  segModelParams: loadParams("segModelParams"),
  detectModelParams: loadParams("detectModelParams"),

  messages: [INITIAL_GREETING],
  stage: "await_region",
  busy: false,

  addImages: (slot, imgs) =>
    set((s) => {
      const key = slot === "inspection" ? "inspectionImages" : "trainingImages";
      const selKey =
        slot === "inspection" ? "selectedInspectionId" : "selectedTrainingId";
      const merged = [...s[key], ...imgs];
      const prevSel = s[selKey];
      return {
        [key]: merged,
        [selKey]: prevSel ?? imgs[0]?.id ?? null,
      } as Partial<AppState>;
    }),

  selectImage: (slot, id) =>
    set(
      slot === "inspection"
        ? { selectedInspectionId: id }
        : { selectedTrainingId: id },
    ),

  clearImages: (slot) =>
    set(
      slot === "inspection"
        ? { inspectionImages: [], selectedInspectionId: null }
        : { trainingImages: [], selectedTrainingId: null },
    ),

  setRoi: (roi) => set({ roi }),
  setRoiConfirmed: (v) => set({ roiConfirmed: v }),
  setDetect: (d) => set({ detect: d }),
  selectDefect: (id) => set({ selectedDefectId: id }),

  setSegments: (segs) => set({ segments: segs, selectedSegmentId: null }),
  selectSegment: (id) => set({ selectedSegmentId: id }),
  updateSegment: (id, patch) =>
    set((s) => ({
      segments: s.segments.map((seg) =>
        seg.id === id ? { ...seg, ...patch } : seg,
      ),
    })),
  setSegModel: (m) => set({ segModel: m }),
  setMaxRegions: (n) => set({ maxRegions: Math.max(1, Math.min(50, Math.round(n))) }),
  setAvailableModels: (m) => set({ availableModels: m }),
  setDetectModel: (m) => set({ detectModel: m }),
  setAvailableDetectModels: (m) => set({ availableDetectModels: m }),

  setSegParam: (model, key, value) =>
    set((s) => {
      const next = {
        ...s.segModelParams,
        [model]: { ...(s.segModelParams[model] ?? {}), [key]: value },
      };
      saveParams("segModelParams", next);
      return { segModelParams: next };
    }),
  setDetectParam: (model, key, value) =>
    set((s) => {
      const next = {
        ...s.detectModelParams,
        [model]: { ...(s.detectModelParams[model] ?? {}), [key]: value },
      };
      saveParams("detectModelParams", next);
      return { detectModelParams: next };
    }),
  resetSegParams: (model) =>
    set((s) => {
      const next = { ...s.segModelParams };
      delete next[model];
      saveParams("segModelParams", next);
      return { segModelParams: next };
    }),
  resetDetectParams: (model) =>
    set((s) => {
      const next = { ...s.detectModelParams };
      delete next[model];
      saveParams("detectModelParams", next);
      return { detectModelParams: next };
    }),

  applySegmentOp: (op) => {
    // 분할 파라미터 변경은 상태만 갱신(재분할은 RoiViewer effect가 수행)
    if (op.op === "set_model") {
      if (op.model) set({ segModel: op.model });
      return;
    }
    if (op.op === "resegment") {
      if (op.max_regions) set({ maxRegions: op.max_regions });
      return;
    }
    set((s) => ({
      segments: s.segments.map((seg) => {
        if (seg.id !== op.target_id) return seg;
        if (op.op === "rename") {
          return { ...seg, name: op.name ?? seg.name };
        }
        if (op.op === "reclassify") {
          return { ...seg, is_roi: op.is_roi ?? seg.is_roi };
        }
        // adjust: 중심 기준 스케일 + 평행이동
        const cx = seg.points.reduce((a, p) => a + p.x, 0) / seg.points.length;
        const cy = seg.points.reduce((a, p) => a + p.y, 0) / seg.points.length;
        const points = seg.points.map((p) => ({
          x: cx + (p.x - cx) * op.scale + op.dx,
          y: cy + (p.y - cy) * op.scale + op.dy,
        }));
        return { ...seg, points };
      }),
      selectedSegmentId: op.target_id,
    }));
  },

  pushMessage: (m) => set((s) => ({ messages: [...s.messages, m] })),
  setStage: (stage) => set({ stage }),
  setBusy: (busy) => set({ busy }),

  resetSession: () =>
    set({
      messages: [INITIAL_GREETING],
      stage: "await_region",
      roi: null,
      roiConfirmed: false,
      detect: null,
      selectedDefectId: null,
      segments: [],
      selectedSegmentId: null,
      busy: false,
    }),
}));
