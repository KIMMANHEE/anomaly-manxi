import { create } from "zustand";
import type {
  ChatMessage,
  ChatStage,
  DetectResult,
  LoadedImage,
  Roi,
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

  pushMessage: (m: ChatMessage) => void;
  setStage: (s: ChatStage) => void;
  setBusy: (b: boolean) => void;

  // 대화/ROI/검출 초기화 (이미지 목록은 유지)
  resetSession: () => void;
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
      busy: false,
    }),
}));
