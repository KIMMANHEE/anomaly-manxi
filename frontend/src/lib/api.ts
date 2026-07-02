import type {
  ChatStage,
  DetectModelInfo,
  DetectResult,
  Roi,
  SegmentModelInfo,
  SegmentOp,
  SegmentRegion,
} from "../types";

export interface ChatApiRequest {
  message: string;
  stage: ChatStage;
  image_width?: number;
  image_height?: number;
  rough_roi?: Roi | null;
}

export interface ChatApiResponse {
  reply: string;
  next_stage: ChatStage;
  proposed_roi: Roi | null;
  segment_op: SegmentOp | null;
}

export async function postChat(req: ChatApiRequest): Promise<ChatApiResponse> {
  const r = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!r.ok) throw new Error(`chat 실패: ${r.status}`);
  return r.json();
}

export interface RoiRefineResponse {
  refined_roi: Roi;
  note: string;
}

export async function postRoiRefine(
  rough_roi: Roi,
  image_width: number,
  image_height: number,
): Promise<RoiRefineResponse> {
  const r = await fetch("/api/roi/refine", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ rough_roi, image_width, image_height }),
  });
  if (!r.ok) throw new Error(`roi/refine 실패: ${r.status}`);
  return r.json();
}

export interface RoiAutoResponse {
  roi: Roi;
  note: string;
}

export async function postRoiAuto(
  image_width: number,
  image_height: number,
): Promise<RoiAutoResponse> {
  const r = await fetch("/api/roi/auto", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_width, image_height }),
  });
  if (!r.ok) throw new Error(`roi/auto 실패: ${r.status}`);
  return r.json();
}

export interface SegmentApiResponse {
  segments: SegmentRegion[];
  note: string;
  model: string;
  model_label: string;
  fallback: boolean;
}

export async function getSegmentModels(): Promise<SegmentModelInfo[]> {
  const r = await fetch("/api/segment/models");
  if (!r.ok) throw new Error(`segment/models 실패: ${r.status}`);
  return r.json();
}

export interface SegmentOptions {
  model?: string;
  maxRegions?: number;
  params?: Record<string, unknown>;
}

export async function postSegment(
  file: File,
  opts: SegmentOptions = {},
): Promise<SegmentApiResponse> {
  const fd = new FormData();
  fd.append("image", file, file.name);
  fd.append("model", opts.model ?? "sam2_refiner");
  fd.append("max_regions", String(opts.maxRegions ?? 10));
  if (opts.params) fd.append("params", JSON.stringify(opts.params));
  const r = await fetch("/api/segment", { method: "POST", body: fd });
  if (!r.ok) throw new Error(`segment 실패: ${r.status}`);
  return r.json();
}

export interface SettingsResponse {
  values: Record<string, string | null>;
  segment_models: SegmentModelInfo[];
  detect_models: DetectModelInfo[];
}

export async function getSettings(): Promise<SettingsResponse> {
  const r = await fetch("/api/settings");
  if (!r.ok) throw new Error(`settings 조회 실패: ${r.status}`);
  return r.json();
}

export async function postSettings(
  values: Record<string, string>,
): Promise<SettingsResponse> {
  const r = await fetch("/api/settings", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ values }),
  });
  if (!r.ok) throw new Error(`settings 적용 실패: ${r.status}`);
  return r.json();
}

export async function getDetectModels(): Promise<DetectModelInfo[]> {
  const r = await fetch("/api/detect/models");
  if (!r.ok) throw new Error(`detect/models 실패: ${r.status}`);
  return r.json();
}

export async function postDetect(
  file: File,
  roi: Roi,
  model?: string,
  params?: Record<string, unknown>,
): Promise<DetectResult> {
  const fd = new FormData();
  fd.append("image", file, file.name);
  fd.append("roi", JSON.stringify(roi));
  if (model) fd.append("model", model);
  if (params) fd.append("params", JSON.stringify(params));
  const r = await fetch("/api/detect", { method: "POST", body: fd });
  if (!r.ok) throw new Error(`detect 실패: ${r.status}`);
  return r.json();
}

// ---------- Subpixel 연산(/api/subpixel) ----------
export interface SubpixelOp {
  id: string;
  label: string;
}

export interface SubpixelResult {
  data_url: string;
  width: number;
  height: number;
  op: string;
  min_pct: number;
  max_pct: number;
  vmin: number;
  vmax: number;
  elapsed_ms: number;
}

export async function getSubpixelOps(): Promise<{ ops: SubpixelOp[]; default: string }> {
  const r = await fetch("/api/subpixel/ops");
  if (!r.ok) throw new Error(`subpixel/ops 실패: ${r.status}`);
  return r.json();
}

export async function computeSubpixel(
  file: File,
  op: string,
  minPct = 0,
  maxPct = 100,
): Promise<SubpixelResult> {
  const fd = new FormData();
  fd.append("image", file, file.name);
  fd.append("op", op);
  fd.append("min_pct", String(minPct));
  fd.append("max_pct", String(maxPct));
  const r = await fetch("/api/subpixel", { method: "POST", body: fd });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(detail.detail || `subpixel 실패: ${r.status}`);
  }
  return r.json();
}

// ---------- 학습 콘솔(/api/train) ----------
export type TrainEngine = "efficient_ad" | "sam2_refiner";

export interface TrainStartParams {
  engine?: TrainEngine;
  out: string;
  device?: string | null;
  // --- EfficientAD 전용 ---
  normal_dir?: string;
  val_normal_dir?: string | null;
  imagenet_dir?: string;
  teacher_dir?: string | null;
  model_size?: "small" | "medium";
  image_size?: number;
  iterations?: number;
  lr?: number;
  weight_decay?: number;
  quantile_a?: number;
  quantile_b?: number;
  padding?: boolean;
  pad_maps?: boolean;
  // --- SAM2Refiner 전용 ---
  image_dir?: string;
  mask_dir?: string;
  modules?: string;
  epochs?: number;
  sam2_lr?: number;
  accum?: number;
  init_from?: string | null;
  max_pairs?: number | null;
  log_every?: number;
}

export interface TrainMetric {
  step: number;
  loss: number;
  // EfficientAD 지표
  st?: number;
  ae?: number;
  stae?: number;
  lr?: number;
  // SAM2Refiner 지표
  epoch?: number;
}

export interface TrainStatus {
  state: string;
  engine?: TrainEngine;
  phase: string;
  step: number;
  total: number;
  progress: number;
  metrics: TrainMetric[];
  out_path: string | null;
  error: string | null;
  elapsed_sec: number | null;
  params: Record<string, unknown>;
  available: boolean;
  unavailable_reason: string | null;
}

export interface DatasetListing {
  path: string;
  exists: boolean;
  dirs: string[];
  image_count: number;
  thumbnails: string[];
}

export async function listDatasets(path: string): Promise<DatasetListing> {
  const r = await fetch(`/api/train/datasets?path=${encodeURIComponent(path)}`);
  if (!r.ok) throw new Error(`datasets 조회 실패: ${r.status}`);
  return r.json();
}

export async function getTrainStatus(): Promise<TrainStatus> {
  const r = await fetch("/api/train/status");
  if (!r.ok) throw new Error(`train/status 실패: ${r.status}`);
  return r.json();
}

export async function startTrain(params: TrainStartParams): Promise<TrainStatus> {
  const r = await fetch("/api/train/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(detail.detail || `train/start 실패: ${r.status}`);
  }
  return r.json();
}

async function trainControl(ep: "pause" | "resume" | "stop"): Promise<TrainStatus> {
  const r = await fetch(`/api/train/${ep}`, { method: "POST" });
  if (!r.ok) throw new Error(`train/${ep} 실패: ${r.status}`);
  return r.json();
}
export const pauseTrain = () => trainControl("pause");
export const resumeTrain = () => trainControl("resume");
export const stopTrain = () => trainControl("stop");

export async function applyTrainedModel(): Promise<{ applied: string; engine?: TrainEngine }> {
  const r = await fetch("/api/train/apply", { method: "POST" });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(detail.detail || `train/apply 실패: ${r.status}`);
  }
  return r.json();
}
