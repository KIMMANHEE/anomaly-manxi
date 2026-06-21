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
  fd.append("model", opts.model ?? "sam2");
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
