import type {
  ChatStage,
  DetectResult,
  Roi,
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
}

export async function postSegment(
  image_width: number,
  image_height: number,
): Promise<SegmentApiResponse> {
  const r = await fetch("/api/segment", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ image_width, image_height }),
  });
  if (!r.ok) throw new Error(`segment 실패: ${r.status}`);
  return r.json();
}

export async function postDetect(file: File, roi: Roi): Promise<DetectResult> {
  const fd = new FormData();
  fd.append("image", file, file.name);
  fd.append("roi", JSON.stringify(roi));
  const r = await fetch("/api/detect", { method: "POST", body: fd });
  if (!r.ok) throw new Error(`detect 실패: ${r.status}`);
  return r.json();
}
