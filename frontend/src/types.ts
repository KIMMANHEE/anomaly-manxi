export type RoiShape = "rect" | "polygon";

export interface Point {
  x: number;
  y: number;
}

export interface Roi {
  shape: RoiShape;
  x: number;
  y: number;
  width: number;
  height: number;
  points: Point[];
}

export interface LoadedImage {
  id: string;
  name: string;
  /** 폴더 드롭 시 상대 경로 (표시용) */
  path: string;
  /** 브라우저 표시용 object URL */
  url: string;
  /** 검출 요청에 보낼 원본 파일 */
  file: File;
  width: number;
  height: number;
}

export type ChatStage =
  | "await_region"
  | "roi_proposed"
  | "await_confirm"
  | "detected";

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface DefectMeasurements {
  width: number;
  height: number;
  length: number;
  area: number;
  diameter: number;
  perimeter: number;
  roundness: number;
  pixel_positions: Point[];
}

export interface Defect {
  id: number;
  type: string;
  confidence: number;
  measurements: DefectMeasurements;
}

export interface DetectResult {
  heatmap_data_url: string;
  heatmap_width: number;
  heatmap_height: number;
  defects: Defect[];
}

export const emptyRoi = (): Roi => ({
  shape: "rect",
  x: 0,
  y: 0,
  width: 0,
  height: 0,
  points: [],
});
