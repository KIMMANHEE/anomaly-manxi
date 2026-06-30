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
  pixel_positions: Point[];
}

export interface Defect {
  id: number;
  type: string;
  confidence: number;
  measurements: DefectMeasurements;
}

/** 검출 판정 진단(EfficientAD 등 실엔진). "히트맵 빨간데 0건"의 단계별 카운트. */
export interface DetectDiagnostics {
  mask_source: string; // "pred_mask" | "threshold"
  threshold?: number | null;
  flagged_px: number; // 이상 표시 픽셀(ROI 전, 전체)
  roi_px: number;
  report_px: number; // ROI ∩ 이상
  components_found: number;
  components_kept: number; // = 보고된 결함 수
  amap_max?: number | null;
  amap_mean?: number | null;
  image_px: number;
}

export interface DetectResult {
  heatmap_data_url: string;
  heatmap_width: number;
  heatmap_height: number;
  defects: Defect[];
  note?: string;
  model?: string;
  model_label?: string;
  fallback?: boolean;
  diagnostics?: DetectDiagnostics | null;
}

/** 모델 튜닝 파라미터 1개의 스키마(백엔드와 동형). 프런트가 그대로 컨트롤로 렌더. */
export interface ModelParameter {
  id: string;
  label: string;
  type: "number" | "select" | "checkbox" | "text";
  scope: "live" | "reload" | "train";
  group: string;
  default: number | string | boolean | null;
  min?: number | null;
  max?: number | null;
  step?: number | null;
  options: Array<{ label: string; value: string | number }>;
  unit: string;
  description: string;
  effect: string;
}

/** 검출 모델 메타데이터(드롭다운 + 설명용) — SegmentModelInfo와 동일 형태 */
export interface DetectModelInfo {
  id: string;
  label: string;
  status: "implemented" | "planned";
  available: boolean;
  features: string;
  use_cases: string;
  expected_effects: string;
  parameters: ModelParameter[];
  unavailable_reason?: string | null;
}

/** 자동 분할된 한 영역. 이름/ROI여부는 사용자가 부여한다. */
export interface SegmentRegion {
  id: number;
  name: string;
  is_roi: boolean;
  points: Point[];
  color: string;
}

/** 세그멘테이션 모델 메타데이터(드롭다운 + 채팅 설명용) */
export interface SegmentModelInfo {
  id: string;
  label: string;
  status: "implemented" | "planned";
  available: boolean;
  features: string;
  use_cases: string;
  expected_effects: string;
  parameters: ModelParameter[];
  unavailable_reason?: string | null;
}

/** 채팅으로 지시한 세그먼트 조작(백엔드 파싱 결과) */
export interface SegmentOp {
  target_id: number;
  op: "adjust" | "rename" | "reclassify" | "resegment" | "set_model";
  dx: number;
  dy: number;
  scale: number;
  name: string | null;
  is_roi: boolean | null;
  max_regions: number | null;
  model: string | null;
}

export const emptyRoi = (): Roi => ({
  shape: "rect",
  x: 0,
  y: 0,
  width: 0,
  height: 0,
  points: [],
});

/** 분할 모델 드롭다운의 프런트 전용 항목: 백엔드 분할 대신 전체 이미지 Rect를 ROI로 둔다. */
export const ALL_MODEL = "all";

/** 이미지 전체를 덮는 사각형 ROI 세그먼트 1개(네 모서리). 모서리는 마우스로 편집 가능. */
export const fullImageRoiSegments = (
  width: number,
  height: number,
): SegmentRegion[] => [
  {
    id: 1,
    name: "전체 이미지",
    is_roi: true,
    color: "#38bdf8",
    points: [
      { x: 0, y: 0 },
      { x: width, y: 0 },
      { x: width, y: height },
      { x: 0, y: height },
    ],
  },
];
