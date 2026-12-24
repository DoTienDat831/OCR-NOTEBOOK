export type ThemeMode =
  | "mint-gold-light"
  | "mint-gold"
  | "lavender"
  | "lavender-dark"
  | "light"
  | "dark";

export interface ThemeOption {
  id: ThemeMode;
  label: string;
}

export const THEME_OPTIONS: ThemeOption[] = [
  {
    id: "mint-gold",
    label: "Mint Gold - Dark",
  },
  {
    id: "mint-gold-light",
    label: "Mint Gold - Light",
  },
  {
    id: "lavender",
    label: "Lavender - Light",
  },
  {
    id: "lavender-dark",
    label: "Lavender · Dark",
  },
  {
    id: "light",
    label: "Classic - Light",
  },
  {
    id: "dark",
    label: "Classic - Dark",
  },
];

export type OcrLanguage = "ja";

export type ModelLangGroup = "jap";

export interface OcrModelInfo {
  id: string;
  name: string;
  arch?: "crnn" | "svtr" | "svtr_vn" | "manga_ocr" | string;
  lang_key: ModelLangGroup;
  onnx_file: string;
  charset_file: string;
  img_height: number;
  max_width: number;
  line_level: boolean;
  size_mb: number;
  is_default: boolean;
}

export interface ModelsCatalog {
  models: Record<ModelLangGroup, OcrModelInfo[]>;
  defaults: Record<ModelLangGroup, string | null>;
  craft_jap_available?: boolean;
  dbnet_novel_available?: boolean;
}

export function languageToModelGroup(_lang?: OcrLanguage): ModelLangGroup {
  return "jap";
}

export type ScanMode = "craft_jap" | "dbnet_novel" | "yolo_manga" | (string & {});

export interface ScanModeOption {
  value: ScanMode;
  label: string;
  shortLabel: string;
  description: string;
}

// Danh sách thuật toán Text Detection hiển thị trên thanh chọn (thêm thuật toán mới tại đây)
export const SCAN_MODE_OPTIONS: ScanModeOption[] = [
  {
    value: "craft_jap",
    label: "CRAFT JAP (Tiếng Nhật · Katakana nhỏ & Game UI)",
    shortLabel: "CRAFT JAP",
    description: "CRAFT fine-tune chuyên biệt cho tiếng Nhật, tối ưu nhận diện Katakana nhỏ, dấu trường âm ー và chữ sáng trên nền Game/VN phức tạp.",
  },
  {
    value: "dbnet_novel",
    label: "DBNet Novel (Chữ dọc tiếng Nhật · Lọc Furigana)",
    shortLabel: "DBNet Novel",
    description: "Phát hiện từng cột chữ dọc Light Novel / sách tiếng Nhật, tự động lọc Furigana, gom mảnh cột dọc và sắp xếp thứ tự đọc Phải → Trái.",
  },
  {
    value: "yolo_manga",
    label: "YOLO11 Manga Balloon (Khung thoại Manga)",
    shortLabel: "YOLO Manga",
    description: "Bắt nguyên khối bong bóng thoại manga (kể cả nhiều cột dọc, đọc Phải → Trái), tối ưu khi kết hợp với MangaOCR 2D.",
  },
];

export interface ScreenRegion {
  x: number;
  y: number;
  width: number;
  height: number;
  scaleFactor: number;
}

export interface RawDetectedBox {
  id: string;
  index: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DetectedBox {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  text: string;
  confidence: number;
}

export interface ProcessingStage {
  key: string;
  label: string;
  imageDataUrl: string;
  description?: string;
}

export interface ClassicalCvMetrics {
  enabled: boolean;
  sharpnessBefore: number;
  sharpnessAfter: number;
  unsharpAmount: number;
  elapsedMs: number;
}

export interface ScanResult {
  id: string;
  timestamp: string;
  language: OcrLanguage;
  scanMode: ScanMode;
  region: ScreenRegion;
  imageWidth: number;
  imageHeight: number;
  imageDataUrl?: string;
  stages?: ProcessingStage[];
  cvStages?: ProcessingStage[];
  cvMetrics?: ClassicalCvMetrics;
  elapsedMs: number;
  boxes: DetectedBox[];
  detectedBoxes: RawDetectedBox[];
  source?: "screen" | "upload";
  fileName?: string;
  ocrEngine?: string;
}

export type UiMode = "simple" | "advanced";

export type SimplePresetId = "manga" | "novel" | "document" | "handwriting" | "game_vn";

export interface SimplePresetOption {
  id: SimplePresetId;
  label: string;
  description: string;
  scanMode: ScanMode;
  language: OcrLanguage;
  modelGroup: ModelLangGroup;
  modelId: string;
}

export const SIMPLE_PRESET_OPTIONS: SimplePresetOption[] = [
  {
    id: "manga",
    label: "Dịch Manga",
    description: "Detect: YOLO Manga · Model: manga_ocr_onnx",
    scanMode: "yolo_manga",
    language: "ja",
    modelGroup: "jap",
    modelId: "manga_ocr_onnx",
  },
  {
    id: "novel",
    label: "Light Novel dọc",
    description: "Detect: DBNet Novel · Model: manga_ocr_onnx",
    scanMode: "dbnet_novel",
    language: "ja",
    modelGroup: "jap",
    modelId: "manga_ocr_onnx",
  },
  {
    id: "document",
    label: "Chụp tài liệu",
    description: "Detect: CRAFT JAP · Model: SVTRv2 Hybrid",
    scanMode: "craft_jap",
    language: "ja",
    modelGroup: "jap",
    modelId: "svtrv2_hybrid",
  },
  {
    id: "handwriting",
    label: "Chữ viết tay",
    description: "Detect: CRAFT JAP · Model: SVTRv2 Hybrid",
    scanMode: "craft_jap",
    language: "ja",
    modelGroup: "jap",
    modelId: "svtrv2_hybrid",
  },
  {
    id: "game_vn",
    label: "Game và VN",
    description: "Detect: CRAFT JAP · Model: SVTRv2 Hybrid",
    scanMode: "craft_jap",
    language: "ja",
    modelGroup: "jap",
    modelId: "svtrv2_hybrid",
  },
];

export interface AppSettings {
  backendUrl: string;
  language: OcrLanguage;
  scanMode: ScanMode;
  minConfidence: number;
  hideMainOnCapture: boolean;
  includeStages: boolean;
  runOcr: boolean;
  coarseToFine: boolean;
  classicalCv: boolean;
  autoCorrect: boolean;
  uiMode: UiMode;
  simplePreset: SimplePresetId;
  modelsByLanguage: Partial<Record<ModelLangGroup, string>>;
}

export type BackendStatus = "checking" | "online" | "offline";

export interface SvtrInspectStep {
  step: number;
  token: string;
  isBlank: boolean;
  isDuplicate: boolean;
  isEmitted: boolean;
  prob: number;
  secondToken: string;
  secondProb: number;
}

export interface SvtrInspectItem {
  id: string;
  index: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  origWidth: number;
  origHeight: number;
  rotatedVertical: boolean;
  bgMedian: number;
  isDarkBg: boolean;
  usedInvert: boolean;
  usedFallback: boolean;
  tensorChannels: number;
  tensorHeight: number;
  tensorWidth: number;
  tSteps: number;
  text: string;
  confidence: number;
  cropDataUrl: string;
  preprocessedDataUrl: string;
  timelineOverlayDataUrl: string;
  steps: SvtrInspectStep[];
}

export interface SvtrInspectResult {
  modelId: string;
  vocabSize: number;
  imgHeight: number;
  maxWidth: number;
  elapsedMs: number;
  items: SvtrInspectItem[];
}
