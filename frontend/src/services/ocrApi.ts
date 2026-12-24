import type {
  ClassicalCvMetrics,
  DetectedBox,
  ModelsCatalog,
  OcrLanguage,
  ProcessingStage,
  RawDetectedBox,
  ScanMode,
  ScanResult,
  ScreenRegion,
  SvtrInspectResult,
} from "../types/ocr";

export function sortBoxesByScanMode(
  boxes: DetectedBox[],
  scanMode: ScanMode = "craft_jap"
): DetectedBox[] {
  const copy = [...boxes];
  // YOLO Manga & DBNet Novel đã được backend sắp xếp đúng thứ tự đọc Phải -> Trái
  if (scanMode === "yolo_manga" || scanMode === "dbnet_novel") {
    return copy;
  }
  // Sắp xếp theo thứ tự đọc Trên -> Dưới, Trái -> Phải, gom các box cùng hàng
  return copy.sort((a, b) => {
    const aCy = (a.y1 + a.y2) / 2;
    const bCy = (b.y1 + b.y2) / 2;
    const avgH = Math.max(10, ((a.y2 - a.y1) + (b.y2 - b.y1)) / 2);
    if (Math.abs(aCy - bCy) > avgH * 0.55) {
      return aCy - bCy;
    }
    return a.x1 - b.x1;
  });
}

export async function checkBackendHealth(baseUrl: string): Promise<boolean> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 2000);
  try {
    const res = await fetch(`${cleanUrl}/health`, {
      method: "GET",
      signal: controller.signal,
    });
    return res.ok;
  } catch {
    return false;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function fetchAvailableModels(baseUrl: string): Promise<ModelsCatalog | null> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), 3000);
  try {
    const res = await fetch(`${cleanUrl}/api/models`, {
      method: "GET",
      signal: controller.signal,
    });
    if (!res.ok) return null;
    const data = await res.json();
    return {
      models: {
        jap: Array.isArray(data?.models?.jap) ? data.models.jap : [],
      },
      defaults: {
        jap: data?.defaults?.jap ?? null,
      },
      craft_jap_available: Boolean(data?.craft_jap_available),
      dbnet_novel_available: Boolean(data?.dbnet_novel_available),
    };
  } catch {
    return null;
  } finally {
    window.clearTimeout(timer);
  }
}

interface BackendDetectResponse {
  boxes: Array<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
    text?: string;
    confidence?: number;
  }>;
  detected_boxes?: Array<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  }>;
  image_width?: number;
  image_height?: number;
  image_base64?: string;
  stages?: Array<{
    key: string;
    label: string;
    image_base64: string;
    description?: string;
  }>;
  cv_stages?: Array<{
    key: string;
    label: string;
    image_base64: string;
    description?: string;
  }>;
  cv_metrics?: {
    enabled?: boolean;
    sharpness_before?: number;
    sharpness_after?: number;
    unsharp_amount?: number;
    elapsed_ms?: number;
  };
  elapsed_ms?: number;
  ocr_engine?: string;
}

function mapRawDetectedBoxes(
  raw?: BackendDetectResponse["detected_boxes"],
  fallbackBoxes?: BackendDetectResponse["boxes"]
): RawDetectedBox[] {
  const src = raw && raw.length > 0 ? raw : fallbackBoxes ?? [];
  const now = Date.now();
  return src.map((b, idx) => ({
    id: `det-${now}-${idx}`,
    index: idx + 1,
    x1: b.x1,
    y1: b.y1,
    x2: b.x2,
    y2: b.y2,
  }));
}

function mapStages(raw?: BackendDetectResponse["stages"]): ProcessingStage[] {
  if (!raw || raw.length === 0) return [];
  return raw.map((s) => ({
    key: s.key,
    label: s.label,
    imageDataUrl: `data:image/png;base64,${s.image_base64}`,
    description: s.description,
  }));
}

function mapCvMetrics(
  raw?: BackendDetectResponse["cv_metrics"]
): ClassicalCvMetrics | undefined {
  if (!raw) return undefined;
  return {
    enabled: Boolean(raw.enabled),
    sharpnessBefore: Number(raw.sharpness_before ?? 0),
    sharpnessAfter: Number(raw.sharpness_after ?? 0),
    unsharpAmount: Number(raw.unsharp_amount ?? 0),
    elapsedMs: Number(raw.elapsed_ms ?? 0),
  };
}

export async function detectScreenRegion(
  baseUrl: string,
  region: ScreenRegion,
  language: OcrLanguage,
  scanMode: ScanMode,
  minConfidence: number,
  includeStages = true,
  runOcr = true,
  modelName?: string,
  coarseToFine = false,
  classicalCv = false,
  autoCorrect = true
): Promise<ScanResult> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/detect-region`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      x: Math.round(region.x),
      y: Math.round(region.y),
      width: Math.round(region.width),
      height: Math.round(region.height),
      language,
      model_name: modelName || undefined,
      scan_mode: scanMode,
      min_confidence: minConfidence,
      include_stages: includeStages,
      run_ocr: runOcr,
      coarse_to_fine: coarseToFine,
      classical_cv: classicalCv,
      auto_correct: autoCorrect,
    }),
  });

  if (!res.ok) {
    throw new Error(`Backend trả về mã lỗi ${res.status}`);
  }

  const data = (await res.json()) as BackendDetectResponse;
  const rawBoxes: DetectedBox[] = (data.boxes ?? []).map((b, idx) => ({
    id: `box-${Date.now()}-${idx}`,
    x1: b.x1,
    y1: b.y1,
    x2: b.x2,
    y2: b.y2,
    text: b.text ?? "",
    confidence: typeof b.confidence === "number" ? b.confidence : 1,
  }));

  return {
    id: `scan-${Date.now()}`,
    timestamp: new Date().toLocaleTimeString("vi-VN", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    }),
    language,
    scanMode,
    region,
    imageWidth: data.image_width ?? Math.round(region.width),
    imageHeight: data.image_height ?? Math.round(region.height),
    imageDataUrl: data.image_base64
      ? `data:image/png;base64,${data.image_base64}`
      : undefined,
    stages: mapStages(data.stages),
    cvStages: mapStages(data.cv_stages),
    cvMetrics: mapCvMetrics(data.cv_metrics),
    elapsedMs: data.elapsed_ms ?? 0,
    boxes: sortBoxesByScanMode(rawBoxes, scanMode),
    detectedBoxes: mapRawDetectedBoxes(data.detected_boxes, data.boxes),
    source: "screen",
    ocrEngine: data.ocr_engine,
  };
}

export function readImageFileMetadata(
  file: File
): Promise<{ dataUrl: string; width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Không đọc được file ảnh"));
    reader.onload = () => {
      const dataUrl = String(reader.result ?? "");
      const img = new Image();
      img.onerror = () => reject(new Error("Định dạng ảnh không hợp lệ"));
      img.onload = () =>
        resolve({
          dataUrl,
          width: img.naturalWidth,
          height: img.naturalHeight,
        });
      img.src = dataUrl;
    };
    reader.readAsDataURL(file);
  });
}

export async function detectUploadedImage(
  baseUrl: string,
  file: File,
  meta: { dataUrl: string; width: number; height: number },
  language: OcrLanguage,
  scanMode: ScanMode,
  minConfidence: number,
  includeStages = true,
  runOcr = true,
  modelName?: string,
  coarseToFine = false,
  classicalCv = false,
  autoCorrect = true
): Promise<ScanResult> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/detect-image`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: meta.dataUrl,
      language,
      model_name: modelName || undefined,
      scan_mode: scanMode,
      min_confidence: minConfidence,
      include_stages: includeStages,
      run_ocr: runOcr,
      coarse_to_fine: coarseToFine,
      classical_cv: classicalCv,
      auto_correct: autoCorrect,
    }),
  });

  if (!res.ok) {
    throw new Error(`Backend trả về mã lỗi ${res.status}`);
  }

  const data = (await res.json()) as BackendDetectResponse;
  const rawBoxes: DetectedBox[] = (data.boxes ?? []).map((b, idx) => ({
    id: `box-${Date.now()}-${idx}`,
    x1: b.x1,
    y1: b.y1,
    x2: b.x2,
    y2: b.y2,
    text: b.text ?? "",
    confidence: typeof b.confidence === "number" ? b.confidence : 1,
  }));

  return {
    id: `upload-${Date.now()}`,
    timestamp: new Date().toLocaleTimeString("vi-VN", {
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    }),
    language,
    scanMode,
    region: {
      x: 0,
      y: 0,
      width: data.image_width ?? meta.width,
      height: data.image_height ?? meta.height,
      scaleFactor: 1,
    },
    imageWidth: data.image_width ?? meta.width,
    imageHeight: data.image_height ?? meta.height,
    imageDataUrl: data.image_base64
      ? `data:image/png;base64,${data.image_base64}`
      : meta.dataUrl,
    stages: mapStages(data.stages),
    cvStages: mapStages(data.cv_stages),
    cvMetrics: mapCvMetrics(data.cv_metrics),
    elapsedMs: data.elapsed_ms ?? 0,
    boxes: sortBoxesByScanMode(rawBoxes, scanMode),
    detectedBoxes: mapRawDetectedBoxes(data.detected_boxes, data.boxes),
    source: "upload",
    fileName: file.name,
    ocrEngine: data.ocr_engine,
  };
}

export async function detectImageFromDataUrl(
  baseUrl: string,
  imageDataUrl: string,
  language: OcrLanguage,
  scanMode: ScanMode,
  minConfidence: number,
  includeStages: boolean,
  runOcr = true,
  modelName?: string,
  coarseToFine = false,
  classicalCv = false,
  autoCorrect = true
): Promise<{
  boxes: DetectedBox[];
  detectedBoxes: RawDetectedBox[];
  stages: ProcessingStage[];
  cvStages: ProcessingStage[];
  cvMetrics?: ClassicalCvMetrics;
  elapsedMs: number;
  ocrEngine?: string;
  imageWidth?: number;
  imageHeight?: number;
}> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/detect-image`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageDataUrl,
      language,
      model_name: modelName || undefined,
      scan_mode: scanMode,
      min_confidence: minConfidence,
      include_stages: includeStages,
      run_ocr: runOcr,
      coarse_to_fine: coarseToFine,
      classical_cv: classicalCv,
      auto_correct: autoCorrect,
    }),
  });

  if (!res.ok) {
    throw new Error(`Backend trả về mã lỗi ${res.status}`);
  }

  const data = (await res.json()) as BackendDetectResponse;
  const rawBoxes: DetectedBox[] = (data.boxes ?? []).map((b, idx) => ({
    id: `box-${Date.now()}-${idx}`,
    x1: b.x1,
    y1: b.y1,
    x2: b.x2,
    y2: b.y2,
    text: b.text ?? "",
    confidence: typeof b.confidence === "number" ? b.confidence : 1,
  }));

  return {
    boxes: sortBoxesByScanMode(rawBoxes, scanMode),
    detectedBoxes: mapRawDetectedBoxes(data.detected_boxes, data.boxes),
    stages: mapStages(data.stages),
    cvStages: mapStages(data.cv_stages),
    cvMetrics: mapCvMetrics(data.cv_metrics),
    elapsedMs: data.elapsed_ms ?? 0,
    ocrEngine: data.ocr_engine,
    imageWidth: data.image_width,
    imageHeight: data.image_height,
  };
}

export function cropImageRegionToBase64(
  imageDataUrl: string,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onerror = () => reject(new Error("Không tải được ảnh để cắt vùng chọn."));
    img.onload = () => {
      const rx1 = Math.max(0, Math.min(img.naturalWidth, Math.round(Math.min(x1, x2))));
      const ry1 = Math.max(0, Math.min(img.naturalHeight, Math.round(Math.min(y1, y2))));
      const rx2 = Math.max(0, Math.min(img.naturalWidth, Math.round(Math.max(x1, x2))));
      const ry2 = Math.max(0, Math.min(img.naturalHeight, Math.round(Math.max(y1, y2))));
      const w = rx2 - rx1;
      const h = ry2 - ry1;
      if (w < 4 || h < 4) {
        reject(new Error("Vùng chọn quá nhỏ."));
        return;
      }
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("Không khởi tạo được canvas cắt ảnh."));
        return;
      }
      ctx.drawImage(img, rx1, ry1, w, h, 0, 0, w, h);
      resolve(canvas.toDataURL("image/png"));
    };
    img.src = imageDataUrl;
  });
}

export interface ManualCropOcrResult {
  text: string;
  confidence: number;
  elapsedMs: number;
  ocrEngine?: string;
}

export async function recognizeManualCrop(
  baseUrl: string,
  imageDataUrl: string,
  box: { x1: number; y1: number; x2: number; y2: number },
  language: OcrLanguage,
  scanMode: ScanMode,
  modelName?: string,
  classicalCv = false,
  autoCorrect = true
): Promise<ManualCropOcrResult> {
  const croppedDataUrl = await cropImageRegionToBase64(
    imageDataUrl,
    box.x1,
    box.y1,
    box.x2,
    box.y2
  );
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/ocr-crop`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: croppedDataUrl,
      language,
      model_name: modelName || undefined,
      scan_mode: scanMode,
      classical_cv: classicalCv,
      auto_correct: autoCorrect,
    }),
  });
  if (!res.ok) {
    throw new Error(`Backend trả về mã lỗi ${res.status}`);
  }
  const data = await res.json();
  return {
    text: String(data?.text ?? ""),
    confidence: typeof data?.confidence === "number" ? data.confidence : 0,
    elapsedMs: typeof data?.elapsed_ms === "number" ? data.elapsed_ms : 0,
    ocrEngine: typeof data?.ocr_engine === "string" ? data.ocr_engine : undefined,
  };
}

export async function rerecognizeExistingBoxes(
  baseUrl: string,
  imageDataUrl: string,
  boxes: Array<{ id: string; x1: number; y1: number; x2: number; y2: number }>,
  language: OcrLanguage,
  scanMode: ScanMode,
  modelName?: string,
  coarseToFine = false,
  classicalCv = false,
  minConfidence = 0.0,
  autoCorrect = true
): Promise<{
  boxes: DetectedBox[];
  cvStages: ProcessingStage[];
  cvMetrics?: ClassicalCvMetrics;
  elapsedMs: number;
  ocrEngine?: string;
}> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/rerecognize-boxes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageDataUrl,
      boxes: boxes.map((b) => ({
        id: b.id,
        x1: Math.round(b.x1),
        y1: Math.round(b.y1),
        x2: Math.round(b.x2),
        y2: Math.round(b.y2),
      })),
      language,
      model_name: modelName || undefined,
      scan_mode: scanMode,
      min_confidence: minConfidence,
      coarse_to_fine: coarseToFine,
      classical_cv: classicalCv,
      auto_correct: autoCorrect,
    }),
  });
  if (!res.ok) {
    throw new Error(`Backend trả về mã lỗi ${res.status}`);
  }
  const data = await res.json();
  const updatedBoxes: DetectedBox[] = (data?.boxes ?? []).map((b: any, idx: number) => ({
    id: String(b.id ?? boxes[idx]?.id ?? `box-${Date.now()}-${idx}`),
    x1: Number(b.x1),
    y1: Number(b.y1),
    x2: Number(b.x2),
    y2: Number(b.y2),
    text: String(b.text ?? ""),
    confidence: typeof b.confidence === "number" ? b.confidence : 0,
  }));
  return {
    boxes: updatedBoxes,
    cvStages: mapStages(data?.cv_stages),
    cvMetrics: mapCvMetrics(data?.cv_metrics),
    elapsedMs: typeof data?.elapsed_ms === "number" ? data.elapsed_ms : 0,
    ocrEngine: typeof data?.ocr_engine === "string" ? data.ocr_engine : undefined,
  };
}

export async function inspectSvtrBoxes(
  baseUrl: string,
  imageDataUrl: string,
  boxes: Array<{ id: string; x1: number; y1: number; x2: number; y2: number }>,
  scanMode: ScanMode = "craft_jap",
  modelName: string = "svtrv2_ja_vn_finetuned"
): Promise<SvtrInspectResult> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/inspect-svtr`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      image_base64: imageDataUrl,
      boxes: boxes.map((b) => ({
        id: b.id,
        x1: Math.round(b.x1),
        y1: Math.round(b.y1),
        x2: Math.round(b.x2),
        y2: Math.round(b.y2),
      })),
      model_name: modelName,
      scan_mode: scanMode,
    }),
  });
  if (!res.ok) {
    let msg = `Backend trả về mã lỗi ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  const data = await res.json();
  return {
    modelId: String(data?.model_id ?? modelName),
    vocabSize: Number(data?.vocab_size ?? 0),
    imgHeight: Number(data?.img_height ?? 0),
    maxWidth: Number(data?.max_width ?? 0),
    elapsedMs: Number(data?.elapsed_ms ?? 0),
    items: (data?.items ?? []).map((it: any) => ({
      id: String(it.id ?? ""),
      index: Number(it.index ?? 0),
      x1: Number(it.x1 ?? 0),
      y1: Number(it.y1 ?? 0),
      x2: Number(it.x2 ?? 0),
      y2: Number(it.y2 ?? 0),
      origWidth: Number(it.orig_width ?? 0),
      origHeight: Number(it.orig_height ?? 0),
      rotatedVertical: Boolean(it.rotated_vertical),
      bgMedian: Number(it.bg_median ?? 0),
      isDarkBg: Boolean(it.is_dark_bg),
      usedInvert: Boolean(it.used_invert),
      usedFallback: Boolean(it.used_fallback),
      tensorChannels: Number(it.tensor_channels ?? 1),
      tensorHeight: Number(it.tensor_height ?? 0),
      tensorWidth: Number(it.tensor_width ?? 0),
      tSteps: Number(it.t_steps ?? 0),
      text: String(it.text ?? ""),
      confidence: Number(it.confidence ?? 0),
      cropDataUrl: `data:image/png;base64,${it.crop_base64 ?? ""}`,
      preprocessedDataUrl: `data:image/png;base64,${it.preprocessed_base64 ?? ""}`,
      timelineOverlayDataUrl: `data:image/png;base64,${it.timeline_overlay_base64 ?? ""}`,
      steps: (it.steps ?? []).map((s: any) => ({
        step: Number(s.step ?? 0),
        token: String(s.token ?? ""),
        isBlank: Boolean(s.is_blank),
        isDuplicate: Boolean(s.is_duplicate),
        isEmitted: Boolean(s.is_emitted),
        prob: Number(s.prob ?? 0),
        secondToken: String(s.second_token ?? ""),
        secondProb: Number(s.second_prob ?? 0),
      })),
    })),
  };
}
