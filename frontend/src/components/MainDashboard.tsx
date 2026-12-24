import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  ArrowDownToLine,
  BookOpen,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Copy,
  Cpu,
  Download,
  Eraser,
  FlaskConical,
  FolderUp,
  Gamepad2,
  Image as ImageIcon,
  Languages,
  Loader2,
  Maximize2,
  Minus,
  Monitor,
  Pencil,
  PenTool,
  Plus,
  Radio,
  RefreshCw,
  ScanText,
  Scissors,
  Sliders,
  Sparkles,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import { AppSidebar, type AppNavTab } from "./AppSidebar";
import { DocumentView } from "./DocumentView";
import { LearningDashboard } from "./LearningDashboard";
import { NotebookView } from "./NotebookView";
import { ThemeDemoGrid } from "./ThemeDemoGrid";
import { TranslateModal } from "./TranslateModal";
import type { LiveOverlayBox } from "./LiveOverlayView";
import {
  addNotebookWordApi,
  fetchNotebooks,
  type NewVocabPayload,
  type Notebook,
} from "../services/notebookApi";
import {
  checkBackendHealth,
  detectImageFromDataUrl,
  detectScreenRegion,
  detectUploadedImage,
  fetchAvailableModels,
  inspectSvtrBoxes,
  readImageFileMetadata,
  recognizeManualCrop,
  rerecognizeExistingBoxes,
} from "../services/ocrApi";
import {
  TARGET_LANG_OPTIONS,
  translateText,
  type TranslateLangCode,
} from "../services/translateApi";
import { renderTranslatedImageToDataUrl } from "../utils/imageTranslateCanvas";
import {
  SCAN_MODE_OPTIONS,
  SIMPLE_PRESET_OPTIONS,
  languageToModelGroup,
  type AppSettings,
  type BackendStatus,
  type DetectedBox,
  type ModelLangGroup,
  type ModelsCatalog,
  type ProcessingStage,
  type ScanMode,
  type ScanResult,
  type ScreenRegion,
  type SimplePresetId,
  type SvtrInspectResult,
  type ThemeMode,
  type UiMode,
} from "../types/ocr";
import { UI_LANGUAGE_SYNC_EVENT, useI18n } from "../i18n/I18nContext";
import {
  TRANSLATE_TARGET_STORAGE_KEY,
  UI_LANGUAGE_OPTIONS,
  type UiLanguage,
} from "../i18n/translations";

interface DesktopWindowInfo {
  hwnd: number;
  title: string;
  x: number;
  y: number;
  width: number;
  height: number;
  thumbnail?: string | null;
}

const OVERLAY_PERM_KEY = "ocr-notebook-overlay-permission-granted";

interface MainDashboardProps {
  theme: ThemeMode;
  onChangeTheme: (theme: ThemeMode) => void;
}

const DEFAULT_SETTINGS: AppSettings = {
  backendUrl: "http://127.0.0.1:8765",
  language: "ja",
  scanMode: "craft_jap",
  minConfidence: 0.0,
  hideMainOnCapture: true,
  includeStages: true,
  runOcr: true,
  coarseToFine: false,
  classicalCv: false,
  autoCorrect: true,
  uiMode: "advanced",
  simplePreset: "handwriting",
  modelsByLanguage: {},
};

function getScanModeShortLabel(mode: ScanMode): string {
  return SCAN_MODE_OPTIONS.find((m) => m.value === mode)?.shortLabel ?? mode;
}

function getScanModeFullLabel(mode: ScanMode): string {
  return SCAN_MODE_OPTIONS.find((m) => m.value === mode)?.label ?? mode;
}

function formatOcrModelLabel(
  ocrEngine: string | undefined,
  catalog: ModelsCatalog | null,
  offLabel = "Chưa bật OCR"
): string {
  if (!ocrEngine || ocrEngine === "none") {
    return offLabel;
  }
  const allModels = catalog?.models?.jap ?? [];
  const parts = ocrEngine
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);

  const formatted = parts.map((raw) => {
    const cleaned = raw.replace(/^onnx:[^/]+\//i, "").replace(/^[^/]+\//, "");
    const matched = allModels.find(
      (m) => m.id === raw || m.id === cleaned || raw.endsWith(`/${m.id}`)
    );
    return matched ? matched.name : cleaned;
  });

  return formatted.length > 0 ? formatted.join(" + ") : ocrEngine;
}

export function MainDashboard({ theme, onChangeTheme }: MainDashboardProps) {
  const { lang: uiLang, setLang: setUiLang, t } = useI18n();

  const getScanModeLocalizedLabel = useCallback(
    (mode: ScanMode): string => {
      if (mode === "craft_jap") return t("scanMode.craft_jap.label");
      if (mode === "dbnet_novel") return t("scanMode.dbnet_novel.label");
      if (mode === "yolo_manga") return t("scanMode.yolo_manga.label");
      return getScanModeFullLabel(mode);
    },
    [t]
  );

  const getScanModeLocalizedDesc = useCallback(
    (mode: ScanMode): string => {
      if (mode === "craft_jap") return t("scanMode.craft_jap.desc");
      if (mode === "dbnet_novel") return t("scanMode.dbnet_novel.desc");
      if (mode === "yolo_manga") return t("scanMode.yolo_manga.desc");
      return SCAN_MODE_OPTIONS.find((m) => m.value === mode)?.description ?? "";
    },
    [t]
  );

  const getSimplePresetLocalizedLabel = useCallback(
    (id: SimplePresetId): string => {
      if (id === "manga") return t("preset.manga.label");
      if (id === "novel") return t("preset.novel.label");
      if (id === "document") return t("preset.document.label");
      if (id === "handwriting") return t("preset.handwriting.label");
      return t("preset.game_vn.label");
    },
    [t]
  );

  const getTranslateLangLabel = useCallback(
    (code: TranslateLangCode): string => {
      if (code === "auto") return t("lang.auto");
      if (code === "ja") return t("lang.ja");
      if (code === "en") return t("lang.en");
      return t("lang.vi");
    },
    [t]
  );

  const [settings, setSettings] = useState<AppSettings>(() => {
    try {
      const saved = localStorage.getItem("ocr-notebook-settings");
      if (!saved) return DEFAULT_SETTINGS;
      const parsed = JSON.parse(saved);
      const savedMode = parsed?.scanMode;
      const validMode: ScanMode = SCAN_MODE_OPTIONS.some((opt) => opt.value === savedMode)
        ? savedMode
        : "craft_jap";
      return {
        ...DEFAULT_SETTINGS,
        ...parsed,
        language: "ja",
        runOcr: true,
        scanMode: validMode,
        modelsByLanguage: {
          ...DEFAULT_SETTINGS.modelsByLanguage,
          ...(parsed?.modelsByLanguage?.jap ? { jap: parsed.modelsByLanguage.jap } : {}),
        },
      };
    } catch {
      return DEFAULT_SETTINGS;
    }
  });

  const [, setBackendStatus] = useState<BackendStatus>("checking");
  const [modelsCatalog, setModelsCatalog] = useState<ModelsCatalog | null>(null);
  const [history, setHistory] = useState<ScanResult[]>([]);
  const [openTabIds, setOpenTabIds] = useState<string[]>([]);
  const [activeScanId, setActiveScanId] = useState<string | null>(null);
  const [activeBoxId, setActiveBoxId] = useState<string | null>(null);
  const [activeDetectId, setActiveDetectId] = useState<string | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [stageView, setStageView] = useState<
    "result" | "translated" | "detection" | "crops" | "stages" | "classical_cv" | "svtr_inspect"
  >("result");
  const [svtrInspectByScanId, setSvtrInspectByScanId] = useState<
    Record<string, SvtrInspectResult>
  >({});
  const [isInspectingSvtr, setIsInspectingSvtr] = useState(false);
  const [svtrInspectError, setSvtrInspectError] = useState<string | null>(null);
  const [zoomedStage, setZoomedStage] = useState<ProcessingStage | null>(null);
  const [lightboxZoom, setLightboxZoom] = useState(1);
  const [imageTranslateTarget, setImageTranslateTarget] = useState<Exclude<TranslateLangCode, "auto">>(() => {
    try {
      const saved = localStorage.getItem(TRANSLATE_TARGET_STORAGE_KEY);
      if (saved === "vi" || saved === "en" || saved === "ja") return saved;
    } catch {
      // ignore
    }
    return "vi";
  });

  // Đồng bộ ngôn ngữ dịch ảnh & Realtime khi đổi ngôn ngữ giao diện trong Settings
  useEffect(() => {
    const onSync = (e: Event) => {
      const next = (e as CustomEvent<{ lang?: UiLanguage }>).detail?.lang;
      if (next === "vi" || next === "en") {
        setImageTranslateTarget(next);
      }
    };
    window.addEventListener(UI_LANGUAGE_SYNC_EVENT, onSync);
    return () => window.removeEventListener(UI_LANGUAGE_SYNC_EVENT, onSync);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem(TRANSLATE_TARGET_STORAGE_KEY, imageTranslateTarget);
    } catch {
      // ignore
    }
  }, [imageTranslateTarget]);
  const [translatedImageCache, setTranslatedImageCache] = useState<
    Record<string, { dataUrl: string; translations: Record<string, string> }>
  >({});
  const [isTranslatingImage, setIsTranslatingImage] = useState(false);
  const [imageTranslateProgress, setImageTranslateProgress] = useState<{ done: number; total: number } | null>(null);
  const [compareOriginalImage, setCompareOriginalImage] = useState(false);
  const imageTranslateAbortRef = useRef<AbortController | null>(null);

  // ==================== DỊCH MÀN HÌNH REALTIME ====================
  const [realtimeActive, setRealtimeActive] = useState(false);
  const [realtimePaused, setRealtimePaused] = useState(false);
  const [realtimeRegion, setRealtimeRegion] = useState<ScreenRegion | null>(null);
  const [realtimeTrigger, setRealtimeTrigger] = useState<"auto" | "hotkey">("auto");
  const [realtimeHotkey, setRealtimeHotkey] = useState<string>("Alt+T");
  const [desktopWindows, setDesktopWindows] = useState<DesktopWindowInfo[]>([]);
  const [isLoadingWindows, setIsLoadingWindows] = useState(false);
  const [overlayPermGranted, setOverlayPermGranted] = useState<boolean>(() => {
    try {
      return localStorage.getItem(OVERLAY_PERM_KEY) === "true";
    } catch {
      return false;
    }
  });
  const [pendingFloatingTarget, setPendingFloatingTarget] = useState<DesktopWindowInfo | null>(null);
  const overlayPurposeRef = useRef<"scan" | "realtime">("scan");
  const scanInFlightRef = useRef(false);
  const realtimeBoxesRef = useRef<LiveOverlayBox[]>([]);
  const realtimeTransCacheRef = useRef<Map<string, string>>(new Map());
  const realtimeInFlightRef = useRef(false);
  const [croppedItems, setCroppedItems] = useState<
    Array<{
      id: string;
      index: number;
      x1: number;
      y1: number;
      x2: number;
      y2: number;
      width: number;
      height: number;
      imageDataUrl: string;
      text?: string;
    }>
  >([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [isScanning, setIsScanning] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [notice, setNotice] = useState<{ type: "error" | "info"; text: string } | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<AppNavTab>("workspace");
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem("ocr-notebook-sidebar-collapsed") === "true";
    } catch {
      return false;
    }
  });
  const [notebooks, setNotebooks] = useState<Notebook[]>([]);
  const [activeNotebookId, setActiveNotebookId] = useState<number | null>(null);
  const [previewExpanded, setPreviewExpanded] = useState(false);
  const [previewWidth, setPreviewWidth] = useState(440);
  const [previewZoom, setPreviewZoom] = useState(1);
  const [previewPan, setPreviewPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [isResizingPreview, setIsResizingPreview] = useState(false);
  const panStartRef = useRef<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const resizeStartRef = useRef<{ x: number; width: number } | null>(null);
  const [translateIndex, setTranslateIndex] = useState<number | null>(null);
  const [translateSelection, setTranslateSelection] = useState<string>("");
  const [isRerecognizing, setIsRerecognizing] = useState(false);
  const [mergeMode, setMergeMode] = useState(false);
  const [selectedMergeIds, setSelectedMergeIds] = useState<string[]>([]);
  const [mergeJoinMode, setMergeJoinMode] = useState<"auto" | "none" | "space" | "newline">("auto");
  const [undoMergeMap, setUndoMergeMap] = useState<Record<string, DetectedBox[][]>>({});
  const [manualDrawMode, setManualDrawMode] = useState(false);
  const [eraseDrawMode, setEraseDrawMode] = useState(false);
  const [manualDraftBox, setManualDraftBox] = useState<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  } | null>(null);
  const [isManualRecognizing, setIsManualRecognizing] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewFrameRef = useRef<HTMLDivElement | null>(null);
  const manualStartRef = useRef<{ x: number; y: number } | null>(null);
  const manualDraftRef = useRef<{
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  } | null>(null);
  const uploadedFilesRef = useRef<Map<string, File>>(new Map());
  const ocrCardRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const detectCardRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const imageTabsBarRef = useRef<HTMLDivElement | null>(null);
  const [flashedBoxId, setFlashedBoxId] = useState<string | null>(null);

  const openTabs = useMemo(
    () =>
      openTabIds
        .map((id) => history.find((item) => item.id === id))
        .filter((item): item is ScanResult => Boolean(item)),
    [openTabIds, history]
  );

  const activeScan = useMemo(() => {
    if (!activeScanId || !openTabIds.includes(activeScanId)) {
      return openTabs[openTabs.length - 1] ?? null;
    }
    return history.find((item) => item.id === activeScanId) ?? null;
  }, [history, activeScanId, openTabIds, openTabs]);

  const openScanInTab = useCallback((scanId: string) => {
    setOpenTabIds((prev) => (prev.includes(scanId) ? prev : [...prev, scanId]));
    setActiveScanId(scanId);
  }, []);

  const handleSelectImageTab = useCallback(
    (scanId: string) => {
      const target = history.find((item) => item.id === scanId) ?? null;
      setOpenTabIds((prev) => (prev.includes(scanId) ? prev : [...prev, scanId]));
      setActiveScanId(scanId);
      setActiveBoxId(target?.boxes[0]?.id ?? null);
      setActiveDetectId(null);
      setTranslateSelection("");
      setTranslateIndex(target && target.boxes.length > 0 ? 0 : null);
      setSelectedMergeIds([]);
      setMergeMode(false);
      setManualDrawMode(false);
      setEraseDrawMode(false);
      setManualDraftBox(null);
      setPreviewZoom(1);
      setPreviewPan({ x: 0, y: 0 });
      setSearchQuery("");
      setActiveTab("workspace");
    },
    [history]
  );

  const handleCloseImageTab = useCallback(
    (scanId: string) => {
      setOpenTabIds((prev) => {
        const idx = prev.indexOf(scanId);
        if (idx < 0) return prev;
        const next = prev.filter((id) => id !== scanId);

        if (activeScanId === scanId) {
          const fallbackId = next[idx] ?? next[idx - 1] ?? null;
          const fallbackScan = fallbackId
            ? history.find((item) => item.id === fallbackId) ?? null
            : null;
          setActiveScanId(fallbackId);
          setActiveBoxId(fallbackScan?.boxes[0]?.id ?? null);
          setActiveDetectId(null);
          setTranslateSelection("");
          setTranslateIndex(fallbackScan && fallbackScan.boxes.length > 0 ? 0 : null);
          setSelectedMergeIds([]);
          setMergeMode(false);
          setManualDrawMode(false);
          setManualDraftBox(null);
          setPreviewZoom(1);
          setPreviewPan({ x: 0, y: 0 });
          setSearchQuery("");
          if (!fallbackScan) {
            setPreviewExpanded(false);
          }
        }
        return next;
      });
    },
    [activeScanId, history]
  );

  const handleCloseAllImageTabs = useCallback(() => {
    setOpenTabIds([]);
    setActiveScanId(null);
    setActiveBoxId(null);
    setActiveDetectId(null);
    setTranslateSelection("");
    setTranslateIndex(null);
    setSelectedMergeIds([]);
    setMergeMode(false);
    setManualDrawMode(false);
    setEraseDrawMode(false);
    setManualDraftBox(null);
    setPreviewZoom(1);
    setPreviewPan({ x: 0, y: 0 });
    setPreviewExpanded(false);
    setSearchQuery("");
  }, []);

  // Phím tắt giống trình duyệt: Ctrl+Tab / Ctrl+Shift+Tab chuyển tab ảnh, Ctrl+W đóng tab ảnh hiện tại
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (activeTab !== "workspace" || openTabIds.length === 0) return;
      const target = e.target as HTMLElement | null;
      const isTyping =
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.isContentEditable);

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "w" && !isTyping) {
        if (activeScan) {
          e.preventDefault();
          handleCloseImageTab(activeScan.id);
        }
      } else if (e.ctrlKey && e.key === "Tab" && openTabIds.length > 1) {
        e.preventDefault();
        const curIdx = activeScan ? openTabIds.indexOf(activeScan.id) : 0;
        const delta = e.shiftKey ? -1 : 1;
        const nextIdx = (curIdx + delta + openTabIds.length) % openTabIds.length;
        handleSelectImageTab(openTabIds[nextIdx]);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [activeTab, openTabIds, activeScan, handleCloseImageTab, handleSelectImageTab]);

  const isGridStageView =
    stageView === "stages" ||
    stageView === "crops" ||
    stageView === "classical_cv" ||
    stageView === "svtr_inspect";

  const runSvtrInspect = useCallback(
    async (force = false) => {
      if (!activeScan?.imageDataUrl) return;
      const sourceBoxes =
        activeScan.detectedBoxes && activeScan.detectedBoxes.length > 0
          ? activeScan.detectedBoxes
          : activeScan.boxes;
      if (sourceBoxes.length === 0) return;
      if (!force && svtrInspectByScanId[activeScan.id]) return;

      setIsInspectingSvtr(true);
      setSvtrInspectError(null);
      try {
        const res = await inspectSvtrBoxes(
          settings.backendUrl,
          activeScan.imageDataUrl,
          sourceBoxes,
          activeScan.scanMode,
          "svtrv2_ja_vn_finetuned"
        );
        setSvtrInspectByScanId((prev) => ({ ...prev, [activeScan.id]: res }));
      } catch (err) {
        setSvtrInspectError(
          err instanceof Error ? err.message : "Không thể phân tích SVTR VN Finetuned."
        );
      } finally {
        setIsInspectingSvtr(false);
      }
    },
    [activeScan, settings.backendUrl, svtrInspectByScanId]
  );

  useEffect(() => {
    if (stageView !== "svtr_inspect") return;
    if (!activeScan?.imageDataUrl) return;
    const hasBoxes =
      (activeScan.detectedBoxes?.length ?? 0) > 0 || activeScan.boxes.length > 0;
    if (!hasBoxes) return;
    if (!svtrInspectByScanId[activeScan.id] && !isInspectingSvtr) {
      void runSvtrInspect(false);
    }
  }, [stageView, activeScan, svtrInspectByScanId, isInspectingSvtr, runSvtrInspect]);

  useEffect(() => {
    if (stageView !== "crops" || !activeScan || !activeScan.imageDataUrl) {
      setCroppedItems([]);
      return;
    }

    const sourceBoxes =
      activeScan.detectedBoxes && activeScan.detectedBoxes.length > 0
        ? activeScan.detectedBoxes
        : activeScan.boxes.map((b, i) => ({
            id: b.id,
            index: i + 1,
            x1: b.x1,
            y1: b.y1,
            x2: b.x2,
            y2: b.y2,
          }));

    if (sourceBoxes.length === 0) {
      setCroppedItems([]);
      return;
    }

    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const pad = 4;
      const items = sourceBoxes
        .map((b) => {
          const rx1 = Math.max(0, Math.round(b.x1) - pad);
          const ry1 = Math.max(0, Math.round(b.y1) - pad);
          const rx2 = Math.min(img.naturalWidth, Math.round(b.x2) + pad);
          const ry2 = Math.min(img.naturalHeight, Math.round(b.y2) + pad);
          const w = rx2 - rx1;
          const h = ry2 - ry1;
          if (w < 2 || h < 2) return null;

          canvas.width = w;
          canvas.height = h;
          ctx.clearRect(0, 0, w, h);
          ctx.drawImage(img, rx1, ry1, w, h, 0, 0, w, h);

          // Khớp text OCR tương ứng (nếu có) theo tọa độ khung
          const matchedOcr = activeScan.boxes.find(
            (ob) =>
              Math.abs(ob.x1 - b.x1) <= 4 &&
              Math.abs(ob.y1 - b.y1) <= 4 &&
              Math.abs(ob.x2 - b.x2) <= 4 &&
              Math.abs(ob.y2 - b.y2) <= 4
          );

          return {
            id: b.id,
            index: b.index,
            x1: Math.round(b.x1),
            y1: Math.round(b.y1),
            x2: Math.round(b.x2),
            y2: Math.round(b.y2),
            width: Math.max(1, Math.round(b.x2 - b.x1)),
            height: Math.max(1, Math.round(b.y2 - b.y1)),
            imageDataUrl: canvas.toDataURL("image/png"),
            text: matchedOcr?.text,
          };
        })
        .filter((item): item is NonNullable<typeof item> => item !== null);

      setCroppedItems(items);
    };
    img.onerror = () => {
      if (!cancelled) setCroppedItems([]);
    };
    img.src = activeScan.imageDataUrl;

    return () => {
      cancelled = true;
    };
  }, [stageView, activeScan]);

  const filteredBoxes = useMemo(() => {
    if (!activeScan) return [];
    const q = searchQuery.trim().toLowerCase();
    if (!q) return activeScan.boxes;
    return activeScan.boxes.filter((b) => b.text.toLowerCase().includes(q));
  }, [activeScan, searchQuery]);

  const activeModelGroup: ModelLangGroup = languageToModelGroup(settings.language);
  const activeGroupModels = modelsCatalog?.models[activeModelGroup] ?? [];
  const activeModelId = useMemo(() => {
    const savedId = settings.modelsByLanguage?.[activeModelGroup];
    if (savedId && activeGroupModels.some((m) => m.id === savedId)) {
      return savedId;
    }
    return modelsCatalog?.defaults[activeModelGroup] ?? activeGroupModels[0]?.id ?? savedId ?? "";
  }, [settings.modelsByLanguage, activeModelGroup, activeGroupModels, modelsCatalog]);

  const setModelForGroup = useCallback((group: ModelLangGroup, modelId: string) => {
    setSettings((prev) => ({
      ...prev,
      modelsByLanguage: {
        ...prev.modelsByLanguage,
        [group]: modelId,
      },
    }));
  }, []);

  const applySimplePreset = useCallback((presetId: SimplePresetId) => {
    const preset =
      SIMPLE_PRESET_OPTIONS.find((p) => p.id === presetId) ?? SIMPLE_PRESET_OPTIONS[0];
    setSettings((prev) => ({
      ...prev,
      simplePreset: preset.id,
      scanMode: preset.scanMode,
      language: preset.language,
      modelsByLanguage: {
        ...prev.modelsByLanguage,
        [preset.modelGroup]: preset.modelId,
      },
    }));
  }, []);

  const handleSwitchUiMode = useCallback((mode: UiMode) => {
    setSettings((prev) => {
      if (mode === "simple") {
        const preset =
          SIMPLE_PRESET_OPTIONS.find((p) => p.id === prev.simplePreset) ??
          SIMPLE_PRESET_OPTIONS[0];
        return {
          ...prev,
          uiMode: "simple",
          simplePreset: preset.id,
          scanMode: preset.scanMode,
          language: preset.language,
          modelsByLanguage: {
            ...prev.modelsByLanguage,
            [preset.modelGroup]: preset.modelId,
          },
        };
      }
      return { ...prev, uiMode: "advanced" };
    });
  }, []);

  // Đảm bảo khi đang ở Simple Mode, model luôn khớp với preset mới nhất
  useEffect(() => {
    if (settings.uiMode !== "simple") return;
    const preset =
      SIMPLE_PRESET_OPTIONS.find((p) => p.id === settings.simplePreset) ??
      SIMPLE_PRESET_OPTIONS[0];
    if (
      settings.scanMode !== preset.scanMode ||
      settings.language !== preset.language ||
      settings.modelsByLanguage[preset.modelGroup] !== preset.modelId
    ) {
      setSettings((prev) => ({
        ...prev,
        scanMode: preset.scanMode,
        language: preset.language,
        modelsByLanguage: {
          ...prev.modelsByLanguage,
          [preset.modelGroup]: preset.modelId,
        },
      }));
    }
  }, [settings.uiMode, settings.simplePreset, settings.scanMode, settings.language, settings.modelsByLanguage]);

  const refreshNotebooks = useCallback(async () => {
    const list = await fetchNotebooks(settings.backendUrl);
    setNotebooks(list);
    setActiveNotebookId((prev) => {
      if (prev !== null && list.some((n) => n.id === prev)) return prev;
      return list[0]?.id ?? null;
    });
  }, [settings.backendUrl]);

  const handleSaveVocabToNotebook = useCallback(
    async (payload: NewVocabPayload) => {
      let targetId = activeNotebookId ?? notebooks[0]?.id ?? null;
      if (targetId === null) {
        const list = await fetchNotebooks(settings.backendUrl);
        targetId = list[0]?.id ?? null;
      }
      if (targetId === null) return;
      await addNotebookWordApi(settings.backendUrl, targetId, payload);
      await refreshNotebooks();
    },
    [activeNotebookId, notebooks, settings.backendUrl, refreshNotebooks]
  );

  const refreshHealth = useCallback(async () => {
    setBackendStatus("checking");
    const ok = await checkBackendHealth(settings.backendUrl);
    setBackendStatus(ok ? "online" : "offline");
    if (ok) {
      const catalog = await fetchAvailableModels(settings.backendUrl);
      if (catalog) {
        setModelsCatalog(catalog);
      }
    }
    await refreshNotebooks();
  }, [settings.backendUrl, refreshNotebooks]);

  useEffect(() => {
    localStorage.setItem("ocr-notebook-settings", JSON.stringify(settings));
  }, [settings]);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    setSelectedMergeIds([]);
    setPreviewZoom(1);
    setPreviewPan({ x: 0, y: 0 });
  }, [activeScan?.id]);

  // Kéo thanh phân cách dọc để thay đổi chiều rộng vùng xem ảnh bên trái
  useEffect(() => {
    if (!isResizingPreview) return;
    const onMove = (e: MouseEvent) => {
      if (!resizeStartRef.current) return;
      const deltaX = e.clientX - resizeStartRef.current.x;
      const maxW = Math.max(320, Math.round(window.innerWidth * 0.62));
      const nextW = Math.max(260, Math.min(maxW, resizeStartRef.current.width + deltaX));
      setPreviewWidth(nextW);
    };
    const onUp = () => {
      setIsResizingPreview(false);
      resizeStartRef.current = null;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [isResizingPreview]);

  // Kéo ảnh (pan) để soi rõ từng chi tiết ảnh đã quét
  useEffect(() => {
    if (!isPanning) return;
    const onMove = (e: MouseEvent) => {
      if (!panStartRef.current) return;
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      setPreviewPan({
        x: panStartRef.current.panX + dx,
        y: panStartRef.current.panY + dy,
      });
    };
    const onUp = () => {
      setIsPanning(false);
      panStartRef.current = null;
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [isPanning]);

  const handleStartPreviewResize = (e: React.MouseEvent) => {
    e.preventDefault();
    resizeStartRef.current = { x: e.clientX, width: previewWidth };
    setIsResizingPreview(true);
  };

  const handleStartPan = (e: React.MouseEvent) => {
    if (!activeScan || isGridStageView || manualDrawMode || eraseDrawMode) return;
    if (e.button !== 0) return;
    e.preventDefault();
    panStartRef.current = {
      x: e.clientX,
      y: e.clientY,
      panX: previewPan.x,
      panY: previewPan.y,
    };
    setIsPanning(true);
  };

  const clientToImagePoint = useCallback(
    (clientX: number, clientY: number) => {
      const el = previewFrameRef.current;
      if (!el || !activeScan) return null;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const x = Math.max(
        0,
        Math.min(activeScan.imageWidth, ((clientX - rect.left) / rect.width) * activeScan.imageWidth)
      );
      const y = Math.max(
        0,
        Math.min(activeScan.imageHeight, ((clientY - rect.top) / rect.height) * activeScan.imageHeight)
      );
      return { x, y };
    },
    [activeScan]
  );

  const handleManualDrawStart = (e: React.MouseEvent) => {
    if (
      (!manualDrawMode && !eraseDrawMode) ||
      !activeScan ||
      !activeScan.imageDataUrl ||
      isManualRecognizing
    ) {
      return;
    }
    if (e.button !== 0) return;
    const pt = clientToImagePoint(e.clientX, e.clientY);
    if (!pt) return;
    e.preventDefault();
    e.stopPropagation();
    manualStartRef.current = pt;
    const initBox = { x1: pt.x, y1: pt.y, x2: pt.x, y2: pt.y };
    manualDraftRef.current = initBox;
    setManualDraftBox(initBox);
  };

  useEffect(() => {
    if (!manualDrawMode && !eraseDrawMode) {
      manualStartRef.current = null;
      manualDraftRef.current = null;
      setManualDraftBox(null);
      return;
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        manualStartRef.current = null;
        manualDraftRef.current = null;
        setManualDraftBox(null);
        setManualDrawMode(false);
        setEraseDrawMode(false);
      }
    };

    const onMouseMove = (e: MouseEvent) => {
      const start = manualStartRef.current;
      if (!start) return;
      const pt = clientToImagePoint(e.clientX, e.clientY);
      if (!pt) return;
      const next = {
        x1: Math.min(start.x, pt.x),
        y1: Math.min(start.y, pt.y),
        x2: Math.max(start.x, pt.x),
        y2: Math.max(start.y, pt.y),
      };
      manualDraftRef.current = next;
      setManualDraftBox(next);
    };

    const onMouseUp = async () => {
      const start = manualStartRef.current;
      const draft = manualDraftRef.current;
      manualStartRef.current = null;
      manualDraftRef.current = null;
      setManualDraftBox(null);

      if (!start || !draft || !activeScan || !activeScan.imageDataUrl) return;
      const w = draft.x2 - draft.x1;
      const h = draft.y2 - draft.y1;
      if (w < 8 || h < 8) return;

      const scanSnapshotId = activeScan.id;
      const scanBoxesSnapshot = activeScan.boxes;
      const cropBox = {
        x1: Math.round(draft.x1),
        y1: Math.round(draft.y1),
        x2: Math.round(draft.x2),
        y2: Math.round(draft.y2),
      };

      // Chế độ khoanh xóa các ô không muốn dịch
      if (eraseDrawMode) {
        const isHitByErase = (b: { x1: number; y1: number; x2: number; y2: number }): boolean => {
          const bArea = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
          const ix1 = Math.max(cropBox.x1, b.x1);
          const iy1 = Math.max(cropBox.y1, b.y1);
          const ix2 = Math.min(cropBox.x2, b.x2);
          const iy2 = Math.min(cropBox.y2, b.y2);
          const interArea = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
          if (interArea / bArea >= 0.25) return true;
          const cx = (b.x1 + b.x2) / 2;
          const cy = (b.y1 + b.y2) / 2;
          return (
            cx >= cropBox.x1 &&
            cx <= cropBox.x2 &&
            cy >= cropBox.y1 &&
            cy <= cropBox.y2
          );
        };

        const removedIds = new Set<string>();
        const nextBoxes = scanBoxesSnapshot.filter((b) => {
          if (isHitByErase(b)) {
            removedIds.add(b.id);
            return false;
          }
          return true;
        });
        const nextDetected = (activeScan.detectedBoxes ?? []).filter((b) => !isHitByErase(b));

        if (
          removedIds.size === 0 &&
          nextDetected.length === (activeScan.detectedBoxes?.length ?? 0)
        ) {
          return;
        }

        if (removedIds.size > 0) {
          setUndoMergeMap((prev) => ({
            ...prev,
            [scanSnapshotId]: [...(prev[scanSnapshotId] ?? []), scanBoxesSnapshot],
          }));
        }
        setHistory((prev) =>
          prev.map((item) =>
            item.id === scanSnapshotId
              ? { ...item, boxes: nextBoxes, detectedBoxes: nextDetected }
              : item
          )
        );
        if (removedIds.size > 0) {
          setSelectedMergeIds((prev) => prev.filter((id) => !removedIds.has(id)));
          setActiveBoxId((prev) =>
            prev && !removedIds.has(prev) ? prev : nextBoxes[0]?.id ?? null
          );
          setTranslateIndex((prev) => {
            if (prev === null) return null;
            if (nextBoxes.length === 0) return null;
            return Math.min(prev, nextBoxes.length - 1);
          });
        }
        return;
      }

      setIsManualRecognizing(true);
      setNotice(null);
      try {
        const res = await recognizeManualCrop(
          settings.backendUrl,
          activeScan.imageDataUrl,
          cropBox,
          settings.language,
          settings.scanMode,
          activeModelId || undefined,
          settings.classicalCv,
          settings.autoCorrect
        );
        const newBox: DetectedBox = {
          id: `manual-${Date.now()}`,
          x1: cropBox.x1,
          y1: cropBox.y1,
          x2: cropBox.x2,
          y2: cropBox.y2,
          text: res.text.trim(),
          confidence: res.confidence,
        };

        const isInsideCrop = (b: DetectedBox): boolean => {
          const bArea = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
          const ix1 = Math.max(cropBox.x1, b.x1);
          const iy1 = Math.max(cropBox.y1, b.y1);
          const ix2 = Math.min(cropBox.x2, b.x2);
          const iy2 = Math.min(cropBox.y2, b.y2);
          const interArea = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
          if (interArea / bArea >= 0.5) return true;
          const cx = (b.x1 + b.x2) / 2;
          const cy = (b.y1 + b.y2) / 2;
          return (
            cx >= cropBox.x1 &&
            cx <= cropBox.x2 &&
            cy >= cropBox.y1 &&
            cy <= cropBox.y2
          );
        };

        const removedIds = new Set<string>();
        const nextBoxes: DetectedBox[] = [];
        let inserted = false;
        let newBoxIndex = 0;

        for (const b of scanBoxesSnapshot) {
          if (isInsideCrop(b)) {
            removedIds.add(b.id);
            if (!inserted) {
              newBoxIndex = nextBoxes.length;
              nextBoxes.push(newBox);
              inserted = true;
            }
          } else {
            nextBoxes.push(b);
          }
        }
        if (!inserted) {
          newBoxIndex = nextBoxes.length;
          nextBoxes.push(newBox);
        }

        setUndoMergeMap((prev) => ({
          ...prev,
          [scanSnapshotId]: [...(prev[scanSnapshotId] ?? []), scanBoxesSnapshot],
        }));
        setHistory((prev) =>
          prev.map((item) =>
            item.id === scanSnapshotId ? { ...item, boxes: nextBoxes } : item
          )
        );
        if (removedIds.size > 0) {
          setSelectedMergeIds((prev) => prev.filter((id) => !removedIds.has(id)));
        }
        setSearchQuery("");
        setActiveBoxId(newBox.id);
        setTranslateSelection("");
        setTranslateIndex(newBoxIndex);

        if (!newBox.text) {
          setNotice({
            type: "info",
            text: t("notice.manualNoText"),
          });
        }
      } catch (err) {
        setNotice({
          type: "error",
          text:
            err instanceof Error
              ? t("notice.manualError", { message: err.message })
              : t("notice.manualErrorFallback"),
        });
      } finally {
        setIsManualRecognizing(false);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
    };
  }, [
    manualDrawMode,
    eraseDrawMode,
    activeScan,
    clientToImagePoint,
    settings.backendUrl,
    settings.language,
    settings.scanMode,
    settings.classicalCv,
    settings.autoCorrect,
    activeModelId,
    t,
  ]);

  const handlePreviewWheel = (e: React.WheelEvent) => {
    if (!activeScan || isGridStageView) return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.15 : -0.15;
    setPreviewZoom((z) => Math.max(0.5, Math.min(4, +(z + delta).toFixed(2))));
  };

  const jumpToOcrBox = useCallback(
    (boxId: string) => {
      if (!activeScan) return;
      setActiveBoxId(boxId);
      setTranslateSelection("");

      // Nếu dòng đang bị ẩn do ô tìm kiếm, tự xóa bộ lọc để cuộn tới đúng dòng
      const idxInFiltered = filteredBoxes.findIndex((b) => b.id === boxId);
      if (idxInFiltered >= 0) {
        setTranslateIndex(idxInFiltered);
      } else {
        setSearchQuery("");
        const idxInAll = activeScan.boxes.findIndex((b) => b.id === boxId);
        if (idxInAll >= 0) setTranslateIndex(idxInAll);
      }

      setFlashedBoxId(boxId);
      window.setTimeout(() => {
        setFlashedBoxId((prev) => (prev === boxId ? null : prev));
      }, 900);

      // Cuộn mượt đến đúng thẻ dòng trong tab Kết quả OCR
      window.requestAnimationFrame(() => {
        const el = ocrCardRefs.current.get(boxId);
        el?.scrollIntoView({ behavior: "smooth", block: "center" });
      });
    },
    [activeScan, filteredBoxes]
  );

  const jumpToDetectBox = useCallback((detectId: string) => {
    setActiveDetectId(detectId);
    setFlashedBoxId(detectId);
    window.setTimeout(() => {
      setFlashedBoxId((prev) => (prev === detectId ? null : prev));
    }, 900);
    window.requestAnimationFrame(() => {
      const el = detectCardRefs.current.get(detectId);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }, []);

  const toggleMergeSelect = useCallback((boxId: string) => {
    setSelectedMergeIds((prev) =>
      prev.includes(boxId) ? prev.filter((id) => id !== boxId) : [...prev, boxId]
    );
  }, []);

  const handleMergeSelected = useCallback(() => {
    if (!activeScan || selectedMergeIds.length < 2) return;
    const selectedSet = new Set(selectedMergeIds);
    const orderedSelected = activeScan.boxes.filter((b) => selectedSet.has(b.id));
    if (orderedSelected.length < 2) return;

    const sep =
      mergeJoinMode === "auto" || mergeJoinMode === "none"
        ? ""
        : mergeJoinMode === "space"
        ? " "
        : "\n";

    const mergedText = orderedSelected
      .map((b) => b.text.trim())
      .filter(Boolean)
      .join(sep);

    const mergedBox: DetectedBox = {
      id: `merged-${Date.now()}`,
      x1: Math.min(...orderedSelected.map((b) => b.x1)),
      y1: Math.min(...orderedSelected.map((b) => b.y1)),
      x2: Math.max(...orderedSelected.map((b) => b.x2)),
      y2: Math.max(...orderedSelected.map((b) => b.y2)),
      text: mergedText,
      confidence:
        orderedSelected.reduce((acc, b) => acc + b.confidence, 0) /
        orderedSelected.length,
    };

    const firstId = orderedSelected[0].id;
    const nextBoxes: DetectedBox[] = [];
    for (const b of activeScan.boxes) {
      if (b.id === firstId) {
        nextBoxes.push(mergedBox);
      } else if (!selectedSet.has(b.id)) {
        nextBoxes.push(b);
      }
    }

    setUndoMergeMap((prev) => ({
      ...prev,
      [activeScan.id]: [...(prev[activeScan.id] ?? []), activeScan.boxes],
    }));

    setHistory((prev) =>
      prev.map((item) =>
        item.id === activeScan.id ? { ...item, boxes: nextBoxes } : item
      )
    );
    setSelectedMergeIds([]);
    setActiveBoxId(mergedBox.id);
    if (translateIndex !== null) {
      const mergedIdx = nextBoxes.findIndex((b) => b.id === mergedBox.id);
      setTranslateIndex(mergedIdx >= 0 ? mergedIdx : null);
    }
  }, [activeScan, selectedMergeIds, mergeJoinMode, translateIndex]);

  const handleMergeDown = useCallback(
    (boxId: string) => {
      if (!activeScan) return;
      const idxInFiltered = filteredBoxes.findIndex((b) => b.id === boxId);
      if (idxInFiltered < 0 || idxInFiltered >= filteredBoxes.length - 1) return;

      const currentBox = filteredBoxes[idxInFiltered];
      const nextBox = filteredBoxes[idxInFiltered + 1];

      const sep =
        mergeJoinMode === "auto" || mergeJoinMode === "none"
          ? ""
          : mergeJoinMode === "space"
          ? " "
          : "\n";

      const mergedText = [currentBox.text.trim(), nextBox.text.trim()]
        .filter(Boolean)
        .join(sep);

      const mergedBox: DetectedBox = {
        id: `merged-${Date.now()}`,
        x1: Math.min(currentBox.x1, nextBox.x1),
        y1: Math.min(currentBox.y1, nextBox.y1),
        x2: Math.max(currentBox.x2, nextBox.x2),
        y2: Math.max(currentBox.y2, nextBox.y2),
        text: mergedText,
        confidence: (currentBox.confidence + nextBox.confidence) / 2,
      };

      const nextBoxes: DetectedBox[] = [];
      for (const b of activeScan.boxes) {
        if (b.id === currentBox.id) {
          nextBoxes.push(mergedBox);
        } else if (b.id !== nextBox.id) {
          nextBoxes.push(b);
        }
      }

      setUndoMergeMap((prev) => ({
        ...prev,
        [activeScan.id]: [...(prev[activeScan.id] ?? []), activeScan.boxes],
      }));
      setHistory((prev) =>
        prev.map((item) =>
          item.id === activeScan.id ? { ...item, boxes: nextBoxes } : item
        )
      );
      setSelectedMergeIds((prev) =>
        prev.filter((id) => id !== currentBox.id && id !== nextBox.id)
      );
      setActiveBoxId(mergedBox.id);
      setTranslateSelection("");
      setTranslateIndex(idxInFiltered);
    },
    [activeScan, filteredBoxes, mergeJoinMode]
  );

  const handleUndoMerge = useCallback(() => {
    if (!activeScan) return;
    const stack = undoMergeMap[activeScan.id];
    if (!stack || stack.length === 0) return;
    const previousBoxes = stack[stack.length - 1];

    setUndoMergeMap((prev) => ({
      ...prev,
      [activeScan.id]: (prev[activeScan.id] ?? []).slice(0, -1),
    }));
    setHistory((prev) =>
      prev.map((item) =>
        item.id === activeScan.id ? { ...item, boxes: previousBoxes } : item
      )
    );
    setSelectedMergeIds([]);
    setTranslateIndex(previousBoxes.length > 0 ? 0 : null);
  }, [activeScan, undoMergeMap]);

  const handleRemoveBox = useCallback(
    (boxId: string) => {
      if (!activeScan) return;
      const removeIdx = activeScan.boxes.findIndex((b) => b.id === boxId);
      if (removeIdx < 0) return;

      const nextBoxes = activeScan.boxes.filter((b) => b.id !== boxId);
      setUndoMergeMap((prev) => ({
        ...prev,
        [activeScan.id]: [...(prev[activeScan.id] ?? []), activeScan.boxes],
      }));
      setHistory((prev) =>
        prev.map((item) =>
          item.id === activeScan.id ? { ...item, boxes: nextBoxes } : item
        )
      );
      setSelectedMergeIds((prev) => prev.filter((id) => id !== boxId));
      setActiveBoxId((prev) => {
        if (prev !== boxId) return prev;
        const fallback = nextBoxes[Math.min(removeIdx, nextBoxes.length - 1)];
        return fallback ? fallback.id : null;
      });
      setTranslateIndex((prev) => {
        if (prev === null) return null;
        if (nextBoxes.length === 0) return null;
        return Math.min(prev, nextBoxes.length - 1);
      });
    },
    [activeScan]
  );

  const handleRemoveSelected = useCallback(() => {
    if (!activeScan || selectedMergeIds.length === 0) return;
    const selectedSet = new Set(selectedMergeIds);
    const nextBoxes = activeScan.boxes.filter((b) => !selectedSet.has(b.id));
    if (nextBoxes.length === activeScan.boxes.length) return;

    setUndoMergeMap((prev) => ({
      ...prev,
      [activeScan.id]: [...(prev[activeScan.id] ?? []), activeScan.boxes],
    }));
    setHistory((prev) =>
      prev.map((item) =>
        item.id === activeScan.id ? { ...item, boxes: nextBoxes } : item
      )
    );
    setSelectedMergeIds([]);
    setActiveBoxId((prev) =>
      prev && !selectedSet.has(prev) ? prev : nextBoxes[0]?.id ?? null
    );
    setTranslateIndex((prev) => {
      if (prev === null) return null;
      if (nextBoxes.length === 0) return null;
      return Math.min(prev, nextBoxes.length - 1);
    });
  }, [activeScan, selectedMergeIds]);

  const handleClearAllBoxes = useCallback(() => {
    if (!activeScan) return;
    if (activeScan.boxes.length === 0 && (activeScan.detectedBoxes?.length ?? 0) === 0) {
      return;
    }

    if (activeScan.boxes.length > 0) {
      setUndoMergeMap((prev) => ({
        ...prev,
        [activeScan.id]: [...(prev[activeScan.id] ?? []), activeScan.boxes],
      }));
    }
    setHistory((prev) =>
      prev.map((item) =>
        item.id === activeScan.id
          ? { ...item, boxes: [], detectedBoxes: [] }
          : item
      )
    );
    setSelectedMergeIds([]);
    setMergeMode(false);
    setActiveBoxId(null);
    setActiveDetectId(null);
    setTranslateSelection("");
    setTranslateIndex(null);
    if (stageView === "translated") {
      setStageView("result");
    }
  }, [activeScan, stageView]);

  const handleRegionCaptured = useCallback(
    async (region: ScreenRegion) => {
      if (scanInFlightRef.current) return;
      scanInFlightRef.current = true;
      setIsScanning(true);
      setNotice(null);
      try {
        const result = await detectScreenRegion(
          settings.backendUrl,
          region,
          settings.language,
          settings.scanMode,
          settings.minConfidence,
          settings.includeStages,
          settings.runOcr,
          activeModelId || undefined,
          settings.coarseToFine,
          settings.classicalCv,
          settings.autoCorrect
        );
        setBackendStatus("online");
        setHistory((prev) => [result, ...prev]);
        openScanInTab(result.id);
        setActiveBoxId(result.boxes[0]?.id ?? null);
        setActiveDetectId(null);
        setTranslateSelection("");
        setTranslateIndex(result.boxes.length > 0 ? 0 : null);
        setActiveTab("workspace");
        if (!settings.runOcr) {
          setStageView("detection");
          setPreviewExpanded(true);
        } else {
          setStageView("result");
          setPreviewExpanded(false);
        }
      } catch (err) {
        setBackendStatus("offline");
        const msg = err instanceof Error ? err.message : t("notice.backendConnectFallback");
        setNotice({
          type: "error",
          text: t("notice.regionBackendError", {
            width: region.width,
            height: region.height,
            url: settings.backendUrl,
            message: msg,
          }),
        });
      } finally {
        scanInFlightRef.current = false;
        setIsScanning(false);
        invoke("show_main_window").catch(() => {});
      }
    },
    [
      settings.backendUrl,
      settings.language,
      settings.scanMode,
      settings.minConfidence,
      settings.includeStages,
      settings.runOcr,
      settings.coarseToFine,
      settings.classicalCv,
      settings.autoCorrect,
      activeModelId,
      openScanInTab,
    ]
  );

  const handleImageFile = useCallback(
    async (file: File) => {
      if (!file.type.startsWith("image/")) {
        setNotice({
          type: "error",
          text: t("notice.invalidImageFile"),
        });
        return;
      }

      setIsScanning(true);
      setNotice(null);
      try {
        const meta = await readImageFileMetadata(file);
        try {
          const result = await detectUploadedImage(
            settings.backendUrl,
            file,
            meta,
            settings.language,
            settings.scanMode,
            settings.minConfidence,
            settings.includeStages,
            settings.runOcr,
            activeModelId || undefined,
            settings.coarseToFine,
            settings.classicalCv,
            settings.autoCorrect
          );
          uploadedFilesRef.current.set(result.id, file);
          setBackendStatus("online");
          setHistory((prev) => [result, ...prev]);
          openScanInTab(result.id);
          setActiveBoxId(result.boxes[0]?.id ?? null);
          setActiveDetectId(null);
          setTranslateSelection("");
          setTranslateIndex(result.boxes.length > 0 ? 0 : null);
          setActiveTab("workspace");
          if (!settings.runOcr) {
            setStageView("detection");
            setPreviewExpanded(true);
          } else {
            setStageView("result");
            setPreviewExpanded(false);
          }
        } catch {
          // Vẫn hiển thị ảnh đã tải lên để người dùng xem trước và quét lại khi bật backend
          setBackendStatus("offline");
          const localOnly: ScanResult = {
            id: `upload-${Date.now()}`,
            timestamp: new Date().toLocaleTimeString("vi-VN", {
              hour: "2-digit",
              minute: "2-digit",
              second: "2-digit",
            }),
            language: settings.language,
            scanMode: settings.scanMode,
            region: {
              x: 0,
              y: 0,
              width: meta.width,
              height: meta.height,
              scaleFactor: 1,
            },
            imageWidth: meta.width,
            imageHeight: meta.height,
            imageDataUrl: meta.dataUrl,
            elapsedMs: 0,
            boxes: [],
            detectedBoxes: [],
            source: "upload",
            fileName: file.name,
          };
          uploadedFilesRef.current.set(localOnly.id, file);
          setHistory((prev) => [localOnly, ...prev]);
          openScanInTab(localOnly.id);
          setActiveBoxId(null);
          setActiveDetectId(null);
          setNotice({
            type: "info",
            text: t("notice.localImageLoaded", {
              name: file.name,
              width: meta.width,
              height: meta.height,
              url: settings.backendUrl,
            }),
          });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : t("notice.readImageError");
        setNotice({ type: "error", text: msg });
      } finally {
        setIsScanning(false);
      }
    },
    [
      settings.backendUrl,
      settings.language,
      settings.scanMode,
      settings.minConfidence,
      settings.includeStages,
      settings.runOcr,
      settings.coarseToFine,
      settings.classicalCv,
      settings.autoCorrect,
      activeModelId,
      openScanInTab,
    ]
  );

  const handleRerecognizeBox = useCallback(
    async (box: DetectedBox, modelId: string) => {
      if (!activeScan || !activeScan.imageDataUrl) return;
      const scanId = activeScan.id;
      const scanGroup = languageToModelGroup(activeScan.language);
      setModelForGroup(scanGroup, modelId);

      setIsRerecognizing(true);
      setNotice(null);
      try {
        const res = await recognizeManualCrop(
          settings.backendUrl,
          activeScan.imageDataUrl,
          { x1: box.x1, y1: box.y1, x2: box.x2, y2: box.y2 },
          activeScan.language,
          activeScan.scanMode,
          modelId,
          settings.classicalCv,
          settings.autoCorrect
        );
        const nextText = res.text.trim();
        setHistory((prev) =>
          prev.map((item) =>
            item.id === scanId
              ? {
                  ...item,
                  ocrEngine: res.ocrEngine ?? item.ocrEngine,
                  boxes: item.boxes.map((b) =>
                    b.id === box.id
                      ? { ...b, text: nextText, confidence: res.confidence }
                      : b
                  ),
                }
              : item
          )
        );
        setTranslateSelection("");
      } catch (err) {
        setNotice({
          type: "error",
          text:
            err instanceof Error
              ? t("notice.rerecognizeBoxError", { modelId, message: err.message })
              : t("notice.rerecognizeBoxErrorFallback"),
        });
      } finally {
        setIsRerecognizing(false);
      }
    },
    [activeScan, settings.backendUrl, settings.classicalCv, settings.autoCorrect, setModelForGroup]
  );

  const handleRerecognizeAllBoxes = useCallback(
    async (modelId?: string) => {
      if (!activeScan || !activeScan.imageDataUrl) return;
      const scanId = activeScan.id;
      const sourceBoxes =
        activeScan.boxes.length > 0
          ? activeScan.boxes
          : (activeScan.detectedBoxes ?? []).map((b, idx) => ({
              id: `box-${Date.now()}-${idx}`,
              x1: b.x1,
              y1: b.y1,
              x2: b.x2,
              y2: b.y2,
              text: "",
              confidence: 1,
            }));
      if (sourceBoxes.length === 0) return;

      const scanGroup = languageToModelGroup(activeScan.language);
      const chosenModelId =
        modelId ||
        settings.modelsByLanguage[scanGroup] ||
        modelsCatalog?.defaults?.[scanGroup] ||
        undefined;
      if (modelId) {
        setModelForGroup(scanGroup, modelId);
      }

      setIsRerecognizing(true);
      setNotice(null);
      try {
        const res = await rerecognizeExistingBoxes(
          settings.backendUrl,
          activeScan.imageDataUrl,
          sourceBoxes,
          activeScan.language,
          activeScan.scanMode,
          chosenModelId,
          settings.coarseToFine,
          settings.classicalCv,
          settings.minConfidence,
          settings.autoCorrect
        );
        setHistory((prev) =>
          prev.map((item) =>
            item.id === scanId
              ? {
                  ...item,
                  boxes: res.boxes,
                  cvStages: res.cvStages.length > 0 ? res.cvStages : item.cvStages,
                  cvMetrics: res.cvMetrics ?? item.cvMetrics,
                  elapsedMs: res.elapsedMs,
                  ocrEngine: res.ocrEngine ?? item.ocrEngine,
                }
              : item
          )
        );
        setTranslateSelection("");
        if (res.boxes.length === 0) {
          setTranslateIndex(null);
          setActiveBoxId(null);
        } else if (translateIndex === null || translateIndex >= res.boxes.length) {
          setTranslateIndex(0);
          setActiveBoxId(res.boxes[0].id);
        }
      } catch (err) {
        setNotice({
          type: "error",
          text:
            err instanceof Error
              ? t("notice.rerecognizeAllError", { message: err.message })
              : t("notice.rerecognizeAllErrorFallback"),
        });
      } finally {
        setIsRerecognizing(false);
      }
    },
    [
      activeScan,
      settings.backendUrl,
      settings.coarseToFine,
      settings.classicalCv,
      settings.minConfidence,
      settings.autoCorrect,
      settings.modelsByLanguage,
      modelsCatalog,
      setModelForGroup,
      translateIndex,
    ]
  );

  const activeTranslatedCacheKey = useMemo(() => {
    if (!activeScan) return "";
    const boxSig = activeScan.boxes
      .map((b) => `${b.id}:${b.x1},${b.y1},${b.x2},${b.y2}:${b.text}`)
      .join("|");
    return `${activeScan.id}::${imageTranslateTarget}::${boxSig}`;
  }, [activeScan, imageTranslateTarget]);

  const activeTranslatedEntry = activeTranslatedCacheKey
    ? translatedImageCache[activeTranslatedCacheKey] ?? null
    : null;

  const handleTranslateOverlayImage = useCallback(
    async (force = false) => {
      if (!activeScan || !activeScan.imageDataUrl) return;
      const cacheKey = activeTranslatedCacheKey;
      if (!force && translatedImageCache[cacheKey]) return;

      imageTranslateAbortRef.current?.abort();
      const controller = new AbortController();
      imageTranslateAbortRef.current = controller;

      const boxesToTranslate = activeScan.boxes.filter((b) => b.text.trim().length > 0);
      if (boxesToTranslate.length === 0) {
        setTranslatedImageCache((prev) => ({
          ...prev,
          [cacheKey]: { dataUrl: activeScan.imageDataUrl!, translations: {} },
        }));
        return;
      }

      const sl: TranslateLangCode =
        activeScan.language === "ja" || activeScan.language === "ja+en"
          ? "ja"
          : activeScan.language === "en"
          ? "en"
          : activeScan.language === "vi"
          ? "vi"
          : "auto";

      setIsTranslatingImage(true);
      setImageTranslateProgress({ done: 0, total: boxesToTranslate.length });
      setNotice(null);

      try {
        const translations: Record<string, string> = {};
        const concurrency = 4;
        let cursor = 0;
        let done = 0;

        const worker = async () => {
          while (cursor < boxesToTranslate.length && !controller.signal.aborted) {
            const idx = cursor++;
            const box = boxesToTranslate[idx];
            try {
              const res = await translateText(
                box.text,
                sl,
                imageTranslateTarget,
                controller.signal
              );
              translations[box.id] = res.translatedText || box.text;
            } catch (err) {
              if (controller.signal.aborted) throw err;
              translations[box.id] = box.text;
            }
            done += 1;
            if (!controller.signal.aborted) {
              setImageTranslateProgress({ done, total: boxesToTranslate.length });
            }
          }
        };

        await Promise.all(
          Array.from({ length: Math.min(concurrency, boxesToTranslate.length) }, () => worker())
        );

        if (controller.signal.aborted) return;

        const renderedUrl = await renderTranslatedImageToDataUrl(
          activeScan.imageDataUrl,
          activeScan.boxes,
          translations
        );

        if (!controller.signal.aborted) {
          setTranslatedImageCache((prev) => ({
            ...prev,
            [cacheKey]: { dataUrl: renderedUrl, translations },
          }));
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setNotice({
            type: "error",
            text:
              err instanceof Error
                ? t("notice.translateImageError", { message: err.message })
                : t("notice.translateImageErrorFallback"),
          });
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsTranslatingImage(false);
          setImageTranslateProgress(null);
        }
      }
    },
    [
      activeScan,
      activeTranslatedCacheKey,
      translatedImageCache,
      imageTranslateTarget,
    ]
  );

  // Tự động dịch ảnh khi đang mở tab "Dịch ảnh" và chưa có bản dịch trong cache
  useEffect(() => {
    if (stageView !== "translated" || !activeScan || !activeScan.imageDataUrl) return;
    if (!activeTranslatedEntry && !isTranslatingImage) {
      void handleTranslateOverlayImage(false);
    }
  }, [stageView, activeScan, activeTranslatedEntry, isTranslatingImage, handleTranslateOverlayImage]);

  const handleRescanActiveImage = useCallback(async () => {
    if (!activeScan) return;
    const file = uploadedFilesRef.current.get(activeScan.id);
    if (file) {
      await handleImageFile(file);
      return;
    }
    if (!activeScan.imageDataUrl) return;
    const scanId = activeScan.id;
    const scanGroup = languageToModelGroup(activeScan.language);
    const chosenModelId =
      settings.modelsByLanguage[scanGroup] ||
      modelsCatalog?.defaults?.[scanGroup] ||
      undefined;

    setIsScanning(true);
    setNotice(null);
    try {
      const res = await detectImageFromDataUrl(
        settings.backendUrl,
        activeScan.imageDataUrl,
        settings.language,
        settings.scanMode,
        settings.minConfidence,
        settings.includeStages,
        settings.runOcr,
        chosenModelId,
        settings.coarseToFine,
        settings.classicalCv,
        settings.autoCorrect
      );
      setHistory((prev) =>
        prev.map((item) =>
          item.id === scanId
            ? {
                ...item,
                language: settings.language,
                scanMode: settings.scanMode,
                boxes: res.boxes,
                detectedBoxes: res.detectedBoxes,
                stages: res.stages,
                cvStages: res.cvStages,
                cvMetrics: res.cvMetrics,
                elapsedMs: res.elapsedMs,
                ocrEngine: res.ocrEngine ?? item.ocrEngine,
              }
            : item
        )
      );
      setTranslateSelection("");
      setTranslateIndex(res.boxes.length > 0 ? 0 : null);
      setActiveBoxId(res.boxes[0]?.id ?? null);
    } catch (err) {
      setNotice({
        type: "error",
        text:
          err instanceof Error
            ? t("notice.rescanError", { message: err.message })
            : t("notice.rescanErrorFallback"),
      });
    } finally {
      setIsScanning(false);
    }
  }, [
    activeScan,
    handleImageFile,
    settings.backendUrl,
    settings.language,
    settings.scanMode,
    settings.minConfidence,
    settings.includeStages,
    settings.runOcr,
    settings.coarseToFine,
    settings.classicalCv,
    settings.autoCorrect,
    settings.modelsByLanguage,
    modelsCatalog,
  ]);

  const runRealtimeTick = useCallback(
    async (regionOverride?: ScreenRegion) => {
      const targetRegion = regionOverride ?? realtimeRegion;
      if (!targetRegion || realtimeInFlightRef.current) return;

      realtimeInFlightRef.current = true;
      try {
        const scanGroup = languageToModelGroup(settings.language);
        const chosenModelId =
          settings.modelsByLanguage[scanGroup] ||
          modelsCatalog?.defaults?.[scanGroup] ||
          undefined;

        const scanRes = await detectScreenRegion(
          settings.backendUrl,
          targetRegion,
          settings.language,
          settings.scanMode,
          settings.minConfidence,
          false,
          true,
          chosenModelId,
          settings.coarseToFine,
          settings.classicalCv,
          settings.autoCorrect
        );

        const normText = (s: string) => s.replace(/\s+/g, "").trim();
        const calcIoU = (
          a: { x1: number; y1: number; x2: number; y2: number },
          b: { x1: number; y1: number; x2: number; y2: number }
        ) => {
          const ix1 = Math.max(a.x1, b.x1);
          const iy1 = Math.max(a.y1, b.y1);
          const ix2 = Math.min(a.x2, b.x2);
          const iy2 = Math.min(a.y2, b.y2);
          const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
          if (inter <= 0) return 0;
          const aArea = Math.max(1, (a.x2 - a.x1) * (a.y2 - a.y1));
          const bArea = Math.max(1, (b.x2 - b.x1) * (b.y2 - b.y1));
          return inter / (aArea + bArea - inter);
        };

        const prevBoxes = realtimeBoxesRef.current;
        const usedPrev = new Set<number>();
        const nextBoxes: LiveOverlayBox[] = [];
        const toTranslate: Array<{ idxInNext: number; text: string }> = [];
        let keptCount = 0;

        for (const nb of scanRes.boxes) {
          const clean = nb.text.trim();
          if (!clean) continue;
          const nNorm = normText(clean);
          const nbH = Math.max(1, nb.y2 - nb.y1);
          const nbCx = (nb.x1 + nb.x2) / 2;
          const nbCy = (nb.y1 + nb.y2) / 2;

          // Tìm vùng cũ có vị trí gần giống VÀ nội dung text không đổi -> giữ nguyên hoàn toàn
          let matchedIdx = -1;
          let bestScore = -1;
          for (let i = 0; i < prevBoxes.length; i++) {
            if (usedPrev.has(i)) continue;
            const pb = prevBoxes[i];
            if (normText(pb.text) !== nNorm) continue;
            const iou = calcIoU(nb, pb);
            const pbH = Math.max(1, pb.y2 - pb.y1);
            const pbCx = (pb.x1 + pb.x2) / 2;
            const pbCy = (pb.y1 + pb.y2) / 2;
            const dist = Math.hypot(nbCx - pbCx, nbCy - pbCy);
            const closeEnough = iou >= 0.25 || dist <= Math.max(nbH, pbH) * 0.85;
            if (closeEnough) {
              const score = iou + 1 / (1 + dist * 0.02);
              if (score > bestScore) {
                bestScore = score;
                matchedIdx = i;
              }
            }
          }

          if (matchedIdx >= 0) {
            usedPrev.add(matchedIdx);
            nextBoxes.push(prevBoxes[matchedIdx]);
            keptCount += 1;
          } else {
            const cacheKey = `${imageTranslateTarget}::${clean}`;
            const cachedTrans = realtimeTransCacheRef.current.get(cacheKey);
            const item: LiveOverlayBox = {
              id: `rt-${Date.now()}-${nextBoxes.length}`,
              x1: nb.x1,
              y1: nb.y1,
              x2: nb.x2,
              y2: nb.y2,
              text: clean,
              translatedText: cachedTrans ?? "",
            };
            const idxInNext = nextBoxes.length;
            nextBoxes.push(item);
            if (!cachedTrans) {
              toTranslate.push({ idxInNext, text: clean });
            }
          }
        }

        const sl: TranslateLangCode =
          settings.language === "ja" || settings.language === "ja+en"
            ? "ja"
            : settings.language === "en"
            ? "en"
            : settings.language === "vi"
            ? "vi"
            : "auto";

        if (toTranslate.length > 0) {
          await Promise.all(
            toTranslate.map(async ({ idxInNext, text }) => {
              try {
                const res = await translateText(text, sl, imageTranslateTarget);
                const translated = (res.translatedText || text).trim();
                const cacheKey = `${imageTranslateTarget}::${text}`;
                realtimeTransCacheRef.current.set(cacheKey, translated);
                nextBoxes[idxInNext] = {
                  ...nextBoxes[idxInNext],
                  translatedText: translated,
                };
              } catch {
                nextBoxes[idxInNext] = {
                  ...nextBoxes[idxInNext],
                  translatedText: text,
                };
              }
            })
          );
        }

        const updatedCount = nextBoxes.length - keptCount;
        const hasAnyDiff =
          updatedCount > 0 ||
          nextBoxes.length !== prevBoxes.length ||
          nextBoxes.some((b, i) => b.id !== prevBoxes[i]?.id);

        if (hasAnyDiff) {
          realtimeBoxesRef.current = nextBoxes;
          const statusLabel =
            realtimeTrigger === "auto"
              ? t("realtime.liveStatusAuto", { count: nextBoxes.length })
              : t("realtime.liveStatusHotkey", {
                  hotkey: realtimeHotkey,
                  count: nextBoxes.length,
                });
          await invoke("update_live_overlay", {
            payload: {
              imageWidth: scanRes.imageWidth || targetRegion.width,
              imageHeight: scanRes.imageHeight || targetRegion.height,
              boxes: nextBoxes,
              statusText: statusLabel,
            },
          }).catch(() => {});
        }
        void keptCount;
        void updatedCount;
      } catch (err) {
        setNotice({
          type: "error",
          text:
            err instanceof Error
              ? t("notice.realtimeError", { message: err.message })
              : t("notice.realtimeErrorFallback"),
        });
      } finally {
        realtimeInFlightRef.current = false;
      }
    },
    [
      realtimeRegion,
      realtimeTrigger,
      realtimeHotkey,
      settings.language,
      settings.modelsByLanguage,
      settings.backendUrl,
      settings.scanMode,
      settings.minConfidence,
      settings.coarseToFine,
      settings.classicalCv,
      settings.autoCorrect,
      modelsCatalog,
      imageTranslateTarget,
    ]
  );

  const handleSelectRealtimeRegion = useCallback(async () => {
    overlayPurposeRef.current = "realtime";
    try {
      await invoke("open_overlay", { hideMain: settings.hideMainOnCapture });
    } catch {
      overlayPurposeRef.current = "scan";
      setNotice({
        type: "info",
        text: t("notice.realtimeTauriOnly"),
      });
    }
  }, [settings.hideMainOnCapture, t]);

  const refreshDesktopWindows = useCallback(async () => {
    setIsLoadingWindows(true);
    try {
      const list = await invoke<DesktopWindowInfo[]>("list_desktop_windows");
      setDesktopWindows(Array.isArray(list) ? list : []);
    } catch {
      setDesktopWindows([]);
    } finally {
      setIsLoadingWindows(false);
    }
  }, []);

  useEffect(() => {
    if (activeTab === "realtime") {
      void refreshDesktopWindows();
    }
  }, [activeTab, refreshDesktopWindows]);

  const launchFloatingForWindow = useCallback(
    async (win: DesktopWindowInfo) => {
      const scale = window.devicePixelRatio || 1;
      const boxW = Math.max(360, Math.round(win.width * 0.72));
      const boxH = Math.max(140, Math.round(win.height * 0.28));
      const boxX = Math.round(win.x + (win.width - boxW) * 0.5);
      const boxY = Math.round(win.y + win.height * 0.62);

      const region: ScreenRegion = {
        x: boxX,
        y: boxY,
        width: boxW,
        height: boxH,
        scaleFactor: scale,
      };

      try {
        await invoke("start_floating_realtime", {
          targetHwnd: win.hwnd || null,
          region,
        });
        setRealtimeRegion(region);
      } catch (err) {
        setNotice({
          type: "info",
          text:
            err instanceof Error
              ? err.message
              : t("notice.realtimeTauriOnly"),
        });
      }
    },
    [t]
  );

  const handleRequestFloatingWindow = useCallback(
    (win: DesktopWindowInfo) => {
      if (!overlayPermGranted) {
        setPendingFloatingTarget(win);
        return;
      }
      void launchFloatingForWindow(win);
    },
    [overlayPermGranted, launchFloatingForWindow]
  );

  const handleConfirmOverlayPermission = useCallback(() => {
    setOverlayPermGranted(true);
    try {
      localStorage.setItem(OVERLAY_PERM_KEY, "true");
    } catch {
      // ignore
    }
    const target = pendingFloatingTarget;
    setPendingFloatingTarget(null);
    if (target) {
      void launchFloatingForWindow(target);
    }
  }, [pendingFloatingTarget, launchFloatingForWindow]);

  // Vòng lặp tự động dịch mỗi 1 giây khi ở chế độ Auto
  useEffect(() => {
    if (!realtimeActive || realtimePaused || !realtimeRegion || realtimeTrigger !== "auto") {
      return;
    }
    let cancelled = false;
    let timerId: number | null = null;

    const loop = async () => {
      if (cancelled) return;
      await runRealtimeTick();
      if (!cancelled) {
        timerId = window.setTimeout(loop, 1000);
      }
    };

    timerId = window.setTimeout(loop, 1000);
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [realtimeActive, realtimePaused, realtimeRegion, realtimeTrigger, runRealtimeTick]);

  // Đăng ký phím tắt toàn cục (Global Hotkey) khi ở chế độ Hotkey
  useEffect(() => {
    const activeCombo =
      realtimeActive && !realtimePaused && realtimeRegion && realtimeTrigger === "hotkey"
        ? realtimeHotkey
        : null;
    invoke("set_realtime_hotkey", { hotkey: activeCombo }).catch(() => {});
  }, [realtimeActive, realtimePaused, realtimeRegion, realtimeTrigger, realtimeHotkey]);

  const handleRegionCapturedRef = useRef(handleRegionCaptured);
  handleRegionCapturedRef.current = handleRegionCaptured;
  const runRealtimeTickRef = useRef(runRealtimeTick);
  runRealtimeTickRef.current = runRealtimeTick;

  // Lắng nghe sự kiện bấm Hotkey từ Rust backend (chống rò rỉ listener khi re-render / StrictMode)
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    listen<string>("realtime-hotkey", () => {
      void runRealtimeTickRef.current();
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {});
    return () => {
      disposed = true;
      if (unlisten) unlisten();
    };
  }, []);

  // Xóa cache khung khi đổi ngôn ngữ đích để dịch lại khung mới
  useEffect(() => {
    if (!realtimeActive || !realtimeRegion) return;
    realtimeBoxesRef.current = [];
    void runRealtimeTick();
  }, [imageTranslateTarget]);

  // Dọn dẹp cửa sổ live-overlay & hotkey khi đóng component
  useEffect(() => {
    return () => {
      invoke("set_realtime_hotkey", { hotkey: null }).catch(() => {});
      invoke("close_live_overlay").catch(() => {});
    };
  }, []);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    listen<ScreenRegion>("region-selected", (event) => {
      if (overlayPurposeRef.current === "realtime") {
        overlayPurposeRef.current = "scan";
        const region = event.payload;
        realtimeBoxesRef.current = [];
        setRealtimeRegion(region);
        setRealtimeActive(false);
        setRealtimePaused(false);
        invoke("start_floating_realtime", { targetHwnd: null, region }).catch(() => {
          invoke("show_main_window").catch(() => {});
        });
        return;
      }
      void handleRegionCapturedRef.current(event.payload);
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {});

    return () => {
      disposed = true;
      if (unlisten) unlisten();
    };
  }, []);

  // Hỗ trợ dán ảnh trực tiếp bằng Ctrl+V
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            e.preventDefault();
            handleImageFile(file);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [handleImageFile]);

  const handleStartCapture = async () => {
    setNotice(null);
    try {
      await invoke("open_overlay", { hideMain: settings.hideMainOnCapture });
    } catch (err) {
      setNotice({
        type: "error",
        text: t("notice.overlayOpenError", { error: String(err) }),
      });
    }
  };

  const handleOpenFilePicker = () => {
    fileInputRef.current?.click();
  };

  const handleFileInputChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    e.target.value = "";
    for (const file of files) {
      await handleImageFile(file);
    }
  };

  const handleDrop = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const files = Array.from(e.dataTransfer.files ?? []).filter((f) =>
      f.type.startsWith("image/")
    );
    for (const file of files) {
      await handleImageFile(file);
    }
  };

  const handleCopy = async (text: string, id: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    } catch {
      setNotice({ type: "error", text: t("notice.clipboardError") });
    }
  };

  const handleCopyAll = () => {
    if (!activeScan || activeScan.boxes.length === 0) return;
    const allText = activeScan.boxes.map((b) => b.text).join("\n");
    handleCopy(allText, "all");
  };

  const canRescanActiveUpload =
    (activeScan?.source === "upload" && uploadedFilesRef.current.has(activeScan.id)) ||
    Boolean(activeScan?.imageDataUrl);

  const activeScanModelGroup: ModelLangGroup = activeScan
    ? languageToModelGroup(activeScan.language)
    : activeModelGroup;
  const activeScanOcrModels = modelsCatalog?.models?.[activeScanModelGroup] ?? [];
  const activeScanSelectedModelId =
    settings.modelsByLanguage[activeScanModelGroup] ??
    modelsCatalog?.defaults?.[activeScanModelGroup] ??
    activeScanOcrModels[0]?.id ??
    "";

  return (
    <div className="app-shell">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        multiple
        style={{ display: "none" }}
        onChange={handleFileInputChange}
      />

      <AppSidebar
        activeTab={activeTab}
        collapsed={sidebarCollapsed}
        notebooksCount={notebooks.length}
        historyCount={history.length}
        realtimeLive={realtimeActive && !realtimePaused}
        onSelectTab={(tab) => {
          setActiveTab(tab);
          if (tab === "notebooks" || tab === "dashboard") {
            void refreshNotebooks();
          }
        }}
        onToggleCollapse={() => {
          setSidebarCollapsed((prev) => {
            const next = !prev;
            try {
              localStorage.setItem("ocr-notebook-sidebar-collapsed", String(next));
            } catch {
              // ignore
            }
            return next;
          });
        }}
      />

      <div className="app-content-column">
      {/* Top Bar */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="topbar-section-title">
            {activeTab === "workspace"
              ? t("nav.workspace")
              : activeTab === "realtime"
              ? t("nav.realtime")
              : activeTab === "documents"
              ? t("nav.documents")
              : activeTab === "dashboard"
              ? t("nav.dashboard")
              : activeTab === "notebooks"
              ? t("nav.notebooks")
              : activeTab === "history"
              ? t("nav.history")
              : t("nav.settings")}
          </div>
        </div>

        <div className="topbar-controls">
          {settings.uiMode === "simple" ? (
            <select
              className="select-input topbar-select-simple"
              value={settings.simplePreset}
              onChange={(e) => applySimplePreset(e.target.value as SimplePresetId)}
              aria-label={t("topbar.simpleModeAria")}
              title={
                SIMPLE_PRESET_OPTIONS.find((p) => p.id === settings.simplePreset)?.description ??
                t("topbar.simpleModeTitle")
              }
            >
              {SIMPLE_PRESET_OPTIONS.map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {t("topbar.simpleModePrefix", {
                    label: getSimplePresetLocalizedLabel(preset.id),
                  })}
                </option>
              ))}
            </select>
          ) : (
            <>
              <select
                className="select-input topbar-select-detect"
                value={settings.scanMode}
                onChange={(e) =>
                  setSettings((prev) => ({
                    ...prev,
                    scanMode: e.target.value as ScanMode,
                  }))
                }
                aria-label={t("topbar.detectAria")}
                title={getScanModeLocalizedDesc(settings.scanMode) || t("topbar.detectTitle")}
              >
                {SCAN_MODE_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {t("topbar.detectPrefix", { label: opt.shortLabel })}
                  </option>
                ))}
              </select>

              <select
                className="select-input topbar-select-model"
                value={activeModelId}
                onChange={(e) => setModelForGroup(activeModelGroup, e.target.value)}
                aria-label={t("topbar.modelAria")}
                title={t("topbar.modelTitle")}
                disabled={activeGroupModels.length === 0}
              >
                {activeGroupModels.length === 0 ? (
                  <option value="">{t("topbar.modelDefault")}</option>
                ) : (
                  activeGroupModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))
                )}
              </select>
            </>
          )}

          <button
            type="button"
            className={`btn topbar-toggle-btn ${settings.classicalCv ? "btn-toggle-active" : ""}`}
            aria-pressed={settings.classicalCv}
            onClick={() =>
              setSettings((prev) => ({
                ...prev,
                classicalCv: !prev.classicalCv,
              }))
            }
            title={t("topbar.sharpenTitle")}
          >
            <Sparkles size={15} />
            <span className="topbar-btn-label">{t("topbar.sharpen")}</span>
          </button>

          <button
            type="button"
            className={`btn topbar-toggle-btn ${settings.coarseToFine ? "btn-toggle-active" : ""}`}
            aria-pressed={settings.coarseToFine}
            onClick={() =>
              setSettings((prev) => ({
                ...prev,
                coarseToFine: !prev.coarseToFine,
              }))
            }
            title={t("topbar.coarseToFineTitle")}
          >
            <ScanText size={15} />
            <span className="topbar-btn-label">Coarse-to-Fine</span>
          </button>

          <button
            className="btn btn-primary topbar-scan-btn"
            onClick={() => {
              overlayPurposeRef.current = "scan";
              void handleStartCapture();
            }}
            disabled={isScanning}
          >
            {isScanning ? (
              <>
                <Loader2 size={15} className="lucide-spin" /> {t("topbar.scanning")}
              </>
            ) : (
              <>
                <Scissors size={15} /> {t("topbar.scan")}
              </>
            )}
          </button>
        </div>
      </header>

      {activeTab === "realtime" ? (
        <section className="settings-tab-view">
          <div className="settings-tab-body">
            <div className="settings-tab-container">
              {notice && (
                <div className={`notice-banner ${notice.type === "info" ? "info" : ""}`}>
                  <span>{notice.text}</span>
                  <button className="btn btn-sm" onClick={() => setNotice(null)}>
                    {t("common.close")}
                  </button>
                </div>
              )}

              <div className="settings-card">
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 8 }}>
                  <div>
                    <h3 className="settings-card-title" style={{ marginBottom: 2 }}>
                      {t("realtime.windowsCardTitle")}
                    </h3>
                    <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                      {t("realtime.windowsCardDesc")}
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                    {overlayPermGranted && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setOverlayPermGranted(false);
                          try {
                            localStorage.removeItem(OVERLAY_PERM_KEY);
                          } catch {
                            // ignore
                          }
                        }}
                        title={t("realtime.permGrantedBadge")}
                      >
                        {t("realtime.permRevokeBtn")}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => void refreshDesktopWindows()}
                      disabled={isLoadingWindows}
                    >
                      <RefreshCw size={13} className={isLoadingWindows ? "lucide-spin" : ""} />{" "}
                      {t("common.refresh")}
                    </button>
                  </div>
                </div>

                <div className="desktop-window-grid">
                  {isLoadingWindows ? (
                    <div style={{ fontSize: 12.5, color: "var(--text-muted)", padding: 8 }}>
                      {t("realtime.loadingWindows")}
                    </div>
                  ) : desktopWindows.length === 0 ? (
                    <>
                      <button
                        type="button"
                        className="desktop-window-card desktop-window-card-primary"
                        onClick={() =>
                          handleRequestFloatingWindow({
                            hwnd: 0,
                            title: t("realtime.fullDesktopTitle"),
                            x: 0,
                            y: 0,
                            width: Math.round(window.screen.width * (window.devicePixelRatio || 1)),
                            height: Math.round(window.screen.height * (window.devicePixelRatio || 1)),
                          })
                        }
                      >
                        <div className="desktop-window-thumb desktop-window-thumb-empty">
                          <Monitor size={28} />
                        </div>
                        <div className="desktop-window-info">
                          <div className="desktop-window-top">
                            <Monitor size={14} />
                            <span className="desktop-window-title">{t("realtime.fullDesktopTitle")}</span>
                          </div>
                          <div className="desktop-window-meta">{t("realtime.fullDesktopDesc")}</div>
                        </div>
                      </button>
                      <div style={{ fontSize: 12.5, color: "var(--text-muted)", padding: 8 }}>
                        {t("realtime.noWindowsFound")}
                      </div>
                    </>
                  ) : (
                    desktopWindows.map((win) => {
                      const isFullDesktop = win.hwnd === 0 || win.title === "__FULL_DESKTOP__";
                      const displayTitle = isFullDesktop
                        ? t("realtime.fullDesktopTitle")
                        : win.title;
                      const displayMeta = isFullDesktop
                        ? t("realtime.fullDesktopDesc")
                        : `${win.width} × ${win.height} px · ${t("realtime.launchFloating")}`;
                      return (
                        <button
                          key={`${win.hwnd}-${win.title}`}
                          type="button"
                          className={`desktop-window-card ${
                            isFullDesktop ? "desktop-window-card-primary" : ""
                          }`}
                          onClick={() =>
                            handleRequestFloatingWindow({
                              ...win,
                              title: displayTitle,
                            })
                          }
                        >
                          <div
                            className={`desktop-window-thumb ${
                              win.thumbnail ? "" : "desktop-window-thumb-empty"
                            }`}
                          >
                            {win.thumbnail ? (
                              <img
                                src={win.thumbnail}
                                alt={displayTitle}
                                draggable={false}
                              />
                            ) : (
                              <Monitor size={26} />
                            )}
                          </div>
                          <div className="desktop-window-info">
                            <div className="desktop-window-top">
                              <Monitor size={14} />
                              <span className="desktop-window-title" title={displayTitle}>
                                {displayTitle}
                              </span>
                            </div>
                            <div className="desktop-window-meta">{displayMeta}</div>
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>
              </div>

              <div className="settings-card">
                <h3 className="settings-card-title">{t("realtime.regionCardTitle")}</h3>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                  <div style={{ fontSize: 13, color: "var(--text-secondary)" }}>
                    {realtimeRegion
                      ? t("realtime.regionInfo", {
                          x: realtimeRegion.x,
                          y: realtimeRegion.y,
                          width: realtimeRegion.width,
                          height: realtimeRegion.height,
                        })
                      : t("realtime.noRegionSelected")}
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => void handleSelectRealtimeRegion()}
                  >
                    <Scissors size={14} />{" "}
                    {realtimeRegion ? t("realtime.changeRegion") : t("realtime.selectRegion")}
                  </button>
                </div>
              </div>

              <div className="settings-card">
                <h3 className="settings-card-title">{t("realtime.configCardTitle")}</h3>

                <div className="form-field">
                  <label>{t("realtime.triggerLabel")}</label>
                  <div
                    className="mode-switch-group"
                    role="radiogroup"
                    aria-label={t("realtime.triggerAria")}
                  >
                    <button
                      type="button"
                      role="radio"
                      aria-checked={realtimeTrigger === "auto"}
                      className={`mode-switch-btn ${realtimeTrigger === "auto" ? "active" : ""}`}
                      onClick={() => setRealtimeTrigger("auto")}
                    >
                      <Radio size={14} /> {t("realtime.triggerAuto")}
                    </button>
                    <button
                      type="button"
                      role="radio"
                      aria-checked={realtimeTrigger === "hotkey"}
                      className={`mode-switch-btn ${realtimeTrigger === "hotkey" ? "active" : ""}`}
                      onClick={() => setRealtimeTrigger("hotkey")}
                    >
                      <Sliders size={14} /> {t("realtime.triggerHotkey")}
                    </button>
                  </div>
                </div>

                {realtimeTrigger === "hotkey" && (
                  <div className="form-field">
                    <label>{t("realtime.hotkeyLabel")}</label>
                    <select
                      className="select-input"
                      style={{ width: "100%" }}
                      value={realtimeHotkey}
                      onChange={(e) => setRealtimeHotkey(e.target.value)}
                      aria-label={t("realtime.hotkeyAria")}
                    >
                      <option value="Alt+T">Alt+T</option>
                      <option value="Alt+Q">Alt+Q</option>
                      <option value="F8">F8</option>
                      <option value="F9">F9</option>
                      <option value="F10">F10</option>
                      <option value="Ctrl+Shift+T">Ctrl+Shift+T</option>
                    </select>
                  </div>
                )}

                <div className="form-field" style={{ marginBottom: 0 }}>
                  <label>{t("realtime.targetLabel")}</label>
                  <select
                    className="select-input"
                    style={{ width: "100%" }}
                    value={imageTranslateTarget}
                    onChange={(e) =>
                      setImageTranslateTarget(e.target.value as Exclude<TranslateLangCode, "auto">)
                    }
                    aria-label={t("realtime.targetAria")}
                  >
                    {TARGET_LANG_OPTIONS.map((opt) => (
                      <option key={opt.code} value={opt.code}>
                        {getTranslateLangLabel(opt.code)}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          </div>
        </section>
      ) : activeTab === "documents" ? (
        <DocumentView
          onScanPage={(file) => {
            setActiveTab("workspace");
            void handleImageFile(file);
          }}
        />
      ) : activeTab === "dashboard" ? (
        <LearningDashboard
          backendUrl={settings.backendUrl}
          notebooks={notebooks}
          activeNotebookId={activeNotebookId}
          onNotebooksChanged={refreshNotebooks}
          onOpenNotebooks={() => {
            setActiveTab("notebooks");
            void refreshNotebooks();
          }}
        />
      ) : activeTab === "notebooks" ? (
        <NotebookView
          backendUrl={settings.backendUrl}
          notebooks={notebooks}
          activeNotebookId={activeNotebookId}
          onSelectNotebookId={setActiveNotebookId}
          onNotebooksChanged={refreshNotebooks}
          onBackToWorkspace={() => setActiveTab("workspace")}
        />
      ) : activeTab === "settings" ? (
        <section className="settings-tab-view">
          <div className="settings-tab-body">
            <div className="settings-tab-container">
              <div className="settings-card">
                <h3 className="settings-card-title">{t("settings.languageCardTitle")}</h3>
                <div className="form-field" style={{ marginBottom: 0 }}>
                  <label>{t("settings.languageLabel")}</label>
                  <div
                    className="mode-switch-group"
                    role="radiogroup"
                    aria-label={t("settings.languageCardTitle")}
                  >
                    {UI_LANGUAGE_OPTIONS.map((opt) => (
                      <button
                        key={opt.code}
                        type="button"
                        role="radio"
                        aria-checked={uiLang === opt.code}
                        className={`mode-switch-btn ${uiLang === opt.code ? "active" : ""}`}
                        onClick={() => setUiLang(opt.code)}
                      >
                        <Languages size={14} /> {opt.nativeLabel} ({opt.shortLabel})
                      </button>
                    ))}
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 8 }}>
                    {t("settings.languageDesc")}
                  </div>
                </div>
              </div>

              <div className="settings-card">
                <h3 className="settings-card-title">{t("settings.themeCardTitle")}</h3>
                <ThemeDemoGrid
                  activeTheme={theme}
                  onSelectTheme={onChangeTheme}
                />
              </div>

              <div className="settings-card">
                <h3 className="settings-card-title">{t("settings.ocrCardTitle")}</h3>

                <div className="form-field">
                  <label>{t("settings.setupMode")}</label>
                  <div className="mode-switch-group" role="tablist" aria-label={t("settings.setupModeAria")}>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={settings.uiMode === "simple"}
                      className={`mode-switch-btn ${settings.uiMode === "simple" ? "active" : ""}`}
                      onClick={() => handleSwitchUiMode("simple")}
                    >
                      <Sparkles size={14} /> {t("settings.simpleMode")}
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={settings.uiMode === "advanced"}
                      className={`mode-switch-btn ${settings.uiMode === "advanced" ? "active" : ""}`}
                      onClick={() => handleSwitchUiMode("advanced")}
                    >
                      <Sliders size={14} /> {t("settings.advancedMode")}
                    </button>
                  </div>
                </div>

                {settings.uiMode === "simple" ? (
                  <div className="form-field">
                    <label>{t("settings.simplePresetLabel")}</label>
                    <div className="simple-preset-grid">
                      {SIMPLE_PRESET_OPTIONS.map((preset) => {
                        const isSelected = settings.simplePreset === preset.id;
                        const IconComp =
                          preset.id === "manga" || preset.id === "novel"
                            ? BookOpen
                            : preset.id === "document"
                            ? ScanText
                            : preset.id === "handwriting"
                            ? PenTool
                            : Gamepad2;
                        return (
                          <button
                            key={preset.id}
                            type="button"
                            className={`simple-preset-card ${isSelected ? "active" : ""}`}
                            onClick={() => applySimplePreset(preset.id)}
                          >
                            <div className="simple-preset-top">
                              <span className="simple-preset-icon">
                                <IconComp size={16} />
                              </span>
                              <span className="simple-preset-title">
                                {getSimplePresetLocalizedLabel(preset.id)}
                              </span>
                              {isSelected && (
                                <span className="simple-preset-check">
                                  <Check size={14} />
                                </span>
                              )}
                            </div>
                            <div className="simple-preset-desc">{preset.description}</div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="form-field">
                      <label>{t("settings.textDetectionLabel")}</label>
                      <select
                        className="select-input"
                        style={{ width: "100%" }}
                        value={settings.scanMode}
                        onChange={(e) =>
                          setSettings((prev) => ({
                            ...prev,
                            scanMode: e.target.value as ScanMode,
                          }))
                        }
                      >
                        {SCAN_MODE_OPTIONS.map((opt) => (
                          <option key={opt.value} value={opt.value}>
                            {getScanModeLocalizedLabel(opt.value)}
                          </option>
                        ))}
                      </select>
                      <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 6 }}>
                        {getScanModeLocalizedDesc(settings.scanMode)}
                      </div>
                    </div>

                    <div className="form-field">
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                        <label style={{ marginBottom: 0 }}>{t("settings.japModelLabel")}</label>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={refreshHealth}
                          title={t("settings.rescanModelsTitle")}
                        >
                          <RefreshCw size={13} /> {t("common.refresh")}
                        </button>
                      </div>
                      <select
                        className="select-input"
                        style={{ width: "100%" }}
                        value={
                          settings.modelsByLanguage?.jap &&
                          modelsCatalog?.models.jap.some((m) => m.id === settings.modelsByLanguage?.jap)
                            ? settings.modelsByLanguage.jap
                            : modelsCatalog?.defaults.jap ?? ""
                        }
                        onChange={(e) => setModelForGroup("jap", e.target.value)}
                        disabled={(modelsCatalog?.models.jap.length ?? 0) === 0}
                      >
                        {(modelsCatalog?.models.jap.length ?? 0) === 0 ? (
                          <option value="">{t("settings.noJapModel")}</option>
                        ) : (
                          modelsCatalog?.models.jap.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.name} · {m.size_mb} MB
                            </option>
                          ))
                        )}
                      </select>
                    </div>
                  </>
                )}

                <div className="form-field">
                  <label>
                    {t("settings.minConfidence", {
                      percent: Math.round(settings.minConfidence * 100),
                    })}
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={0.95}
                    step={0.05}
                    value={settings.minConfidence}
                    onChange={(e) =>
                      setSettings((prev) => ({
                        ...prev,
                        minConfidence: parseFloat(e.target.value),
                      }))
                    }
                    style={{ width: "100%" }}
                  />
                </div>

                <div className="form-field">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={settings.autoCorrect}
                      onChange={(e) =>
                        setSettings((prev) => ({
                          ...prev,
                          autoCorrect: e.target.checked,
                        }))
                      }
                    />
                    {t("settings.autoCorrect")}
                  </label>
                </div>

                {settings.uiMode === "advanced" && (
                  <>
                    <div className="form-field">
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={settings.includeStages}
                          onChange={(e) =>
                            setSettings((prev) => ({
                              ...prev,
                              includeStages: e.target.checked,
                            }))
                          }
                        />
                        {t("settings.includeStages")}
                      </label>
                    </div>

                    <div className="form-field">
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={settings.classicalCv}
                          onChange={(e) =>
                            setSettings((prev) => ({
                              ...prev,
                              classicalCv: e.target.checked,
                            }))
                          }
                        />
                        {t("settings.classicalCv")}
                      </label>
                    </div>

                    <div className="form-field" style={{ marginBottom: 0 }}>
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={settings.coarseToFine}
                          onChange={(e) =>
                            setSettings((prev) => ({
                              ...prev,
                              coarseToFine: e.target.checked,
                            }))
                          }
                        />
                        {t("settings.coarseToFine")}
                      </label>
                    </div>
                  </>
                )}
              </div>

              <div className="settings-card">
                <h3 className="settings-card-title">{t("settings.connectionCardTitle")}</h3>

                <div className="form-field">
                  <label>{t("settings.backendUrlLabel")}</label>
                  <input
                    className="text-input"
                    type="text"
                    value={settings.backendUrl}
                    onChange={(e) =>
                      setSettings((prev) => ({ ...prev, backendUrl: e.target.value }))
                    }
                  />
                </div>

                <div className="form-field">
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={settings.hideMainOnCapture}
                      onChange={(e) =>
                        setSettings((prev) => ({
                          ...prev,
                          hideMainOnCapture: e.target.checked,
                        }))
                      }
                    />
                    {t("settings.hideMainOnCapture")}
                  </label>
                </div>

                <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={refreshHealth}
                  >
                    <RefreshCw size={14} /> {t("settings.saveAndTest")}
                  </button>
                </div>
              </div>
            </div>
          </div>
        </section>
      ) : activeTab === "history" ? (
        <section className="history-tab-view">
          <div className="history-tab-body">
            {history.length === 0 ? (
              <div className="empty-state" style={{ marginTop: 48 }}>
                <div className="empty-icon"><Clock size={26} /></div>
                <h2>{t("history.emptyTitle")}</h2>
                <p>
                  {t("history.emptyBodyPrefix")} <strong>{t("history.emptyActionCapture")}</strong>,{" "}
                  <strong>{t("history.emptyActionUpload")}</strong> {t("history.emptyActionPaste")}{" "}
                  <strong>Ctrl+V</strong>.
                </p>
              </div>
            ) : (
              <div className="history-grid">
                {history.map((item) => {
                  const isSelected = activeScan?.id === item.id;
                  const tag =
                    item.source === "upload"
                      ? t("history.sourceUpload")
                      : t("history.sourceScreen");
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`history-card ${isSelected ? "active" : ""}`}
                      onClick={() => {
                        handleSelectImageTab(item.id);
                      }}
                    >
                      {item.imageDataUrl && (
                        <div className="history-card-thumb">
                          <img src={item.imageDataUrl} alt={item.fileName ?? "Preview"} />
                        </div>
                      )}
                      <div className="history-meta">
                        <span>{item.timestamp}</span>
                        <span>
                          {t("history.linesCount", { count: item.boxes.length })} ·{" "}
                          {getScanModeShortLabel(item.scanMode)} · {tag}
                        </span>
                      </div>
                      <div className="history-card-title">
                        {item.boxes[0]?.text ||
                          item.fileName ||
                          t("history.regionFallback", {
                            width: item.region.width,
                            height: item.region.height,
                          })}
                      </div>
                      {item.boxes.length > 1 && (
                        <div className="history-card-sub">
                          {item.boxes
                            .slice(1, 3)
                            .map((b) => b.text)
                            .filter(Boolean)
                            .join(" / ")}
                        </div>
                      )}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </section>
      ) : (
        /* Main Layout: Thanh Tab ảnh kiểu trình duyệt + Trái = Ảnh đã quét | Giữa = Kết quả OCR | Phải = Dịch Mazii */
        <div className="workspace-with-tabs">
          {openTabs.length > 0 && (
            <div className="image-tabs-bar" role="tablist" aria-label={t("tabs.ariaLabel")}>
              <div
                ref={imageTabsBarRef}
                className="image-tabs-strip"
                onWheel={(e) => {
                  if (Math.abs(e.deltaY) > Math.abs(e.deltaX) && imageTabsBarRef.current) {
                    imageTabsBarRef.current.scrollLeft += e.deltaY;
                  }
                }}
              >
                {openTabs.map((tab, idx) => {
                  const isActive = activeScan?.id === tab.id;
                  const tabTitle =
                    tab.fileName ||
                    tab.boxes[0]?.text?.slice(0, 22) ||
                    t("tabs.imageFallback", {
                      index: idx + 1,
                      width: tab.region.width,
                      height: tab.region.height,
                    });
                  const sourceTag =
                    tab.source === "upload" ? t("tabs.sourceUpload") : t("tabs.sourceScreen");

                  return (
                    <div
                      key={tab.id}
                      role="tab"
                      aria-selected={isActive}
                      tabIndex={0}
                      className={`image-tab ${isActive ? "active" : ""}`}
                      onClick={() => handleSelectImageTab(tab.id)}
                      onAuxClick={(e) => {
                        if (e.button === 1) {
                          e.preventDefault();
                          handleCloseImageTab(tab.id);
                        }
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          handleSelectImageTab(tab.id);
                        }
                      }}
                      title={t("tabs.tabTitleTooltip", {
                        title: tabTitle,
                        source: sourceTag,
                        time: tab.timestamp,
                        count: tab.boxes.length,
                      })}
                    >
                      {tab.imageDataUrl ? (
                        <img
                          className="image-tab-thumb"
                          src={tab.imageDataUrl}
                          alt=""
                          draggable={false}
                        />
                      ) : (
                        <span className="image-tab-icon"><ImageIcon size={14} /></span>
                      )}
                      <span className="image-tab-title">{tabTitle}</span>
                      <span className="image-tab-count">{tab.boxes.length}</span>
                      <button
                        type="button"
                        className="image-tab-close"
                        aria-label={t("tabs.closeTabAria", { title: tabTitle })}
                        title={t("tabs.closeTabTitle")}
                        onClick={(e) => {
                          e.stopPropagation();
                          handleCloseImageTab(tab.id);
                        }}
                      >
                        <X size={13} />
                      </button>
                    </div>
                  );
                })}

                <button
                  type="button"
                  className="image-tab-add"
                  onClick={handleOpenFilePicker}
                  disabled={isScanning}
                  title={t("tabs.addImageTitle")}
                >
                  <Plus size={15} />
                </button>
              </div>

              <div className="image-tabs-actions">
                <span className="image-tabs-counter" title={t("tabs.counterTitle")}>
                  {t("tabs.counterLabel", { count: openTabs.length })}
                </span>
                {openTabs.length > 1 && (
                  <button
                    type="button"
                    className="image-tabs-clear-btn"
                    onClick={handleCloseAllImageTabs}
                    title={t("tabs.closeAllTitle")}
                  >
                    {t("tabs.closeAll")}
                  </button>
                )}
              </div>
            </div>
          )}

          <div className="main-horizontal-shell">
          {/* Thanh dọc thu gọn Ảnh đã quét ở mép trái */}
          {activeScan && !previewExpanded && (
            <aside className="preview-collapse-rail">
              <button
                type="button"
                className="preview-rail-btn"
                onClick={() => setPreviewExpanded(true)}
                title={t("stage.expandPreviewTitle")}
              >
                <span className="preview-rail-icon"><ImageIcon size={16} /></span>
                <span className="preview-rail-label">{t("stage.scannedImage")} <ChevronRight size={13} /></span>
              </button>
            </aside>
          )}

          {/* Vùng Ảnh Preview bên trái (mở toàn màn khi chưa có ảnh HOẶC mở rộng bên trái khi bấm) */}
          {(!activeScan || previewExpanded) && (
            <div
              className={`preview-left-pane ${activeScan ? "expanded" : "empty-full"}`}
              style={activeScan ? { width: previewWidth } : undefined}
            >
              {/* Left: Visual Preview & Bounding Boxes */}
              <main className={`stage ${activeScan ? "stage-with-vbar" : ""}`}>
          <div className={activeScan ? "stage-toolbar-vertical" : "stage-toolbar"}>
            {activeScan ? (
              <>
                <div className="stage-tabs vbar-tabs">
                  <button
                    className={`stage-tab ${stageView === "result" ? "active" : ""}`}
                    onClick={() => setStageView("result")}
                  >
                    OCR ({activeScan.boxes.length})
                  </button>
                  <button
                    className={`stage-tab ${stageView === "translated" ? "active" : ""}`}
                    onClick={() => {
                      setManualDrawMode(false);
                      setEraseDrawMode(false);
                      setStageView("translated");
                    }}
                    disabled={!activeScan.imageDataUrl || activeScan.boxes.length === 0}
                    title={t("stage.tabTranslatedTitle")}
                  >
                    <Languages size={12} style={{ marginRight: 4, verticalAlign: "-1px" }} />
                    {t("stage.translateImage")}
                  </button>
                  <button
                    className={`stage-tab ${stageView === "detection" ? "active" : ""}`}
                    onClick={() => setStageView("detection")}
                  >
                    Detection ({activeScan.detectedBoxes?.length ?? 0})
                  </button>
                  <button
                    className={`stage-tab ${stageView === "crops" ? "active" : ""}`}
                    onClick={() => setStageView("crops")}
                    title={t("stage.tabCropsTitle")}
                  >
                    {t("stage.tabCrops", {
                      count: activeScan.detectedBoxes?.length || activeScan.boxes.length,
                    })}
                  </button>
                  <button
                    className={`stage-tab ${stageView === "stages" ? "active" : ""}`}
                    onClick={() => setStageView("stages")}
                  >
                    {t("stage.tabStages", { count: activeScan.stages?.length ?? 0 })}
                  </button>
                  <button
                    className={`stage-tab ${stageView === "classical_cv" ? "active" : ""}`}
                    onClick={() => setStageView("classical_cv")}
                    title={t("stage.tabClassicalCvTitle")}
                  >
                    <Sparkles size={12} style={{ marginRight: 4, verticalAlign: "-1px" }} />
                    Classical CV ({activeScan.cvStages?.length ?? 0})
                  </button>
                  <button
                    className={`stage-tab ${stageView === "svtr_inspect" ? "active" : ""}`}
                    onClick={() => setStageView("svtr_inspect")}
                    title="Minh họa chi tiết cách mô hình SVTRv2 VN Finetuned xử lý và giải mã CTC trên từng khung ảnh"
                  >
                    <Cpu size={12} style={{ marginRight: 4, verticalAlign: "-1px" }} />
                    SVTR VN ({svtrInspectByScanId[activeScan.id]?.items.length ?? activeScan.detectedBoxes?.length ?? activeScan.boxes.length})
                  </button>
                </div>

                <div className="vbar-divider" />

                {canRescanActiveUpload && (
                  <button
                    className="btn btn-sm btn-primary vbar-btn"
                    onClick={handleRescanActiveImage}
                    disabled={isScanning || isRerecognizing}
                    title={t("stage.rescanTitle")}
                  >
                    {t("stage.rescan")}
                  </button>
                )}
                {activeScan.imageDataUrl &&
                  (activeScan.boxes.length > 0 || (activeScan.detectedBoxes?.length ?? 0) > 0) && (
                    <button
                      className="btn btn-sm vbar-btn"
                      onClick={() => void handleRerecognizeAllBoxes()}
                      disabled={isScanning || isRerecognizing}
                      title={t("stage.rerecognizeTitle")}
                    >
                      <RefreshCw size={13} className={isRerecognizing ? "lucide-spin" : ""} />{" "}
                      {isRerecognizing ? t("stage.rerecognizing") : t("stage.rerecognize")}
                    </button>
                  )}
                {!isGridStageView && (
                  <button
                    className={`btn btn-sm vbar-btn ${manualDrawMode ? "btn-toggle-active" : ""}`}
                    onClick={() => {
                      setManualDrawMode((v) => {
                        const next = !v;
                        if (next) {
                          setEraseDrawMode(false);
                          setStageView("result");
                          setShowBoxes(true);
                        }
                        return next;
                      });
                    }}
                    disabled={!activeScan.imageDataUrl || isManualRecognizing}
                    title={t("stage.manualDrawTitle")}
                  >
                    {isManualRecognizing ? (
                      <>
                        <Loader2 size={13} className="lucide-spin" /> {t("stage.manualReading")}
                      </>
                    ) : manualDrawMode ? (
                      <>
                        <Check size={13} /> {t("stage.manualDrawing")}
                      </>
                    ) : (
                      <>
                        <Pencil size={13} /> {t("stage.manualDraw")}
                      </>
                    )}
                  </button>
                )}
                {!isGridStageView &&
                  (activeScan.boxes.length > 0 || (activeScan.detectedBoxes?.length ?? 0) > 0) && (
                    <button
                      type="button"
                      className={`btn btn-sm vbar-btn ${eraseDrawMode ? "btn-danger btn-toggle-active" : ""}`}
                      onClick={() => {
                        setEraseDrawMode((v) => {
                          const next = !v;
                          if (next) {
                            setManualDrawMode(false);
                            setStageView("result");
                            setShowBoxes(true);
                          }
                          return next;
                        });
                      }}
                      disabled={!activeScan.imageDataUrl || isManualRecognizing}
                      title={t("stage.eraseDrawTitle")}
                    >
                      {eraseDrawMode ? (
                        <>
                          <Check size={13} /> {t("stage.eraseDrawing")}
                        </>
                      ) : (
                        <>
                          <Eraser size={13} /> {t("stage.eraseDraw")}
                        </>
                      )}
                    </button>
                  )}
                {!isGridStageView && (
                  <button
                    className="btn btn-sm vbar-btn"
                    onClick={() => setShowBoxes((v) => !v)}
                  >
                    {showBoxes ? t("stage.hideBoxes") : t("stage.showBoxes")}
                  </button>
                )}
                {!isGridStageView &&
                  (activeScan.boxes.length > 0 || (activeScan.detectedBoxes?.length ?? 0) > 0) && (
                    <button
                      type="button"
                      className="btn btn-sm btn-danger vbar-btn"
                      onClick={handleClearAllBoxes}
                      disabled={isScanning || isRerecognizing || isManualRecognizing}
                      title={t("stage.clearAllBoxesTitle")}
                    >
                      <Trash2 size={13} /> {t("stage.clearAllBoxes")}
                    </button>
                  )}
              </>
            ) : (
              <div>{t("stage.readyText")}</div>
            )}
          </div>

          <div className="stage-body-wrap">
          {activeScan && (
            <div className="stage-model-bar">
              <div className="stage-model-pills">
                <span
                  className="stage-model-pill"
                  title={t("stage.modelDetectTooltip", {
                    label: getScanModeLocalizedLabel(activeScan.scanMode),
                  })}
                >
                  <ScanText size={13} className="stage-model-icon" />
                  <span className="stage-model-label">{t("stage.modelDetectLabel")}</span>
                  <strong className="stage-model-value">
                    {getScanModeShortLabel(activeScan.scanMode)}
                  </strong>
                </span>

                <span
                  className="stage-model-pill"
                  title={t("stage.modelOcrTooltip", {
                    label: activeScan.ocrEngine || t("stage.modelOcrUnknown"),
                  })}
                >
                  <Sparkles size={13} className="stage-model-icon" />
                  <span className="stage-model-label">{t("stage.modelOcrLabel")}</span>
                  <strong className="stage-model-value">
                    {formatOcrModelLabel(activeScan.ocrEngine, modelsCatalog, t("stage.modelOcrOff"))}
                  </strong>
                </span>
              </div>

              {activeScan.elapsedMs > 0 && (
                <span className="stage-model-meta" title={t("stage.elapsedTooltip")}>
                  {Math.round(activeScan.elapsedMs)} ms
                </span>
              )}
            </div>
          )}
          {stageView === "translated" && activeScan && (
            <div className="translated-image-toolbar">
              <div className="translated-image-toolbar-group">
                <select
                  className="select-input"
                  value={imageTranslateTarget}
                  disabled={isTranslatingImage}
                  onChange={(e) =>
                    setImageTranslateTarget(e.target.value as Exclude<TranslateLangCode, "auto">)
                  }
                  aria-label={t("stage.translatedTargetAria")}
                >
                  {TARGET_LANG_OPTIONS.map((opt) => (
                    <option key={opt.code} value={opt.code}>
                      {t("realtime.targetPrefix", { label: getTranslateLangLabel(opt.code) })}
                    </option>
                  ))}
                </select>
              </div>
              <div className="translated-image-toolbar-group">
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={isTranslatingImage}
                  onClick={() => void handleTranslateOverlayImage(true)}
                  title={t("stage.retranslateImageTitle")}
                >
                  <RefreshCw size={13} className={isTranslatingImage ? "lucide-spin" : ""} />{" "}
                  {isTranslatingImage && imageTranslateProgress
                    ? t("stage.translatingProgress", {
                        done: imageTranslateProgress.done,
                        total: imageTranslateProgress.total,
                      })
                    : t("stage.retranslate")}
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${compareOriginalImage ? "btn-toggle-active" : ""}`}
                  onClick={() => setCompareOriginalImage((v) => !v)}
                  title={t("stage.compareOriginalTitle")}
                >
                  {compareOriginalImage ? t("stage.viewingOriginal") : t("stage.viewOriginal")}
                </button>
                {activeTranslatedEntry?.dataUrl && (
                  <a
                    className="btn btn-sm btn-primary"
                    style={{ textDecoration: "none" }}
                    href={activeTranslatedEntry.dataUrl}
                    download={`translated_${(activeScan.fileName || "image").replace(/\.[^.]+$/, "")}.png`}
                    title={t("stage.downloadPngTitle")}
                  >
                    <Download size={13} /> {t("stage.downloadPng")}
                  </a>
                )}
              </div>
            </div>
          )}
          {manualDrawMode && activeScan && !isGridStageView && (
            <div className="notice-banner info">
              <span className="inline-icon-text">
                {isManualRecognizing ? (
                  <>
                    <Loader2 size={14} className="lucide-spin" /> {t("stage.manualBannerReading")}
                  </>
                ) : (
                  <>
                    <Pencil size={14} /> {t("stage.manualBannerHint")}
                  </>
                )}
              </span>
              <button className="btn btn-sm" onClick={() => setManualDrawMode(false)}>
                {t("common.exit")}
              </button>
            </div>
          )}
          {eraseDrawMode && activeScan && !isGridStageView && (
            <div className="notice-banner">
              <span className="inline-icon-text">
                <Eraser size={14} /> {t("stage.eraseBannerHint")}
              </span>
              <button className="btn btn-sm" onClick={() => setEraseDrawMode(false)}>
                {t("common.exit")}
              </button>
            </div>
          )}
          {notice && (
            <div className={`notice-banner ${notice.type === "info" ? "info" : ""}`}>
              <span>{notice.text}</span>
              <button className="btn btn-sm" onClick={() => setNotice(null)}>
                {t("common.close")}
              </button>
            </div>
          )}

          <div className="stage-viewport-wrap">
          <div
            className={`stage-content ${isDragOver ? "drag-over" : ""} ${
              activeScan && !isGridStageView
                ? manualDrawMode || eraseDrawMode
                  ? "manual-draw-stage"
                  : isPanning
                  ? "pan-grabbing"
                  : "pan-grab"
                : ""
            }`}
            onMouseDown={handleStartPan}
            onWheel={handlePreviewWheel}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={handleDrop}
          >
            {!activeScan ? (
              <div className="empty-state">
                <div className="empty-icon"><ScanText size={28} /></div>
                <h2>{t("stage.emptyTitle")}</h2>
                <p>{t("stage.emptyDesc")}</p>
                <div className="empty-actions">
                  <button className="btn btn-primary" onClick={handleStartCapture}>
                    <Scissors size={15} /> {t("stage.emptyCaptureBtn")}
                  </button>
                  <button className="btn" onClick={handleOpenFilePicker}>
                    <FolderUp size={15} /> {t("stage.emptyUploadBtn")}
                  </button>
                </div>
                <div className="drop-hint">{t("stage.emptyDropHint")}</div>
              </div>
            ) : stageView === "crops" ? (
              croppedItems.length > 0 ? (
                <div className="crops-grid">
                  {croppedItems.map((crop) => (
                    <div key={crop.id} className="crop-card">
                      <div className="crop-card-header">
                        <span className="line-badge">
                          {t("stage.cropBadge", { index: crop.index })}
                        </span>
                        <span className="crop-meta">
                          {crop.width}×{crop.height}px
                        </span>
                        <a
                          className="btn btn-sm"
                          style={{ marginLeft: "auto", textDecoration: "none" }}
                          href={crop.imageDataUrl}
                          download={`crop_${crop.index}.png`}
                          title={t("stage.cropDownloadTitle")}
                        >
                          <Download size={13} />
                        </a>
                      </div>
                      <div
                        className="crop-card-body"
                        onClick={() =>
                          setZoomedStage({
                            key: crop.id,
                            label: `${t("stage.cropBadge", { index: crop.index })} (${crop.width}×${crop.height}px · x=${crop.x1}, y=${crop.y1})`,
                            imageDataUrl: crop.imageDataUrl,
                          })
                        }
                        title={t("stage.cropZoomTitle")}
                      >
                        <img
                          className="crop-card-img"
                          src={crop.imageDataUrl}
                          alt={t("stage.cropAlt", { index: crop.index })}
                        />
                      </div>
                      {crop.text && (
                        <div className="crop-card-text" title={crop.text}>
                          {crop.text}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="empty-state">
                  <div className="empty-icon"><Scissors size={26} /></div>
                  <h2>{t("stage.emptyCropsTitle")}</h2>
                  <p>{t("stage.emptyCropsDesc")}</p>
                  <div className="empty-actions">
                    <button className="btn btn-primary" onClick={() => setStageView("result")}>
                      {t("stage.backToResultImage")}
                    </button>
                  </div>
                </div>
              )
            ) : stageView === "stages" ? (
              activeScan.stages && activeScan.stages.length > 0 ? (
                <div className="stages-grid">
                  {activeScan.stages.map((st) => (
                    <div
                      key={st.key}
                      className="stage-card"
                      onClick={() => setZoomedStage(st)}
                      title={t("stage.clickToZoom")}
                    >
                      <div className="stage-card-header">{st.label}</div>
                      <div className="stage-card-body">
                        <img
                          className="stage-card-img"
                          src={st.imageDataUrl}
                          alt={st.label}
                        />
                      </div>
                      {st.description && (
                        <div className="stage-card-desc">{st.description}</div>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="empty-state">
                  <div className="empty-icon"><FlaskConical size={26} /></div>
                  <h2>{t("stage.emptyStagesTitle")}</h2>
                  <p>
                    {t("stage.emptyStagesDescPrefix")}{" "}
                    <strong>{t("stage.emptyStagesDescOption")}</strong>{" "}
                    {t("stage.emptyStagesDescSuffix")}
                  </p>
                  <div className="empty-actions">
                    <button className="btn btn-primary" onClick={() => setStageView("result")}>
                      {t("stage.backToResultImage")}
                    </button>
                  </div>
                </div>
              )
            ) : stageView === "classical_cv" ? (
              activeScan.cvStages && activeScan.cvStages.length > 0 ? (
                <div className="cv-stages-wrap">
                  {activeScan.cvMetrics && (
                    <div className="cv-metrics-bar">
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">{t("stage.cvStatus")}</span>
                        <strong className={activeScan.cvMetrics.enabled ? "cv-metric-on" : ""}>
                          {activeScan.cvMetrics.enabled ? t("stage.cvOn") : t("stage.cvOff")}
                        </strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">{t("stage.cvSharpnessBefore")}</span>
                        <strong>{activeScan.cvMetrics.sharpnessBefore.toFixed(1)}</strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">{t("stage.cvSharpnessAfter")}</span>
                        <strong className="cv-metric-on">
                          {activeScan.cvMetrics.sharpnessAfter.toFixed(1)}
                          {activeScan.cvMetrics.sharpnessBefore > 0
                            ? ` (${activeScan.cvMetrics.sharpnessAfter >= activeScan.cvMetrics.sharpnessBefore ? "+" : ""}${(
                                ((activeScan.cvMetrics.sharpnessAfter -
                                  activeScan.cvMetrics.sharpnessBefore) /
                                  activeScan.cvMetrics.sharpnessBefore) *
                                100
                              ).toFixed(0)}%)`
                            : ""}
                        </strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">{t("stage.cvUnsharpAmount")}</span>
                        <strong>{activeScan.cvMetrics.unsharpAmount.toFixed(2)}</strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">{t("stage.cvElapsed")}</span>
                        <strong>{activeScan.cvMetrics.elapsedMs.toFixed(1)} ms</strong>
                      </div>
                    </div>
                  )}
                  <div className="stages-grid">
                    {activeScan.cvStages.map((st) => (
                      <div
                        key={st.key}
                        className="stage-card"
                        onClick={() => setZoomedStage(st)}
                        title={t("stage.clickToZoom")}
                      >
                        <div className="stage-card-header">{st.label}</div>
                        <div className="stage-card-body">
                          <img
                            className="stage-card-img"
                            src={st.imageDataUrl}
                            alt={st.label}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="empty-state">
                  <div className="empty-icon"><Sparkles size={26} /></div>
                  <h2>{t("stage.emptyCvTitle")}</h2>
                  <p>
                    {t("stage.emptyCvDesc1")} <strong>{t("stage.emptyCvDescOpt1")}</strong>{" "}
                    {t("stage.emptyCvDescAnd")} <strong>{t("stage.emptyCvDescOpt2")}</strong>{" "}
                    {t("stage.emptyCvDesc2")} <strong>{t("stage.rescan")}</strong>{" "}
                    {t("stage.emptyCvDescOr")} <strong>{t("stage.rerecognize")}</strong>{" "}
                    {t("stage.emptyCvDesc3")}
                  </p>
                  <div className="empty-actions">
                    {!settings.classicalCv && (
                      <button
                        className="btn btn-primary"
                        onClick={() =>
                          setSettings((prev) => ({
                            ...prev,
                            classicalCv: true,
                            includeStages: true,
                          }))
                        }
                      >
                        {t("stage.enableCvBtn")}
                      </button>
                    )}
                    <button className="btn" onClick={() => setStageView("result")}>
                      {t("stage.backToResultImage")}
                    </button>
                  </div>
                </div>
              )
            ) : stageView === "svtr_inspect" ? (
              (() => {
                const svtrData = svtrInspectByScanId[activeScan.id];
                const hasBoxes =
                  (activeScan.detectedBoxes?.length ?? 0) > 0 || activeScan.boxes.length > 0;
                if (!activeScan.imageDataUrl || !hasBoxes) {
                  return (
                    <div className="empty-state">
                      <div className="empty-icon"><Cpu size={26} /></div>
                      <h2>Chưa có khung chữ để phân tích SVTR VN</h2>
                      <p>
                        Hãy chạy phát hiện vùng chữ (CRAFT / DBNet / YOLO) trên một ảnh trước, sau đó mở tab{" "}
                        <strong>SVTR VN</strong> để xem chi tiết từng bước nhận dạng.
                      </p>
                      <div className="empty-actions">
                        <button className="btn btn-primary" onClick={() => setStageView("result")}>
                          {t("stage.backToResultImage")}
                        </button>
                      </div>
                    </div>
                  );
                }
                if (isInspectingSvtr && !svtrData) {
                  return (
                    <div className="empty-state">
                      <div className="empty-icon"><Loader2 size={26} className="lucide-spin" /></div>
                      <h2>Đang phân tích bằng SVTRv2 VN Finetuned...</h2>
                      <p>
                        Đang chạy tiền xử lý, suy luận ONNX và trích xuất phân phối xác suất CTC trên từng khung chữ.
                      </p>
                    </div>
                  );
                }
                if (svtrInspectError && !svtrData) {
                  return (
                    <div className="empty-state">
                      <div className="empty-icon"><Cpu size={26} /></div>
                      <h2>Không thể phân tích SVTR VN</h2>
                      <p>{svtrInspectError}</p>
                      <div className="empty-actions">
                        <button
                          className="btn btn-primary"
                          onClick={() => void runSvtrInspect(true)}
                        >
                          <RefreshCw size={13} /> Thử lại
                        </button>
                      </div>
                    </div>
                  );
                }
                if (!svtrData) return null;

                return (
                  <div className="svtr-inspect-wrap">
                    <div className="svtr-summary-bar">
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">Mô hình Recognition</span>
                        <strong className="cv-metric-on">{svtrData.modelId}</strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">Bộ từ điển (Vocab + ε)</span>
                        <strong>{svtrData.vocabSize.toLocaleString()} lớp</strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">Chiều cao chuẩn</span>
                        <strong>H = {svtrData.imgHeight}px (max W = {svtrData.maxWidth}px)</strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">Số khung phân tích</span>
                        <strong>{svtrData.items.length} khung</strong>
                      </div>
                      <div className="cv-metric-pill">
                        <span className="cv-metric-label">Thời gian suy luận</span>
                        <strong>{svtrData.elapsedMs.toFixed(1)} ms</strong>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ marginLeft: "auto" }}
                        disabled={isInspectingSvtr}
                        onClick={() => void runSvtrInspect(true)}
                      >
                        <RefreshCw size={12} className={isInspectingSvtr ? "lucide-spin" : ""} />{" "}
                        {isInspectingSvtr ? "Đang chạy..." : "Chạy lại phân tích"}
                      </button>
                    </div>

                    <div className="svtr-pipeline-banner">
                      <strong>Luồng hoạt động SVTRv2 VN Finetuned (Single Visual Model + CTC):</strong>{" "}
                      1. Cắt khung từ Detector → 2. Xác định độ sáng nền &amp; đảo cực (nếu nền sáng), giãn tương phản p1–p99, resize về H={svtrData.imgHeight}px &amp; pad → 3. Mạng SVTRv2 (Local/Global Mixing) nén chiều cao H→1 tạo chuỗi <code>T</code> vector đặc trưng ngang → 4. Linear + Softmax dự đoán xác suất trên {svtrData.vocabSize.toLocaleString()} ký tự ở mỗi bước <code>t</code> → 5. CTC Collapse (gộp ký tự lặp liên tiếp, loại bỏ blank <code>ε</code>).
                    </div>

                    <div className="svtr-cards-list">
                      {svtrData.items.map((item) => {
                        const emittedSteps = item.steps.filter((s) => s.isEmitted);
                        const dupCount = item.steps.filter((s) => s.isDuplicate).length;
                        const blankCount = item.steps.filter((s) => s.isBlank).length;
                        return (
                          <div key={`${item.id}-${item.index}`} className="svtr-box-card">
                            <div className="svtr-box-header">
                              <div className="svtr-box-title-group">
                                <span className="svtr-box-badge">Khung #{item.index}</span>
                                <span className="svtr-box-meta">
                                  ({item.x1}, {item.y1})–({item.x2}, {item.y2}) · Gốc {item.origWidth}×{item.origHeight}px → Tensor 1×{item.tensorChannels}×{item.tensorHeight}×{item.tensorWidth} · {item.tSteps} bước CTC
                                </span>
                                <span className={`svtr-pill ${item.isDarkBg ? "pill-dark" : "pill-light"}`}>
                                  {item.isDarkBg ? "Nền tối" : "Nền sáng"} (med={item.bgMedian.toFixed(0)}) · {item.usedInvert ? "Đã đảo cực" : "Giữ nguyên cực"}
                                </span>
                                {item.usedFallback && (
                                  <span className="svtr-pill pill-warn">2-pass Fallback</span>
                                )}
                                {item.rotatedVertical && (
                                  <span className="svtr-pill pill-info">Xoay dọc 90°</span>
                                )}
                              </div>
                              <div className="svtr-box-result">
                                <span className="svtr-result-text">
                                  {item.text || "(Trống)"}
                                </span>
                                <span className="svtr-result-conf">
                                  {(item.confidence * 100).toFixed(1)}%
                                </span>
                              </div>
                            </div>

                            <div className="svtr-visual-row">
                              <div
                                className="svtr-visual-col"
                                onClick={() =>
                                  setZoomedStage({
                                    key: `svtr-crop-${item.index}`,
                                    label: `Khung #${item.index} — 1. Ảnh cắt gốc (${item.origWidth}×${item.origHeight}px)`,
                                    imageDataUrl: item.cropDataUrl,
                                    description: `Vùng ảnh được cắt ra từ tọa độ Detection (${item.x1}, ${item.y1})–(${item.x2}, ${item.y2}) với lề đệm 6px. Độ sáng trung vị viền = ${item.bgMedian.toFixed(1)} (${item.isDarkBg ? "nền tối" : "nền sáng"}).`,
                                  })
                                }
                              >
                                <div className="svtr-visual-label">1. Ảnh cắt từ Detection</div>
                                <div className="svtr-visual-img-wrap">
                                  <img src={item.cropDataUrl} alt={`Crop ${item.index}`} />
                                </div>
                              </div>

                              <div
                                className="svtr-visual-col"
                                onClick={() =>
                                  setZoomedStage({
                                    key: `svtr-pre-${item.index}`,
                                    label: `Khung #${item.index} — 2. Tiền xử lý SVTR VN (1×${item.tensorChannels}×${item.tensorHeight}×${item.tensorWidth})`,
                                    imageDataUrl: item.preprocessedDataUrl,
                                    description: `Ảnh sau chuyển Grayscale, ${item.usedInvert ? "đảo cực màu (255 - I) để khớp miền huấn luyện VN" : "giữ nguyên cực màu"}, giãn tương phản p1–p99, thêm viền đệm (10% Y / 12% X), resize về chiều cao H=${item.tensorHeight}px, làm nét nhẹ (nếu chữ nhỏ < 28px) và pad phải về chiều rộng ${item.tensorWidth}px chia hết cho 4.`,
                                  })
                                }
                              >
                                <div className="svtr-visual-label">
                                  2. Tensor đầu vào ({item.tensorHeight}×{item.tensorWidth})
                                </div>
                                <div className="svtr-visual-img-wrap">
                                  <img src={item.preprocessedDataUrl} alt={`Preproc ${item.index}`} />
                                </div>
                              </div>

                              <div
                                className="svtr-visual-col svtr-visual-col-wide"
                                onClick={() =>
                                  setZoomedStage({
                                    key: `svtr-tl-${item.index}`,
                                    label: `Khung #${item.index} — 3. Căn chỉnh ${item.tSteps} bước thời gian CTC`,
                                    imageDataUrl: item.timelineOverlayDataUrl,
                                    description: `SVTRv2 nén chiều cao H về 1 nhưng giữ nguyên chiều ngang thành T=${item.tSteps} cột thời gian (mỗi đường kẻ xanh lơ là 1 bước t). Cột màu XANH LÁ là bước phát sinh ký tự mới (${emittedSteps.length} ký tự), cột màu VÀNG là ký tự lặp liên tiếp được CTC tự động gộp (${dupCount} bước), phần còn lại là blank ε (${blankCount} bước).`,
                                  })
                                }
                              >
                                <div className="svtr-visual-label">
                                  3. Lưới {item.tSteps} bước CTC (Xanh: phát sinh · Vàng: lặp bị gộp)
                                </div>
                                <div className="svtr-visual-img-wrap">
                                  <img src={item.timelineOverlayDataUrl} alt={`Timeline ${item.index}`} />
                                </div>
                              </div>
                            </div>

                            <div className="svtr-ctc-section">
                              <div className="svtr-ctc-row">
                                <div className="svtr-ctc-row-title">
                                  Raw Argmax ({item.tSteps} bước: {emittedSteps.length} giữ · {dupCount} lặp · {blankCount} blank ε):
                                </div>
                                <div className="svtr-raw-tokens">
                                  {item.steps.map((st) => (
                                    <span
                                      key={st.step}
                                      className={`svtr-raw-tok ${
                                        st.isEmitted
                                          ? "tok-emitted"
                                          : st.isDuplicate
                                            ? "tok-dup"
                                            : "tok-blank"
                                      }`}
                                      title={`t=${st.step} · Top-1: "${st.token}" (${(st.prob * 100).toFixed(1)}%) · Top-2: "${st.secondToken}" (${(st.secondProb * 100).toFixed(1)}%)`}
                                    >
                                      {st.token}
                                    </span>
                                  ))}
                                </div>
                              </div>

                              <div className="svtr-ctc-row">
                                <div className="svtr-ctc-row-title">
                                  Ký tự sau CTC Collapse ({emittedSteps.length}):
                                </div>
                                <div className="svtr-emitted-chips">
                                  {emittedSteps.length > 0 ? (
                                    emittedSteps.map((st) => (
                                      <div
                                        key={`em-${st.step}`}
                                        className="svtr-char-chip"
                                        title={`Bước t=${st.step} · Top-2: "${st.secondToken}" (${(st.secondProb * 100).toFixed(1)}%)`}
                                      >
                                        <span className="svtr-char-glyph">{st.token}</span>
                                        <span className="svtr-char-prob">
                                          {(st.prob * 100).toFixed(1)}%
                                        </span>
                                        <span className="svtr-char-meta">
                                          t={st.step}
                                          {st.secondProb >= 0.01
                                            ? ` · #2:${st.secondToken}(${(st.secondProb * 100).toFixed(0)}%)`
                                            : ""}
                                        </span>
                                      </div>
                                    ))
                                  ) : (
                                    <span className="svtr-empty-hint">
                                      Tất cả {item.tSteps} bước đều dự đoán blank (ε).
                                    </span>
                                  )}
                                </div>
                              </div>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })()
            ) : stageView === "translated" ? (
              <div
                className="preview-frame preview-transform-layer"
                style={{
                  transform: `translate(${previewPan.x}px, ${previewPan.y}px) scale(${previewZoom})`,
                }}
              >
                <img
                  className="preview-img"
                  src={
                    compareOriginalImage
                      ? activeScan.imageDataUrl
                      : activeTranslatedEntry?.dataUrl || activeScan.imageDataUrl
                  }
                  alt={
                    activeScan.fileName
                      ? t("stage.translatedImageLabel", { name: activeScan.fileName })
                      : t("stage.altTranslated")
                  }
                  draggable={false}
                />
                {activeScan.boxes.length > 0 && (
                  <svg
                    className="preview-svg"
                    viewBox={`0 0 ${activeScan.imageWidth} ${activeScan.imageHeight}`}
                    preserveAspectRatio="none"
                  >
                    {activeScan.boxes.map((box) => (
                      <rect
                        key={box.id}
                        className={`bbox-rect translated-hitbox ${
                          activeBoxId === box.id ? "active" : ""
                        }`}
                        x={box.x1}
                        y={box.y1}
                        width={Math.max(1, box.x2 - box.x1)}
                        height={Math.max(1, box.y2 - box.y1)}
                        rx={3}
                        onMouseDown={(e) => e.stopPropagation()}
                        onMouseEnter={() => setActiveBoxId(box.id)}
                        onClick={(e) => {
                          e.stopPropagation();
                          jumpToOcrBox(box.id);
                        }}
                      >
                        <title>
                          {activeTranslatedEntry?.translations?.[box.id]
                            ? `${box.text}\n→ ${activeTranslatedEntry.translations[box.id]}`
                            : box.text}
                        </title>
                      </rect>
                    ))}
                  </svg>
                )}
              </div>
            ) : stageView === "detection" ? (
              <div
                className="preview-frame preview-transform-layer"
                style={{
                  transform: `translate(${previewPan.x}px, ${previewPan.y}px) scale(${previewZoom})`,
                }}
              >
                {activeScan.imageDataUrl ? (
                  <img
                    className="preview-img"
                    src={activeScan.imageDataUrl}
                    alt={activeScan.fileName ?? t("stage.altDetection")}
                    draggable={false}
                  />
                ) : (
                  <div
                    style={{
                      width: Math.min(activeScan.imageWidth, 640),
                      height: Math.min(activeScan.imageHeight, 360),
                      background: "var(--bg-elevated)",
                    }}
                  />
                )}

                {showBoxes && activeScan.detectedBoxes && activeScan.detectedBoxes.length > 0 && (
                  <svg
                    className="preview-svg"
                    viewBox={`0 0 ${activeScan.imageWidth} ${activeScan.imageHeight}`}
                    preserveAspectRatio="none"
                  >
                    {activeScan.detectedBoxes.map((box) => {
                      const isActive = activeDetectId === box.id;
                      const label = `#${box.index}`;
                      const tagW = Math.max(22, label.length * 8 + 8);
                      const tagH = 16;
                      const tagY = box.y1 >= tagH ? box.y1 - tagH : box.y1;
                      return (
                        <g key={box.id}>
                          <rect
                            className={`bbox-detect-rect ${isActive ? "active" : ""}`}
                            x={box.x1}
                            y={box.y1}
                            width={Math.max(1, box.x2 - box.x1)}
                            height={Math.max(1, box.y2 - box.y1)}
                            rx={3}
                            onMouseDown={(e) => e.stopPropagation()}
                            onMouseEnter={() => setActiveDetectId(box.id)}
                            onClick={(e) => {
                              e.stopPropagation();
                              jumpToDetectBox(box.id);
                            }}
                          />
                          <rect
                            className={`bbox-index-bg ${isActive ? "active" : ""}`}
                            x={box.x1}
                            y={tagY}
                            width={tagW}
                            height={tagH}
                            rx={3}
                          />
                          <text
                            className="bbox-index-text"
                            x={box.x1 + 4}
                            y={tagY + 12}
                          >
                            {label}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                )}
              </div>
            ) : (
              <div
                ref={previewFrameRef}
                className={`preview-frame preview-transform-layer ${
                  manualDrawMode || eraseDrawMode ? "manual-draw" : ""
                }`}
                style={{
                  transform: `translate(${previewPan.x}px, ${previewPan.y}px) scale(${previewZoom})`,
                }}
                onMouseDown={handleManualDrawStart}
              >
                {activeScan.imageDataUrl ? (
                  <img
                    className="preview-img"
                    src={activeScan.imageDataUrl}
                    alt={activeScan.fileName ?? t("stage.altScanned")}
                    draggable={false}
                  />
                ) : (
                  <div
                    style={{
                      width: Math.min(activeScan.imageWidth, 640),
                      height: Math.min(activeScan.imageHeight, 360),
                      background: "var(--bg-elevated)",
                    }}
                  />
                )}

                {((showBoxes && activeScan.boxes.length > 0) || manualDraftBox) && (
                  <svg
                    className="preview-svg"
                    viewBox={`0 0 ${activeScan.imageWidth} ${activeScan.imageHeight}`}
                    preserveAspectRatio="none"
                  >
                    {showBoxes &&
                      activeScan.boxes.map((box) => (
                        <rect
                          key={box.id}
                          className={`bbox-rect ${activeBoxId === box.id ? "active" : ""}`}
                          style={
                            manualDrawMode || eraseDrawMode ? { pointerEvents: "none" } : undefined
                          }
                          x={box.x1}
                          y={box.y1}
                          width={Math.max(1, box.x2 - box.x1)}
                          height={Math.max(1, box.y2 - box.y1)}
                          rx={3}
                          onMouseDown={(e) => e.stopPropagation()}
                          onMouseEnter={() => {
                            if (!manualDrawMode && !eraseDrawMode) setActiveBoxId(box.id);
                          }}
                          onClick={(e) => {
                            if (manualDrawMode || eraseDrawMode) return;
                            e.stopPropagation();
                            jumpToOcrBox(box.id);
                          }}
                        />
                      ))}
                    {manualDraftBox && (
                      <rect
                        className={eraseDrawMode ? "bbox-erase-draft" : "bbox-manual-draft"}
                        x={manualDraftBox.x1}
                        y={manualDraftBox.y1}
                        width={Math.max(1, manualDraftBox.x2 - manualDraftBox.x1)}
                        height={Math.max(1, manualDraftBox.y2 - manualDraftBox.y1)}
                        rx={3}
                      />
                    )}
                  </svg>
                )}
              </div>
            )}
          </div>

          {activeScan && !isGridStageView && (
            <div
              className="stage-floating-zoom"
              title={t("stage.zoomHelpTitle")}
              onMouseDown={(e) => e.stopPropagation()}
              onWheel={(e) => e.stopPropagation()}
            >
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  setPreviewZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))
                }
                title={t("common.zoomOut")}
              >
                <Minus size={13} />
              </button>
              <button
                type="button"
                className="btn btn-sm vbar-zoom-val"
                onClick={() => {
                  setPreviewZoom(1);
                  setPreviewPan({ x: 0, y: 0 });
                }}
                title={t("common.resetZoomAndCenter")}
              >
                {Math.round(previewZoom * 100)}%
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  setPreviewZoom((z) => Math.min(4, +(z + 0.25).toFixed(2)))
                }
                title={t("common.zoomIn")}
              >
                <Plus size={13} />
              </button>
              {activeScan.imageDataUrl && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    const imgUrl =
                      stageView === "translated" &&
                      !compareOriginalImage &&
                      activeTranslatedEntry?.dataUrl
                        ? activeTranslatedEntry.dataUrl
                        : activeScan.imageDataUrl!;
                    const baseName =
                      activeScan.fileName ??
                      `${activeScan.region.width}×${activeScan.region.height}px`;
                    setLightboxZoom(1);
                    setZoomedStage({
                      key: `preview-${activeScan.id}-${stageView}`,
                      label:
                        stageView === "translated" && !compareOriginalImage
                          ? t("stage.translatedImageLabel", { name: baseName })
                          : baseName,
                      imageDataUrl: imgUrl,
                    });
                  }}
                  title={t("stage.fullscreenTitle")}
                >
                  <Maximize2 size={13} />
                </button>
              )}
            </div>
          )}

          {activeScan && (
            <button
              type="button"
              className="btn btn-sm stage-floating-collapse"
              onClick={() => setPreviewExpanded(false)}
              onMouseDown={(e) => e.stopPropagation()}
              title={t("stage.collapsePreviewTitle")}
              aria-label={t("stage.collapsePreviewTitle")}
            >
              <ChevronLeft size={14} /> {t("nav.collapse")}
            </button>
          )}
          </div>
          </div>
        </main>
              {activeScan && (
                <div
                  className={`preview-resize-handle-v ${isResizingPreview ? "dragging" : ""}`}
                  onMouseDown={handleStartPreviewResize}
                  title={t("stage.resizeHandleTitle")}
                >
                  <span className="preview-resize-grip-v" />
                </div>
              )}
            </div>
          )}

          {/* Màn hình chính: Trái = Kết quả OCR | Phải = Giao diện Dịch & Phân tích từ (kiểu Mazii) */}
          {activeScan && (
            <div className="ocr-translate-main">
              {/* Left: OCR Text Results OR Raw Detection Regions */}
              <section className="panel panel-ocr-main">
          {stageView === "detection" ? (
            <>
              <div className="panel-header">
                <span className="panel-title">
                  {t("ocrPanel.detectionTitle", {
                    count: activeScan?.detectedBoxes?.length ?? 0,
                  })}
                </span>
                <span style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                  {t("ocrPanel.readingOrder", {
                    count: activeScan?.detectedBoxes?.length ?? 0,
                  })}
                </span>
              </div>
              <div className="panel-body">
                {!activeScan || !activeScan.detectedBoxes || activeScan.detectedBoxes.length === 0 ? (
                  <div style={{ fontSize: 12.5, color: "var(--text-muted)", padding: 8 }}>
                    {t("ocrPanel.noDetection")}
                  </div>
                ) : (
                  activeScan.detectedBoxes.map((box) => {
                    const bw = box.x2 - box.x1;
                    const bh = box.y2 - box.y1;
                    return (
                      <div
                        key={box.id}
                        ref={(el) => {
                          if (el) detectCardRefs.current.set(box.id, el);
                          else detectCardRefs.current.delete(box.id);
                        }}
                        className={`ocr-card ${activeDetectId === box.id ? "active" : ""} ${
                          flashedBoxId === box.id ? "flash-jump" : ""
                        }`}
                        onMouseEnter={() => setActiveDetectId(box.id)}
                        onClick={() => setActiveDetectId(box.id)}
                        style={{ cursor: "pointer" }}
                      >
                        <div className="ocr-card-top">
                          <span className="line-badge">
                            {t("ocrPanel.regionBadge", { index: box.index })}
                          </span>
                          <span className="conf-badge">
                            {bw} × {bh} px
                          </span>
                        </div>
                        <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                          {t("ocrPanel.coords", {
                            x1: box.x1,
                            y1: box.y1,
                            x2: box.x2,
                            y2: box.y2,
                          })}
                        </div>
                      </div>
                    );
                  })
                )}
              </div>
            </>
          ) : (
            <>
              <div className="panel-header">
                <span className="panel-title">
                  ({filteredBoxes.length})
                </span>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>

                  <button
                    className={`btn btn-sm ${mergeMode ? "btn-primary" : ""}`}
                    disabled={!activeScan || activeScan.boxes.length < 2}
                    onClick={() => {
                      setMergeMode((prev) => {
                        if (prev) setSelectedMergeIds([]);
                        return !prev;
                      });
                    }}
                    title={t("ocrPanel.mergeModeTitle")}
                  >
                    {mergeMode ? t("ocrPanel.merging") : t("ocrPanel.mergeLines")}
                  </button>
                  <button
                    className="btn btn-sm btn-primary"
                    disabled={!activeScan || activeScan.boxes.length === 0}
                    onClick={handleCopyAll}
                  >
                    {copiedId === "all" ? (
                      <>
                        <Check size={13} /> {t("ocrPanel.copied")}
                      </>
                    ) : (
                      <>
                        <Copy size={13} /> {t("ocrPanel.copyAll")}
                      </>
                    )}
                  </button>
                </div>
              </div>

              <div className="search-box">
                <input
                  className="text-input"
                  type="text"
                  placeholder={t("ocrPanel.filterPlaceholder")}
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                />
              </div>

              {(mergeMode || (activeScan && (undoMergeMap[activeScan.id]?.length ?? 0) > 0)) && (
                <div className="merge-toolbar">
                  {mergeMode ? (
                    <>
                      <div className="merge-toolbar-row">
                        <span className="merge-count">
                          {t("ocrPanel.selectedCountPrefix")} <strong>{selectedMergeIds.length}</strong>{" "}
                          {t("ocrPanel.selectedCountSuffix")}
                        </span>
                        <select
                          className="select-input merge-join-select"
                          value={mergeJoinMode}
                          onChange={(e) =>
                            setMergeJoinMode(
                              e.target.value as "auto" | "none" | "space" | "newline"
                            )
                          }
                          title={t("ocrPanel.joinModeTitle")}
                        >
                          <option value="auto">{t("ocrPanel.joinAuto")}</option>
                          <option value="none">{t("ocrPanel.joinNone")}</option>
                          <option value="space">{t("ocrPanel.joinSpace")}</option>
                          <option value="newline">{t("ocrPanel.joinNewline")}</option>
                        </select>
                      </div>
                      <div className="merge-toolbar-row">
                        <button
                          className="btn btn-sm btn-primary"
                          disabled={selectedMergeIds.length < 2}
                          onClick={handleMergeSelected}
                        >
                          {t("ocrPanel.mergeBtn")}{" "}
                          {selectedMergeIds.length >= 2 ? `(${selectedMergeIds.length})` : ""}
                        </button>
                        <button
                          className="btn btn-sm btn-danger"
                          disabled={selectedMergeIds.length === 0}
                          onClick={handleRemoveSelected}
                          title={t("ocrPanel.removeSelectedTitle")}
                        >
                          {t("ocrPanel.removeBtn")}{" "}
                          {selectedMergeIds.length > 0 ? `(${selectedMergeIds.length})` : ""}
                        </button>
                        {selectedMergeIds.length > 0 && (
                          <button
                            className="btn btn-sm"
                            onClick={() => setSelectedMergeIds([])}
                          >
                            {t("ocrPanel.clearSelection")}
                          </button>
                        )}
                        {activeScan && (undoMergeMap[activeScan.id]?.length ?? 0) > 0 && (
                          <button
                            className="btn btn-sm"
                            onClick={handleUndoMerge}
                            title={t("ocrPanel.undoTitle")}
                          >
                            <Undo2 size={13} /> {t("common.undo")}
                          </button>
                        )}
                        <button
                          className="btn btn-sm"
                          style={{ marginLeft: "auto" }}
                          onClick={() => {
                            setMergeMode(false);
                            setSelectedMergeIds([]);
                          }}
                        >
                          {t("common.done")}
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="merge-toolbar-row">
                      <span className="merge-count">
                        {t("ocrPanel.editedBoxesCount", {
                          count: undoMergeMap[activeScan?.id ?? ""]?.length ?? 0,
                        })}
                      </span>
                      <button
                        className="btn btn-sm"
                        style={{ marginLeft: "auto" }}
                        onClick={handleUndoMerge}
                      >
                        <Undo2 size={13} /> {t("common.undo")}
                      </button>
                    </div>
                  )}
                </div>
              )}

              <div className="panel-body">
                {!activeScan || filteredBoxes.length === 0 ? (
                  <div style={{ fontSize: 12.5, color: "var(--text-muted)", padding: 8 }}>
                    {activeScan
                      ? activeScan.boxes.length === 0
                        ? t("ocrPanel.noOcrYet")
                        : t("ocrPanel.noFilterMatch")
                      : t("ocrPanel.resultsPlaceholder")}
                  </div>
                ) : (
                  filteredBoxes.map((box, index) => {
                    const isMergeSelected = selectedMergeIds.includes(box.id);
                    return (
                      <div
                        key={box.id}
                        ref={(el) => {
                          if (el) ocrCardRefs.current.set(box.id, el);
                          else ocrCardRefs.current.delete(box.id);
                        }}
                        className={`ocr-card ocr-card-clickable ${
                          activeBoxId === box.id ? "active" : ""
                        } ${isMergeSelected ? "merge-selected" : ""} ${
                          flashedBoxId === box.id ? "flash-jump" : ""
                        }`}
                        onMouseEnter={() => setActiveBoxId(box.id)}
                        onClick={() => {
                          setActiveBoxId(box.id);
                          if (mergeMode) {
                            toggleMergeSelect(box.id);
                          } else if (box.text) {
                            const sel = window.getSelection()?.toString().trim() ?? "";
                            const matchedSel =
                              sel && sel !== box.text.trim() && box.text.includes(sel)
                                ? sel
                                : "";
                            setTranslateSelection(matchedSel);
                            setTranslateIndex(index);
                          }
                        }}
                        title={
                          mergeMode
                            ? t("ocrPanel.cardMergeTitle")
                            : box.text
                            ? t("ocrPanel.cardTranslateTitle")
                            : undefined
                        }
                      >
                        <div className="ocr-card-top">
                          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            {mergeMode && (
                              <input
                                type="checkbox"
                                checked={isMergeSelected}
                                onChange={() => toggleMergeSelect(box.id)}
                                onClick={(e) => e.stopPropagation()}
                                aria-label={t("ocrPanel.selectLineAria", { index: index + 1 })}
                              />
                            )}
                            <span className="line-badge">
                              {t("ocrPanel.lineBadge", { index: index + 1 })}
                            </span>
                          </div>
                          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            <span className="conf-badge">
                              {Math.round(box.confidence * 100)}%
                            </span>
                            <button
                              className="btn btn-sm"
                              disabled={index >= filteredBoxes.length - 1}
                              onClick={(e) => {
                                e.stopPropagation();
                                handleMergeDown(box.id);
                              }}
                              title={t("ocrPanel.mergeDownTitle")}
                              aria-label={t("ocrPanel.mergeDownAria", { index: index + 1 })}
                            >
                              <ArrowDownToLine size={13} />
                            </button>
                            <button
                              className="btn btn-sm"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleCopy(box.text, box.id);
                              }}
                            >
                              {copiedId === box.id ? <Check size={13} /> : <Copy size={13} />}
                            </button>
                            <button
                              className="btn btn-sm btn-danger"
                              onClick={(e) => {
                                e.stopPropagation();
                                handleRemoveBox(box.id);
                              }}
                              title={t("ocrPanel.removeBoxTitle")}
                              aria-label={t("ocrPanel.removeLineAria", { index: index + 1 })}
                            >
                              <X size={13} />
                            </button>
                          </div>
                        </div>
                        <p className="ocr-text">{box.text || t("ocrPanel.boxOnlyPlaceholder")}</p>
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}
              </section>

              {/* Right Main Area: Giao diện Dịch & Phân tích từ kiểu Mazii */}
              <TranslateModal
                backendUrl={settings.backendUrl}
                boxes={filteredBoxes}
                currentIndex={
                  translateIndex !== null && filteredBoxes[translateIndex]
                    ? translateIndex
                    : 0
                }
                ocrLanguage={activeScan.language}
                ocrModels={activeScanOcrModels}
                selectedOcrModelId={activeScanSelectedModelId}
                canRerecognize={Boolean(activeScan.imageDataUrl)}
                isRerecognizing={isRerecognizing}
                onRerecognizeBox={handleRerecognizeBox}
                onRerecognizeAll={handleRerecognizeAllBoxes}
                initialSelection={translateSelection}
                notebooks={notebooks}
                activeNotebookId={activeNotebookId}
                onSelectNotebookId={setActiveNotebookId}
                onOpenNotebook={() => {
                  setActiveTab("notebooks");
                  void refreshNotebooks();
                }}
                onSaveVocab={handleSaveVocabToNotebook}
                onSelectIndex={(idx) => {
                  setTranslateSelection("");
                  setTranslateIndex(idx);
                  const nextBox = filteredBoxes[idx];
                  if (nextBox) setActiveBoxId(nextBox.id);
                }}
                onRemoveBox={handleRemoveBox}
              />
            </div>
          )}
          </div>
        </div>
      )}
      </div>

      {/* Overlay Permission Confirmation Modal */}
      {pendingFloatingTarget && (
        <div className="modal-backdrop" onClick={() => setPendingFloatingTarget(null)}>
          <div className="modal-card" style={{ width: "min(460px, 92vw)" }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3 style={{ margin: 0, fontSize: 15 }}>{t("realtime.permTitle")}</h3>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setPendingFloatingTarget(null)}
                aria-label={t("common.close")}
              >
                <X size={14} />
              </button>
            </div>
            <p style={{ fontSize: 13, color: "var(--text-secondary)", lineHeight: 1.55, margin: "8px 0 14px" }}>
              {t("realtime.permBody")}
            </p>
            <div
              style={{
                padding: "8px 10px",
                borderRadius: 8,
                background: "var(--bg-elevated)",
                border: "1px solid var(--border-subtle)",
                fontSize: 12.5,
                marginBottom: 14,
              }}
            >
              <strong>{pendingFloatingTarget.title}</strong> ({pendingFloatingTarget.width} ×{" "}
              {pendingFloatingTarget.height} px)
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setPendingFloatingTarget(null)}
              >
                {t("common.cancel")}
              </button>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={handleConfirmOverlayPermission}
              >
                <Radio size={13} /> {t("realtime.permGrantBtn")}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Zoomed Stage Lightbox */}
      {zoomedStage && (
        <div
          className="modal-backdrop"
          onClick={() => {
            setZoomedStage(null);
            setLightboxZoom(1);
          }}
        >
          <div className="stage-lightbox" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header" style={{ padding: "12px 16px", marginBottom: 0 }}>
              <h3>{zoomedStage.label}</h3>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    setLightboxZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))
                  }
                  title={t("common.zoomOut")}
                >
                  <Minus size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setLightboxZoom(1)}
                  title={t("common.resetZoom")}
                >
                  {Math.round(lightboxZoom * 100)}%
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    setLightboxZoom((z) => Math.min(4, +(z + 0.25).toFixed(2)))
                  }
                  title={t("common.zoomIn")}
                >
                  <Plus size={13} />
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setZoomedStage(null);
                    setLightboxZoom(1);
                  }}
                >
                  <X size={13} /> {t("common.close")}
                </button>
              </div>
            </div>
            <div
              className="stage-lightbox-body"
              onWheel={(e) => {
                e.preventDefault();
                const delta = e.deltaY < 0 ? 0.2 : -0.2;
                setLightboxZoom((z) =>
                  Math.max(0.5, Math.min(4, +(z + delta).toFixed(2)))
                );
              }}
            >
              <img
                className="stage-lightbox-img"
                src={zoomedStage.imageDataUrl}
                alt={zoomedStage.label}
                style={{
                  transform: `scale(${lightboxZoom})`,
                  transformOrigin: "center center",
                  transition: "transform 0.1s ease-out",
                }}
              />
            </div>
            {zoomedStage.description && (
              <div className="stage-lightbox-desc">{zoomedStage.description}</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
