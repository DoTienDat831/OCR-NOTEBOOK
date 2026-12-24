import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  ArrowRight,
  Crop,
  Eye,
  EyeOff,
  GripVertical,
  Loader2,
  Lock,
  RefreshCw,
  Search,
  Unlock,
  X,
} from "lucide-react";
import { useI18n } from "../i18n/I18nContext";
import { TRANSLATE_TARGET_STORAGE_KEY } from "../i18n/translations";
import { detectScreenRegion } from "../services/ocrApi";
import { translateText, type TranslateLangCode } from "../services/translateApi";
import type { AppSettings, ScreenRegion } from "../types/ocr";
import type { LiveOverlayBox } from "./LiveOverlayView";

function readSettings(): Partial<AppSettings> {
  try {
    const raw = localStorage.getItem("ocr-notebook-settings");
    if (raw) return JSON.parse(raw) as Partial<AppSettings>;
  } catch {
    // ignore
  }
  return {};
}

export function RealtimeToolbarView() {
  const { lang: uiLang, t } = useI18n();
  const [sourceLang, setSourceLang] = useState<"ja" | "en">("ja");
  const [targetLang, setTargetLang] = useState<Exclude<TranslateLangCode, "auto">>(() => {
    try {
      const saved = localStorage.getItem(TRANSLATE_TARGET_STORAGE_KEY);
      if (saved === "vi" || saved === "en" || saved === "ja") return saved;
    } catch {
      // ignore
    }
    return "vi";
  });
  const [autoMode, setAutoMode] = useState(false);
  const [locked, setLocked] = useState(false);
  const [overlayVisible, setOverlayVisible] = useState(true);
  const [hotkey, setHotkey] = useState("Alt+T");
  const [isScanning, setIsScanning] = useState(false);

  // Đồng bộ ngôn ngữ dịch đích khi người dùng đổi ngôn ngữ giao diện ở Cài đặt
  useEffect(() => {
    setTargetLang(uiLang);
  }, [uiLang]);

  const inFlightRef = useRef(false);
  const transCacheRef = useRef<Map<string, string>>(new Map());

  const runScanOnce = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setIsScanning(true);
    try {
      const region = await invoke<ScreenRegion>("get_live_overlay_region");
      const s = readSettings();
      const backendUrl = s.backendUrl || "http://127.0.0.1:8765";
      const scanMode = s.scanMode || "craft_jap";
      const minConfidence = typeof s.minConfidence === "number" ? s.minConfidence : 0.0;
      const modelId = s.modelsByLanguage?.jap || undefined;
      const coarseToFine = Boolean(s.coarseToFine);
      const classicalCv = Boolean(s.classicalCv);
      const autoCorrect = s.autoCorrect !== false;

      const scanRes = await detectScreenRegion(
        backendUrl,
        region,
        "ja",
        scanMode,
        minConfidence,
        false,
        true,
        modelId,
        coarseToFine,
        classicalCv,
        autoCorrect
      );

      const nextBoxes: LiveOverlayBox[] = [];
      const toTranslate: Array<{ idx: number; text: string }> = [];

      for (const b of scanRes.boxes) {
        const clean = b.text.trim();
        if (!clean) continue;
        const cacheKey = `${sourceLang}->${targetLang}::${clean}`;
        const cached = transCacheRef.current.get(cacheKey);
        const idx = nextBoxes.length;
        nextBoxes.push({
          id: `flt-${Date.now()}-${idx}`,
          x1: b.x1,
          y1: b.y1,
          x2: b.x2,
          y2: b.y2,
          text: clean,
          translatedText: cached ?? "",
        });
        if (!cached) {
          toTranslate.push({ idx, text: clean });
        }
      }

      if (toTranslate.length > 0) {
        await Promise.all(
          toTranslate.map(async ({ idx, text }) => {
            try {
              const res = await translateText(text, sourceLang, targetLang);
              const translated = (res.translatedText || text).trim();
              transCacheRef.current.set(`${sourceLang}->${targetLang}::${text}`, translated);
              nextBoxes[idx] = { ...nextBoxes[idx], translatedText: translated };
            } catch {
              nextBoxes[idx] = { ...nextBoxes[idx], translatedText: text };
            }
          })
        );
      }

      await invoke("update_live_overlay", {
        payload: {
          imageWidth: scanRes.imageWidth || region.width,
          imageHeight: scanRes.imageHeight || region.height,
          boxes: nextBoxes,
          statusText: "",
        },
      }).catch(() => {});
    } catch {
      // ignore transient errors
    } finally {
      inFlightRef.current = false;
      setIsScanning(false);
    }
  }, [sourceLang, targetLang]);

  // Tự động quét 1 lượt ngay khi thanh nổi vừa hiện ra
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void runScanOnce();
    }, 300);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Đăng ký phím tắt toàn cục
  useEffect(() => {
    invoke("set_realtime_hotkey", { hotkey: hotkey || null }).catch(() => {});
    return () => {
      invoke("set_realtime_hotkey", { hotkey: null }).catch(() => {});
    };
  }, [hotkey]);

  // Lắng nghe phím tắt, sự kiện PICK vùng mới & đồng bộ trạng thái khóa từ khung quét
  useEffect(() => {
    let disposed = false;
    let unlistenHotkey: (() => void) | undefined;
    let unlistenPicked: (() => void) | undefined;
    let unlistenMode: (() => void) | undefined;

    listen<string>("realtime-hotkey", () => {
      void runScanOnce();
    })
      .then((fn) => {
        if (disposed) fn();
        else unlistenHotkey = fn;
      })
      .catch(() => {});

    listen<ScreenRegion>("realtime-region-picked", () => {
      window.setTimeout(() => {
        void runScanOnce();
      }, 120);
    })
      .then((fn) => {
        if (disposed) fn();
        else unlistenPicked = fn;
      })
      .catch(() => {});

    listen<boolean>("live-overlay-mode", (event) => {
      setLocked(Boolean(event.payload));
    })
      .then((fn) => {
        if (disposed) fn();
        else unlistenMode = fn;
      })
      .catch(() => {});

    return () => {
      disposed = true;
      if (unlistenHotkey) unlistenHotkey();
      if (unlistenPicked) unlistenPicked();
      if (unlistenMode) unlistenMode();
    };
  }, [runScanOnce]);

  // Vòng lặp Auto mỗi 1.2 giây
  useEffect(() => {
    if (!autoMode) return;
    let cancelled = false;
    let timerId: number | null = null;
    const loop = async () => {
      if (cancelled) return;
      await runScanOnce();
      if (!cancelled) {
        timerId = window.setTimeout(loop, 1200);
      }
    };
    void loop();
    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
    };
  }, [autoMode, runScanOnce]);

  const handlePickRegion = async () => {
    await invoke("open_overlay", { hideMain: false }).catch(() => {});
  };

  const handleToggleLock = async () => {
    const next = !locked;
    setLocked(next);
    await invoke("set_live_overlay_clickthrough", { clickthrough: next }).catch(() => {});
  };

  const handleToggleVisible = async () => {
    const next = !overlayVisible;
    setOverlayVisible(next);
    await invoke("set_live_overlay_visible", { visible: next }).catch(() => {});
  };

  const handleClose = async () => {
    setAutoMode(false);
    await invoke("stop_floating_realtime").catch(() => {});
  };

  const handleStartDrag = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("button, select, input, a, option")) return;
    e.preventDefault();
    getCurrentWindow().startDragging().catch(() => {});
  };

  return (
    <div className="flt-hud-bar" onMouseDown={handleStartDrag}>
      <button
        type="button"
        className="flt-hud-btn flt-hud-btn-pick"
        onClick={() => void handlePickRegion()}
        title={t("realtime.changeRegion")}
      >
        <Crop size={12} />
        <span>{uiLang === "vi" ? "CHỌN" : "PICK"}</span>
      </button>

      <div className="flt-hud-lang">
        <select
          className="flt-hud-select flt-hud-lang-select"
          value={sourceLang}
          onChange={(e) => setSourceLang(e.target.value as "ja" | "en")}
          aria-label={uiLang === "vi" ? "Ngôn ngữ nguồn" : "Source language"}
        >
          <option value="ja">{uiLang === "vi" ? "NHẬT (日本語)" : "JAPANESE"}</option>
          <option value="en">{uiLang === "vi" ? "ANH (EN)" : "ENGLISH"}</option>
        </select>
        <span className="flt-hud-arrow-box">
          <ArrowRight size={11} />
        </span>
        <select
          className="flt-hud-select flt-hud-lang-select"
          value={targetLang}
          onChange={(e) => {
            const next = e.target.value as Exclude<TranslateLangCode, "auto">;
            setTargetLang(next);
            try {
              localStorage.setItem(TRANSLATE_TARGET_STORAGE_KEY, next);
            } catch {
              // ignore
            }
          }}
          aria-label={t("realtime.targetAria")}
        >
          <option value="vi">{uiLang === "vi" ? "TIẾNG VIỆT" : "VIETNAMESE"}</option>
          <option value="en">{uiLang === "vi" ? "TIẾNG ANH" : "ENGLISH"}</option>
          <option value="ja">{uiLang === "vi" ? "TIẾNG NHẬT" : "JAPANESE"}</option>
        </select>
      </div>

      <button
        type="button"
        className={`flt-hud-btn flt-hud-btn-scan ${isScanning ? "scanning" : ""}`}
        onClick={() => void runScanOnce()}
        disabled={isScanning}
        title={t("realtime.translateNowTitle")}
      >
        {isScanning ? <Loader2 size={12} className="lucide-spin" /> : <Search size={12} />}
        <span>{uiLang === "vi" ? "QUÉT" : "SCAN"}</span>
      </button>

      <button
        type="button"
        className={`flt-hud-btn flt-hud-btn-lock ${locked ? "is-locked" : ""}`}
        onClick={() => void handleToggleLock()}
        title={locked ? t("realtime.unlockRegionTitle") : t("realtime.lockRegionTitle")}
      >
        {locked ? <Lock size={12} /> : <Unlock size={12} />}
        <span>
          {locked
            ? uiLang === "vi"
              ? "ĐÃ KHÓA"
              : "LOCKED"
            : uiLang === "vi"
            ? "KHÓA"
            : "LOCK"}
        </span>
      </button>

      <button
        type="button"
        className={`flt-hud-btn flt-hud-btn-auto ${autoMode ? "active" : ""}`}
        onClick={() => setAutoMode((v) => !v)}
        title={t("realtime.triggerAuto")}
      >
        <RefreshCw size={11} className={autoMode ? "lucide-spin" : ""} />
        <span>{uiLang === "vi" ? "TỰ ĐỘNG" : "AUTO"}</span>
      </button>

      <select
        className="flt-hud-select flt-hud-hotkey"
        value={hotkey}
        onChange={(e) => setHotkey(e.target.value)}
        aria-label={t("realtime.hotkeyAria")}
        title={t("realtime.hotkeyLabel")}
      >
        <option value="Alt+T">Alt+T</option>
        <option value="Alt+Q">Alt+Q</option>
        <option value="F8">F8</option>
        <option value="F9">F9</option>
        <option value="F10">F10</option>
      </select>

      <button
        type="button"
        className="flt-hud-icon-btn"
        onClick={() => void handleToggleVisible()}
        title={overlayVisible ? t("stage.hideBoxes") : t("stage.showBoxes")}
      >
        {overlayVisible ? <Eye size={13} /> : <EyeOff size={13} />}
      </button>

      <button
        type="button"
        className="flt-hud-icon-btn flt-hud-close"
        onClick={() => void handleClose()}
        title={t("realtime.stop")}
        aria-label={t("realtime.stop")}
      >
        <X size={13} />
      </button>

      <div className="flt-hud-grip" data-tauri-drag-region title={t("realtime.dragToolbarTitle")}>
        <GripVertical size={14} />
      </div>
    </div>
  );
}
