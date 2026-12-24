import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Lock, Unlock } from "lucide-react";
import { useI18n } from "../i18n/I18nContext";

export interface LiveOverlayBox {
  id: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  text: string;
  translatedText: string;
}

export interface LiveOverlayPayload {
  imageWidth: number;
  imageHeight: number;
  boxes: LiveOverlayBox[];
  statusText: string;
}

type ResizeDirection =
  | "East"
  | "North"
  | "NorthEast"
  | "NorthWest"
  | "South"
  | "SouthEast"
  | "SouthWest"
  | "West";

const RESIZE_HANDLES: Array<{ dir: ResizeDirection; cls: string }> = [
  { dir: "North", cls: "dir-n" },
  { dir: "South", cls: "dir-s" },
  { dir: "East", cls: "dir-e" },
  { dir: "West", cls: "dir-w" },
  { dir: "NorthWest", cls: "dir-nw" },
  { dir: "NorthEast", cls: "dir-ne" },
  { dir: "SouthWest", cls: "dir-sw" },
  { dir: "SouthEast", cls: "dir-se" },
];

function computeOverlayFontSize(boxHpx: number, boxWpx: number, textLen: number): number {
  const safeLen = Math.max(1, textLen);
  const areaFont = Math.sqrt((boxWpx * boxHpx) / (safeLen * 0.75));
  const heightCap = boxHpx * 0.68;
  return Math.max(10, Math.min(26, Math.floor(Math.min(areaFont, heightCap))));
}

export function LiveOverlayView() {
  const { t } = useI18n();
  const [locked, setLocked] = useState(false);
  const [payload, setPayload] = useState<LiveOverlayPayload>({
    imageWidth: Math.max(1, window.innerWidth),
    imageHeight: Math.max(1, window.innerHeight),
    boxes: [],
    statusText: "",
  });

  useEffect(() => {
    let disposed = false;
    let unlistenUpdate: (() => void) | undefined;
    let unlistenMode: (() => void) | undefined;

    listen<LiveOverlayPayload>("live-overlay-update", (event) => {
      if (event.payload) {
        setPayload(event.payload);
      }
    })
      .then((fn) => {
        if (disposed) fn();
        else unlistenUpdate = fn;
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
      if (unlistenUpdate) unlistenUpdate();
      if (unlistenMode) unlistenMode();
    };
  }, []);

  const imgW = Math.max(1, payload.imageWidth || window.innerWidth);
  const imgH = Math.max(1, payload.imageHeight || window.innerHeight);
  const viewW = Math.max(1, window.innerWidth);
  const viewH = Math.max(1, window.innerHeight);

  const handleToggleLock = async (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const next = !locked;
    setLocked(next);
    await invoke("set_live_overlay_clickthrough", { clickthrough: next }).catch(() => {});
  };

  const handleStartDrag = (e: React.MouseEvent) => {
    if (locked || e.button !== 0) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest(".live-overlay-lock-btn, .live-overlay-resize-handle")) {
      return;
    }
    e.preventDefault();
    getCurrentWindow().startDragging().catch(() => {});
  };

  const handleStartResize = (dir: ResizeDirection) => (e: React.MouseEvent) => {
    if (locked || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    getCurrentWindow().startResizeDragging(dir).catch(() => {});
  };

  return (
    <div
      className={`live-overlay-root ${locked ? "is-locked" : "is-editable"}`}
      onMouseDown={handleStartDrag}
    >
      <button
        type="button"
        className={`live-overlay-lock-btn ${locked ? "is-locked" : ""}`}
        onMouseDown={(e) => e.stopPropagation()}
        onClick={(e) => void handleToggleLock(e)}
        title={locked ? t("realtime.unlockRegionTitle") : t("realtime.lockRegionTitle")}
        aria-label={locked ? t("realtime.unlockRegionTitle") : t("realtime.lockRegionTitle")}
      >
        {locked ? <Lock size={13} /> : <Unlock size={13} />}
      </button>

      {!locked &&
        RESIZE_HANDLES.map(({ dir, cls }) => (
          <div
            key={dir}
            className={`live-overlay-resize-handle ${cls}`}
            onMouseDown={handleStartResize(dir)}
          />
        ))}

      {payload.boxes.map((box) => {
        if (!box.translatedText.trim()) return null;
        const leftPct = (box.x1 / imgW) * 100;
        const topPct = (box.y1 / imgH) * 100;
        const widthPct = (Math.max(4, box.x2 - box.x1) / imgW) * 100;
        const heightPct = (Math.max(4, box.y2 - box.y1) / imgH) * 100;

        const boxWpx = (widthPct / 100) * viewW;
        const boxHpx = (heightPct / 100) * viewH;
        const fontSize = computeOverlayFontSize(boxHpx, boxWpx, box.translatedText.length);

        return (
          <div
            key={box.id}
            className="live-overlay-box"
            style={{
              left: `${leftPct}%`,
              top: `${topPct}%`,
              width: `${widthPct}%`,
              minHeight: `${heightPct}%`,
              fontSize: `${fontSize}px`,
            }}
          >
            <span>{box.translatedText}</span>
          </div>
        );
      })}
    </div>
  );
}
