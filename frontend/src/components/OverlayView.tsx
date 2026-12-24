import { useCallback, useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useI18n } from "../i18n/I18nContext";
import type { ScreenRegion } from "../types/ocr";

interface DragRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

interface MonitorMetrics {
  x: number;
  y: number;
  width: number;
  height: number;
  scaleFactor: number;
}

export function OverlayView() {
  const { t } = useI18n();
  const [rect, setRect] = useState<DragRect | null>(null);
  const startRef = useRef<{ x: number; y: number } | null>(null);
  const rectRef = useRef<DragRect | null>(null);
  const submittingRef = useRef(false);
  const monitorRef = useRef<MonitorMetrics>({
    x: 0,
    y: 0,
    width: window.screen.width,
    height: window.screen.height,
    scaleFactor: window.devicePixelRatio || 1,
  });

  const handleCancel = useCallback(() => {
    startRef.current = null;
    rectRef.current = null;
    setRect(null);
    invoke("close_overlay").catch(() => {});
  }, []);

  useEffect(() => {
    window.focus();
    invoke<MonitorMetrics>("get_primary_monitor_metrics")
      .then((m) => {
        monitorRef.current = m;
      })
      .catch(() => {});

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        handleCancel();
      }
    };

    const onMouseMove = (e: MouseEvent) => {
      if (!startRef.current) return;
      const x1 = Math.min(startRef.current.x, e.clientX);
      const y1 = Math.min(startRef.current.y, e.clientY);
      const w = Math.abs(e.clientX - startRef.current.x);
      const h = Math.abs(e.clientY - startRef.current.y);
      const next = { left: x1, top: y1, width: w, height: h };
      rectRef.current = next;
      setRect(next);
    };

    const onMouseUp = async () => {
      const current = rectRef.current;
      if (!startRef.current || !current) {
        startRef.current = null;
        return;
      }
      startRef.current = null;

      if (current.width < 8 || current.height < 8) {
        rectRef.current = null;
        setRect(null);
        return;
      }

      if (submittingRef.current) return;
      submittingRef.current = true;

      const scale = monitorRef.current.scaleFactor || window.devicePixelRatio || 1;
      const region: ScreenRegion = {
        x: Math.round(monitorRef.current.x + current.left * scale),
        y: Math.round(monitorRef.current.y + current.top * scale),
        width: Math.round(current.width * scale),
        height: Math.round(current.height * scale),
        scaleFactor: scale,
      };

      try {
        await invoke("submit_region", { region });
      } catch {
        await invoke("close_overlay").catch(() => {});
      } finally {
        submittingRef.current = false;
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
  }, [handleCancel]);

  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button === 2) {
      e.preventDefault();
      handleCancel();
      return;
    }
    if (e.button !== 0) return;

    startRef.current = { x: e.clientX, y: e.clientY };
    const init = { left: e.clientX, top: e.clientY, width: 0, height: 0 };
    rectRef.current = init;
    setRect(init);
  };

  return (
    <div
      className="overlay-root"
      onMouseDown={handleMouseDown}
      onContextMenu={(e) => {
        e.preventDefault();
        handleCancel();
      }}
    >
      <div
        className="overlay-hint"
        onMouseDown={(e) => e.stopPropagation()}
        onMouseUp={(e) => e.stopPropagation()}
      >
        <span>{t("overlay.hintDrag")}</span>
        <span className="overlay-kbd">Esc</span>
        <span>{t("overlay.hintCancel")}</span>
        <button
          type="button"
          className="overlay-cancel-btn"
          onClick={handleCancel}
        >
          {t("common.cancel")}
        </button>
      </div>

      {rect && rect.width > 2 && rect.height > 2 && (
        <div
          className="overlay-selection"
          style={{
            left: rect.left,
            top: rect.top,
            width: rect.width,
            height: rect.height,
          }}
        >
          <div className="overlay-size-tag">
            {Math.round(rect.width * (monitorRef.current.scaleFactor || 1))} ×{" "}
            {Math.round(rect.height * (monitorRef.current.scaleFactor || 1))} px
          </div>
        </div>
      )}
    </div>
  );
}
