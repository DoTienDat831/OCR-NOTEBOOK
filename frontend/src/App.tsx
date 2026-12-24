import { useEffect, useState } from "react";
import { emit, listen } from "@tauri-apps/api/event";
import { AppDialogProvider } from "./components/AppDialog";
import { LiveOverlayView } from "./components/LiveOverlayView";
import { MainDashboard } from "./components/MainDashboard";
import { OverlayView } from "./components/OverlayView";
import { RealtimeToolbarView } from "./components/RealtimeToolbarView";
import { I18nProvider } from "./i18n/I18nContext";
import type { ThemeMode } from "./types/ocr";
import "./App.css";

const THEME_STORAGE_KEY = "ocr-notebook-theme-v2";
const TAURI_THEME_EVENT = "ui-theme-changed";

function isValidTheme(value: string | null): value is ThemeMode {
  return (
    value === "mint-gold-light" ||
    value === "mint-gold" ||
    value === "lavender" ||
    value === "lavender-dark" ||
    value === "light" ||
    value === "dark"
  );
}

function App() {
  const mode = new URLSearchParams(window.location.search).get("mode");
  const isOverlay = mode === "overlay";
  const isLiveOverlay = mode === "live-overlay";
  const isRealtimeToolbar = mode === "realtime-toolbar";

  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    return isValidTheme(saved) ? saved : "mint-gold";
  });

  useEffect(() => {
    document.body.className = isRealtimeToolbar
      ? "mode-realtime-toolbar"
      : isLiveOverlay
      ? "mode-live-overlay"
      : isOverlay
      ? "mode-overlay"
      : "mode-main";
    if (!isOverlay && !isLiveOverlay && !isRealtimeToolbar) {
      document.documentElement.setAttribute("data-theme", theme);
      localStorage.setItem(THEME_STORAGE_KEY, theme);
      emit(TAURI_THEME_EVENT, theme).catch(() => {});
    } else {
      document.documentElement.setAttribute("data-theme", theme);
    }
  }, [isOverlay, isLiveOverlay, isRealtimeToolbar, theme]);

  // Đồng bộ theme giữa cửa sổ chính và thanh điều khiển / khung quét nổi
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === THEME_STORAGE_KEY && isValidTheme(e.newValue)) {
        setTheme(e.newValue);
      }
    };
    window.addEventListener("storage", onStorage);

    let disposed = false;
    let unlisten: (() => void) | undefined;
    listen<string>(TAURI_THEME_EVENT, (event) => {
      if (isValidTheme(event.payload)) {
        setTheme(event.payload);
      }
    })
      .then((fn) => {
        if (disposed) fn();
        else unlisten = fn;
      })
      .catch(() => {});

    return () => {
      disposed = true;
      window.removeEventListener("storage", onStorage);
      if (unlisten) unlisten();
    };
  }, []);

  if (isRealtimeToolbar) {
    return (
      <I18nProvider>
        <RealtimeToolbarView />
      </I18nProvider>
    );
  }

  if (isLiveOverlay) {
    return (
      <I18nProvider>
        <LiveOverlayView />
      </I18nProvider>
    );
  }

  if (isOverlay) {
    return (
      <I18nProvider>
        <OverlayView />
      </I18nProvider>
    );
  }

  return (
    <I18nProvider>
      <AppDialogProvider>
        <MainDashboard
          theme={theme}
          onChangeTheme={setTheme}
        />
      </AppDialogProvider>
    </I18nProvider>
  );
}

export default App;
