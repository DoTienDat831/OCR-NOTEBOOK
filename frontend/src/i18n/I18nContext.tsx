import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import { emit, listen } from "@tauri-apps/api/event";
import {
  TRANSLATE_TARGET_STORAGE_KEY,
  UI_LANGUAGE_STORAGE_KEY,
  translations,
  type TranslationKey,
  type UiLanguage,
} from "./translations";

export const UI_LANGUAGE_SYNC_EVENT = "ocr-notebook-language-sync";
const TAURI_UI_LANG_EVENT = "ui-language-changed";

function isValidUiLanguage(value: string | null): value is UiLanguage {
  return value === "vi" || value === "en";
}

function readStoredUiLanguage(): UiLanguage {
  try {
    const saved = localStorage.getItem(UI_LANGUAGE_STORAGE_KEY);
    if (isValidUiLanguage(saved)) return saved;
  } catch {
    // ignore storage errors
  }
  return "vi";
}

interface I18nContextValue {
  lang: UiLanguage;
  setLang: (nextLang: UiLanguage) => void;
  t: (key: TranslationKey, params?: Record<string, string | number>) => string;
}

const I18nContext = createContext<I18nContextValue | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<UiLanguage>(readStoredUiLanguage);

  const setLang = useCallback((nextLang: UiLanguage) => {
    setLangState(nextLang);
    try {
      localStorage.setItem(UI_LANGUAGE_STORAGE_KEY, nextLang);
      // Đồng bộ luôn ngôn ngữ dịch đích mặc định theo ngôn ngữ giao diện
      localStorage.setItem(TRANSLATE_TARGET_STORAGE_KEY, nextLang);
    } catch {
      // ignore storage errors
    }
    window.dispatchEvent(
      new CustomEvent(UI_LANGUAGE_SYNC_EVENT, { detail: { lang: nextLang } })
    );
    emit(TAURI_UI_LANG_EVENT, nextLang).catch(() => {});
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang;
    try {
      localStorage.setItem(UI_LANGUAGE_STORAGE_KEY, lang);
    } catch {
      // ignore storage errors
    }
  }, [lang]);

  // Đồng bộ ngôn ngữ giữa tất cả các tab và cửa sổ Tauri (Main, Overlay, LiveOverlay, Toolbar)
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === UI_LANGUAGE_STORAGE_KEY && isValidUiLanguage(e.newValue)) {
        setLangState(e.newValue);
      }
    };
    window.addEventListener("storage", onStorage);

    let disposed = false;
    let unlistenTauri: (() => void) | undefined;
    listen<string>(TAURI_UI_LANG_EVENT, (event) => {
      if (isValidUiLanguage(event.payload)) {
        setLangState(event.payload);
      }
    })
      .then((fn) => {
        if (disposed) fn();
        else unlistenTauri = fn;
      })
      .catch(() => {});

    return () => {
      disposed = true;
      window.removeEventListener("storage", onStorage);
      if (unlistenTauri) unlistenTauri();
    };
  }, []);

  const t = useCallback(
    (key: TranslationKey, params?: Record<string, string | number>): string => {
      const dict = translations[lang] ?? translations.vi;
      let text: string = dict[key] ?? translations.vi[key] ?? key;
      if (params) {
        for (const [k, v] of Object.entries(params)) {
          text = text.replace(new RegExp(`\\{${k}\\}`, "g"), String(v));
        }
      }
      return text;
    },
    [lang]
  );

  const value = useMemo<I18nContextValue>(
    () => ({ lang, setLang, t }),
    [lang, setLang, t]
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error("useI18n must be used within an I18nProvider");
  }
  return ctx;
}
