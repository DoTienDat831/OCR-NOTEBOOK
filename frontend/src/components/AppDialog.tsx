import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { AlertTriangle, CheckCircle2, Info, X, XCircle } from "lucide-react";
import { useI18n } from "../i18n/I18nContext";

export type DialogTone = "info" | "success" | "warning" | "danger";

interface ConfirmOptions {
  title?: string;
  message: string;
  confirmText?: string;
  cancelText?: string;
  tone?: DialogTone;
}

interface AlertOptions {
  title?: string;
  message: string;
  okText?: string;
  tone?: DialogTone;
}

interface ToastItem {
  id: number;
  message: string;
  tone: DialogTone;
}

interface DialogState {
  kind: "confirm" | "alert";
  title?: string;
  message: string;
  confirmText?: string;
  cancelText?: string;
  tone: DialogTone;
  resolve: (value: boolean) => void;
}

interface AppDialogContextValue {
  confirm: (opts: ConfirmOptions | string) => Promise<boolean>;
  alert: (opts: AlertOptions | string) => Promise<void>;
  toast: (message: string, tone?: DialogTone, durationMs?: number) => void;
}

const AppDialogContext = createContext<AppDialogContextValue | null>(null);

function ToneIcon({ tone, size = 20 }: { tone: DialogTone; size?: number }) {
  if (tone === "success") return <CheckCircle2 size={size} />;
  if (tone === "warning") return <AlertTriangle size={size} />;
  if (tone === "danger") return <XCircle size={size} />;
  return <Info size={size} />;
}

export function AppDialogProvider({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  const [dialog, setDialog] = useState<DialogState | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastIdRef = useRef(0);
  const confirmBtnRef = useRef<HTMLButtonElement>(null);

  const confirm = useCallback((opts: ConfirmOptions | string) => {
    const o = typeof opts === "string" ? { message: opts } : opts;
    return new Promise<boolean>((resolve) => {
      setDialog({
        kind: "confirm",
        title: o.title,
        message: o.message,
        confirmText: o.confirmText,
        cancelText: o.cancelText,
        tone: o.tone ?? "warning",
        resolve,
      });
    });
  }, []);

  const alert = useCallback((opts: AlertOptions | string) => {
    const o = typeof opts === "string" ? { message: opts } : opts;
    return new Promise<void>((resolve) => {
      setDialog({
        kind: "alert",
        title: o.title,
        message: o.message,
        confirmText: o.okText,
        tone: o.tone ?? "info",
        resolve: () => resolve(),
      });
    });
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((x) => x.id !== id));
  }, []);

  const toast = useCallback(
    (message: string, tone: DialogTone = "info", durationMs = 3200) => {
      const id = ++toastIdRef.current;
      setToasts((prev) => [...prev.slice(-3), { id, message, tone }]);
      window.setTimeout(() => dismissToast(id), durationMs);
    },
    [dismissToast]
  );

  const closeDialog = useCallback(
    (result: boolean) => {
      setDialog((current) => {
        current?.resolve(result);
        return null;
      });
    },
    []
  );

  // Keyboard: Enter = confirm, Esc = cancel
  useEffect(() => {
    if (!dialog) return;
    confirmBtnRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        closeDialog(false);
      } else if (e.key === "Enter") {
        e.preventDefault();
        e.stopPropagation();
        closeDialog(true);
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [dialog, closeDialog]);

  const value = useMemo(() => ({ confirm, alert, toast }), [confirm, alert, toast]);

  const defaultTitle = (d: DialogState) => {
    if (d.title) return d.title;
    if (d.kind === "confirm") return t("dialog.confirmTitle");
    if (d.tone === "danger") return t("dialog.errorTitle");
    if (d.tone === "success") return t("dialog.successTitle");
    return t("dialog.infoTitle");
  };

  return (
    <AppDialogContext.Provider value={value}>
      {children}

      {dialog && (
        <div
          className="app-dialog-backdrop"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) closeDialog(false);
          }}
        >
          <div
            className={`app-dialog tone-${dialog.tone}`}
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="app-dialog-title"
          >
            <div className="app-dialog-head">
              <span className="app-dialog-icon">
                <ToneIcon tone={dialog.tone} />
              </span>
              <h3 id="app-dialog-title">{defaultTitle(dialog)}</h3>
              <button
                type="button"
                className="app-dialog-x"
                onClick={() => closeDialog(false)}
                aria-label={t("common.close")}
              >
                <X size={15} />
              </button>
            </div>
            <div className="app-dialog-body">{dialog.message}</div>
            <div className="app-dialog-actions">
              {dialog.kind === "confirm" && (
                <button type="button" className="btn btn-sm" onClick={() => closeDialog(false)}>
                  {dialog.cancelText ?? t("common.cancel")}
                </button>
              )}
              <button
                ref={confirmBtnRef}
                type="button"
                className={`btn btn-sm ${dialog.tone === "danger" ? "btn-dialog-danger" : "btn-primary"}`}
                onClick={() => closeDialog(true)}
              >
                {dialog.confirmText ?? (dialog.kind === "confirm" ? t("dialog.confirmBtn") : t("dialog.okBtn"))}
              </button>
            </div>
          </div>
        </div>
      )}

      {toasts.length > 0 && (
        <div className="app-toast-stack" role="status" aria-live="polite">
          {toasts.map((item) => (
            <div key={item.id} className={`app-toast tone-${item.tone}`}>
              <span className="app-toast-icon">
                <ToneIcon tone={item.tone} size={16} />
              </span>
              <span className="app-toast-msg">{item.message}</span>
              <button
                type="button"
                className="app-toast-x"
                onClick={() => dismissToast(item.id)}
                aria-label={t("common.close")}
              >
                <X size={13} />
              </button>
            </div>
          ))}
        </div>
      )}
    </AppDialogContext.Provider>
  );
}

export function useAppDialog(): AppDialogContextValue {
  const ctx = useContext(AppDialogContext);
  if (!ctx) {
    throw new Error("useAppDialog must be used within an AppDialogProvider");
  }
  return ctx;
}
