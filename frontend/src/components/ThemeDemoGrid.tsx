import { Check } from "lucide-react";
import { useI18n } from "../i18n/I18nContext";
import type { TranslationKey } from "../i18n/translations";
import { THEME_OPTIONS, type ThemeMode } from "../types/ocr";

interface ThemeDemoGridProps {
  activeTheme: ThemeMode;
  onSelectTheme: (theme: ThemeMode) => void;
}

const THEME_META_KEYS: Record<ThemeMode, { badgeKey: TranslationKey; descKey: TranslationKey }> = {
  "mint-gold-light": {
    badgeKey: "theme.badgeLight",
    descKey: "theme.mintGoldLightDesc",
  },
  "mint-gold": {
    badgeKey: "theme.badgeDark",
    descKey: "theme.mintGoldDesc",
  },
  lavender: {
    badgeKey: "theme.badgeLight",
    descKey: "theme.lavenderDesc",
  },
  "lavender-dark": {
    badgeKey: "theme.badgeDark",
    descKey: "theme.lavenderDarkDesc",
  },
  light: {
    badgeKey: "theme.badgeLight",
    descKey: "theme.lightDesc",
  },
  dark: {
    badgeKey: "theme.badgeDark",
    descKey: "theme.darkDesc",
  },
};

export function ThemeDemoGrid({ activeTheme, onSelectTheme }: ThemeDemoGridProps) {
  const { t } = useI18n();

  return (
    <div className="theme-demo-grid" role="radiogroup" aria-label={t("settings.themeGroupAria")}>
      {THEME_OPTIONS.map((opt) => {
        const isSelected = activeTheme === opt.id;
        const meta = THEME_META_KEYS[opt.id];
        return (
          <button
            key={opt.id}
            type="button"
            role="radio"
            aria-checked={isSelected}
            className={`theme-demo-card ${isSelected ? "active" : ""}`}
            onClick={() => onSelectTheme(opt.id)}
          >
            {/* Live mini-app preview scoped with data-theme */}
            <div className="theme-demo-stage" data-theme={opt.id} aria-hidden="true">
              <div className="theme-demo-sidebar">
                <div className="theme-demo-logo brand-badge" />
                <div className="theme-demo-nav">
                  <span className="theme-demo-nav-item active" />
                  <span className="theme-demo-nav-item" />
                  <span className="theme-demo-nav-item" />
                </div>
                <span className="theme-demo-nav-bottom" />
              </div>

              <div className="theme-demo-main">
                <div className="theme-demo-topbar">
                  <span className="theme-demo-title-bar" />
                  <div className="theme-demo-topbar-actions">
                    <span className="theme-demo-pill" />
                    <span className="theme-demo-btn-primary btn-primary" />
                  </div>
                </div>

                <div className="theme-demo-body">
                  <div className="theme-demo-canvas">
                    <span className="theme-demo-box box-default" />
                    <span className="theme-demo-box box-active" />
                  </div>
                  <div className="theme-demo-panel">
                    <div className="theme-demo-card-row active">
                      <span className="theme-demo-line w-80" />
                      <span className="theme-demo-line muted w-55" />
                    </div>
                    <div className="theme-demo-card-row">
                      <span className="theme-demo-line w-70" />
                      <span className="theme-demo-line muted w-45" />
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="theme-demo-footer">
              <div className="theme-demo-info">
                <div className="theme-demo-name-row">
                  <span className="theme-demo-name">{opt.label}</span>
                  <span className="theme-demo-mode-badge">{t(meta.badgeKey)}</span>
                </div>
                <span className="theme-demo-desc">{t(meta.descKey)}</span>
              </div>
              <span className={`theme-demo-check ${isSelected ? "checked" : ""}`}>
                {isSelected && <Check size={13} />}
              </span>
            </div>
          </button>
        );
      })}
    </div>
  );
}
