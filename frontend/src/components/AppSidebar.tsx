import {
  BarChart3,
  BookOpen,
  Clock,
  FolderOpen,
  PanelLeftClose,
  PanelLeftOpen,
  Radio,
  ScanText,
  Settings,
} from "lucide-react";
import { useI18n } from "../i18n/I18nContext";

export type AppNavTab =
  | "workspace"
  | "realtime"
  | "documents"
  | "dashboard"
  | "notebooks"
  | "history"
  | "settings";

interface AppSidebarProps {
  activeTab: AppNavTab;
  collapsed: boolean;
  notebooksCount: number;
  historyCount: number;
  realtimeLive?: boolean;
  onSelectTab: (tab: AppNavTab) => void;
  onToggleCollapse: () => void;
}

export function AppSidebar({
  activeTab,
  collapsed,
  notebooksCount,
  historyCount,
  realtimeLive = false,
  onSelectTab,
  onToggleCollapse,
}: AppSidebarProps) {
  const { t } = useI18n();

  const navItems: Array<{
    id: AppNavTab;
    label: string;
    count?: number;
    icon: typeof ScanText;
  }> = [
    {
      id: "workspace",
      label: t("nav.workspace"),
      icon: ScanText,
    },
    {
      id: "realtime",
      label: t("nav.realtime"),
      icon: Radio,
    },
    {
      id: "documents",
      label: t("nav.documents"),
      icon: FolderOpen,
    },
    {
      id: "dashboard",
      label: t("nav.dashboard"),
      icon: BarChart3,
    },
    {
      id: "notebooks",
      label: t("nav.notebooks"),
      count: notebooksCount,
      icon: BookOpen,
    },
    {
      id: "history",
      label: t("nav.history"),
      count: historyCount,
      icon: Clock,
    },
  ];

  return (
    <aside
      className={`app-sidebar ${collapsed ? "collapsed" : ""}`}
      aria-label={t("nav.ariaMain")}
    >
      <div className="sidebar-header">
        <div className="brand" title="OCR Notebook">
          <div className="brand-badge" aria-hidden="true">
            <svg
              xmlns="http://www.w3.org/2000/svg"
              width="19"
              height="19"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.1"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H19a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1H6.5a1 1 0 0 1 0-5H20" />
              <path
                d="M7.3 9.5C8.6 7 10.2 6 12 6s3.4 1 4.7 3.5C15.4 12 13.8 13 12 13s-3.4-1-4.7-3.5Z"
                strokeWidth="1.75"
              />
              <circle cx="12" cy="9.5" r="1.45" fill="currentColor" stroke="none" />
            </svg>
          </div>
          {!collapsed && (
            <div className="sidebar-brand-text">
              <div className="brand-title">OCR Notebook</div>
            </div>
          )}
        </div>
      </div>

      <nav className="sidebar-nav" role="tablist" aria-orientation="vertical" aria-label={t("nav.ariaTabs")}>
        {navItems.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          const tooltipText =
            typeof item.count === "number"
              ? `${item.label} (${item.count})`
              : item.label;

          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-label={tooltipText}
              title={collapsed ? tooltipText : undefined}
              className={`sidebar-nav-item ${isActive ? "active" : ""}`}
              onClick={() => onSelectTab(item.id)}
            >
              <span className="sidebar-nav-icon" aria-hidden="true">
                <Icon size={18} />
              </span>
              {!collapsed && (
                <>
                  <span className="sidebar-nav-label">{item.label}</span>
                  {item.id === "realtime" && realtimeLive && (
                    <span className="realtime-dot live" aria-hidden="true" />
                  )}
                  {typeof item.count === "number" && (
                    <span className="sidebar-nav-badge">{item.count}</span>
                  )}
                </>
              )}
            </button>
          );
        })}
      </nav>

      <div className="sidebar-footer">
        <button
          type="button"
          role="tab"
          aria-selected={activeTab === "settings"}
          className={`sidebar-nav-item ${activeTab === "settings" ? "active" : ""}`}
          onClick={() => onSelectTab("settings")}
          aria-label={t("nav.settings")}
          title={collapsed ? t("nav.settings") : undefined}
        >
          <span className="sidebar-nav-icon" aria-hidden="true">
            <Settings size={18} />
          </span>
          {!collapsed && <span className="sidebar-nav-label">{t("nav.settings")}</span>}
        </button>

        <button
          type="button"
          className="sidebar-toggle-btn"
          onClick={onToggleCollapse}
          aria-expanded={!collapsed}
          aria-label={collapsed ? t("nav.expandAria") : t("nav.collapseAria")}
          title={collapsed ? t("nav.expandAria") : t("nav.collapseAria")}
        >
          {collapsed ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
          {!collapsed && <span className="sidebar-toggle-label">{t("nav.collapse")}</span>}
        </button>
      </div>
    </aside>
  );
}
