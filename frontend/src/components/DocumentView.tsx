import { useCallback, useEffect, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import pdfWorkerUrl from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import {
  BookOpen,
  ChevronLeft,
  ChevronRight,
  FileText,
  FolderOpen,
  FolderPlus,
  FolderUp,
  Grid,
  ImagePlus,
  Loader2,
  Rows3,
  ScanText,
  Trash2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useI18n } from "../i18n/I18nContext";
import { useAppDialog } from "./AppDialog";
import {
  addPagesToFolder,
  createDocumentFolder,
  deleteDocumentFolder,
  deleteFolderPage,
  listDocumentFolders,
  listFolderPages,
  type DocumentFolder,
  type DocumentPage,
} from "../services/documentStore";

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

interface DocumentViewProps {
  onScanPage: (file: File) => void;
}

const naturalCollator = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: "base",
});

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Failed to read image"));
    reader.readAsDataURL(file);
  });
}

async function dataUrlToFile(dataUrl: string, filename: string): Promise<File> {
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  const ext = blob.type.includes("png") ? "png" : "jpg";
  const safeName = filename.includes(".") ? filename : `${filename}.${ext}`;
  return new File([blob], safeName, { type: blob.type || "image/jpeg" });
}

export function DocumentView({ onScanPage }: DocumentViewProps) {
  const { t } = useI18n();
  const dialog = useAppDialog();
  const [folders, setFolders] = useState<DocumentFolder[]>([]);
  const [activeFolderId, setActiveFolderId] = useState<string | null>(null);
  const [pages, setPages] = useState<DocumentPage[]>([]);

  const [showCreateForm, setShowCreateForm] = useState(false);
  const [newFolderName, setNewFolderName] = useState("");

  // Reader state
  const [viewMode, setViewMode] = useState<"grid" | "reader">("grid");
  const [readLayout, setReadLayout] = useState<"single" | "strip">("single");
  const [currentPageIdx, setCurrentPageIdx] = useState(0);
  const [readerZoom, setReaderZoom] = useState(100);

  // Import progress
  const [busyLabel, setBusyLabel] = useState<string | null>(null);

  const pdfInputRef = useRef<HTMLInputElement>(null);
  const imagesInputRef = useRef<HTMLInputElement>(null);
  const folderInputRef = useRef<HTMLInputElement>(null);
  const readerScrollRef = useRef<HTMLDivElement>(null);

  // Đảm bảo thuộc tính webkitdirectory được gắn chuẩn trên DOM (tránh lỗi WebView2/Windows)
  useEffect(() => {
    const el = folderInputRef.current;
    if (el) {
      el.setAttribute("webkitdirectory", "");
      el.setAttribute("directory", "");
      (el as HTMLInputElement & { webkitdirectory?: boolean }).webkitdirectory = true;
    }
  }, []);

  const refreshFolders = useCallback(async (selectId?: string) => {
    const list = await listDocumentFolders();
    setFolders(list);
    if (selectId) {
      setActiveFolderId(selectId);
    } else {
      setActiveFolderId((prev) => {
        if (prev && list.some((f) => f.id === prev)) return prev;
        return list[0]?.id ?? null;
      });
    }
  }, []);

  const refreshPages = useCallback(async (folderId: string | null) => {
    if (!folderId) {
      setPages([]);
      return;
    }
    const list = await listFolderPages(folderId);
    setPages(list);
    setCurrentPageIdx((idx) => (list.length === 0 ? 0 : Math.min(idx, list.length - 1)));
  }, []);

  useEffect(() => {
    void refreshFolders();
  }, [refreshFolders]);

  useEffect(() => {
    void refreshPages(activeFolderId);
  }, [activeFolderId, refreshPages]);

  // Keyboard navigation in manga single-page reader
  useEffect(() => {
    if (viewMode !== "reader" || readLayout !== "single" || pages.length === 0) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName)) return;
      if (e.key === "ArrowRight" || e.key === "PageDown") {
        e.preventDefault();
        setCurrentPageIdx((i) => Math.min(pages.length - 1, i + 1));
      } else if (e.key === "ArrowLeft" || e.key === "PageUp") {
        e.preventDefault();
        setCurrentPageIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "Escape") {
        setViewMode("grid");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [viewMode, readLayout, pages.length]);

  // Scroll reader to top when flipping pages in single mode
  useEffect(() => {
    if (viewMode === "reader" && readLayout === "single" && readerScrollRef.current) {
      readerScrollRef.current.scrollTop = 0;
    }
  }, [currentPageIdx, viewMode, readLayout]);

  const ensureTargetFolder = async (fallbackName: string): Promise<string> => {
    if (activeFolderId) return activeFolderId;
    const created = await createDocumentFolder(fallbackName);
    await refreshFolders(created.id);
    return created.id;
  };

  const handleCreateFolder = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newFolderName.trim();
    if (!trimmed) return;
    const created = await createDocumentFolder(trimmed);
    setNewFolderName("");
    setShowCreateForm(false);
    setViewMode("grid");
    await refreshFolders(created.id);
  };

  const handleDeleteFolder = async (folder: DocumentFolder) => {
    const ok = await dialog.confirm({
      title: t("doc.deleteFolderTitle"),
      message: t("doc.deleteFolderConfirm", { name: folder.name }),
      confirmText: t("common.delete"),
      tone: "danger",
    });
    if (!ok) return;
    await deleteDocumentFolder(folder.id);
    if (activeFolderId === folder.id) {
      setViewMode("grid");
    }
    await refreshFolders();
    dialog.toast(t("doc.folderDeleted", { name: folder.name }), "success");
  };

  const handleImportImageFiles = async (files: File[], autoFolderName?: string) => {
    const imageFiles = files
      .filter(
        (f) =>
          f.type.startsWith("image/") ||
          /\.(png|jpe?g|jfif|webp|gif|bmp|avif|tiff?)$/i.test(f.name)
      )
      .sort((a, b) =>
        naturalCollator.compare(a.webkitRelativePath || a.name, b.webkitRelativePath || b.name)
      );

    if (imageFiles.length === 0) {
      if (files.length > 0) {
        dialog.toast(t("doc.importEmpty"), "warning");
      }
      return;
    }

    let targetId = activeFolderId;
    if (autoFolderName) {
      // When uploading a full OS folder, create a dedicated folder if none active or always create named folder if empty
      if (!targetId) {
        const created = await createDocumentFolder(autoFolderName);
        targetId = created.id;
      }
    } else {
      targetId = await ensureTargetFolder("Images");
    }

    const batch: Array<{ name: string; dataUrl: string }> = [];
    try {
      for (let i = 0; i < imageFiles.length; i++) {
        setBusyLabel(t("doc.importingImages", { current: i + 1, total: imageFiles.length }));
        const dataUrl = await readFileAsDataUrl(imageFiles[i]);
        batch.push({ name: imageFiles[i].name, dataUrl });
      }
      await addPagesToFolder(targetId, batch);
      await refreshFolders(targetId);
      await refreshPages(targetId);
      dialog.toast(t("doc.importDone", { count: batch.length }), "success");
    } catch (err) {
      void dialog.alert({
        message: t("doc.importError", { error: err instanceof Error ? err.message : String(err) }),
        tone: "danger",
      });
    } finally {
      setBusyLabel(null);
    }
  };

  const handleImagesInputChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    e.target.value = "";
    await handleImportImageFiles(files);
  };

  const handleFolderInputChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files ?? []);
    e.target.value = "";
    if (files.length === 0) return;
    const rel = files[0].webkitRelativePath || "";
    const folderName = rel.split("/")[0]?.trim() || "Folder";
    await handleImportImageFiles(files, folderName);
  };

  const handlePdfInputChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    const baseName = file.name.replace(/\.pdf$/i, "").trim() || "PDF Document";
    const targetId = await ensureTargetFolder(baseName);

    try {
      setBusyLabel(t("doc.extractingPdf", { current: 0, total: "?" }));
      const buf = await file.arrayBuffer();
      const pdf = await pdfjsLib.getDocument({ data: new Uint8Array(buf) }).promise;
      const total = pdf.numPages;
      const extracted: Array<{ name: string; dataUrl: string }> = [];

      const canvas = document.createElement("canvas");
      const ctx = canvas.getContext("2d");

      for (let pageNum = 1; pageNum <= total; pageNum++) {
        setBusyLabel(t("doc.extractingPdf", { current: pageNum, total }));
        const page = await pdf.getPage(pageNum);
        const viewport = page.getViewport({ scale: 1.75 });
        canvas.width = Math.max(1, Math.floor(viewport.width));
        canvas.height = Math.max(1, Math.floor(viewport.height));
        if (ctx) {
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          await page.render({ canvasContext: ctx, viewport, canvas }).promise;
          const dataUrl = canvas.toDataURL("image/jpeg", 0.9);
          extracted.push({
            name: `${baseName}_p${String(pageNum).padStart(3, "0")}.jpg`,
            dataUrl,
          });
        }
      }

      await addPagesToFolder(targetId, extracted);
      await refreshFolders(targetId);
      await refreshPages(targetId);
      dialog.toast(t("doc.importDone", { count: extracted.length }), "success");
    } catch (err) {
      void dialog.alert({
        message: t("doc.pdfError", { error: err instanceof Error ? err.message : String(err) }),
        tone: "danger",
      });
    } finally {
      setBusyLabel(null);
    }
  };

  const handleOpenReaderAt = (idx: number) => {
    setCurrentPageIdx(idx);
    setViewMode("reader");
  };

  const handleDeletePage = async (e: React.MouseEvent, page: DocumentPage) => {
    e.stopPropagation();
    if (!activeFolderId) return;
    const ok = await dialog.confirm({
      message: t("doc.deletePageConfirm", { name: page.name }),
      confirmText: t("common.delete"),
      tone: "danger",
    });
    if (!ok) return;
    await deleteFolderPage(activeFolderId, page.id);
    await refreshFolders(activeFolderId);
    await refreshPages(activeFolderId);
  };

  const handleScanDocumentPage = async (page: DocumentPage) => {
    const file = await dataUrlToFile(page.dataUrl, page.name);
    onScanPage(file);
  };

  const activeFolder = folders.find((f) => f.id === activeFolderId) ?? null;
  const activePage = pages[currentPageIdx] ?? null;

  return (
    <section className="doc-view">
      {/* Hidden inputs for PDF, multi-image, and directory upload */}
      <input
        ref={pdfInputRef}
        type="file"
        accept="application/pdf,.pdf"
        style={{ display: "none" }}
        onChange={(e) => void handlePdfInputChange(e)}
      />
      <input
        ref={imagesInputRef}
        type="file"
        accept="image/*,.png,.jpg,.jpeg,.webp,.gif,.bmp,.avif"
        multiple
        style={{ display: "none" }}
        onChange={(e) => void handleImagesInputChange(e)}
      />
      <input
        ref={folderInputRef}
        type="file"
        multiple
        webkitdirectory=""
        style={{ display: "none" }}
        onChange={(e) => void handleFolderInputChange(e)}
      />

      {/* Left Sidebar: Folder List */}
      <aside className="doc-sidebar">
        <div className="doc-sidebar-top">
          <span className="doc-sidebar-heading">{t("doc.foldersTitle")}</span>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() => setShowCreateForm((v) => !v)}
          >
            <FolderPlus size={13} /> {t("doc.createFolder")}
          </button>
        </div>

        {showCreateForm && (
          <form className="doc-create-form" onSubmit={(e) => void handleCreateFolder(e)}>
            <input
              type="text"
              className="text-input"
              placeholder={t("doc.folderNamePlaceholder")}
              value={newFolderName}
              onChange={(e) => setNewFolderName(e.target.value)}
              autoFocus
            />
            <button type="submit" className="btn btn-sm btn-primary" disabled={!newFolderName.trim()}>
              {t("doc.createBtn")}
            </button>
          </form>
        )}

        <div className="doc-folder-list">
          {folders.length === 0 ? (
            <div className="doc-folder-empty">
              <FolderOpen size={24} />
              <div className="doc-folder-empty-title">{t("doc.emptyFoldersTitle")}</div>
              <div className="doc-folder-empty-desc">{t("doc.emptyFoldersDesc")}</div>
            </div>
          ) : (
            folders.map((folder) => {
              const isSelected = folder.id === activeFolderId;
              return (
                <div
                  key={folder.id}
                  className={`doc-folder-item ${isSelected ? "active" : ""}`}
                  onClick={() => {
                    setActiveFolderId(folder.id);
                    setViewMode("grid");
                    setCurrentPageIdx(0);
                  }}
                >
                  <div className="doc-folder-thumb">
                    {folder.coverDataUrl ? (
                      <img src={folder.coverDataUrl} alt={folder.name} />
                    ) : (
                      <FolderOpen size={18} />
                    )}
                  </div>
                  <div className="doc-folder-meta">
                    <div className="doc-folder-name" title={folder.name}>
                      {folder.name}
                    </div>
                    <div className="doc-folder-count">
                      {t("doc.pageCount", { count: folder.pageCount })}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="doc-folder-del-btn"
                    title={t("common.delete")}
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleDeleteFolder(folder);
                    }}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Content Area: Toolbar + Grid or Manga Reader */}
      <div className="doc-main">
        <div className="doc-toolbar">
          <div className="doc-toolbar-left">
            {viewMode === "reader" ? (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setViewMode("grid")}
              >
                <Grid size={13} /> {t("doc.backToGrid")}
              </button>
            ) : (
              <span className="doc-active-title">
                {activeFolder ? activeFolder.name : t("nav.documents")}
                {activeFolder && (
                  <span className="doc-active-count">
                    {t("doc.pageCount", { count: pages.length })}
                  </span>
                )}
              </span>
            )}
          </div>

          <div className="doc-toolbar-actions">
            {busyLabel && (
              <span className="doc-busy-pill">
                <Loader2 size={13} className="lucide-spin" /> {busyLabel}
              </span>
            )}

            <button
              type="button"
              className="btn btn-sm"
              disabled={Boolean(busyLabel)}
              onClick={() => pdfInputRef.current?.click()}
            >
              <FileText size={13} /> {t("doc.uploadPdf")}
            </button>

            <button
              type="button"
              className="btn btn-sm"
              disabled={Boolean(busyLabel)}
              onClick={() => folderInputRef.current?.click()}
            >
              <FolderUp size={13} /> {t("doc.uploadFolder")}
            </button>

            <button
              type="button"
              className="btn btn-sm"
              disabled={Boolean(busyLabel)}
              onClick={() => imagesInputRef.current?.click()}
            >
              <ImagePlus size={13} /> {t("doc.uploadImages")}
            </button>

            {pages.length > 0 && (
              <div className="doc-mode-toggle">
                <button
                  type="button"
                  className={`btn btn-sm ${viewMode === "grid" ? "btn-primary" : ""}`}
                  onClick={() => setViewMode("grid")}
                >
                  <Grid size={13} /> {t("doc.gridMode")}
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${viewMode === "reader" ? "btn-primary" : ""}`}
                  onClick={() => setViewMode("reader")}
                >
                  <BookOpen size={13} /> {t("doc.readerMode")}
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Body */}
        {pages.length === 0 ? (
          <div className="doc-empty-stage">
            <div className="empty-icon">
              <FolderOpen size={28} />
            </div>
            <h3>{activeFolder ? t("doc.emptyPagesTitle") : t("doc.emptyFoldersTitle")}</h3>
            <p>{activeFolder ? t("doc.emptyPagesDesc") : t("doc.emptyFoldersDesc")}</p>
            <div className="doc-empty-actions">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => pdfInputRef.current?.click()}
              >
                <FileText size={15} /> {t("doc.uploadPdf")}
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => folderInputRef.current?.click()}
              >
                <FolderUp size={15} /> {t("doc.uploadFolder")}
              </button>
              <button
                type="button"
                className="btn"
                onClick={() => imagesInputRef.current?.click()}
              >
                <ImagePlus size={15} /> {t("doc.uploadImages")}
              </button>
            </div>
          </div>
        ) : viewMode === "grid" ? (
          <div className="doc-grid-scroll">
            <div className="doc-page-grid">
              {pages.map((page, idx) => (
                <div
                  key={page.id}
                  className="doc-page-card"
                  onClick={() => handleOpenReaderAt(idx)}
                >
                  <div className="doc-page-thumb">
                    <img src={page.dataUrl} alt={page.name} loading="lazy" />
                    <span className="doc-page-num">#{idx + 1}</span>
                    <button
                      type="button"
                      className="doc-page-del"
                      title={t("common.delete")}
                      onClick={(e) => void handleDeletePage(e, page)}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                  <div className="doc-page-footer">
                    <span className="doc-page-name" title={page.name}>
                      {page.name}
                    </span>
                    <button
                      type="button"
                      className="btn btn-sm doc-page-scan-btn"
                      title={t("doc.scanPage")}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleScanDocumentPage(page);
                      }}
                    >
                      <ScanText size={12} /> {t("doc.scanPage")}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : (
          /* Manga Reader Mode */
          <div className="doc-reader-wrap">
            <div className="doc-reader-bar">
              <div className="doc-reader-nav">
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={currentPageIdx <= 0}
                  onClick={() => setCurrentPageIdx((i) => Math.max(0, i - 1))}
                >
                  <ChevronLeft size={14} /> {t("doc.prevPage")}
                </button>

                <select
                  className="select-input doc-page-select"
                  value={currentPageIdx}
                  onChange={(e) => setCurrentPageIdx(Number(e.target.value))}
                >
                  {pages.map((p, idx) => (
                    <option key={p.id} value={idx}>
                      {t("doc.pageOf", { current: idx + 1, total: pages.length })} — {p.name}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={currentPageIdx >= pages.length - 1}
                  onClick={() => setCurrentPageIdx((i) => Math.min(pages.length - 1, i + 1))}
                >
                  {t("doc.nextPage")} <ChevronRight size={14} />
                </button>
              </div>

              <div className="doc-reader-tools">
                <div className="doc-layout-pills">
                  <button
                    type="button"
                    className={`btn btn-sm ${readLayout === "single" ? "btn-primary" : ""}`}
                    onClick={() => setReadLayout("single")}
                  >
                    <BookOpen size={13} /> {t("doc.singlePage")}
                  </button>
                  <button
                    type="button"
                    className={`btn btn-sm ${readLayout === "strip" ? "btn-primary" : ""}`}
                    onClick={() => setReadLayout("strip")}
                  >
                    <Rows3 size={13} /> {t("doc.longStrip")}
                  </button>
                </div>

                <div className="doc-zoom-group">
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setReaderZoom((z) => Math.max(40, z - 15))}
                    title={t("common.zoomOut")}
                  >
                    <ZoomOut size={13} />
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setReaderZoom(100)}
                    title={t("doc.fitWidth")}
                  >
                    {readerZoom}%
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setReaderZoom((z) => Math.min(200, z + 15))}
                    title={t("common.zoomIn")}
                  >
                    <ZoomIn size={13} />
                  </button>
                </div>

                {activePage && (
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    onClick={() => void handleScanDocumentPage(activePage)}
                  >
                    <ScanText size={13} /> {t("doc.scanPage")}
                  </button>
                )}
              </div>
            </div>

            <div className="doc-reader-stage" ref={readerScrollRef}>
              {readLayout === "single" && activePage ? (
                <div className="doc-single-stage">
                  <div className="doc-reader-hint">{t("doc.readerHint")}</div>
                  <div
                    className="doc-single-img-box"
                    style={{ width: `${Math.min(100, readerZoom)}%`, maxWidth: `${Math.round(920 * (readerZoom / 100))}px` }}
                  >
                    <img src={activePage.dataUrl} alt={activePage.name} draggable={false} />
                    {/* Manga-style left/right click zones for instant page turning */}
                    <button
                      type="button"
                      className="doc-click-zone left"
                      disabled={currentPageIdx <= 0}
                      onClick={() => setCurrentPageIdx((i) => Math.max(0, i - 1))}
                      aria-label={t("doc.prevPage")}
                      title={t("doc.prevPage")}
                    />
                    <button
                      type="button"
                      className="doc-click-zone right"
                      disabled={currentPageIdx >= pages.length - 1}
                      onClick={() => setCurrentPageIdx((i) => Math.min(pages.length - 1, i + 1))}
                      aria-label={t("doc.nextPage")}
                      title={t("doc.nextPage")}
                    />
                  </div>
                </div>
              ) : (
                <div className="doc-strip-stage">
                  {pages.map((p, idx) => (
                    <div
                      key={p.id}
                      className="doc-strip-page"
                      style={{ width: `${Math.min(100, readerZoom)}%`, maxWidth: `${Math.round(920 * (readerZoom / 100))}px` }}
                    >
                      <div className="doc-strip-page-head">
                        <span>
                          {t("doc.pageOf", { current: idx + 1, total: pages.length })} · {p.name}
                        </span>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => void handleScanDocumentPage(p)}
                        >
                          <ScanText size={12} /> {t("doc.scanPage")}
                        </button>
                      </div>
                      <img src={p.dataUrl} alt={p.name} loading="lazy" />
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
