import { useCallback, useEffect, useMemo, useState } from "react";
import { ArrowLeft, Bookmark, BookMarked, Plus, StickyNote } from "lucide-react";
import { useI18n } from "../i18n/I18nContext";
import { useAppDialog } from "./AppDialog";
import {
  addNotebookWordApi,
  createNotebookApi,
  deleteNotebookApi,
  deleteNotebookWordApi,
  fetchNotebookWords,
  updateNotebookApi,
  updateNotebookWordApi,
  type Notebook,
  type VocabItem,
} from "../services/notebookApi";
import { fetchFurigana, fetchJlptLevels, type FuriganaResult } from "../services/translateApi";

const HAS_KANJI_RE = /[\u4e00-\u9faf\u3400-\u4dbf々〆]/;
const HAS_JA_RE = /[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9faf\u3400-\u4dbf]/;

function renderWithFurigana(text: string, furi?: FuriganaResult) {
  if (!furi || !furi.tokens.length) return text;
  return furi.tokens.map((tok, ti) => (
    <span key={ti}>
      {tok.parts.map((part, pi) =>
        part.ruby ? (
          <ruby key={pi} className="furigana-ruby">
            {part.text}
            <rp>(</rp>
            <rt>{part.ruby}</rt>
            <rp>)</rp>
          </ruby>
        ) : (
          <span key={pi}>{part.text}</span>
        )
      )}
    </span>
  ));
}

interface NotebookViewProps {
  backendUrl: string;
  notebooks: Notebook[];
  activeNotebookId: number | null;
  onSelectNotebookId: (id: number | null) => void;
  onNotebooksChanged: () => Promise<void>;
  onBackToWorkspace: () => void;
}

export function NotebookView({
  backendUrl,
  notebooks,
  activeNotebookId,
  onSelectNotebookId,
  onNotebooksChanged,
  onBackToWorkspace,
}: NotebookViewProps) {
  const { t } = useI18n();
  const dialog = useAppDialog();
  const activeNotebook = useMemo(
    () => notebooks.find((n) => n.id === activeNotebookId) ?? notebooks[0] ?? null,
    [notebooks, activeNotebookId]
  );

  const [words, setWords] = useState<VocabItem[]>([]);
  const [isLoadingWords, setIsLoadingWords] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [showFurigana, setShowFurigana] = useState(true);
  const [furiganaMap, setFuriganaMap] = useState<Record<string, FuriganaResult>>({});
  const [jlptMap, setJlptMap] = useState<Record<string, number | null>>({});

  // Tạo Notebook mới
  const [creatingNb, setCreatingNb] = useState(false);
  const [newNbTitle, setNewNbTitle] = useState("");
  const [newNbDesc, setNewNbDesc] = useState("");

  // Sửa Notebook
  const [editingNbId, setEditingNbId] = useState<number | null>(null);
  const [editNbTitle, setEditNbTitle] = useState("");
  const [editNbDesc, setEditNbDesc] = useState("");

  // Thêm từ / note thủ công
  const [addingWord, setAddingWord] = useState(false);
  const [newWord, setNewWord] = useState("");
  const [newMeaning, setNewMeaning] = useState("");
  const [newReading, setNewReading] = useState("");
  const [newKind, setNewKind] = useState("vocab");
  const [newJlpt, setNewJlpt] = useState<string>("");
  const [newNote, setNewNote] = useState("");

  // Sửa từ / note
  const [editingWordId, setEditingWordId] = useState<number | null>(null);
  const [editWordVal, setEditWordVal] = useState("");
  const [editMeaningVal, setEditMeaningVal] = useState("");
  const [editReadingVal, setEditReadingVal] = useState("");
  const [editJlptVal, setEditJlptVal] = useState<string>("");
  const [editNoteVal, setEditNoteVal] = useState("");

  const loadWords = useCallback(async () => {
    if (!activeNotebook) {
      setWords([]);
      return;
    }
    setIsLoadingWords(true);
    try {
      const list = await fetchNotebookWords(backendUrl, activeNotebook.id);
      setWords(list);
    } finally {
      setIsLoadingWords(false);
    }
  }, [backendUrl, activeNotebook]);

  useEffect(() => {
    void loadWords();
  }, [loadWords]);

  // Tải Furigana cho các từ chứa Kanji trong Notebook
  useEffect(() => {
    if (!showFurigana || words.length === 0) return;

    const textsToFetch = new Set<string>();
    for (const w of words) {
      if (w.word && HAS_KANJI_RE.test(w.word) && !furiganaMap[w.word]) {
        textsToFetch.add(w.word);
      }
    }
    if (textsToFetch.size === 0) return;

    const controller = new AbortController();
    Promise.all(
      Array.from(textsToFetch).map(async (text) => {
        try {
          const res = await fetchFurigana(text, backendUrl, controller.signal);
          return [text, res] as const;
        } catch {
          return [text, null] as const;
        }
      })
    ).then((entries) => {
      if (controller.signal.aborted) return;
      const updates: Record<string, FuriganaResult> = {};
      for (const [text, res] of entries) {
        if (res) updates[text] = res;
      }
      if (Object.keys(updates).length > 0) {
        setFuriganaMap((prev) => ({ ...prev, ...updates }));
      }
    });

    return () => controller.abort();
  }, [words, showFurigana, backendUrl, furiganaMap]);

  // Tải cấp độ JLPT (N1-N5) cho các từ tiếng Nhật chưa có cấp độ
  useEffect(() => {
    if (words.length === 0) return;
    const missingWords = words
      .filter(
        (w) =>
          w.kind !== "sentence" &&
          w.kind !== "english" &&
          !w.jlpt &&
          HAS_JA_RE.test(w.word) &&
          !(w.word in jlptMap)
      )
      .map((w) => w.word);

    if (missingWords.length === 0) return;
    const controller = new AbortController();
    fetchJlptLevels(missingWords, backendUrl, controller.signal)
      .then((levels) => {
        if (!controller.signal.aborted && Object.keys(levels).length > 0) {
          setJlptMap((prev) => ({ ...prev, ...levels }));
        }
      })
      .catch(() => {
        // ignore
      });
    return () => controller.abort();
  }, [words, backendUrl, jlptMap]);

  const filteredWords = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return words;
    return words.filter((w) => {
      const effectiveJlpt = w.jlpt ?? jlptMap[w.word] ?? null;
      const effectiveReading = w.reading || furiganaMap[w.word]?.reading || "";
      return (
        w.word.toLowerCase().includes(q) ||
        w.meaning.toLowerCase().includes(q) ||
        effectiveReading.toLowerCase().includes(q) ||
        w.note.toLowerCase().includes(q) ||
        (effectiveJlpt ? `n${effectiveJlpt}`.includes(q) : false)
      );
    });
  }, [words, searchQuery, jlptMap, furiganaMap]);

  const handleCreateNotebook = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newNbTitle.trim()) return;
    const created = await createNotebookApi(backendUrl, newNbTitle, newNbDesc);
    setNewNbTitle("");
    setNewNbDesc("");
    setCreatingNb(false);
    await onNotebooksChanged();
    onSelectNotebookId(created.id);
  };

  const handleSaveEditNotebook = async (nbId: number) => {
    if (!editNbTitle.trim()) return;
    await updateNotebookApi(backendUrl, nbId, editNbTitle, editNbDesc);
    setEditingNbId(null);
    await onNotebooksChanged();
  };

  const handleDeleteNotebook = async (nb: Notebook) => {
    const ok = await dialog.confirm({
      title: t("notebook.deleteTitle"),
      message: t("notebook.deleteConfirm", { name: nb.title, count: nb.word_count }),
      confirmText: t("common.delete"),
      tone: "danger",
    });
    if (!ok) return;
    await deleteNotebookApi(backendUrl, nb.id);
    if (activeNotebook?.id === nb.id) {
      const remaining = notebooks.filter((n) => n.id !== nb.id);
      onSelectNotebookId(remaining[0]?.id ?? null);
    }
    await onNotebooksChanged();
    dialog.toast(t("notebook.deletedToast", { name: nb.title }), "success");
  };

  const handleAddWord = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeNotebook || !newWord.trim()) return;
    await addNotebookWordApi(backendUrl, activeNotebook.id, {
      word: newWord,
      meaning: newMeaning,
      reading: newReading,
      kind: newKind,
      note: newNote,
      jlpt: newJlpt ? Number(newJlpt) : null,
    });
    setNewWord("");
    setNewMeaning("");
    setNewReading("");
    setNewJlpt("");
    setNewNote("");
    setAddingWord(false);
    await Promise.all([loadWords(), onNotebooksChanged()]);
  };

  const handleStartEditWord = (item: VocabItem) => {
    const effectiveJlpt = item.jlpt ?? jlptMap[item.word] ?? null;
    setEditingWordId(item.id);
    setEditWordVal(item.word);
    setEditMeaningVal(item.meaning);
    setEditReadingVal(item.reading || furiganaMap[item.word]?.reading || "");
    setEditJlptVal(effectiveJlpt ? String(effectiveJlpt) : "");
    setEditNoteVal(item.note);
  };

  const handleSaveEditWord = async (wordId: number) => {
    if (!editWordVal.trim()) return;
    await updateNotebookWordApi(backendUrl, wordId, {
      word: editWordVal,
      meaning: editMeaningVal,
      reading: editReadingVal,
      note: editNoteVal,
      jlpt: editJlptVal ? Number(editJlptVal) : null,
    });
    setEditingWordId(null);
    await loadWords();
  };

  const handleDeleteWord = async (wordId: number) => {
    await deleteNotebookWordApi(backendUrl, wordId);
    await Promise.all([loadWords(), onNotebooksChanged()]);
  };

  return (
    <section className="notebook-shell">
      {/* Sidebar trái: Danh sách Notebook */}
      <aside className="panel notebook-sidebar">
        <div className="panel-header">
          <span className="panel-title">{t("notebook.sidebarTitle", { count: notebooks.length })}</span>
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={() => setCreatingNb((v) => !v)}
          >
            {creatingNb ? t("common.close") : t("notebook.newBtn")}
          </button>
        </div>

        <div className="panel-body">
          {creatingNb && (
            <form className="notebook-form-card" onSubmit={handleCreateNotebook}>
              <input
                className="text-input"
                type="text"
                placeholder={t("notebook.newTitlePlaceholder")}
                value={newNbTitle}
                onChange={(e) => setNewNbTitle(e.target.value)}
                autoFocus
              />
              <input
                className="text-input"
                type="text"
                placeholder={t("notebook.newDescPlaceholder")}
                value={newNbDesc}
                onChange={(e) => setNewNbDesc(e.target.value)}
              />
              <div style={{ display: "flex", gap: 6, justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setCreatingNb(false)}
                >
                  {t("common.cancel")}
                </button>
                <button
                  type="submit"
                  className="btn btn-sm btn-primary"
                  disabled={!newNbTitle.trim()}
                >
                  {t("notebook.createBtn")}
                </button>
              </div>
            </form>
          )}

          {notebooks.length === 0 ? (
            <div style={{ fontSize: 12.5, color: "var(--text-muted)", padding: 8 }}>
              {t("notebook.emptySidebarPrefix")} <strong>{t("notebook.newBtn")}</strong>.
            </div>
          ) : (
            notebooks.map((nb) => {
              const isSelected = activeNotebook?.id === nb.id;
              const isEditing = editingNbId === nb.id;

              if (isEditing) {
                return (
                  <div key={nb.id} className="notebook-form-card">
                    <input
                      className="text-input"
                      type="text"
                      value={editNbTitle}
                      onChange={(e) => setEditNbTitle(e.target.value)}
                    />
                    <input
                      className="text-input"
                      type="text"
                      placeholder={t("notebook.descPlaceholder")}
                      value={editNbDesc}
                      onChange={(e) => setEditNbDesc(e.target.value)}
                    />
                    <div style={{ display: "flex", gap: 6, justifyContent: "flex-end" }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => setEditingNbId(null)}
                      >
                        {t("common.cancel")}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        onClick={() => handleSaveEditNotebook(nb.id)}
                      >
                        {t("common.save")}
                      </button>
                    </div>
                  </div>
                );
              }

              return (
                <div
                  key={nb.id}
                  className={`notebook-list-item ${isSelected ? "active" : ""}`}
                  onClick={() => onSelectNotebookId(nb.id)}
                >
                  <div className="notebook-list-top">
                    <span className="notebook-list-title inline-icon-text">
                      <BookMarked size={14} /> {nb.title}
                    </span>
                    <span className="dict-tag">{t("notebook.wordCount", { count: nb.word_count })}</span>
                  </div>
                  {nb.description && (
                    <div className="notebook-list-desc">{nb.description}</div>
                  )}
                  <div className="notebook-list-actions">
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={(e) => {
                        e.stopPropagation();
                        setEditingNbId(nb.id);
                        setEditNbTitle(nb.title);
                        setEditNbDesc(nb.description);
                      }}
                    >
                      {t("common.edit")}
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeleteNotebook(nb);
                      }}
                    >
                      {t("common.delete")}
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Vùng chính phải: Các từ vựng & ghi chú trong Notebook đang chọn */}
      <div className="notebook-main">
        <div className="notebook-main-header">
          <div>
            <h2 className="inline-icon-text" style={{ margin: 0, fontSize: 16 }}>
              {activeNotebook ? (
                <>
                  <BookMarked size={17} /> {activeNotebook.title}
                </>
              ) : (
                t("notebook.noSelected")
              )}
            </h2>
            {activeNotebook?.description && (
              <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 2 }}>
                {activeNotebook.description}
              </div>
            )}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {activeNotebook && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => setAddingWord((v) => !v)}
              >
                {addingWord ? (
                  t("notebook.closeForm")
                ) : (
                  <>
                    <Plus size={13} /> {t("notebook.addWordBtn")}
                  </>
                )}
              </button>
            )}
            <button type="button" className="btn btn-sm" onClick={onBackToWorkspace}>
              <ArrowLeft size={13} /> {t("nav.workspace")}
            </button>
          </div>
        </div>

        {activeNotebook && (
          <div className="notebook-toolbar">
            <input
              className="text-input"
              type="text"
              placeholder={t("notebook.searchPlaceholder")}
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{ maxWidth: 420 }}
            />
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button
                type="button"
                className={`btn btn-sm ${showFurigana ? "btn-primary" : ""}`}
                onClick={() => setShowFurigana((v) => !v)}
                title={t("translate.toggleFuriganaTitle")}
              >
                ふ Furigana
              </button>
              <span style={{ fontSize: 12, color: "var(--text-secondary)" }}>
                {t("notebook.showingCount", { filtered: filteredWords.length, total: words.length })}
              </span>
            </div>
          </div>
        )}

        <div className="notebook-main-body">
          {addingWord && activeNotebook && (
            <form className="notebook-add-form" onSubmit={handleAddWord}>
              <div className="notebook-add-grid">
                <input
                  className="text-input"
                  type="text"
                  placeholder={t("notebook.wordPlaceholder")}
                  value={newWord}
                  onChange={(e) => setNewWord(e.target.value)}
                  autoFocus
                />
                <input
                  className="text-input"
                  type="text"
                  placeholder={t("notebook.meaningPlaceholder")}
                  value={newMeaning}
                  onChange={(e) => setNewMeaning(e.target.value)}
                />
                <input
                  className="text-input"
                  type="text"
                  placeholder={t("notebook.readingPlaceholder")}
                  value={newReading}
                  onChange={(e) => setNewReading(e.target.value)}
                />
                <select
                  className="select-input"
                  value={newKind}
                  onChange={(e) => setNewKind(e.target.value)}
                >
                  <option value="kanji">{t("notebook.kindKanji")}</option>
                  <option value="vocab">{t("notebook.kindVocab")}</option>
                  <option value="english">{t("notebook.kindEnglish")}</option>
                  <option value="sentence">{t("notebook.kindSentence")}</option>
                </select>
                <select
                  className="select-input"
                  value={newJlpt}
                  onChange={(e) => setNewJlpt(e.target.value)}
                  aria-label={t("notebook.jlptAria")}
                >
                  <option value="">{t("notebook.jlptAuto")}</option>
                  <option value="5">JLPT N5</option>
                  <option value="4">JLPT N4</option>
                  <option value="3">JLPT N3</option>
                  <option value="2">JLPT N2</option>
                  <option value="1">JLPT N1</option>
                </select>
              </div>
              <textarea
                className="translate-textarea"
                rows={2}
                placeholder={t("notebook.notePlaceholder")}
                value={newNote}
                onChange={(e) => setNewNote(e.target.value)}
              />
              <div style={{ display: "flex", gap: 6, justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setAddingWord(false)}
                >
                  {t("common.cancel")}
                </button>
                <button
                  type="submit"
                  className="btn btn-sm btn-primary"
                  disabled={!newWord.trim()}
                >
                  {t("notebook.saveToNotebook")}
                </button>
              </div>
            </form>
          )}

          {!activeNotebook ? (
            <div className="empty-state" style={{ marginTop: 40 }}>
              <div className="empty-icon"><BookMarked size={26} /></div>
              <h2>{t("notebook.createFirstTitle")}</h2>
              <p>{t("notebook.createFirstDesc")}</p>
            </div>
          ) : isLoadingWords ? (
            <div className="translate-status" style={{ padding: 24 }}>
              {t("notebook.loadingWords")}
            </div>
          ) : filteredWords.length === 0 ? (
            <div className="empty-state" style={{ marginTop: 40 }}>
              <div className="empty-icon"><Bookmark size={26} /></div>
              <h2>
                {words.length === 0
                  ? t("notebook.emptyWordsTitle")
                  : t("notebook.emptyFilterTitle")}
              </h2>
              <p>
                {t("notebook.emptyWordsDesc1")} <strong>{t("common.save")}</strong> {t("notebook.emptyWordsDesc2")} <strong>{t("nav.workspace")}</strong>{" "}
                {t("notebook.emptyWordsDesc3")} <strong>+ {t("notebook.addWordBtn")}</strong> {t("notebook.emptyWordsDesc4")}
              </p>
            </div>
          ) : (
            <div className="vocab-grid">
              {filteredWords.map((item) => {
                const isEditing = editingWordId === item.id;
                const effectiveJlpt =
                  item.kind !== "sentence" && item.kind !== "english"
                    ? item.jlpt ?? jlptMap[item.word] ?? null
                    : null;
                const displayReading =
                  item.reading || furiganaMap[item.word]?.reading || "";
                const kindLabel =
                  item.kind === "kanji"
                    ? t("notebook.tagKanji")
                    : item.kind === "english"
                    ? t("notebook.tagEnglish")
                    : item.kind === "sentence"
                    ? t("notebook.tagSentence")
                    : t("notebook.tagVocab");

                if (isEditing) {
                  return (
                    <div key={item.id} className="vocab-card">
                      <input
                        className="text-input"
                        value={editWordVal}
                        onChange={(e) => setEditWordVal(e.target.value)}
                      />
                      <input
                        className="text-input"
                        placeholder={t("notebook.meaningPlaceholder")}
                        value={editMeaningVal}
                        onChange={(e) => setEditMeaningVal(e.target.value)}
                      />
                      <input
                        className="text-input"
                        placeholder={t("notebook.readingPlaceholder")}
                        value={editReadingVal}
                        onChange={(e) => setEditReadingVal(e.target.value)}
                      />
                      <select
                        className="select-input"
                        value={editJlptVal}
                        onChange={(e) => setEditJlptVal(e.target.value)}
                        aria-label={t("notebook.jlptAria")}
                      >
                        <option value="">{t("notebook.jlptNone")}</option>
                        <option value="5">JLPT N5</option>
                        <option value="4">JLPT N4</option>
                        <option value="3">JLPT N3</option>
                        <option value="2">JLPT N2</option>
                        <option value="1">JLPT N1</option>
                      </select>
                      <textarea
                        className="translate-textarea"
                        rows={2}
                        placeholder={t("notebook.editNotePlaceholder")}
                        value={editNoteVal}
                        onChange={(e) => setEditNoteVal(e.target.value)}
                      />
                      <div style={{ display: "flex", gap: 6, justifyContent: "flex-end" }}>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => setEditingWordId(null)}
                        >
                          {t("common.cancel")}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() => handleSaveEditWord(item.id)}
                        >
                          {t("common.saveChanges")}
                        </button>
                      </div>
                    </div>
                  );
                }

                return (
                  <div key={item.id} className="vocab-card">
                    <div className="vocab-card-top">
                      <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                        <span className="vocab-word">
                          {showFurigana
                            ? renderWithFurigana(item.word, furiganaMap[item.word])
                            : item.word}
                        </span>
                        {effectiveJlpt && (
                          <span className={`jlpt-badge jlpt-n${effectiveJlpt}`}>
                            N{effectiveJlpt}
                          </span>
                        )}
                        <span className="dict-tag">{kindLabel}</span>
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => handleStartEditWord(item)}
                        >
                          {t("common.edit")}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          onClick={() => handleDeleteWord(item.id)}
                        >
                          {t("common.delete")}
                        </button>
                      </div>
                    </div>

                    {displayReading && <div className="vocab-reading">{displayReading}</div>}
                    {item.meaning && <div className="vocab-meaning">{item.meaning}</div>}
                    {item.note && (
                      <div className="vocab-note inline-icon-text">
                        <StickyNote size={13} /> {item.note}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
