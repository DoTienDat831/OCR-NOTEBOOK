import { useCallback, useEffect, useMemo, useState } from "react";
import { BookMarked, MoreVertical, Plus, RefreshCw, X } from "lucide-react";
import { useI18n } from "../i18n/I18nContext";
import {
  addNotebookWordApi,
  fetchNotebookWords,
  type Notebook,
  type VocabItem,
} from "../services/notebookApi";

interface LearningDashboardProps {
  backendUrl: string;
  notebooks: Notebook[];
  activeNotebookId: number | null;
  onNotebooksChanged: () => Promise<void>;
  onOpenNotebooks: () => void;
}

function toDateKey(d: Date): string {
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function parseItemDateKey(createdAt: string): string | null {
  if (!createdAt) return null;
  const isoMatch = createdAt.match(/^(\d{4}-\d{2}-\d{2})/);
  if (isoMatch) return isoMatch[1];
  const parsed = new Date(createdAt);
  if (Number.isNaN(parsed.getTime())) return null;
  return toDateKey(parsed);
}

function normalizeKind(kind: string): "kanji" | "vocab" | "sentence" {
  if (kind === "kanji") return "kanji";
  if (kind === "sentence") return "sentence";
  return "vocab";
}

interface DayBucket {
  dateKey: string;
  label: string;
  kanji: number;
  vocab: number;
  sentence: number;
  total: number;
}

export function LearningDashboard({
  backendUrl,
  notebooks,
  activeNotebookId,
  onNotebooksChanged,
  onOpenNotebooks,
}: LearningDashboardProps) {
  const { t } = useI18n();
  const [allWords, setAllWords] = useState<VocabItem[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [rangeDays, setRangeDays] = useState<14 | 30>(30);
  const [hoveredBar, setHoveredBar] = useState<DayBucket | null>(null);
  const [hoveredCell, setHoveredCell] = useState<{ dateKey: string; count: number } | null>(null);

  // Quick Add Word modal
  const [addModalOpen, setAddModalOpen] = useState(false);
  const [targetNbId, setTargetNbId] = useState<number | null>(
    activeNotebookId ?? notebooks[0]?.id ?? null
  );
  const [newWord, setNewWord] = useState("");
  const [newMeaning, setNewMeaning] = useState("");
  const [newReading, setNewReading] = useState("");
  const [newKind, setNewKind] = useState("vocab");
  const [newJlpt, setNewJlpt] = useState("");
  const [newNote, setNewNote] = useState("");
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    if (targetNbId === null && notebooks.length > 0) {
      setTargetNbId(activeNotebookId ?? notebooks[0].id);
    }
  }, [notebooks, activeNotebookId, targetNbId]);

  const loadAllWords = useCallback(async () => {
    if (notebooks.length === 0) {
      setAllWords([]);
      return;
    }
    setIsLoading(true);
    try {
      const lists = await Promise.all(
        notebooks.map((nb) => fetchNotebookWords(backendUrl, nb.id).catch(() => []))
      );
      const merged = lists.flat().sort((a, b) => {
        const ta = a.created_at || "";
        const tb = b.created_at || "";
        if (tb !== ta) return tb.localeCompare(ta);
        return b.id - a.id;
      });
      setAllWords(merged);
    } finally {
      setIsLoading(false);
    }
  }, [backendUrl, notebooks]);

  useEffect(() => {
    void loadAllWords();
  }, [loadAllWords]);

  // Aggregate by dateKey
  const byDateMap = useMemo(() => {
    const map = new Map<string, { kanji: number; vocab: number; sentence: number; total: number }>();
    for (const w of allWords) {
      const key = parseItemDateKey(w.created_at);
      if (!key) continue;
      let entry = map.get(key);
      if (!entry) {
        entry = { kanji: 0, vocab: 0, sentence: 0, total: 0 };
        map.set(key, entry);
      }
      const k = normalizeKind(w.kind);
      entry[k] += 1;
      entry.total += 1;
    }
    return map;
  }, [allWords]);

  // Bar chart series (last N days)
  const barSeries = useMemo<DayBucket[]>(() => {
    const today = new Date();
    today.setHours(0, 0, 0, 0);
    const items: DayBucket[] = [];
    for (let i = rangeDays - 1; i >= 0; i--) {
      const d = new Date(today);
      d.setDate(today.getDate() - i);
      const dateKey = toDateKey(d);
      const entry = byDateMap.get(dateKey);
      items.push({
        dateKey,
        label: `${d.getDate()}/${d.getMonth() + 1}`,
        kanji: entry?.kanji ?? 0,
        vocab: entry?.vocab ?? 0,
        sentence: entry?.sentence ?? 0,
        total: entry?.total ?? 0,
      });
    }
    return items;
  }, [byDateMap, rangeDays]);

  const barMax = useMemo(() => {
    const rawMax = Math.max(0, ...barSeries.map((b) => b.total));
    if (rawMax <= 4) return 4;
    if (rawMax <= 10) return 10;
    return Math.ceil(rawMax / 5) * 5;
  }, [barSeries]);

  // Heatmap matrix: 7 rows (Mon..Sun) x 28 weeks = 196 days
  const heatmapData = useMemo(() => {
    const cols = 28;
    const rows = 7;
    const totalCells = cols * rows;
    const today = new Date();
    today.setHours(0, 0, 0, 0);

    const cells: Array<{ dateKey: string; count: number; level: 0 | 1 | 2 | 3 | 4 }> = [];
    let maxCount = 0;

    for (let i = totalCells - 1; i >= 0; i--) {
      const d = new Date(today);
      d.setDate(today.getDate() - i);
      const dateKey = toDateKey(d);
      const count = byDateMap.get(dateKey)?.total ?? 0;
      if (count > maxCount) maxCount = count;
      cells.push({ dateKey, count, level: 0 });
    }

    for (const c of cells) {
      if (c.count <= 0) {
        c.level = 0;
      } else if (maxCount <= 3) {
        c.level = Math.min(4, c.count + 1) as 1 | 2 | 3 | 4;
      } else {
        const ratio = c.count / maxCount;
        if (ratio <= 0.25) c.level = 1;
        else if (ratio <= 0.5) c.level = 2;
        else if (ratio <= 0.75) c.level = 3;
        else c.level = 4;
      }
    }

    // Reorder into row-major (7 rows x 28 cols) so columns represent weeks left->right
    const gridRows: Array<typeof cells> = Array.from({ length: rows }, () => []);
    for (let idx = 0; idx < cells.length; idx++) {
      const row = idx % rows;
      gridRows[row].push(cells[idx]);
    }
    return { gridRows, maxCount };
  }, [byDateMap]);

  // Summary KPIs
  const metrics = useMemo(() => {
    const todayKey = toDateKey(new Date());
    const todayCount = byDateMap.get(todayKey)?.total ?? 0;

    // Current streak (consecutive days up to today or yesterday)
    let streak = 0;
    const cursor = new Date();
    cursor.setHours(0, 0, 0, 0);
    if ((byDateMap.get(toDateKey(cursor))?.total ?? 0) === 0) {
      cursor.setDate(cursor.getDate() - 1);
    }
    while ((byDateMap.get(toDateKey(cursor))?.total ?? 0) > 0) {
      streak += 1;
      cursor.setDate(cursor.getDate() - 1);
    }

    const activeDays = byDateMap.size;
    const avgPerDay = activeDays > 0 ? (allWords.length / activeDays).toFixed(1) : "0";
    let peak = 0;
    for (const v of byDateMap.values()) {
      if (v.total > peak) peak = v.total;
    }

    return {
      total: allWords.length,
      todayCount,
      streak,
      avgPerDay,
      peak,
    };
  }, [allWords.length, byDateMap]);

  // JLPT distribution
  const jlptStats = useMemo(() => {
    const counts = { 5: 0, 4: 0, 3: 0, 2: 0, 1: 0, none: 0 };
    for (const w of allWords) {
      if (w.jlpt && w.jlpt >= 1 && w.jlpt <= 5) {
        counts[w.jlpt as 1 | 2 | 3 | 4 | 5] += 1;
      } else {
        counts.none += 1;
      }
    }
    const maxVal = Math.max(1, ...Object.values(counts));
    return [
      { key: "n5", label: "JLPT N5", count: counts[5], cls: "jlpt-n5", pct: (counts[5] / maxVal) * 100 },
      { key: "n4", label: "JLPT N4", count: counts[4], cls: "jlpt-n4", pct: (counts[4] / maxVal) * 100 },
      { key: "n3", label: "JLPT N3", count: counts[3], cls: "jlpt-n3", pct: (counts[3] / maxVal) * 100 },
      { key: "n2", label: "JLPT N2", count: counts[2], cls: "jlpt-n2", pct: (counts[2] / maxVal) * 100 },
      { key: "n1", label: "JLPT N1", count: counts[1], cls: "jlpt-n1", pct: (counts[1] / maxVal) * 100 },
      { key: "none", label: t("dashboard.unclassified"), count: counts.none, cls: "jlpt-none", pct: (counts.none / maxVal) * 100 },
    ];
  }, [allWords, t]);

  const recentWords = useMemo(() => allWords.slice(0, 8), [allWords]);

  const handleQuickAddWord = async (e: React.FormEvent) => {
    e.preventDefault();
    const nbId = targetNbId ?? notebooks[0]?.id;
    if (!nbId || !newWord.trim()) return;
    setIsSaving(true);
    try {
      await addNotebookWordApi(backendUrl, nbId, {
        word: newWord.trim(),
        meaning: newMeaning.trim(),
        reading: newReading.trim(),
        kind: newKind,
        note: newNote.trim(),
        jlpt: newJlpt ? Number(newJlpt) : null,
      });
      setNewWord("");
      setNewMeaning("");
      setNewReading("");
      setNewJlpt("");
      setNewNote("");
      setAddModalOpen(false);
      await onNotebooksChanged();
      await loadAllWords();
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <section className="ldash-view">
      <div className="ldash-body">
        <div className="ldash-container">
          {/* Primary 2-column chart row matching the reference screenshot */}
          <div className="ldash-grid-2">
            {/* Left Card: Stacked Bar Chart */}
            <div className="ldash-card">
              <div className="ldash-card-header">
                <h3 className="ldash-card-title">{t("dashboard.barCardTitle")}</h3>
                <div className="ldash-card-tools">
                  <div className="ldash-range-pills">
                    <button
                      type="button"
                      className={`ldash-range-pill ${rangeDays === 14 ? "active" : ""}`}
                      onClick={() => setRangeDays(14)}
                    >
                      {t("dashboard.range14")}
                    </button>
                    <button
                      type="button"
                      className={`ldash-range-pill ${rangeDays === 30 ? "active" : ""}`}
                      onClick={() => setRangeDays(30)}
                    >
                      {t("dashboard.range30")}
                    </button>
                  </div>
                  <span className="ldash-card-dots" aria-hidden="true">
                    <MoreVertical size={15} />
                  </span>
                </div>
              </div>

              <div className="ldash-bar-status">
                {hoveredBar ? (
                  <span>
                    {t("dashboard.barTooltip", {
                      date: hoveredBar.dateKey,
                      total: hoveredBar.total,
                      kanji: hoveredBar.kanji,
                      vocab: hoveredBar.vocab,
                      sentence: hoveredBar.sentence,
                    })}
                  </span>
                ) : (
                  <span>
                    {t("dashboard.metricTotal")} <strong>{barSeries.reduce((s, b) => s + b.total, 0)}</strong>
                  </span>
                )}
              </div>

              <div className="ldash-bar-chart">
                <div className="ldash-y-axis">
                  <span>{t("dashboard.barUnit", { count: barMax })}</span>
                  <span>{t("dashboard.barUnit", { count: Math.round(barMax / 2) })}</span>
                  <span>{t("dashboard.barUnit", { count: 0 })}</span>
                </div>

                <div className="ldash-bars-area">
                  {barSeries.map((day) => {
                    const kanjiPct = (day.kanji / barMax) * 100;
                    const vocabPct = (day.vocab / barMax) * 100;
                    const sentPct = (day.sentence / barMax) * 100;
                    const isEmpty = day.total === 0;
                    return (
                      <div
                        key={day.dateKey}
                        className="ldash-bar-col"
                        onMouseEnter={() => setHoveredBar(day)}
                        onMouseLeave={() => setHoveredBar(null)}
                        title={t("dashboard.barTooltip", {
                          date: day.dateKey,
                          total: day.total,
                          kanji: day.kanji,
                          vocab: day.vocab,
                          sentence: day.sentence,
                        })}
                      >
                        <div className="ldash-bar-stack">
                          {isEmpty ? (
                            <div className="ldash-bar-empty-stub" />
                          ) : (
                            <>
                              {day.sentence > 0 && (
                                <div
                                  className="ldash-bar-seg seg-sentence"
                                  style={{ height: `${Math.max(4, sentPct)}%` }}
                                />
                              )}
                              {day.vocab > 0 && (
                                <div
                                  className="ldash-bar-seg seg-vocab"
                                  style={{ height: `${Math.max(4, vocabPct)}%` }}
                                />
                              )}
                              {day.kanji > 0 && (
                                <div
                                  className="ldash-bar-seg seg-kanji"
                                  style={{ height: `${Math.max(4, kanjiPct)}%` }}
                                />
                              )}
                            </>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="ldash-legend">
                <span className="ldash-legend-item">
                  <span className="ldash-legend-dot seg-kanji" />
                  {t("dashboard.legendKanji")}
                </span>
                <span className="ldash-legend-item">
                  <span className="ldash-legend-dot seg-vocab" />
                  {t("dashboard.legendVocab")}
                </span>
                <span className="ldash-legend-item">
                  <span className="ldash-legend-dot seg-sentence" />
                  {t("dashboard.legendSentence")}
                </span>
              </div>
            </div>

            {/* Right Card: Activity Heatmap Matrix */}
            <div className="ldash-card">
              <div className="ldash-card-header">
                <h3 className="ldash-card-title">{t("dashboard.heatmapCardTitle")}</h3>
                <span className="ldash-card-dots" aria-hidden="true">
                  <MoreVertical size={15} />
                </span>
              </div>

              <div className="ldash-metrics-strip">
                <span className="ldash-metric-item">
                  <span className="ldash-metric-label">{t("dashboard.metricTotal")}</span>{" "}
                  <strong>{metrics.total}</strong>
                </span>
                <span className="ldash-metric-item">
                  <span className="ldash-metric-label">{t("dashboard.metricToday")}</span>{" "}
                  <strong>{metrics.todayCount}</strong>
                </span>
                <span className="ldash-metric-item">
                  <span className="ldash-metric-label">{t("dashboard.metricStreak")}</span>{" "}
                  <strong>{t("dashboard.streakDays", { count: metrics.streak })}</strong>
                </span>
                <span className="ldash-metric-item">
                  <span className="ldash-metric-label">{t("dashboard.metricAvg")}</span>{" "}
                  <strong>{t("dashboard.wordsPerDayShort", { count: metrics.avgPerDay })}</strong>
                </span>
                <span className="ldash-metric-item">
                  <span className="ldash-metric-label">{t("dashboard.metricPeak")}</span>{" "}
                  <strong>{metrics.peak}</strong>
                </span>
              </div>

              <div className="ldash-heatmap-grid" role="img" aria-label={t("dashboard.heatmapCardTitle")}>
                {heatmapData.gridRows.map((row, ri) => (
                  <div key={ri} className="ldash-heatmap-row">
                    {row.map((cell) => (
                      <div
                        key={cell.dateKey}
                        className={`ldash-heatmap-cell level-${cell.level}`}
                        onMouseEnter={() =>
                          setHoveredCell({ dateKey: cell.dateKey, count: cell.count })
                        }
                        onMouseLeave={() => setHoveredCell(null)}
                        title={t("dashboard.heatmapTooltip", {
                          date: cell.dateKey,
                          count: cell.count,
                        })}
                      />
                    ))}
                  </div>
                ))}
              </div>

              <div className="ldash-heatmap-footer">
                <span className="ldash-heatmap-hover">
                  {hoveredCell
                    ? t("dashboard.heatmapTooltip", {
                        date: hoveredCell.dateKey,
                        count: hoveredCell.count,
                      })
                    : ""}
                </span>
                <div className="ldash-heatmap-scale" aria-hidden="true">
                  <span className="ldash-heatmap-cell level-0" />
                  <span className="ldash-heatmap-cell level-1" />
                  <span className="ldash-heatmap-cell level-2" />
                  <span className="ldash-heatmap-cell level-3" />
                  <span className="ldash-heatmap-cell level-4" />
                </div>
              </div>
            </div>
          </div>

          {/* Secondary 2-column row: JLPT Distribution & Recently Added Words */}
          <div className="ldash-grid-2">
            <div className="ldash-card">
              <div className="ldash-card-header">
                <h3 className="ldash-card-title">{t("dashboard.jlptCardTitle")}</h3>
              </div>
              <div className="ldash-jlpt-list">
                {jlptStats.map((row) => (
                  <div key={row.key} className="ldash-jlpt-row">
                    <span className="ldash-jlpt-label">{row.label}</span>
                    <div className="ldash-jlpt-track">
                      <div
                        className={`ldash-jlpt-fill ${row.cls}`}
                        style={{ width: `${row.count > 0 ? Math.max(4, row.pct) : 0}%` }}
                      />
                    </div>
                    <span className="ldash-jlpt-count">{row.count}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="ldash-card">
              <div className="ldash-card-header">
                <h3 className="ldash-card-title">{t("dashboard.recentCardTitle")}</h3>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={onOpenNotebooks}
                >
                  <BookMarked size={13} /> {t("dashboard.openNotebooks")}
                </button>
              </div>
              {recentWords.length === 0 ? (
                <div className="ldash-empty-note">{t("dashboard.noWordsYet")}</div>
              ) : (
                <div className="ldash-recent-list">
                  {recentWords.map((item) => (
                    <div key={`${item.notebook_id}-${item.id}`} className="ldash-recent-item">
                      <div className="ldash-recent-main">
                        <span className="ldash-recent-word">{item.word}</span>
                        {item.jlpt && (
                          <span className={`jlpt-badge jlpt-n${item.jlpt}`}>
                            N{item.jlpt}
                          </span>
                        )}
                        {item.reading && (
                          <span className="ldash-recent-reading">{item.reading}</span>
                        )}
                      </div>
                      <div className="ldash-recent-sub">
                        <span className="ldash-recent-meaning">{item.meaning}</span>
                        <span className="ldash-recent-date">
                          {parseItemDateKey(item.created_at) ?? ""}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Quick Add Word Modal */}
      {addModalOpen && (
        <div className="modal-backdrop" onClick={() => setAddModalOpen(false)}>
          <div className="modal-card ldash-add-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>{t("dashboard.addModalTitle")}</h3>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setAddModalOpen(false)}
                aria-label={t("common.close")}
              >
                <X size={14} />
              </button>
            </div>

            <form className="ldash-add-form" onSubmit={handleQuickAddWord}>
              <div className="form-field">
                <label>{t("dashboard.selectNotebook")}</label>
                <select
                  className="select-input"
                  style={{ width: "100%" }}
                  value={targetNbId ?? notebooks[0]?.id ?? ""}
                  onChange={(e) => setTargetNbId(Number(e.target.value))}
                >
                  {notebooks.map((nb) => (
                    <option key={nb.id} value={nb.id}>
                      {nb.title} ({nb.word_count})
                    </option>
                  ))}
                </select>
              </div>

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

              <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setAddModalOpen(false)}
                >
                  {t("common.cancel")}
                </button>
                <button
                  type="submit"
                  className="btn btn-sm btn-primary"
                  disabled={isSaving || !newWord.trim()}
                >
                  <Plus size={13} /> {t("notebook.saveToNotebook")}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
      <div className="ldash-fab-actions">
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => void loadAllWords()}
          disabled={isLoading}
          title={t("common.refresh")}
          aria-label={t("common.refresh")}
        >
          <RefreshCw size={13} className={isLoading ? "lucide-spin" : ""} />
        </button>
        <button
          type="button"
          className="btn btn-sm ldash-add-btn"
          onClick={() => setAddModalOpen(true)}
          disabled={notebooks.length === 0}
        >
          <Plus size={14} /> {t("dashboard.addWordBtn")}
        </button>
      </div>
    </section>
  );
}
