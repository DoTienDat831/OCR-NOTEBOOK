import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowLeftRight,
  ArrowRight,
  Bookmark,
  BookMarked,
  Check,
  Copy,
  Cpu,
  Diamond,
  ExternalLink,
  PanelRightClose,
  PanelRightOpen,
  RefreshCw,
  Search,
  X,
} from "lucide-react";
import {
  analyzeSentenceWords,
  classifyWordKind,
  lookupWordOrKanji,
  segmentSentence,
  type AnalyzedWord,
  type TokenKind,
  type WordLookupResult,
} from "../services/dictionaryApi";
import {
  fetchFurigana,
  fetchJlptLevels,
  SOURCE_LANG_OPTIONS,
  TARGET_LANG_OPTIONS,
  translateText,
  type FuriganaResult,
  type TranslateLangCode,
  type TranslateResult,
} from "../services/translateApi";
import type { NewVocabPayload, Notebook } from "../services/notebookApi";
import type { DetectedBox, OcrLanguage, OcrModelInfo } from "../types/ocr";
import { UI_LANGUAGE_SYNC_EVENT, useI18n } from "../i18n/I18nContext";
import type { UiLanguage } from "../i18n/translations";

interface TranslateModalProps {
  backendUrl?: string;
  boxes: DetectedBox[];
  currentIndex: number;
  ocrLanguage: OcrLanguage;
  ocrModels?: OcrModelInfo[];
  selectedOcrModelId?: string;
  canRerecognize?: boolean;
  isRerecognizing?: boolean;
  onRerecognizeBox?: (box: DetectedBox, modelId: string) => Promise<void>;
  onRerecognizeAll?: (modelId: string) => Promise<void>;
  initialSelection?: string;
  notebooks?: Notebook[];
  activeNotebookId?: number | null;
  onSelectNotebookId?: (id: number) => void;
  onOpenNotebook?: () => void;
  onSaveVocab?: (payload: NewVocabPayload) => Promise<void>;
  onSelectIndex: (index: number) => void;
  onRemoveBox?: (boxId: string) => void;
  onClose?: () => void;
}

function defaultSourceLang(_ocrLang: OcrLanguage): TranslateLangCode {
  return "ja";
}

function defaultTargetLang(_ocrLang: OcrLanguage): Exclude<TranslateLangCode, "auto"> {
  try {
    const saved = localStorage.getItem("ocr-notebook-translate-target");
    if (saved && TARGET_LANG_OPTIONS.some((o) => o.code === saved)) {
      return saved as Exclude<TranslateLangCode, "auto">;
    }
  } catch {
    // ignore storage errors
  }
  return "vi";
}

export function TranslateModal({
  backendUrl = "http://127.0.0.1:8765",
  boxes,
  currentIndex,
  ocrLanguage,
  ocrModels = [],
  selectedOcrModelId = "",
  canRerecognize = false,
  isRerecognizing = false,
  onRerecognizeBox,
  onRerecognizeAll,
  initialSelection,
  notebooks = [],
  activeNotebookId = null,
  onSelectNotebookId,
  onOpenNotebook,
  onSaveVocab,
  onSelectIndex,
  onRemoveBox,
}: TranslateModalProps) {
  const { lang: uiLang, t } = useI18n();
  const activeBox = boxes[currentIndex];
  const [sourceLang, setSourceLang] = useState<TranslateLangCode>(() =>
    defaultSourceLang(ocrLanguage)
  );
  const [targetLang, setTargetLang] = useState<Exclude<TranslateLangCode, "auto">>(() =>
    defaultTargetLang(ocrLanguage)
  );

  const getLangOptionLabel = useCallback(
    (code: TranslateLangCode) => {
      if (code === "auto") return t("lang.auto");
      if (code === "ja") return t("lang.ja");
      if (code === "en") return t("lang.en");
      return t("lang.vi");
    },
    [t]
  );

  // Đồng bộ ngôn ngữ đích khi người dùng đổi ngôn ngữ giao diện trong Settings
  useEffect(() => {
    const onSync = (e: Event) => {
      const next = (e as CustomEvent<{ lang?: UiLanguage }>).detail?.lang;
      if (next === "vi" || next === "en") {
        setTargetLang(next);
      }
    };
    window.addEventListener(UI_LANGUAGE_SYNC_EVENT, onSync);
    return () => window.removeEventListener(UI_LANGUAGE_SYNC_EVENT, onSync);
  }, []);
  const [subTab, setSubTab] = useState<"vocab" | "kanji">("vocab");
  const [showRomaji, setShowRomaji] = useState(true);
  const [showFurigana, setShowFurigana] = useState(true);
  const [analysisCollapsed, setAnalysisCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem("ocr-notebook-analysis-collapsed") === "true";
    } catch {
      return false;
    }
  });
  const [furigana, setFurigana] = useState<FuriganaResult | null>(null);

  const toggleAnalysisCollapsed = useCallback(() => {
    setAnalysisCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem("ocr-notebook-analysis-collapsed", String(next));
      } catch {
        // ignore
      }
      return next;
    });
  }, []);

  const [sourceText, setSourceText] = useState<string>(activeBox?.text ?? "");
  const [highlightedText, setHighlightedText] = useState<string>(
    initialSelection?.trim() ?? ""
  );
  const [activeTranslatedSegment, setActiveTranslatedSegment] = useState<string | null>(
    initialSelection?.trim() || null
  );
  const [result, setResult] = useState<TranslateResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedKey, setCopiedKey] = useState<"source" | "target" | null>(null);
  const [savedKeys, setSavedKeys] = useState<Record<string, boolean>>({});

  const handleSaveToNotebook = async (key: string, payload: NewVocabPayload) => {
    if (!onSaveVocab) return;
    try {
      await onSaveVocab(payload);
      setSavedKeys((prev) => ({ ...prev, [key]: true }));
      window.setTimeout(() => {
        setSavedKeys((prev) => ({ ...prev, [key]: false }));
      }, 1800);
    } catch {
      // ignore
    }
  };

  // Phân tích từ vựng trong câu (cột phải giống Mazii)
  const [analyzedWords, setAnalyzedWords] = useState<AnalyzedWord[]>([]);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [jlptMap, setJlptMap] = useState<Record<string, number | null>>({});

  // Tra chi tiết 1 từ / 1 chữ Kanji
  const [selectedWordKey, setSelectedWordKey] = useState<string | null>(null);
  const [lookupResult, setLookupResult] = useState<WordLookupResult | null>(null);
  const [isLookupLoading, setIsLookupLoading] = useState(false);
  const [lookupError, setLookupError] = useState<string | null>(null);
  const lookupAbortRef = useRef<AbortController | null>(null);

  const segLang = sourceLang === "en" ? "en" : "ja";
  const segments = useMemo(
    () => segmentSentence(sourceText, segLang),
    [sourceText, segLang]
  );

  // Danh sách các chữ Kanji duy nhất trong câu cho tab "Hán tự"
  const uniqueKanjis = useMemo(() => {
    const matches = sourceText.match(/[\u4e00-\u9faf\u3400-\u4dbf]/g) ?? [];
    return Array.from(new Set(matches));
  }, [sourceText]);

  // Chỉ hiển thị Furigana khi dịch Tiếng Nhật sang Tiếng Anh hoặc Tiếng Việt
  const isJaToEnOrVi = useMemo(() => {
    if (targetLang !== "en" && targetLang !== "vi") return false;
    if (sourceLang === "ja") return true;
    if (sourceLang === "auto") {
      if (result?.detectedSourceLang === "ja") return true;
      return /[\u3040-\u30ff\u4e00-\u9faf\u3400-\u4dbf]/.test(sourceText);
    }
    return false;
  }, [sourceLang, targetLang, result?.detectedSourceLang, sourceText]);

  // Gọi backend tạo Furigana cho câu tiếng Nhật (có debounce nhẹ khi người dùng sửa câu)
  useEffect(() => {
    if (!isJaToEnOrVi || !sourceText.trim() || !/[\u4e00-\u9faf\u3400-\u4dbf々〆]/.test(sourceText)) {
      setFurigana(null);
      return;
    }
    const controller = new AbortController();
    const delay = sourceText === (activeBox?.text ?? "") ? 0 : 180;
    const timer = window.setTimeout(() => {
      fetchFurigana(sourceText, backendUrl, controller.signal)
        .then((res) => {
          if (!controller.signal.aborted) setFurigana(res);
        })
        .catch(() => {
          if (!controller.signal.aborted) setFurigana(null);
        });
    }, delay);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [isJaToEnOrVi, sourceText, activeBox?.text, backendUrl]);

  // Tra cấp độ JLPT (N1-N5) hàng loạt cho các từ tiếng Nhật đã phân tích & từ đang chọn tra
  useEffect(() => {
    const candidates: string[] = [];
    for (const w of analyzedWords) {
      if (w.kind !== "english" && !(w.word in jlptMap)) {
        candidates.push(w.word);
      }
    }
    if (
      lookupResult &&
      lookupResult.kind !== "english" &&
      !lookupResult.jlpt &&
      !(lookupResult.word in jlptMap)
    ) {
      candidates.push(lookupResult.word);
    }
    if (candidates.length === 0) return;

    const controller = new AbortController();
    fetchJlptLevels(candidates, backendUrl, controller.signal)
      .then((levels) => {
        if (!controller.signal.aborted && Object.keys(levels).length > 0) {
          setJlptMap((prev) => ({ ...prev, ...levels }));
        }
      })
      .catch(() => {
        // ignore
      });

    return () => controller.abort();
  }, [analyzedWords, lookupResult, backendUrl, jlptMap]);

  // Tra phiên âm Hiragana cho từng từ trong cột "Phân tích từ" dựa trên kết quả Furigana
  const getWordFurigana = useCallback(
    (word: string): string | undefined => {
      if (!isJaToEnOrVi || !furigana || !/[\u4e00-\u9faf\u3400-\u4dbf々〆]/.test(word)) {
        return undefined;
      }
      const exact = furigana.tokens.find((t) => t.surface === word && t.has_kanji && t.reading);
      if (exact) return exact.reading;

      // Ghép nhiều token fugashi liên tiếp nếu từ được tách gộp (vd: 日本語 = 日本 + 語)
      for (let i = 0; i < furigana.tokens.length; i++) {
        let accSurface = "";
        let accReading = "";
        for (let j = i; j < furigana.tokens.length && accSurface.length < word.length; j++) {
          accSurface += furigana.tokens[j].surface;
          accReading += furigana.tokens[j].reading || furigana.tokens[j].surface;
          if (accSurface === word) {
            return accReading;
          }
        }
      }
      return undefined;
    },
    [isJaToEnOrVi, furigana]
  );

  // Đồng bộ khi chuyển dòng OCR khác
  useEffect(() => {
    setSourceText(activeBox?.text ?? "");
    const initSel = initialSelection?.trim() ?? "";
    setHighlightedText(initSel);
    setActiveTranslatedSegment(initSel || null);
    setSelectedWordKey(null);
    setLookupResult(null);
    setLookupError(null);
  }, [activeBox?.id, activeBox?.text, initialSelection]);

  // Đồng bộ ngôn ngữ nguồn khi đổi ngôn ngữ OCR trên topbar
  useEffect(() => {
    setSourceLang(defaultSourceLang(ocrLanguage));
  }, [ocrLanguage]);

  useEffect(() => {
    try {
      localStorage.setItem("ocr-notebook-translate-target", targetLang);
    } catch {
      // ignore
    }
  }, [targetLang]);

  const runTranslate = useCallback(
    async (
      textToTranslate: string,
      sl: TranslateLangCode,
      tl: Exclude<TranslateLangCode, "auto">,
      signal?: AbortSignal
    ) => {
      const clean = textToTranslate.trim();
      if (!clean) {
        setResult({ translatedText: "", provider: "google" });
        setErrorMsg(null);
        setIsLoading(false);
        return;
      }

      setIsLoading(true);
      setErrorMsg(null);
      try {
        const res = await translateText(clean, sl, tl, signal);
        if (!signal?.aborted) setResult(res);
      } catch (err) {
        if (!signal?.aborted) {
          setResult(null);
          setErrorMsg(
            err instanceof Error
              ? err.message
              : t("translate.errorTranslateFallback")
          );
        }
      } finally {
        if (!signal?.aborted) setIsLoading(false);
      }
    },
    [t]
  );

  // Tự động dịch câu & phân tích từ vựng khi đổi dòng / ngôn ngữ
  useEffect(() => {
    const controller = new AbortController();
    const textForTrans = activeTranslatedSegment || activeBox?.text || "";
    void runTranslate(textForTrans, sourceLang, targetLang, controller.signal);

    const textForAnalysis = activeBox?.text || "";
    if (textForAnalysis.trim()) {
      setIsAnalyzing(true);
      analyzeSentenceWords(textForAnalysis, sourceLang, targetLang, controller.signal)
        .then((words) => {
          if (!controller.signal.aborted) setAnalyzedWords(words);
        })
        .catch(() => {
          if (!controller.signal.aborted) setAnalyzedWords([]);
        })
        .finally(() => {
          if (!controller.signal.aborted) setIsAnalyzing(false);
        });
    } else {
      setAnalyzedWords([]);
    }

    return () => controller.abort();
  }, [
    activeBox?.id,
    activeBox?.text,
    activeTranslatedSegment,
    sourceLang,
    targetLang,
    runTranslate,
  ]);

  const handleLookupWord = useCallback(
    async (word: string, kind: Exclude<TokenKind, "plain">) => {
      lookupAbortRef.current?.abort();
      const controller = new AbortController();
      lookupAbortRef.current = controller;

      setSelectedWordKey(word.toLowerCase());
      setIsLookupLoading(true);
      setLookupError(null);
      try {
        // Nếu là từ Kanji dài > 1 ký tự, tra từng chữ Kanji đầu tiên hoặc dịch cụm từ
        const lookupKind: Exclude<TokenKind, "plain"> =
          kind === "kanji" && word.length > 1 ? "katakana" : kind;
        const res = await lookupWordOrKanji(word, lookupKind, controller.signal);
        if (!controller.signal.aborted) {
          setLookupResult({ ...res, kind });
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setLookupResult(null);
          setLookupError(
            err instanceof Error ? err.message : t("translate.errorLookupFallback")
          );
        }
      } finally {
        if (!controller.signal.aborted) setIsLookupLoading(false);
      }
    },
    [t]
  );

  const handleInputSelect = (e: React.SyntheticEvent<HTMLInputElement>) => {
    const el = e.currentTarget;
    const start = el.selectionStart ?? 0;
    const end = el.selectionEnd ?? 0;
    const sel = el.value.slice(start, end).trim();
    if (sel && sel !== sourceText.trim()) {
      setHighlightedText(sel);
    } else if (!sel) {
      setHighlightedText("");
    }
  };

  const handleTranslateSelection = () => {
    const sel = highlightedText.trim();
    if (!sel) return;
    setActiveTranslatedSegment(sel);
    void runTranslate(sel, sourceLang, targetLang);
  };

  const handleTranslateFullLine = () => {
    setHighlightedText("");
    setActiveTranslatedSegment(null);
    void runTranslate(sourceText, sourceLang, targetLang);
    if (sourceText.trim()) {
      setIsAnalyzing(true);
      analyzeSentenceWords(sourceText, sourceLang, targetLang)
        .then(setAnalyzedWords)
        .finally(() => setIsAnalyzing(false));
    }
  };

  const handleSwapLanguages = () => {
    if (sourceLang === "auto") {
      setSourceLang(targetLang);
      setTargetLang("ja");
      return;
    }
    const prevSource = sourceLang;
    setSourceLang(targetLang);
    setTargetLang(prevSource);
  };

  const handleCopy = async (text: string, key: "source" | "target") => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1400);
    } catch {
      // ignore
    }
  };

  if (!activeBox) {
    return (
      <section className="mazii-workspace mazii-empty">
        <div className="empty-state">
          <div className="empty-icon">辞</div>
          <h2>{t("translate.emptyTitle")}</h2>
          <p>
            {t("translate.emptyDesc1")} <strong>{t("translate.emptyDescCapture")}</strong> {t("translate.emptyDescOr")} <strong>{t("translate.emptyDescUpload")}</strong> {t("translate.emptyDesc2")}
          </p>
        </div>
      </section>
    );
  }

  const canPrev = currentIndex > 0;
  const canNext = currentIndex < boxes.length - 1;
  const googleTranslateWebUrl = `https://translate.google.com/?sl=${encodeURIComponent(
    sourceLang
  )}&tl=${encodeURIComponent(targetLang)}&text=${encodeURIComponent(
    activeTranslatedSegment || sourceText
  )}&op=translate`;

  return (
    <section className="mazii-workspace" aria-label={t("translate.workspaceAria")}>
      {/* Thanh tìm kiếm / nhập câu + chọn cặp ngôn ngữ + sub-tabs (phong cách Mazii) */}
      <div className="mazii-top-card">
        <div className="mazii-search-row">
          <div className="mazii-search-input-wrap">
            <span className="mazii-search-icon"><Search size={15} /></span>
            <input
              type="text"
              className="mazii-search-input"
              value={sourceText}
              onChange={(e) => setSourceText(e.target.value)}
              onSelect={handleInputSelect}
              onMouseUp={handleInputSelect}
              onKeyUp={handleInputSelect}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  if (highlightedText.trim()) handleTranslateSelection();
                  else handleTranslateFullLine();
                }
              }}
              placeholder={t("translate.inputPlaceholder")}
            />
            {sourceText && (
              <button
                type="button"
                className="mazii-clear-btn"
                onClick={() => {
                  setSourceText("");
                  setHighlightedText("");
                  setActiveTranslatedSegment(null);
                }}
                title={t("translate.clearInputTitle")}
              >
                <X size={13} />
              </button>
            )}
          </div>

          <div className="mazii-lang-pill">
            <select
              className="mazii-lang-select"
              value={sourceLang}
              onChange={(e) => setSourceLang(e.target.value as TranslateLangCode)}
              aria-label={t("translate.sourceLangAria")}
            >
              {SOURCE_LANG_OPTIONS.map((opt) => (
                <option key={opt.code} value={opt.code}>
                  {getLangOptionLabel(opt.code)}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="mazii-swap-btn"
              onClick={handleSwapLanguages}
              title={t("translate.swapLangTitle")}
            >
              <ArrowLeftRight size={14} />
            </button>
            <select
              className="mazii-lang-select"
              value={targetLang}
              onChange={(e) =>
                setTargetLang(e.target.value as Exclude<TranslateLangCode, "auto">)
              }
              aria-label={t("translate.targetLangAria")}
            >
              {TARGET_LANG_OPTIONS.map((opt) => (
                <option key={opt.code} value={opt.code}>
                  {getLangOptionLabel(opt.code)}
                </option>
              ))}
            </select>
          </div>
        </div>

        {/* Sub-tabs: Từ vựng | Hán tự | Notebook hiện tại + điều hướng dòng */}
        <div className="mazii-subtabs-row">
          <div className="mazii-subtabs">
            <button
              type="button"
              className={`mazii-subtab ${subTab === "vocab" ? "active" : ""}`}
              onClick={() => setSubTab("vocab")}
            >
              {t("translate.tabVocab")}
            </button>
            <button
              type="button"
              className={`mazii-subtab ${subTab === "kanji" ? "active" : ""}`}
              onClick={() => setSubTab("kanji")}
            >
              {t("translate.tabKanji", { count: uniqueKanjis.length })}
            </button>

            <div className="mazii-notebook-bar" title={t("translate.notebookBarTitle")}>
              <span className="mazii-notebook-icon" aria-hidden="true"><BookMarked size={14} /></span>
              {notebooks.length > 0 && onSelectNotebookId ? (
                <select
                  className="mazii-notebook-select"
                  value={activeNotebookId ?? notebooks[0]?.id ?? ""}
                  onChange={(e) => onSelectNotebookId(Number(e.target.value))}
                  aria-label={t("translate.notebookSelectAria")}
                >
                  {notebooks.map((nb) => (
                    <option key={nb.id} value={nb.id}>
                      {nb.title} ({nb.word_count})
                    </option>
                  ))}
                </select>
              ) : (
                <span className="mazii-notebook-empty">
                  {notebooks[0]
                    ? `${notebooks[0].title} (${notebooks[0].word_count})`
                    : t("translate.noNotebook")}
                </span>
              )}
              {onOpenNotebook && (
                <button
                  type="button"
                  className="mazii-notebook-open-btn"
                  onClick={onOpenNotebook}
                  title={t("translate.openNotebookTitle")}
                >
                  {t("common.open")}
                </button>
              )}
            </div>

            {canRerecognize && ocrModels.length > 0 && onRerecognizeBox && (
              <div
                className="mazii-notebook-bar"
                title={t("translate.ocrBarTitle")}
              >
                <span className="mazii-notebook-icon" aria-hidden="true">
                  <Cpu size={14} />
                </span>
                <select
                  className="mazii-notebook-select"
                  value={selectedOcrModelId || ocrModels[0]?.id || ""}
                  disabled={isRerecognizing}
                  onChange={(e) => {
                    const nextModelId = e.target.value;
                    if (activeBox && nextModelId) {
                      void onRerecognizeBox(activeBox, nextModelId);
                    }
                  }}
                  aria-label={t("translate.ocrModelAria")}
                >
                  {ocrModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      OCR: {m.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="mazii-notebook-open-btn"
                  disabled={isRerecognizing || !activeBox}
                  onClick={() => {
                    const modelId = selectedOcrModelId || ocrModels[0]?.id || "";
                    if (activeBox && modelId) {
                      void onRerecognizeBox(activeBox, modelId);
                    }
                  }}
                  title={t("translate.rerecognizeBoxTitle")}
                >
                  <RefreshCw size={12} className={isRerecognizing ? "lucide-spin" : ""} />
                </button>
                {onRerecognizeAll && (
                  <button
                    type="button"
                    className="mazii-notebook-open-btn"
                    disabled={isRerecognizing}
                    onClick={() => {
                      const modelId = selectedOcrModelId || ocrModels[0]?.id || "";
                      if (modelId) {
                        void onRerecognizeAll(modelId);
                      }
                    }}
                    title={t("translate.rerecognizeAllTitle")}
                  >
                    {t("translate.rerecognizeAllBtn")}
                  </button>
                )}
              </div>
            )}
          </div>

          <div className="mazii-line-nav">
            <span className="line-badge">
              {t("translate.lineBadge", { current: currentIndex + 1, total: boxes.length })}
            </span>
            <span className="conf-badge">
              {Math.round(activeBox.confidence * 100)}%
            </span>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canPrev}
              onClick={() => onSelectIndex(currentIndex - 1)}
              title={t("translate.prevLineTitle")}
            >
              <ArrowLeft size={13} />
            </button>
            <button
              type="button"
              className="btn btn-sm"
              disabled={!canNext}
              onClick={() => onSelectIndex(currentIndex + 1)}
              title={t("translate.nextLineTitle")}
            >
              <ArrowRight size={13} />
            </button>
            {onRemoveBox && (
              <button
                type="button"
                className="btn btn-sm btn-danger"
                onClick={() => onRemoveBox(activeBox.id)}
                title={t("ocrPanel.removeBoxTitle")}
              >
                <X size={13} /> {t("translate.removeBoxBtn")}
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Bố cục chính 2 cột kiểu Mazii: Trái (Câu gốc + Bản dịch + Tra từ) | Phải (Phân tích N từ) */}
      <div className={`mazii-body-grid ${analysisCollapsed ? "analysis-collapsed" : ""}`}>
        {/* Cột trái */}
        <div className="mazii-left-col">
          {/* Card Câu gốc + Bản dịch */}
          <div className="mazii-card">
            <div className="mazii-card-header">
              <span className="mazii-section-title">{t("translate.sourceTitle")}</span>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                {onSaveVocab && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={!sourceText.trim()}
                    onClick={() =>
                      handleSaveToNotebook("sentence", {
                        word: activeTranslatedSegment || sourceText,
                        meaning: result?.translatedText ?? "",
                        kind: "sentence",
                        reading: furigana?.reading || result?.romanization || "",
                        source_sentence: activeTranslatedSegment ? sourceText : "",
                      })
                    }
                    title={t("translate.saveSentenceTitle")}
                  >
                    {savedKeys["sentence"] ? (
                      <>
                        <Check size={13} /> {t("common.saved")}
                      </>
                    ) : (
                      <>
                        <Bookmark size={13} /> {t("translate.saveSentence")}
                      </>
                    )}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => handleCopy(sourceText, "source")}
                  title={t("translate.copySourceTitle")}
                >
                  {copiedKey === "source" ? <Check size={13} /> : <Copy size={13} />}
                </button>
                {isJaToEnOrVi && (
                  <button
                    type="button"
                    className={`btn btn-sm ${showFurigana ? "btn-primary" : ""}`}
                    onClick={() => setShowFurigana((v) => !v)}
                    title={t("translate.toggleFuriganaTitle")}
                  >
                    ふ
                  </button>
                )}
                <button
                  type="button"
                  className={`btn btn-sm ${showRomaji ? "btn-primary" : ""}`}
                  onClick={() => setShowRomaji((v) => !v)}
                  title={t("translate.toggleRomajiTitle")}
                >
                  Aa
                </button>
              </div>
            </div>

            {/* Câu gốc tách từ bấm được (kèm Furigana khi dịch Nhật -> Anh/Việt) */}
            <div
              className={`mazii-sentence ${
                isJaToEnOrVi && showFurigana && furigana ? "has-furigana" : ""
              }`}
            >
              {isJaToEnOrVi && showFurigana && furigana && furigana.tokens.length > 0
                ? furigana.tokens.map((tok, i) => {
                    const s = tok.surface;
                    const isPlain =
                      !s.trim() ||
                      tok.clickable === false ||
                      /^[\s\d.,!?;:'"()[\]{}【】「」『』、。・\-/]+$/.test(s);
                    const kind: TokenKind = isPlain
                      ? "plain"
                      : tok.has_kanji
                      ? "kanji"
                      : classifyWordKind(s);

                    const content = tok.parts.map((part, pi) =>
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
                    );

                    if (kind === "plain") {
                      return (
                        <span key={i} className="mazii-plain">
                          {content}
                        </span>
                      );
                    }

                    return (
                      <button
                        key={i}
                        type="button"
                        className={`mazii-word mazii-word-ruby ${
                          selectedWordKey === s.toLowerCase() ? "active" : ""
                        }`}
                        onClick={() => handleLookupWord(s, kind)}
                        title={`${t("translate.clickLookupTitle", { word: s })}${
                          tok.has_kanji && tok.reading ? ` (${tok.reading})` : ""
                        }`}
                      >
                        {content}
                      </button>
                    );
                  })
                : segments.map((seg, i) =>
                    seg.isWordLike && seg.kind !== "plain" ? (
                      <button
                        key={i}
                        type="button"
                        className={`mazii-word ${
                          selectedWordKey === seg.wordKey ? "active" : ""
                        }`}
                        onClick={() =>
                          handleLookupWord(
                            seg.text,
                            seg.kind as Exclude<TokenKind, "plain">
                          )
                        }
                        title={t("translate.clickLookupTitle", { word: seg.text })}
                      >
                        {seg.text}
                      </button>
                    ) : (
                      <span key={i} className="mazii-plain">
                        {seg.text}
                      </span>
                    )
                  )}
            </div>

            {showRomaji && result?.romanization && (
              <div className="mazii-romaji">{result.romanization}</div>
            )}

            {/* Thanh dịch riêng đoạn bôi đen */}
            {highlightedText && (
              <div className="selection-translate-bar" style={{ marginTop: 10 }}>
                <span className="selection-preview" title={highlightedText}>
                  {t("translate.highlighting")} <strong>&ldquo;{highlightedText}&rdquo;</strong>
                </span>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={isLoading}
                  onClick={handleTranslateSelection}
                >
                  {t("translate.translateSelection")}
                </button>
              </div>
            )}

            <div className="mazii-divider" />

            {/* Phần Bản dịch */}
            <div className="mazii-card-header" style={{ marginBottom: 10 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <span className="mazii-section-title">{t("translate.translationTitle")}</span>
                {activeTranslatedSegment && (
                  <span className="selection-mode-badge">{t("translate.selectionBadge")}</span>
                )}
              </div>
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                {activeTranslatedSegment ? (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={handleTranslateFullLine}
                  >
                    {t("translate.translateFullLine")}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isLoading}
                    onClick={handleTranslateFullLine}
                  >
                    {t("translate.quickTranslate")}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  disabled={!result?.translatedText}
                  onClick={() => handleCopy(result?.translatedText ?? "", "target")}
                >
                  {copiedKey === "target" ? (
                    <>
                      <Check size={13} /> {t("ocrPanel.copied")}
                    </>
                  ) : (
                    <>
                      <Copy size={13} /> {t("translate.copyTranslation")}
                    </>
                  )}
                </button>
              </div>
            </div>

            {activeTranslatedSegment && (
              <div className="selection-active-quote" style={{ marginBottom: 8 }}>
                {t("translate.translatingSegment")} <strong>&ldquo;{activeTranslatedSegment}&rdquo;</strong>
              </div>
            )}

            <div className="mazii-translation-result">
              {isLoading ? (
                <span style={{ color: "var(--text-muted)", fontWeight: 400 }}>
                  {t("translate.translating")}
                </span>
              ) : errorMsg ? (
                <div className="translate-error" style={{ alignItems: "flex-start" }}>
                  <p>{errorMsg}</p>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={handleTranslateFullLine}
                  >
                    {t("common.retry")}
                  </button>
                </div>
              ) : (
                result?.translatedText || t("translate.noContent")
              )}
            </div>

            <div className="mazii-card-footer">
              <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                {t("translate.footerHint")}
              </span>
              <a
                className="btn btn-sm"
                href={googleTranslateWebUrl}
                target="_blank"
                rel="noreferrer"
                style={{ textDecoration: "none" }}
              >
                Google Translate <ExternalLink size={12} />
              </a>
            </div>
          </div>

          {/* Card dưới: Tab Hán tự (lưới Kanji bấm tra) hoặc Chi tiết từ đang chọn */}
          {(subTab === "kanji" || selectedWordKey) && (
            <div className="mazii-card">
              {subTab === "kanji" && (
                <>
                  <div className="mazii-card-header" style={{ marginBottom: 10 }}>
                    <span className="mazii-section-title">
                      {t("translate.kanjiInSentence", { count: uniqueKanjis.length })}
                    </span>
                    <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                      {t("translate.kanjiHint")}
                    </span>
                  </div>
                  {uniqueKanjis.length === 0 ? (
                    <div style={{ fontSize: 12.5, color: "var(--text-muted)" }}>
                      {t("translate.noKanji")}
                    </div>
                  ) : (
                    <div className="kanji-tile-grid">
                      {uniqueKanjis.map((k) => (
                        <button
                          key={k}
                          type="button"
                          className={`kanji-tile ${
                            selectedWordKey === k.toLowerCase() ? "active" : ""
                          }`}
                          onClick={() => handleLookupWord(k, "kanji")}
                        >
                          {k}
                        </button>
                      ))}
                    </div>
                  )}
                </>
              )}

              {selectedWordKey && (
                <div className="dict-card" style={{ marginTop: subTab === "kanji" ? 12 : 0 }}>
                  {isLookupLoading ? (
                    <div className="translate-status">{t("translate.lookingUp")}</div>
                  ) : lookupError ? (
                    <div className="translate-error">
                      <p>{lookupError}</p>
                    </div>
                  ) : lookupResult ? (
                    (() => {
                      const effectiveJlpt =
                        lookupResult.kind !== "english"
                          ? lookupResult.jlpt ?? jlptMap[lookupResult.word] ?? null
                          : null;
                      const lookupReading =
                        getWordFurigana(lookupResult.word) || lookupResult.phonetic || "";
                      const enJoined = lookupResult.enMeanings?.join(", ") ?? "";
                      const primaryMeaning =
                        uiLang === "en" && enJoined ? enJoined : lookupResult.viMeaning;
                      const secondaryMeaning =
                        uiLang === "en" && enJoined
                          ? lookupResult.viMeaning
                          : enJoined;
                      return (
                    <>
                      <div className="dict-header">
                        <div className="dict-head-stack">
                          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                            <span
                              className={`dict-headword ${
                                lookupResult.kind === "kanji" && lookupResult.word.length === 1
                                  ? "dict-kanji-big"
                                  : ""
                              }`}
                            >
                              {lookupResult.word}
                            </span>
                            {effectiveJlpt && (
                              <span className={`jlpt-badge jlpt-n${effectiveJlpt}`}>
                                N{effectiveJlpt}
                              </span>
                            )}
                          </div>
                          {lookupReading && (
                            <div className="dict-reading-below">{lookupReading}</div>
                          )}
                        </div>
                        <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                          {onSaveVocab && (
                            <button
                              type="button"
                              className="btn btn-sm btn-primary"
                              onClick={() => {
                                const readings = [
                                  ...(lookupResult.onReadings ?? []),
                                  ...(lookupResult.kunReadings ?? []),
                                ];
                                void handleSaveToNotebook(`dict-${lookupResult.word}`, {
                                  word: lookupResult.word,
                                  meaning: primaryMeaning,
                                  kind: lookupResult.kind,
                                  reading:
                                    lookupReading ||
                                    (readings.length > 0 ? readings.join(" · ") : ""),
                                  note: secondaryMeaning,
                                  source_sentence: sourceText,
                                  jlpt: effectiveJlpt,
                                });
                              }}
                              title={t("translate.saveWordTitle")}
                            >
                              {savedKeys[`dict-${lookupResult.word}`] ? (
                                <>
                                  <Check size={13} /> {t("common.saved")}
                                </>
                              ) : (
                                <>
                                  <Bookmark size={13} /> {t("common.save")}
                                </>
                              )}
                            </button>
                          )}
                          {lookupResult.strokeCount && (
                            <span className="dict-tag">
                              {t("translate.strokes", { count: lookupResult.strokeCount })}
                            </span>
                          )}
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              setSelectedWordKey(null);
                              setLookupResult(null);
                            }}
                            aria-label={t("common.close")}
                          >
                            <X size={13} />
                          </button>
                        </div>
                      </div>

                      <div className="dict-vi-meaning">
                        <strong>{t("translate.meaningLabel")}</strong> {primaryMeaning}
                      </div>

                      {lookupResult.onReadings && lookupResult.onReadings.length > 0 && (
                        <div className="dict-row">
                          <span className="dict-label">{t("translate.onReadingLabel")}</span>{" "}
                          {lookupResult.onReadings.join(" · ")}
                        </div>
                      )}
                      {lookupResult.kunReadings && lookupResult.kunReadings.length > 0 && (
                        <div className="dict-row">
                          <span className="dict-label">{t("translate.kunReadingLabel")}</span>{" "}
                          {lookupResult.kunReadings.join(" · ")}
                        </div>
                      )}
                      {secondaryMeaning && secondaryMeaning !== primaryMeaning && (
                        <div className="dict-row">
                          <span className="dict-label">{t("translate.secondaryMeaningLabel")}</span>{" "}
                          {secondaryMeaning}
                        </div>
                      )}
                      {lookupResult.definitions && lookupResult.definitions.length > 0 && (
                        <div className="dict-defs">
                          {lookupResult.definitions.map((d, di) => (
                            <div key={di} className="dict-def-item">
                              {d.partOfSpeech && (
                                <span className="dict-pos">{d.partOfSpeech}</span>
                              )}
                              <span>{d.definition}</span>
                              {d.example && (
                                <div className="dict-example">&ldquo;{d.example}&rdquo;</div>
                              )}
                            </div>
                          ))}
                        </div>
                      )}
                    </>
                      );
                    })()
                  ) : null}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Cột phải: Phân tích N từ (giống Mazii) */}
        <aside
          className={`mazii-card mazii-analysis-card ${
            analysisCollapsed ? "collapsed" : ""
          }`}
        >
          {analysisCollapsed ? (
            <button
              type="button"
              className="mazii-analysis-rail-btn"
              onClick={toggleAnalysisCollapsed}
              title={t("translate.expandAnalysis")}
              aria-label={t("translate.expandAnalysis")}
              aria-expanded={false}
            >
              <PanelRightOpen size={15} />
              <span className="mazii-analysis-rail-label">
                {t("translate.analysisTitle", { count: analyzedWords.length })}
              </span>
            </button>
          ) : (
            <>
              <div className="mazii-card-header" style={{ marginBottom: 10 }}>
                <span className="mazii-section-title">
                  {t("translate.analysisTitle", { count: analyzedWords.length })}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={toggleAnalysisCollapsed}
                  title={t("translate.collapseAnalysis")}
                  aria-label={t("translate.collapseAnalysis")}
                  aria-expanded={true}
                >
                  <PanelRightClose size={14} />
                </button>
              </div>

              <div className="mazii-analysis-list">
                {isAnalyzing ? (
                  <div className="translate-status" style={{ padding: 16 }}>
                    {t("translate.analyzing")}
                  </div>
                ) : analyzedWords.length === 0 ? (
                  <div style={{ fontSize: 12.5, color: "var(--text-muted)", padding: 6 }}>
                    {t("translate.noWordsToAnalyze")}
                  </div>
                ) : (
                  analyzedWords.map((item) => {
                    const isSelected = selectedWordKey === item.word.toLowerCase();
                    const wordReading =
                      item.reading || getWordFurigana(item.word);
                    const wordJlpt =
                      item.kind !== "english" ? jlptMap[item.word] ?? null : null;
                    const badgeLabel =
                      item.kind === "kanji"
                        ? t("translate.kindKanji")
                        : item.kind === "english"
                        ? t("translate.kindEnglish")
                        : t("translate.kindVocab");
                    return (
                      <div
                        key={item.id}
                        className={`mazii-word-item ${isSelected ? "active" : ""}`}
                        onClick={() => handleLookupWord(item.word, item.kind)}
                      >
                        <div className="mazii-word-item-top">
                          <div
                            style={{
                              display: "flex",
                              alignItems: "center",
                              gap: 6,
                              minWidth: 0,
                              flexWrap: "wrap",
                            }}
                          >
                            <span className="mazii-diamond"><Diamond size={10} fill="currentColor" /></span>
                            <span className="mazii-word-text">{item.word}</span>
                            {wordJlpt && (
                              <span className={`jlpt-badge jlpt-n${wordJlpt}`}>
                                N{wordJlpt}
                              </span>
                            )}
                            <span className="mazii-pos-pill">{badgeLabel}</span>
                          </div>
                          {onSaveVocab && (
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleSaveToNotebook(item.id, {
                                  word: item.word,
                                  meaning: item.meaning,
                                  kind: item.kind,
                                  reading: wordReading ?? "",
                                  source_sentence: sourceText,
                                  jlpt: wordJlpt,
                                });
                              }}
                              title={t("translate.saveWordItemTitle", { word: item.word })}
                            >
                              {savedKeys[item.id] ? <Check size={13} /> : <Bookmark size={13} />}
                            </button>
                          )}
                        </div>
                        {wordReading && (
                          <div className="mazii-word-reading-below">{wordReading}</div>
                        )}
                        <div className="mazii-word-meaning">{item.meaning}</div>
                      </div>
                    );
                  })
                )}
              </div>
            </>
          )}
        </aside>
      </div>
    </section>
  );
}
