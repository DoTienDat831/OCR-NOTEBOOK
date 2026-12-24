import { translateText } from "./translateApi";

export type TokenKind = "kanji" | "english" | "katakana" | "plain";

export interface TextToken {
  text: string;
  kind: TokenKind;
}

export interface EnglishDefinition {
  partOfSpeech: string;
  definition: string;
  example?: string;
}

export interface WordLookupResult {
  word: string;
  kind: Exclude<TokenKind, "plain">;
  viMeaning: string;
  enMeanings?: string[];
  phonetic?: string;
  audioUrl?: string;
  kunReadings?: string[];
  onReadings?: string[];
  jlpt?: number | null;
  strokeCount?: number | null;
  definitions?: EnglishDefinition[];
}

const lookupCache = new Map<string, WordLookupResult>();

/**
 * Tách chuỗi văn bản thành các token có thể bấm tra nghĩa:
 * - Từng chữ Kanji riêng lẻ
 * - Từ tiếng Anh (bao gồm dạng sở hữu/viết tắt như don't, Lab's)
 * - Cụm từ Katakana (>= 2 ký tự)
 * - Phần còn lại (Hiragana, dấu câu, khoảng trắng) giữ nguyên
 */
export function tokenizeForLookup(text: string): TextToken[] {
  if (!text) return [];
  const regex = /([\u4e00-\u9faf\u3400-\u4dbf]|[A-Za-z]+(?:'[A-Za-z]+)?|[\u30a0-\u30ffー]{2,})/g;
  const tokens: TextToken[] = [];
  let lastIndex = 0;

  for (const match of text.matchAll(regex)) {
    const idx = match.index ?? 0;
    if (idx > lastIndex) {
      tokens.push({ text: text.slice(lastIndex, idx), kind: "plain" });
    }
    const seg = match[0];
    if (/^[\u4e00-\u9faf\u3400-\u4dbf]$/.test(seg)) {
      tokens.push({ text: seg, kind: "kanji" });
    } else if (/^[A-Za-z]/.test(seg)) {
      tokens.push({ text: seg, kind: "english" });
    } else {
      tokens.push({ text: seg, kind: "katakana" });
    }
    lastIndex = idx + seg.length;
  }

  if (lastIndex < text.length) {
    tokens.push({ text: text.slice(lastIndex), kind: "plain" });
  }
  return tokens;
}

async function lookupKanji(char: string, signal?: AbortSignal): Promise<WordLookupResult> {
  const [kanjiApiRes, viRes] = await Promise.allSettled([
    fetch(`https://kanjiapi.dev/v1/kanji/${encodeURIComponent(char)}`, { signal }).then(
      async (r) => (r.ok ? r.json() : null)
    ),
    translateText(char, "ja", "vi", signal),
  ]);

  const kData = kanjiApiRes.status === "fulfilled" ? kanjiApiRes.value : null;
  const viMeaning =
    viRes.status === "fulfilled" && viRes.value.translatedText
      ? viRes.value.translatedText
      : "";

  const enMeanings: string[] = Array.isArray(kData?.meanings)
    ? kData.meanings.slice(0, 6)
    : [];
  const kunReadings: string[] = Array.isArray(kData?.kun_readings)
    ? kData.kun_readings.slice(0, 5)
    : [];
  const onReadings: string[] = Array.isArray(kData?.on_readings)
    ? kData.on_readings.slice(0, 5)
    : [];

  return {
    word: char,
    kind: "kanji",
    viMeaning: viMeaning || enMeanings[0] || "Không tìm thấy nghĩa tiếng Việt",
    enMeanings,
    kunReadings,
    onReadings,
    jlpt: typeof kData?.jlpt === "number" ? kData.jlpt : null,
    strokeCount: typeof kData?.stroke_count === "number" ? kData.stroke_count : null,
  };
}

async function lookupEnglishWord(word: string, signal?: AbortSignal): Promise<WordLookupResult> {
  const cleanWord = word.replace(/^'+|'+$/g, "").toLowerCase();
  const [dictRes, viRes] = await Promise.allSettled([
    fetch(
      `https://api.dictionaryapi.dev/api/v2/entries/en/${encodeURIComponent(cleanWord)}`,
      { signal }
    ).then(async (r) => (r.ok ? r.json() : null)),
    translateText(word, "en", "vi", signal),
  ]);

  const entries = dictRes.status === "fulfilled" && Array.isArray(dictRes.value)
    ? dictRes.value
    : [];
  const firstEntry = entries[0] ?? null;

  let phonetic: string | undefined =
    typeof firstEntry?.phonetic === "string" && firstEntry.phonetic
      ? firstEntry.phonetic
      : undefined;
  let audioUrl: string | undefined;

  if (Array.isArray(firstEntry?.phonetics)) {
    for (const p of firstEntry.phonetics) {
      if (!phonetic && typeof p?.text === "string" && p.text) {
        phonetic = p.text;
      }
      if (!audioUrl && typeof p?.audio === "string" && p.audio) {
        audioUrl = p.audio;
      }
    }
  }

  const definitions: EnglishDefinition[] = [];
  if (Array.isArray(firstEntry?.meanings)) {
    for (const m of firstEntry.meanings) {
      const pos = String(m?.partOfSpeech ?? "");
      const defs = Array.isArray(m?.definitions) ? m.definitions : [];
      for (const d of defs.slice(0, 2)) {
        if (typeof d?.definition === "string" && d.definition) {
          definitions.push({
            partOfSpeech: pos,
            definition: d.definition,
            example: typeof d?.example === "string" ? d.example : undefined,
          });
        }
      }
      if (definitions.length >= 4) break;
    }
  }

  const viMeaning =
    viRes.status === "fulfilled" && viRes.value.translatedText
      ? viRes.value.translatedText
      : "";

  return {
    word,
    kind: "english",
    viMeaning: viMeaning || definitions[0]?.definition || "Không tìm thấy nghĩa",
    phonetic,
    audioUrl,
    definitions,
  };
}

async function lookupKatakana(word: string, signal?: AbortSignal): Promise<WordLookupResult> {
  const [viRes, enRes] = await Promise.allSettled([
    translateText(word, "ja", "vi", signal),
    translateText(word, "ja", "en", signal),
  ]);
  const viMeaning =
    viRes.status === "fulfilled" && viRes.value.translatedText
      ? viRes.value.translatedText
      : "Không tìm thấy nghĩa";
  const enMeaning =
    enRes.status === "fulfilled" && enRes.value.translatedText
      ? [enRes.value.translatedText]
      : [];

  return {
    word,
    kind: "katakana",
    viMeaning,
    enMeanings: enMeaning,
  };
}

export interface AnalyzedWord {
  id: string;
  word: string;
  kind: Exclude<TokenKind, "plain">;
  meaning: string;
  reading?: string;
}

export interface SentenceSegment {
  text: string;
  isWordLike: boolean;
  kind: TokenKind;
  wordKey?: string;
}

const sentenceAnalysisCache = new Map<string, AnalyzedWord[]>();

// Danh sách trợ từ / trợ động từ / đuôi ngữ pháp tiếng Nhật không có nghĩa độc lập để tra từ
const JA_NON_CONTENT_HIRA = new Set([
  "です", "ます", "でした", "ました", "ません", "ない", "なかった", "なく", "なくて",
  "から", "まで", "より", "ので", "のに", "けど", "けれど", "けれども", "って",
  "では", "には", "とは", "へは", "にも", "でも", "とも", "だけ", "しか", "など",
  "ほど", "くらい", "ぐらい", "ばかり", "ながら", "たり", "なら", "たら",
  "てい", "ている", "ていた", "ていま", "ています", "ていました", "てる", "てた",
  "られる", "させる", "れる", "せる", "かも", "かな", "よね", "だね", "だよ",
  "なの", "んだ", "んです", "だろう", "でしょう", "らしい", "みたい",
]);

export function classifyWordKind(word: string): TokenKind {
  if (/[\u4e00-\u9faf\u3400-\u4dbf]/.test(word)) return "kanji";
  if (/^[A-Za-z]+(?:'[A-Za-z]+)?$/.test(word)) {
    return word.length >= 2 ? "english" : "plain";
  }
  if (/^[\u30a0-\u30ffー]+$/.test(word)) {
    return word.length >= 2 ? "katakana" : "plain";
  }
  if (/^[\u3040-\u309f]+$/.test(word)) {
    // Bỏ chữ hiragana đơn lẻ (は, の, が, を, に, で, と...) và các trợ từ/trợ động từ ngữ pháp
    if (word.length < 2 || JA_NON_CONTENT_HIRA.has(word)) return "plain";
    return "katakana";
  }
  return "plain";
}

/**
 * Tách câu thành các từ tự nhiên (dùng Intl.Segmenter của trình duyệt cho tiếng Nhật & Anh).
 */
export function segmentSentence(text: string, lang: "ja" | "en" | "auto" = "ja"): SentenceSegment[] {
  if (!text) return [];
  const locale = lang === "en" ? "en" : "ja";

  const IntlAny = Intl as unknown as {
    Segmenter?: new (
      locale: string,
      opts: { granularity: "word" | "grapheme" | "sentence" }
    ) => {
      segment: (input: string) => Iterable<{ segment: string; isWordLike?: boolean }>;
    };
  };

  if (typeof IntlAny.Segmenter === "function") {
    const segmenter = new IntlAny.Segmenter(locale, { granularity: "word" });
    const result: SentenceSegment[] = [];
    for (const seg of segmenter.segment(text)) {
      const s = seg.segment;
      const wordLike = Boolean(seg.isWordLike) && !/^[\s\d.,!?;:'"()[\]{}【】「」『』、。・\-/]+$/.test(s);
      const kind = wordLike ? classifyWordKind(s) : "plain";
      result.push({
        text: s,
        isWordLike: wordLike && kind !== "plain",
        kind,
        wordKey: wordLike && kind !== "plain" ? s.toLowerCase() : undefined,
      });
    }
    return result;
  }

  // Fallback nếu môi trường không có Intl.Segmenter
  return tokenizeForLookup(text).map((t) => ({
    text: t.text,
    isWordLike: t.kind !== "plain",
    kind: t.kind,
    wordKey: t.kind !== "plain" ? t.text.toLowerCase() : undefined,
  }));
}

/**
 * Phân tích danh sách các từ quan trọng trong câu và dịch nhanh hàng loạt (1 request duy nhất).
 */
export async function analyzeSentenceWords(
  text: string,
  sourceLang: "auto" | "ja" | "en" | "vi",
  targetLang: "vi" | "en" | "ja",
  signal?: AbortSignal
): Promise<AnalyzedWord[]> {
  const clean = text.trim();
  if (!clean) return [];

  const cacheKey = `${sourceLang}|${targetLang}|${clean}`;
  const cached = sentenceAnalysisCache.get(cacheKey);
  if (cached) return cached;

  const segLang = sourceLang === "en" ? "en" : "ja";
  const segments = segmentSentence(clean, segLang);

  // Gom các từ duy nhất (bỏ trợ từ 1 chữ hiragana quá ngắn như の, は, が, を, に nếu đã nhiều từ)
  const seen = new Set<string>();
  const picked: Array<{ word: string; kind: Exclude<TokenKind, "plain"> }> = [];
  for (const seg of segments) {
    if (!seg.isWordLike || seg.kind === "plain") continue;
    const w = seg.text.trim();
    if (!w) continue;
    // Bỏ qua 1 ký tự hiragana đơn lẻ để danh sách phân tích gọn gàng giống Mazii
    if (/^[\u3040-\u309f]$/.test(w)) continue;
    const key = w.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    picked.push({ word: w, kind: seg.kind });
    if (picked.length >= 18) break;
  }

  if (picked.length === 0) return [];

  let meanings: string[] = [];
  try {
    const batchText = picked.map((p) => p.word).join("\n");
    const res = await translateText(batchText, sourceLang, targetLang, signal);
    meanings = res.translatedText.split("\n").map((s) => s.trim());
  } catch (err) {
    if (signal?.aborted) throw err;
    meanings = picked.map(() => "");
  }

  const analyzed: AnalyzedWord[] = picked.map((p, i) => ({
    id: `w-${i}-${p.word}`,
    word: p.word,
    kind: p.kind,
    meaning: meanings[i] || "...",
  }));

  sentenceAnalysisCache.set(cacheKey, analyzed);
  return analyzed;
}

export async function lookupWordOrKanji(
  word: string,
  kind: Exclude<TokenKind, "plain">,
  signal?: AbortSignal
): Promise<WordLookupResult> {
  const cacheKey = `${kind}:${word.toLowerCase()}`;
  const cached = lookupCache.get(cacheKey);
  if (cached) return cached;

  let res: WordLookupResult;
  if (kind === "kanji") {
    res = await lookupKanji(word, signal);
  } else if (kind === "english") {
    res = await lookupEnglishWord(word, signal);
  } else {
    res = await lookupKatakana(word, signal);
  }

  lookupCache.set(cacheKey, res);
  return res;
}
