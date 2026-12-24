export type TranslateLangCode = "auto" | "ja" | "en" | "vi";

export interface TranslateLangOption {
  code: TranslateLangCode;
  label: string;
}

export const SOURCE_LANG_OPTIONS: TranslateLangOption[] = [
  { code: "auto", label: "Tự nhận diện" },
  { code: "ja", label: "Tiếng Nhật (日本語)" },
  { code: "en", label: "Tiếng Anh (English)" },
  { code: "vi", label: "Tiếng Việt" },
];

export const TARGET_LANG_OPTIONS: TranslateLangOption[] = [
  { code: "vi", label: "Tiếng Việt" },
  { code: "en", label: "Tiếng Anh (English)" },
  { code: "ja", label: "Tiếng Nhật (日本語)" },
];

export type TranslateProvider = "google";

export interface TranslateResult {
  translatedText: string;
  detectedSourceLang?: string;
  romanization?: string;
  provider: "google" | "mymemory";
}

export interface FuriganaPart {
  text: string;
  ruby: string | null;
}

export interface FuriganaToken {
  surface: string;
  reading: string;
  has_kanji: boolean;
  pos?: string;
  clickable?: boolean;
  parts: FuriganaPart[];
}

export interface FuriganaResult {
  tokens: FuriganaToken[];
  reading: string;
}

const furiganaCache = new Map<string, FuriganaResult>();

export async function fetchFurigana(
  text: string,
  backendUrl = "http://127.0.0.1:8765",
  signal?: AbortSignal
): Promise<FuriganaResult | null> {
  const clean = text.trim();
  if (!clean) return null;

  const cached = furiganaCache.get(text);
  if (cached) return cached;

  const cleanUrl = backendUrl.replace(/\/+$/, "");
  const res = await fetch(`${cleanUrl}/api/furigana`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
    signal,
  });
  if (!res.ok) {
    return null;
  }
  const data = (await res.json()) as FuriganaResult;
  if (!data || !Array.isArray(data.tokens)) {
    return null;
  }
  furiganaCache.set(text, data);
  return data;
}

const jlptCache = new Map<string, number | null>();

export async function fetchJlptLevels(
  words: string[],
  backendUrl = "http://127.0.0.1:8765",
  signal?: AbortSignal
): Promise<Record<string, number | null>> {
  const unique = Array.from(new Set(words.map((w) => w.trim()).filter(Boolean)));
  const result: Record<string, number | null> = {};
  const missing: string[] = [];

  for (const w of unique) {
    if (jlptCache.has(w)) {
      result[w] = jlptCache.get(w) ?? null;
    } else {
      missing.push(w);
    }
  }

  if (missing.length === 0) return result;

  try {
    const cleanUrl = backendUrl.replace(/\/+$/, "");
    const res = await fetch(`${cleanUrl}/api/jlpt`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ words: missing }),
      signal,
    });
    if (!res.ok) return result;
    const data = (await res.json()) as { levels?: Record<string, number | null> };
    if (data?.levels && typeof data.levels === "object") {
      for (const [k, v] of Object.entries(data.levels)) {
        const level = typeof v === "number" && v >= 1 && v <= 5 ? v : null;
        jlptCache.set(k, level);
        result[k] = level;
      }
    }
  } catch (err) {
    if (signal?.aborted) throw err;
  }

  return result;
}

async function translateViaGoogle(
  text: string,
  sourceLang: TranslateLangCode,
  targetLang: Exclude<TranslateLangCode, "auto">,
  signal?: AbortSignal
): Promise<TranslateResult> {
  const params = new URLSearchParams({
    client: "gtx",
    sl: sourceLang,
    tl: targetLang,
    q: text,
  });
  const url = `https://translate.googleapis.com/translate_a/single?${params.toString()}&dt=t&dt=rm`;
  const res = await fetch(url, { method: "GET", signal });
  if (!res.ok) {
    throw new Error(`Google Translate lỗi ${res.status}`);
  }
  const data = await res.json();
  const segments = Array.isArray(data?.[0]) ? data[0] : [];

  const translatedParts: string[] = [];
  const romajiParts: string[] = [];

  for (const seg of segments) {
    if (Array.isArray(seg)) {
      if (typeof seg[0] === "string" && seg[0].length > 0) {
        translatedParts.push(seg[0]);
      }
      if (typeof seg[3] === "string" && seg[3].trim().length > 0) {
        romajiParts.push(seg[3].trim());
      }
    }
  }

  const translatedText = translatedParts.join("").trim();
  if (!translatedText) {
    throw new Error("Không nhận được nội dung bản dịch.");
  }

  return {
    translatedText,
    detectedSourceLang: typeof data?.[2] === "string" ? data[2] : undefined,
    romanization: romajiParts.length > 0 ? romajiParts.join(" ") : undefined,
    provider: "google",
  };
}

async function translateViaMyMemory(
  text: string,
  sourceLang: TranslateLangCode,
  targetLang: Exclude<TranslateLangCode, "auto">,
  signal?: AbortSignal
): Promise<TranslateResult> {
  const sl = sourceLang === "auto" ? "ja" : sourceLang;
  const params = new URLSearchParams({
    q: text,
    langpair: `${sl}|${targetLang}`,
  });
  const res = await fetch(`https://api.mymemory.translated.net/get?${params.toString()}`, {
    method: "GET",
    signal,
  });
  if (!res.ok) {
    throw new Error(`MyMemory lỗi ${res.status}`);
  }
  const data = await res.json();
  const translatedText = String(data?.responseData?.translatedText ?? "").trim();
  if (!translatedText) {
    throw new Error("Không nhận được bản dịch từ MyMemory.");
  }
  return {
    translatedText,
    provider: "mymemory",
  };
}

export async function translateText(
  text: string,
  sourceLang: TranslateLangCode,
  targetLang: Exclude<TranslateLangCode, "auto">,
  signal?: AbortSignal
): Promise<TranslateResult> {
  const clean = text.trim();
  if (!clean) {
    return { translatedText: "", provider: "google" };
  }

  try {
    return await translateViaGoogle(clean, sourceLang, targetLang, signal);
  } catch (err) {
    if (signal?.aborted) throw err;
    return await translateViaMyMemory(clean, sourceLang, targetLang, signal);
  }
}
