export interface Notebook {
  id: number;
  title: string;
  description: string;
  created_at: string;
  updated_at: string;
  word_count: number;
}

export interface VocabItem {
  id: number;
  notebook_id: number;
  word: string;
  kind: string;
  meaning: string;
  reading: string;
  note: string;
  source_sentence: string;
  jlpt?: number | null;
  created_at: string;
}

export interface NewVocabPayload {
  word: string;
  meaning: string;
  kind?: string;
  reading?: string;
  note?: string;
  source_sentence?: string;
  jlpt?: number | null;
}

const LOCAL_KEY = "ocr-notebook-notebooks-fallback-v1";

interface LocalDb {
  nextNbId: number;
  nextWordId: number;
  notebooks: Omit<Notebook, "word_count">[];
  words: VocabItem[];
}

function nowStr(): string {
  return new Date().toISOString().slice(0, 19).replace("T", " ");
}

function loadLocalDb(): LocalDb {
  try {
    const raw = localStorage.getItem(LOCAL_KEY);
    if (raw) return JSON.parse(raw) as LocalDb;
  } catch {
    // ignore
  }
  const now = nowStr();
  const init: LocalDb = {
    nextNbId: 2,
    nextWordId: 1,
    notebooks: [
      {
        id: 1,
        title: "Sổ tay mặc định",
        description: "Lưu nhanh từ vựng, chữ Kanji và ghi chú từ kết quả quét OCR.",
        created_at: now,
        updated_at: now,
      },
    ],
    words: [],
  };
  saveLocalDb(init);
  return init;
}

function saveLocalDb(db: LocalDb): void {
  try {
    localStorage.setItem(LOCAL_KEY, JSON.stringify(db));
  } catch {
    // ignore
  }
}

export async function fetchNotebooks(baseUrl: string): Promise<Notebook[]> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    return Array.isArray(data?.notebooks) ? data.notebooks : [];
  } catch {
    const db = loadLocalDb();
    return db.notebooks.map((n) => ({
      ...n,
      word_count: db.words.filter((w) => w.notebook_id === n.id).length,
    }));
  }
}

export async function createNotebookApi(
  baseUrl: string,
  title: string,
  description = ""
): Promise<Notebook> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, description }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as Notebook;
  } catch {
    const db = loadLocalDb();
    const now = nowStr();
    const item = {
      id: db.nextNbId++,
      title: title.trim(),
      description: description.trim(),
      created_at: now,
      updated_at: now,
    };
    db.notebooks.push(item);
    saveLocalDb(db);
    return { ...item, word_count: 0 };
  }
}

export async function updateNotebookApi(
  baseUrl: string,
  notebookId: number,
  title: string,
  description?: string
): Promise<Notebook> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks/${notebookId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, description }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as Notebook;
  } catch {
    const db = loadLocalDb();
    const target = db.notebooks.find((n) => n.id === notebookId);
    if (!target) throw new Error("Không tìm thấy notebook");
    target.title = title.trim();
    if (description !== undefined) target.description = description.trim();
    target.updated_at = nowStr();
    saveLocalDb(db);
    return {
      ...target,
      word_count: db.words.filter((w) => w.notebook_id === notebookId).length,
    };
  }
}

export async function deleteNotebookApi(
  baseUrl: string,
  notebookId: number
): Promise<void> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks/${notebookId}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch {
    const db = loadLocalDb();
    db.notebooks = db.notebooks.filter((n) => n.id !== notebookId);
    db.words = db.words.filter((w) => w.notebook_id !== notebookId);
    saveLocalDb(db);
  }
}

export async function fetchNotebookWords(
  baseUrl: string,
  notebookId: number
): Promise<VocabItem[]> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks/${notebookId}/words`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    return Array.isArray(data?.words) ? data.words : [];
  } catch {
    const db = loadLocalDb();
    return db.words
      .filter((w) => w.notebook_id === notebookId)
      .sort((a, b) => b.id - a.id);
  }
}

export async function addNotebookWordApi(
  baseUrl: string,
  notebookId: number,
  payload: NewVocabPayload
): Promise<VocabItem> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks/${notebookId}/words`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as VocabItem;
  } catch {
    const db = loadLocalDb();
    const now = nowStr();
    const item: VocabItem = {
      id: db.nextWordId++,
      notebook_id: notebookId,
      word: payload.word.trim(),
      kind: payload.kind ?? "vocab",
      meaning: payload.meaning.trim(),
      reading: payload.reading?.trim() ?? "",
      note: payload.note?.trim() ?? "",
      source_sentence: payload.source_sentence?.trim() ?? "",
      jlpt: payload.jlpt ?? null,
      created_at: now,
    };
    db.words.unshift(item);
    saveLocalDb(db);
    return item;
  }
}

export async function updateNotebookWordApi(
  baseUrl: string,
  wordId: number,
  patch: Partial<Pick<VocabItem, "word" | "meaning" | "reading" | "note" | "jlpt">>
): Promise<VocabItem> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks/words/${wordId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as VocabItem;
  } catch {
    const db = loadLocalDb();
    const target = db.words.find((w) => w.id === wordId);
    if (!target) throw new Error("Không tìm thấy từ vựng");
    if (patch.word !== undefined) target.word = patch.word.trim();
    if (patch.meaning !== undefined) target.meaning = patch.meaning.trim();
    if (patch.reading !== undefined) target.reading = patch.reading.trim();
    if (patch.note !== undefined) target.note = patch.note.trim();
    if (patch.jlpt !== undefined) target.jlpt = patch.jlpt;
    saveLocalDb(db);
    return { ...target };
  }
}

export async function deleteNotebookWordApi(
  baseUrl: string,
  wordId: number
): Promise<void> {
  const cleanUrl = baseUrl.replace(/\/+$/, "");
  try {
    const res = await fetch(`${cleanUrl}/api/notebooks/words/${wordId}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch {
    const db = loadLocalDb();
    db.words = db.words.filter((w) => w.id !== wordId);
    saveLocalDb(db);
  }
}
