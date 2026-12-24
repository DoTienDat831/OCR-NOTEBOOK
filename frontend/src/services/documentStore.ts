export interface DocumentPage {
  id: string;
  folderId: string;
  name: string;
  dataUrl: string;
  order: number;
  createdAt: number;
}

export interface DocumentFolder {
  id: string;
  name: string;
  createdAt: number;
  updatedAt: number;
  coverDataUrl?: string;
  pageCount: number;
}

const DB_NAME = "ocr-notebook-documents-db";
const DB_VERSION = 1;
const STORE_FOLDERS = "folders";
const STORE_PAGES = "pages";

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_FOLDERS)) {
        db.createObjectStore(STORE_FOLDERS, { keyPath: "id" });
      }
      if (!db.objectStoreNames.contains(STORE_PAGES)) {
        const pageStore = db.createObjectStore(STORE_PAGES, { keyPath: "id" });
        pageStore.createIndex("by_folder", "folderId", { unique: false });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open IndexedDB"));
  });
}

function idbReq<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
  });
}

export async function listDocumentFolders(): Promise<DocumentFolder[]> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_FOLDERS, "readonly");
    const items = await idbReq<DocumentFolder[]>(tx.objectStore(STORE_FOLDERS).getAll());
    return items.sort((a, b) => b.updatedAt - a.updatedAt);
  } finally {
    db.close();
  }
}

export async function createDocumentFolder(name: string): Promise<DocumentFolder> {
  const db = await openDb();
  const now = Date.now();
  const folder: DocumentFolder = {
    id: `fld-${now}-${Math.random().toString(36).slice(2, 8)}`,
    name: name.trim() || "Untitled Folder",
    createdAt: now,
    updatedAt: now,
    pageCount: 0,
  };
  try {
    const tx = db.transaction(STORE_FOLDERS, "readwrite");
    await idbReq(tx.objectStore(STORE_FOLDERS).put(folder));
    return folder;
  } finally {
    db.close();
  }
}

export async function renameDocumentFolder(folderId: string, newName: string): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_FOLDERS, "readwrite");
    const store = tx.objectStore(STORE_FOLDERS);
    const existing = await idbReq<DocumentFolder | undefined>(store.get(folderId));
    if (!existing) return;
    existing.name = newName.trim() || existing.name;
    existing.updatedAt = Date.now();
    await idbReq(store.put(existing));
  } finally {
    db.close();
  }
}

export async function deleteDocumentFolder(folderId: string): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction([STORE_FOLDERS, STORE_PAGES], "readwrite");
    tx.objectStore(STORE_FOLDERS).delete(folderId);
    const pageStore = tx.objectStore(STORE_PAGES);
    const idx = pageStore.index("by_folder");
    const pages = await idbReq<DocumentPage[]>(idx.getAll(folderId));
    for (const p of pages) {
      pageStore.delete(p.id);
    }
    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("Delete transaction failed"));
    });
  } finally {
    db.close();
  }
}

export async function listFolderPages(folderId: string): Promise<DocumentPage[]> {
  const db = await openDb();
  try {
    const tx = db.transaction(STORE_PAGES, "readonly");
    const idx = tx.objectStore(STORE_PAGES).index("by_folder");
    const pages = await idbReq<DocumentPage[]>(idx.getAll(folderId));
    return pages.sort((a, b) => a.order - b.order || a.createdAt - b.createdAt);
  } finally {
    db.close();
  }
}

export async function addPagesToFolder(
  folderId: string,
  newPages: Array<{ name: string; dataUrl: string }>
): Promise<DocumentPage[]> {
  if (newPages.length === 0) return [];
  const db = await openDb();
  try {
    const tx = db.transaction([STORE_FOLDERS, STORE_PAGES], "readwrite");
    const folderStore = tx.objectStore(STORE_FOLDERS);
    const pageStore = tx.objectStore(STORE_PAGES);
    const existingFolder = await idbReq<DocumentFolder | undefined>(folderStore.get(folderId));
    if (!existingFolder) {
      throw new Error("Folder not found");
    }
    const existingPages = await idbReq<DocumentPage[]>(
      pageStore.index("by_folder").getAll(folderId)
    );
    const maxOrder = existingPages.reduce((m, p) => Math.max(m, p.order), -1);
    const now = Date.now();
    const inserted: DocumentPage[] = [];

    for (let i = 0; i < newPages.length; i++) {
      const page: DocumentPage = {
        id: `pg-${now}-${i}-${Math.random().toString(36).slice(2, 7)}`,
        folderId,
        name: newPages[i].name,
        dataUrl: newPages[i].dataUrl,
        order: maxOrder + 1 + i,
        createdAt: now + i,
      };
      pageStore.put(page);
      inserted.push(page);
    }

    existingFolder.pageCount = existingPages.length + inserted.length;
    existingFolder.updatedAt = Date.now();
    if (!existingFolder.coverDataUrl && inserted.length > 0) {
      existingFolder.coverDataUrl = inserted[0].dataUrl;
    }
    folderStore.put(existingFolder);

    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("Add pages transaction failed"));
    });
    return inserted;
  } finally {
    db.close();
  }
}

export async function deleteFolderPage(folderId: string, pageId: string): Promise<void> {
  const db = await openDb();
  try {
    const tx = db.transaction([STORE_FOLDERS, STORE_PAGES], "readwrite");
    const folderStore = tx.objectStore(STORE_FOLDERS);
    const pageStore = tx.objectStore(STORE_PAGES);
    pageStore.delete(pageId);

    const remaining = (
      await idbReq<DocumentPage[]>(pageStore.index("by_folder").getAll(folderId))
    )
      .filter((p) => p.id !== pageId)
      .sort((a, b) => a.order - b.order);

    const folder = await idbReq<DocumentFolder | undefined>(folderStore.get(folderId));
    if (folder) {
      folder.pageCount = remaining.length;
      folder.coverDataUrl = remaining[0]?.dataUrl;
      folder.updatedAt = Date.now();
      folderStore.put(folder);
    }

    await new Promise<void>((resolve, reject) => {
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("Delete page failed"));
    });
  } finally {
    db.close();
  }
}
