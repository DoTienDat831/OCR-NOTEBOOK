use chrono::Local;
use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::models_dto::{NotebookDto, VocabItemDto};

fn now_iso() -> String {
    Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

pub struct NotebookStore {
    conn: Mutex<Connection>,
    #[allow(dead_code)]
    db_path: PathBuf,
}

impl NotebookStore {
    pub fn open(db_path: &Path) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Không tạo được thư mục DB: {e}"))?;
        }
        let conn = Connection::open(db_path)
            .map_err(|e| format!("Không mở được SQLite DB ({}): {e}", db_path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS notebooks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vocab_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                notebook_id INTEGER NOT NULL,
                word TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'vocab',
                meaning TEXT NOT NULL DEFAULT '',
                reading TEXT NOT NULL DEFAULT '',
                note TEXT NOT NULL DEFAULT '',
                source_sentence TEXT NOT NULL DEFAULT '',
                jlpt INTEGER DEFAULT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (notebook_id) REFERENCES notebooks(id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_vocab_notebook_id ON vocab_items(notebook_id);
            ",
        )
        .map_err(|e| format!("Lỗi khởi tạo schema SQLite: {e}"))?;

        // Auto-migrate jlpt column if missing from legacy DB
        let has_jlpt: bool = {
            let mut stmt = conn
                .prepare("PRAGMA table_info(vocab_items)")
                .map_err(|e| e.to_string())?;
            let names: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .map_err(|e| e.to_string())?
                .filter_map(Result::ok)
                .collect();
            names.iter().any(|c| c == "jlpt")
        };
        if !has_jlpt {
            let _ = conn.execute("ALTER TABLE vocab_items ADD COLUMN jlpt INTEGER DEFAULT NULL", []);
        }

        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM notebooks", [], |row| row.get(0))
            .unwrap_or(0);
        if count == 0 {
            let now = now_iso();
            let _ = conn.execute(
                "INSERT INTO notebooks (title, description, created_at, updated_at) VALUES (?1, ?2, ?3, ?4)",
                params![
                    "Sổ tay mặc định",
                    "Lưu nhanh từ vựng, chữ Kanji và ghi chú từ kết quả quét OCR.",
                    now,
                    now
                ],
            );
        }

        Ok(Self {
            conn: Mutex::new(conn),
            db_path: db_path.to_path_buf(),
        })
    }

    pub fn list_notebooks(&self) -> Result<Vec<NotebookDto>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "
                SELECT n.id, n.title, n.description, n.created_at, n.updated_at,
                       COUNT(v.id) AS word_count
                FROM notebooks n
                LEFT JOIN vocab_items v ON v.notebook_id = n.id
                GROUP BY n.id
                ORDER BY n.id ASC
                ",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map([], |row| {
                Ok(NotebookDto {
                    id: row.get(0)?,
                    title: row.get(1)?,
                    description: row.get(2)?,
                    created_at: row.get(3)?,
                    updated_at: row.get(4)?,
                    word_count: row.get(5)?,
                })
            })
            .map_err(|e| e.to_string())?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    pub fn create_notebook(&self, title: &str, description: &str) -> Result<NotebookDto, String> {
        let clean_title = title.trim();
        if clean_title.is_empty() {
            return Err("Tên notebook không được để trống.".to_string());
        }
        let clean_desc = description.trim();
        let now = now_iso();
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        conn.execute(
            "INSERT INTO notebooks (title, description, created_at, updated_at) VALUES (?1, ?2, ?3, ?4)",
            params![clean_title, clean_desc, now, now],
        )
        .map_err(|e| e.to_string())?;
        let id = conn.last_insert_rowid();
        Ok(NotebookDto {
            id,
            title: clean_title.to_string(),
            description: clean_desc.to_string(),
            created_at: now.clone(),
            updated_at: now,
            word_count: 0,
        })
    }

    pub fn update_notebook(
        &self,
        notebook_id: i64,
        title: &str,
        description: Option<&str>,
    ) -> Result<Option<NotebookDto>, String> {
        let clean_title = title.trim();
        if clean_title.is_empty() {
            return Err("Tên notebook không được để trống.".to_string());
        }
        let now = now_iso();
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let existing_desc: Option<String> = conn
            .query_row(
                "SELECT description FROM notebooks WHERE id = ?1",
                params![notebook_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(old_desc) = existing_desc else {
            return Ok(None);
        };
        let next_desc = description.map(|d| d.trim().to_string()).unwrap_or(old_desc);
        conn.execute(
            "UPDATE notebooks SET title = ?1, description = ?2, updated_at = ?3 WHERE id = ?4",
            params![clean_title, next_desc, now, notebook_id],
        )
        .map_err(|e| e.to_string())?;

        let updated = conn
            .query_row(
                "
                SELECT n.id, n.title, n.description, n.created_at, n.updated_at,
                       COUNT(v.id) AS word_count
                FROM notebooks n
                LEFT JOIN vocab_items v ON v.notebook_id = n.id
                WHERE n.id = ?1
                GROUP BY n.id
                ",
                params![notebook_id],
                |row| {
                    Ok(NotebookDto {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        description: row.get(2)?,
                        created_at: row.get(3)?,
                        updated_at: row.get(4)?,
                        word_count: row.get(5)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;
        Ok(updated)
    }

    pub fn delete_notebook(&self, notebook_id: i64) -> Result<bool, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let affected = conn
            .execute("DELETE FROM notebooks WHERE id = ?1", params![notebook_id])
            .map_err(|e| e.to_string())?;
        Ok(affected > 0)
    }

    pub fn list_words(&self, notebook_id: i64) -> Result<Vec<VocabItemDto>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let mut stmt = conn
            .prepare(
                "
                SELECT id, notebook_id, word, kind, meaning, reading, note, source_sentence, jlpt, created_at
                FROM vocab_items
                WHERE notebook_id = ?1
                ORDER BY id DESC
                ",
            )
            .map_err(|e| e.to_string())?;
        let rows = stmt
            .query_map(params![notebook_id], |row| {
                Ok(VocabItemDto {
                    id: row.get(0)?,
                    notebook_id: row.get(1)?,
                    word: row.get(2)?,
                    kind: row.get(3)?,
                    meaning: row.get(4)?,
                    reading: row.get(5)?,
                    note: row.get(6)?,
                    source_sentence: row.get(7)?,
                    jlpt: row.get(8)?,
                    created_at: row.get(9)?,
                })
            })
            .map_err(|e| e.to_string())?;
        Ok(rows.filter_map(Result::ok).collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_word(
        &self,
        notebook_id: i64,
        word: &str,
        meaning: &str,
        kind: &str,
        reading: &str,
        note: &str,
        source_sentence: &str,
        jlpt: Option<i32>,
    ) -> Result<Result<VocabItemDto, String>, String> {
        let clean_word = word.trim();
        if clean_word.is_empty() {
            return Err("Nội dung từ vựng không được để trống.".to_string());
        }
        let clean_jlpt = jlpt.filter(|&v| (1..=5).contains(&v));
        let clean_kind = {
            let k = kind.trim();
            if k.is_empty() { "vocab" } else { k }
        };
        let now = now_iso();
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let exists: Option<i64> = conn
            .query_row(
                "SELECT id FROM notebooks WHERE id = ?1",
                params![notebook_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| e.to_string())?;
        if exists.is_none() {
            return Ok(Err(format!("Không tìm thấy notebook id={notebook_id}")));
        }

        conn.execute(
            "
            INSERT INTO vocab_items
                (notebook_id, word, kind, meaning, reading, note, source_sentence, jlpt, created_at)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ",
            params![
                notebook_id,
                clean_word,
                clean_kind,
                meaning.trim(),
                reading.trim(),
                note.trim(),
                source_sentence.trim(),
                clean_jlpt,
                now
            ],
        )
        .map_err(|e| e.to_string())?;
        let item_id = conn.last_insert_rowid();
        let _ = conn.execute(
            "UPDATE notebooks SET updated_at = ?1 WHERE id = ?2",
            params![now, notebook_id],
        );

        Ok(Ok(VocabItemDto {
            id: item_id,
            notebook_id,
            word: clean_word.to_string(),
            kind: clean_kind.to_string(),
            meaning: meaning.trim().to_string(),
            reading: reading.trim().to_string(),
            note: note.trim().to_string(),
            source_sentence: source_sentence.trim().to_string(),
            jlpt: clean_jlpt,
            created_at: now,
        }))
    }

    pub fn update_word(
        &self,
        word_id: i64,
        word: Option<&str>,
        meaning: Option<&str>,
        reading: Option<&str>,
        note: Option<&str>,
        jlpt: Option<Option<i32>>,
    ) -> Result<Option<VocabItemDto>, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let existing: Option<VocabItemDto> = conn
            .query_row(
                "SELECT id, notebook_id, word, kind, meaning, reading, note, source_sentence, jlpt, created_at FROM vocab_items WHERE id = ?1",
                params![word_id],
                |row| {
                    Ok(VocabItemDto {
                        id: row.get(0)?,
                        notebook_id: row.get(1)?,
                        word: row.get(2)?,
                        kind: row.get(3)?,
                        meaning: row.get(4)?,
                        reading: row.get(5)?,
                        note: row.get(6)?,
                        source_sentence: row.get(7)?,
                        jlpt: row.get(8)?,
                        created_at: row.get(9)?,
                    })
                },
            )
            .optional()
            .map_err(|e| e.to_string())?;
        let Some(old) = existing else {
            return Ok(None);
        };

        let next_word = word.map(|s| s.trim().to_string()).unwrap_or(old.word);
        let next_meaning = meaning.map(|s| s.trim().to_string()).unwrap_or(old.meaning);
        let next_reading = reading.map(|s| s.trim().to_string()).unwrap_or(old.reading);
        let next_note = note.map(|s| s.trim().to_string()).unwrap_or(old.note);
        let next_jlpt = match jlpt {
            None => old.jlpt,
            Some(None) => None,
            Some(Some(v)) if (1..=5).contains(&v) => Some(v),
            Some(Some(_)) => None,
        };

        conn.execute(
            "UPDATE vocab_items SET word = ?1, meaning = ?2, reading = ?3, note = ?4, jlpt = ?5 WHERE id = ?6",
            params![next_word, next_meaning, next_reading, next_note, next_jlpt, word_id],
        )
        .map_err(|e| e.to_string())?;
        let _ = conn.execute(
            "UPDATE notebooks SET updated_at = ?1 WHERE id = ?2",
            params![now_iso(), old.notebook_id],
        );

        Ok(Some(VocabItemDto {
            id: old.id,
            notebook_id: old.notebook_id,
            word: next_word,
            kind: old.kind,
            meaning: next_meaning,
            reading: next_reading,
            note: next_note,
            source_sentence: old.source_sentence,
            jlpt: next_jlpt,
            created_at: old.created_at,
        }))
    }

    pub fn delete_word(&self, word_id: i64) -> Result<bool, String> {
        let conn = self.conn.lock().map_err(|e| e.to_string())?;
        let affected = conn
            .execute("DELETE FROM vocab_items WHERE id = ?1", params![word_id])
            .map_err(|e| e.to_string())?;
        Ok(affected > 0)
    }
}
