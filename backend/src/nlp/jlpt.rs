use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use crate::nlp::furigana::FuriganaService;

fn has_ja_char(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{3040}'..='\u{309F}'
                | '\u{30A0}'..='\u{30FF}'
                | '\u{4E00}'..='\u{9FAF}'
                | '\u{3400}'..='\u{4DBF}'
        )
    })
}

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FAF}' | '\u{3400}'..='\u{4DBF}')
}

pub struct JlptService {
    cache_path: PathBuf,
    cache: RwLock<HashMap<String, Option<i32>>>,
    client: reqwest::Client,
}

impl JlptService {
    pub fn new(cache_path: &Path) -> Self {
        let loaded: HashMap<String, Option<i32>> = std::fs::read_to_string(cache_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(4))
            .user_agent("OCRNotebook-Desktop/1.0")
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());

        Self {
            cache_path: cache_path.to_path_buf(),
            cache: RwLock::new(loaded),
            client,
        }
    }

    fn get_cached(&self, key: &str) -> Option<Option<i32>> {
        self.cache.read().ok()?.get(key).copied()
    }

    fn set_cached(&self, key: String, val: Option<i32>) {
        if let Ok(mut guard) = self.cache.write() {
            guard.insert(key, val);
        }
    }

    fn persist_cache(&self) {
        let snapshot = match self.cache.read() {
            Ok(g) => g.clone(),
            Err(_) => return,
        };
        if let Some(parent) = self.cache_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(&snapshot) {
            let tmp = self.cache_path.with_extension("json.tmp");
            if std::fs::write(&tmp, json).is_ok() {
                let _ = std::fs::rename(&tmp, &self.cache_path);
            }
        }
    }

    async fn fetch_kanji_jlpt(&self, ch: char) -> Option<i32> {
        let url = format!(
            "https://kanjiapi.dev/v1/kanji/{}",
            urlencoding::encode(&ch.to_string())
        );
        let resp = self.client.get(&url).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let lvl = data.get("jlpt")?.as_i64()? as i32;
        if (1..=5).contains(&lvl) {
            Some(lvl)
        } else {
            None
        }
    }

    async fn fetch_jisho_jlpt(&self, term: &str) -> Option<i32> {
        let url = format!(
            "https://jisho.org/api/v1/search/words?keyword={}",
            urlencoding::encode(term)
        );
        let resp = self.client.get(&url).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let entries = data.get("data")?.as_array()?;

        let mut fallback: Option<i32> = None;
        for entry in entries.iter().take(5) {
            let jlpt_tags = entry.get("jlpt").and_then(|v| v.as_array());
            let mut max_lvl: Option<i32> = None;
            if let Some(tags) = jlpt_tags {
                for tag in tags {
                    if let Some(s) = tag.as_str() {
                        if let Some(rest) = s.strip_prefix("jlpt-n") {
                            if let Ok(n) = rest.parse::<i32>() {
                                if (1..=5).contains(&n) {
                                    max_lvl = Some(max_lvl.map_or(n, |cur| cur.max(n)));
                                }
                            }
                        }
                    }
                }
            }
            let Some(lvl) = max_lvl else { continue };
            if fallback.is_none() {
                fallback = Some(lvl);
            }
            let slug_match = entry
                .get("slug")
                .and_then(|s| s.as_str())
                .is_some_and(|s| s == term);
            let jp_match = entry
                .get("japanese")
                .and_then(|v| v.as_array())
                .is_some_and(|arr| {
                    arr.iter().any(|item| {
                        item.get("word").and_then(|w| w.as_str()) == Some(term)
                            || item.get("reading").and_then(|r| r.as_str()) == Some(term)
                    })
                });
            if slug_match || jp_match {
                return Some(lvl);
            }
        }
        fallback
    }

    async fn lookup_one(&self, word: &str, furigana: &FuriganaService) -> Option<i32> {
        let clean = word.trim();
        if clean.is_empty() || clean.chars().count() > 20 || !has_ja_char(clean) {
            return None;
        }
        if let Some(cached) = self.get_cached(clean) {
            return cached;
        }

        let chars: Vec<char> = clean.chars().collect();
        let mut level: Option<i32> = None;

        // Step 1: Single Kanji
        if chars.len() == 1 && is_kanji(chars[0]) {
            level = self.fetch_kanji_jlpt(chars[0]).await;
        }

        // Step 2: Jisho word search
        if level.is_none() {
            level = self.fetch_jisho_jlpt(clean).await;
        }

        // Step 2b: Lemma fallback via Lindera
        if level.is_none() {
            if let Some(lemma) = furigana.lemma(clean) {
                if let Some(cached_l) = self.get_cached(&lemma) {
                    level = cached_l;
                } else {
                    level = self.fetch_jisho_jlpt(&lemma).await;
                }
            }
        }

        // Step 3: Multi-char kanji fallback (hardest kanji = min N-level)
        if level.is_none() {
            let mut seen = HashSet::new();
            let mut kanji_levels = Vec::new();
            for &ch in &chars {
                if is_kanji(ch) && seen.insert(ch) {
                    let key = ch.to_string();
                    let kl = if let Some(c) = self.get_cached(&key) {
                        c
                    } else {
                        let fetched = self.fetch_kanji_jlpt(ch).await;
                        self.set_cached(key, fetched);
                        fetched
                    };
                    if let Some(v) = kl {
                        kanji_levels.push(v);
                    }
                    if seen.len() >= 4 {
                        break;
                    }
                }
            }
            if let Some(&hardest) = kanji_levels.iter().min() {
                level = Some(hardest);
            }
        }

        self.set_cached(clean.to_string(), level);
        level
    }

    pub async fn lookup_batch(
        self: &Arc<Self>,
        words: &[String],
        furigana: Arc<FuriganaService>,
    ) -> HashMap<String, Option<i32>> {
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for w in words.iter().take(50) {
            let clean = w.trim().to_string();
            if !clean.is_empty() && seen.insert(clean.clone()) {
                unique.push(clean);
            }
        }

        let mut results = HashMap::new();
        let mut missing = Vec::new();
        for w in unique {
            if let Some(cached) = self.get_cached(&w) {
                results.insert(w, cached);
            } else {
                missing.push(w);
            }
        }

        if !missing.is_empty() {
            let sem = Arc::new(tokio::sync::Semaphore::new(6));
            let mut handles = Vec::with_capacity(missing.len());
            for w in missing {
                let svc = Arc::clone(self);
                let furi = Arc::clone(&furigana);
                let permit = sem.clone();
                handles.push(tokio::spawn(async move {
                    let _p = permit.acquire_owned().await;
                    let lvl = svc.lookup_one(&w, &furi).await;
                    (w, lvl)
                }));
            }
            for h in handles {
                if let Ok((w, lvl)) = h.await {
                    results.insert(w, lvl);
                }
            }
            self.persist_cache();
        }

        results
    }
}
