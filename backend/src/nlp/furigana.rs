use lindera::dictionary::{load_dictionary_from_kind, DictionaryKind};
use lindera::mode::Mode;
use lindera::segmenter::Segmenter;
use lindera::tokenizer::Tokenizer;
use regex::Regex;
use std::sync::OnceLock;

use crate::models_dto::{FuriganaPartDto, FuriganaResponse, FuriganaTokenDto};

fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FAF}' | '\u{3400}'..='\u{4DBF}' | '々' | '〆')
}

fn is_hiragana(c: char) -> bool {
    matches!(c, '\u{3040}'..='\u{309F}')
}

fn is_katakana_or_prolong(c: char) -> bool {
    matches!(c, '\u{30A0}'..='\u{30FF}')
}

fn is_kana(c: char) -> bool {
    is_hiragana(c) || is_katakana_or_prolong(c)
}

pub fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|c| {
            let code = c as u32;
            if (0x30A1..=0x30F6).contains(&code) {
                char::from_u32(code - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn is_non_content_pos(pos: &str) -> bool {
    matches!(pos, "助詞" | "助動詞" | "補助記号" | "記号" | "空白")
}

fn is_eng_word(s: &str) -> bool {
    static ENG_RE: OnceLock<Regex> = OnceLock::new();
    let re = ENG_RE.get_or_init(|| Regex::new(r"^[A-Za-z]+(?:'[A-Za-z]+)?$").unwrap());
    re.is_match(s)
}

fn align_kanji_okurigana(surface: &str, reading_hira: &str) -> Vec<FuriganaPartDto> {
    if surface.is_empty() || reading_hira.is_empty() || !surface.chars().any(is_kanji) {
        return vec![FuriganaPartDto {
            text: surface.to_string(),
            ruby: None,
        }];
    }

    // Split surface into alternating (is_kana, text) runs
    let mut runs: Vec<(bool, String)> = Vec::new();
    for ch in surface.chars() {
        let k = is_kana(ch);
        if let Some((last_k, last_s)) = runs.last_mut() {
            if *last_k == k {
                last_s.push(ch);
                continue;
            }
        }
        runs.push((k, ch.to_string()));
    }

    // Build anchored regex from kana runs
    let mut pattern = String::from("^");
    let mut non_kana_indices = Vec::new();
    for (idx, (k, seg)) in runs.iter().enumerate() {
        if *k {
            let h = katakana_to_hiragana(seg);
            pattern.push_str(&regex::escape(&h));
        } else {
            pattern.push_str("(.+?)");
            non_kana_indices.push(idx);
        }
    }
    pattern.push('$');

    if let Ok(re) = Regex::new(&pattern) {
        if let Some(caps) = re.captures(reading_hira) {
            let mut parts = Vec::with_capacity(runs.len());
            let mut cap_i = 1usize;
            for (k, seg) in runs {
                if k {
                    parts.push(FuriganaPartDto {
                        text: seg,
                        ruby: None,
                    });
                } else {
                    let ruby_str = caps
                        .get(cap_i)
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default();
                    cap_i += 1;
                    let show_ruby = !ruby_str.is_empty() && ruby_str != seg;
                    parts.push(FuriganaPartDto {
                        text: seg,
                        ruby: if show_ruby { Some(ruby_str) } else { None },
                    });
                }
            }
            return parts;
        }
    }

    // Fallback: strip matching hiragana prefix & suffix
    let s_chars: Vec<char> = surface.chars().collect();
    let r_chars: Vec<char> = reading_hira.chars().collect();
    let mut pre = 0usize;
    while pre < s_chars.len()
        && pre < r_chars.len()
        && is_kana(s_chars[pre])
        && katakana_to_hiragana(&s_chars[pre].to_string()) == r_chars[pre].to_string()
    {
        pre += 1;
    }
    let mut suf = 0usize;
    while suf < (s_chars.len() - pre)
        && suf < (r_chars.len() - pre)
        && is_kana(s_chars[s_chars.len() - 1 - suf])
        && katakana_to_hiragana(&s_chars[s_chars.len() - 1 - suf].to_string())
            == r_chars[r_chars.len() - 1 - suf].to_string()
    {
        suf += 1;
    }

    let mut parts = Vec::new();
    if pre > 0 {
        parts.push(FuriganaPartDto {
            text: s_chars[..pre].iter().collect(),
            ruby: None,
        });
    }
    let mid_s: String = s_chars[pre..s_chars.len() - suf].iter().collect();
    let mid_r: String = r_chars[pre..r_chars.len() - suf].iter().collect();
    if !mid_s.is_empty() {
        parts.push(FuriganaPartDto {
            text: mid_s.clone(),
            ruby: if !mid_r.is_empty() && mid_r != mid_s {
                Some(mid_r)
            } else {
                None
            },
        });
    }
    if suf > 0 {
        parts.push(FuriganaPartDto {
            text: s_chars[s_chars.len() - suf..].iter().collect(),
            ruby: None,
        });
    }
    parts
}

pub struct FuriganaService {
    tokenizer: Option<Tokenizer>,
}

impl FuriganaService {
    pub fn new() -> Self {
        let tokenizer = load_dictionary_from_kind(DictionaryKind::IPADIC).ok().map(|dict| {
            let segmenter = Segmenter::new(Mode::Normal, dict, None);
            Tokenizer::new(segmenter)
        });
        Self { tokenizer }
    }

    /// Return base/lemma form for a Japanese word (used by JLPT lookup fallback).
    pub fn lemma(&self, word: &str) -> Option<String> {
        let tok = self.tokenizer.as_ref()?;
        let mut tokens = tok.tokenize(word).ok()?;
        let first = tokens.first_mut()?;
        // IPADIC details: [pos0, pos1, pos2, pos3, conj_type, conj_form, base_form, reading, pron]
        let base = first.get_detail(6).unwrap_or("");
        if base.is_empty() || base == "*" {
            return None;
        }
        let cleaned = base.split('-').next().unwrap_or(base).trim();
        if cleaned.is_empty() || cleaned == word {
            None
        } else {
            Some(cleaned.to_string())
        }
    }

    pub fn annotate(&self, text: &str) -> Result<FuriganaResponse, String> {
        let tok = self.tokenizer.as_ref().ok_or_else(|| {
            "Không nạp được bộ tách từ tiếng Nhật (Lindera IPADIC).".to_string()
        })?;

        static WS_RE: OnceLock<Regex> = OnceLock::new();
        let ws_re = WS_RE.get_or_init(|| Regex::new(r"(\s+)").unwrap());

        let mut out_tokens: Vec<FuriganaTokenDto> = Vec::new();
        let mut full_reading = String::new();

        let mut last = 0usize;
        for m in ws_re.find_iter(text) {
            if m.start() > last {
                self.tokenize_chunk(tok, &text[last..m.start()], &mut out_tokens, &mut full_reading)?;
            }
            let ws = m.as_str();
            out_tokens.push(FuriganaTokenDto {
                surface: ws.to_string(),
                reading: ws.to_string(),
                has_kanji: false,
                pos: "空白".to_string(),
                clickable: false,
                parts: vec![FuriganaPartDto {
                    text: ws.to_string(),
                    ruby: None,
                }],
            });
            full_reading.push_str(ws);
            last = m.end();
        }
        if last < text.len() {
            self.tokenize_chunk(tok, &text[last..], &mut out_tokens, &mut full_reading)?;
        }

        Ok(FuriganaResponse {
            tokens: out_tokens,
            reading: full_reading,
        })
    }

    fn tokenize_chunk(
        &self,
        tok: &Tokenizer,
        chunk: &str,
        out_tokens: &mut Vec<FuriganaTokenDto>,
        full_reading: &mut String,
    ) -> Result<(), String> {
        let mut tokens = tok
            .tokenize(chunk)
            .map_err(|e| format!("Lỗi tách từ Furigana: {e}"))?;

        for t in tokens.iter_mut() {
            let surface = t.text.as_ref().to_string();
            if surface.is_empty() {
                continue;
            }
            let pos = t.get_detail(0).unwrap_or("").to_string();
            let raw_reading = t
                .get_detail(7)
                .filter(|s| !s.is_empty() && *s != "*")
                .map(|s| s.to_string())
                .or_else(|| {
                    t.get_detail(8)
                        .filter(|s| !s.is_empty() && *s != "*")
                        .map(|s| s.to_string())
                })
                .unwrap_or_default();
            let reading_hira = if raw_reading.is_empty() {
                katakana_to_hiragana(&surface)
            } else {
                katakana_to_hiragana(&raw_reading)
            };

            let has_kanji = surface.chars().any(is_kanji);
            let char_len = surface.chars().count();
            let all_hira = surface.chars().all(is_hiragana);
            let all_kata = surface.chars().all(is_katakana_or_prolong);

            let clickable = if surface.trim().is_empty() {
                false
            } else if has_kanji {
                true
            } else if is_eng_word(&surface) {
                char_len >= 2
            } else if is_non_content_pos(&pos) {
                false
            } else if all_kata || all_hira {
                char_len >= 2
            } else {
                false
            };

            let parts = if has_kanji && !reading_hira.is_empty() {
                align_kanji_okurigana(&surface, &reading_hira)
            } else {
                vec![FuriganaPartDto {
                    text: surface.clone(),
                    ruby: None,
                }]
            };

            if has_kanji && !reading_hira.is_empty() {
                full_reading.push_str(&reading_hira);
            } else {
                full_reading.push_str(&surface);
            }

            out_tokens.push(FuriganaTokenDto {
                surface,
                reading: reading_hira,
                has_kanji,
                pos,
                clickable,
                parts,
            });
        }
        Ok(())
    }
}
