//! Bộ hậu xử lý sửa lỗi OCR tiếng Nhật bằng Masked Language Model (MLM)
//! `ku-nlp/deberta-v2-tiny-japanese-char-wwm` (INT8 ONNX, ~11 MB) kết hợp bảng nhầm lẫn thị giác.
//!
//! Nguyên lý:
//! 1. Chuẩn hóa nhẹ dấu câu nhiễu OCR (`....` -> `...`).
//! 2. Với mỗi ký tự tiếng Nhật có tập nhầm lẫn thị giác (vd: `ち` <-> `す/ら`, `ユ` <-> `イ`,
//!    hoặc chữ số/Kanji nét đơn kẹp giữa Katakana như `ン4ベ` -> `ンイベ`), che `[MASK]` vị trí đó
//!    và chạy DeBERTa-v2-tiny-japanese-char-wwm theo lô (batched) trong 1 lần suy luận `ort`.
//! 3. Chỉ thay thế khi mô hình đánh giá ký tự gốc rất bất hợp lý (`p_orig` thấp) VÀ ký tự
//!    ứng viên tương tự về mặt thị giác có xác suất ngữ cảnh vượt trội (`p_alt / p_orig` cao),
//!    đảm bảo không sửa nhầm câu đúng hay tên riêng.

use lindera::dictionary::{load_dictionary_from_kind, DictionaryKind};
use lindera::mode::Mode;
use lindera::segmenter::Segmenter;
use lindera::tokenizer::Tokenizer;
use ndarray::Array2;
use ort::session::Session;
use ort::value::Tensor;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

const MAX_SEQ_CHARS: usize = 126; // + [CLS] + [SEP] = 128
const MAX_BATCH_SIZE: usize = 16;

#[derive(Debug, Deserialize)]
struct MlmConfig {
    cls_token_id: i64,
    sep_token_id: i64,
    mask_token_id: i64,
    unk_token_id: i64,
    #[serde(default)]
    vocab_size: usize,
}

struct DebertaMlmInner {
    session: Session,
    cfg: MlmConfig,
    char_to_id: HashMap<char, i64>,
}

impl DebertaMlmInner {
    fn load(model_dir: &Path) -> Result<Self, String> {
        let onnx_path = model_dir.join("model_int8.onnx");
        let vocab_path = model_dir.join("vocab.json");
        let cfg_path = model_dir.join("config.json");

        if !onnx_path.is_file() || !vocab_path.is_file() || !cfg_path.is_file() {
            return Err(format!(
                "Thiếu file DeBERTa MLM ONNX trong {}",
                model_dir.display()
            ));
        }

        let cfg_str = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("Không đọc được config.json: {e}"))?;
        let mut cfg: MlmConfig = serde_json::from_str(&cfg_str)
            .map_err(|e| format!("config.json không hợp lệ: {e}"))?;

        let vocab_str = std::fs::read_to_string(&vocab_path)
            .map_err(|e| format!("Không đọc được vocab.json: {e}"))?;
        let id_to_token: Vec<String> = serde_json::from_str(&vocab_str)
            .map_err(|e| format!("vocab.json không hợp lệ: {e}"))?;

        if cfg.vocab_size == 0 {
            cfg.vocab_size = id_to_token.len();
        }

        let mut char_to_id = HashMap::with_capacity(id_to_token.len());
        for (idx, tok) in id_to_token.iter().enumerate() {
            let mut it = tok.chars();
            if let (Some(ch), None) = (it.next(), it.next()) {
                char_to_id.entry(ch).or_insert(idx as i64);
            }
        }

        let session = Session::builder(crate::ort_env()?)
            .map_err(|e| format!("DeBERTa MLM builder: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| format!("DeBERTa MLM threads: {e}"))?
            .commit_from_file(&onnx_path)
            .map_err(|e| format!("Không nạp được DeBERTa MLM ONNX: {e}"))?;

        Ok(Self {
            session,
            cfg,
            char_to_id,
        })
    }

    fn encode_chars(&self, chars: &[char]) -> Vec<i64> {
        let mut ids = Vec::with_capacity(chars.len() + 2);
        ids.push(self.cfg.cls_token_id);
        for &ch in chars {
            ids.push(*self.char_to_id.get(&ch).unwrap_or(&self.cfg.unk_token_id));
        }
        ids.push(self.cfg.sep_token_id);
        ids
    }

    /// Chạy 1 lượt batched Masked LM trên các vị trí ứng viên và trả về sửa đổi tốt nhất (nếu đủ ngưỡng).
    fn find_best_edit(
        &mut self,
        chars: &[char],
        candidates: &[(usize, Vec<char>, bool)],
        tokenizer: Option<&Tokenizer>,
    ) -> Option<(usize, char, f32)> {
        if candidates.is_empty() {
            return None;
        }

        let base_ids = self.encode_chars(chars);
        let seq_len = base_ids.len();

        let mut best_edit: Option<(usize, char, f32)> = None;

        for chunk in candidates.chunks(MAX_BATCH_SIZE) {
            let batch_size = chunk.len();
            let mut batch_ids = Array2::<i64>::zeros((batch_size, seq_len));
            let batch_mask = Array2::<i64>::ones((batch_size, seq_len));

            for (row_idx, (char_pos, _, _)) in chunk.iter().enumerate() {
                for (col_idx, &tid) in base_ids.iter().enumerate() {
                    batch_ids[[row_idx, col_idx]] = tid;
                }
                batch_ids[[row_idx, char_pos + 1]] = self.cfg.mask_token_id;
            }

            let Ok(ids_tensor) = Tensor::from_array(batch_ids) else {
                continue;
            };
            let Ok(mask_tensor) = Tensor::from_array(batch_mask) else {
                continue;
            };

            let Ok(outputs) = self.session.run(ort::inputs![
                "input_ids" => ids_tensor,
                "attention_mask" => mask_tensor,
            ]) else {
                continue;
            };

            let Ok((shape, data)) = outputs[0].try_extract_tensor::<f32>() else {
                continue;
            };
            if shape.len() != 3 {
                continue;
            }
            let out_seq = shape[1] as usize;
            let vocab_size = shape[2] as usize;

            for (row_idx, (char_pos, alts, is_embedded_noise)) in chunk.iter().enumerate() {
                let tok_pos = char_pos + 1;
                if tok_pos >= out_seq {
                    continue;
                }
                let offset = (row_idx * out_seq + tok_pos) * vocab_size;
                if offset + vocab_size > data.len() {
                    continue;
                }
                let logits = &data[offset..offset + vocab_size];

                // Softmax ổn định số học
                let mut max_v = f32::NEG_INFINITY;
                for &v in logits {
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in logits {
                    sum_exp += ((v - max_v) as f64).exp();
                }
                if sum_exp <= 0.0 {
                    continue;
                }

                let orig_ch = chars[*char_pos];
                let orig_id = *self.char_to_id.get(&orig_ch).unwrap_or(&self.cfg.unk_token_id) as usize;
                let p_orig = if orig_id < vocab_size && orig_id != self.cfg.unk_token_id as usize {
                    (((logits[orig_id] - max_v) as f64).exp() / sum_exp) as f32
                } else {
                    0.0
                };

                let mut top_alt_ch = orig_ch;
                let mut top_alt_p = 0.0f32;
                for &alt_ch in alts {
                    if alt_ch == orig_ch {
                        continue;
                    }
                    if let Some(&aid) = self.char_to_id.get(&alt_ch) {
                        let aid_u = aid as usize;
                        if aid_u < vocab_size {
                            let p = (((logits[aid_u] - max_v) as f64).exp() / sum_exp) as f32;
                            if p > top_alt_p {
                                top_alt_p = p;
                                top_alt_ch = alt_ch;
                            }
                        }
                    }
                }

                if top_alt_ch == orig_ch {
                    continue;
                }

                let ratio = top_alt_p / p_orig.max(1e-6);
                let accepted = if *is_embedded_noise {
                    // Ký tự số/Latinh/Kanji nét đơn kẹp giữa Katakana chắc chắn là nhiễu OCR
                    top_alt_p >= 0.0002 && ratio >= 2.0
                } else {
                    (p_orig < 0.04 && top_alt_p >= 0.12 && ratio >= 15.0)
                        || (p_orig < 0.003 && top_alt_p >= 0.05 && ratio >= 30.0)
                };

                if accepted && morph_allows_edit(tokenizer, chars, *char_pos, top_alt_ch) {
                    // Ưu tiên sửa vị trí có xác suất ngữ cảnh (top_alt_p) cao nhất trước,
                    // tránh việc ký tự sai làm nhiễu ký tự đúng bên cạnh trong lượt đầu.
                    let score = top_alt_p * ratio.ln().max(1.0);
                    let is_better = match best_edit {
                        None => true,
                        Some((_, _, best_score)) => score > best_score,
                    };
                    if is_better {
                        best_edit = Some((*char_pos, top_alt_ch, score));
                    }
                }
            }
        }

        best_edit
    }
}

/// Kiểm tra token Lindera IPADIC có phải từ ngoài từ điển (UNK) hay không.
fn is_unk_token(token: &mut lindera::token::Token) -> bool {
    // Với IPADIC, token UNK thường không có base_form/reading (detail 6/7 là None hoặc "*")
    match token.get_detail(6) {
        None | Some("") | Some("*") => true,
        _ => false,
    }
}

/// Bảo vệ hình thái bằng Lindera IPADIC:
/// - Nếu sửa đổi giúp giảm số token UNK (vd 1 cụm Katakana UNK -> 2 từ chuẩn) -> luôn cho phép.
/// - Nếu sửa đổi làm tăng số token UNK -> từ chối.
/// - Nếu số UNK bằng nhau -> chỉ cho phép khi không làm vỡ từ thành nhiều token hơn.
fn morph_allows_edit(tokenizer: Option<&Tokenizer>, chars: &[char], pos: usize, alt: char) -> bool {
    let Some(tok) = tokenizer else {
        return true;
    };
    let orig_str: String = chars.iter().collect();
    let mut cand_chars = chars.to_vec();
    cand_chars[pos] = alt;
    let cand_str: String = cand_chars.iter().collect();

    let Ok(mut orig_toks) = tok.tokenize(&orig_str) else {
        return true;
    };
    let Ok(mut cand_toks) = tok.tokenize(&cand_str) else {
        return true;
    };

    let orig_unk = orig_toks.iter_mut().fold(0usize, |acc, t| acc + usize::from(is_unk_token(t)));
    let cand_unk = cand_toks.iter_mut().fold(0usize, |acc, t| acc + usize::from(is_unk_token(t)));
    if cand_unk < orig_unk {
        return true;
    }
    if cand_unk > orig_unk {
        return false;
    }
    cand_toks.len() <= orig_toks.len()
}

pub struct JaCorrectorService {
    model_dir: PathBuf,
    inner: OnceLock<Option<Mutex<DebertaMlmInner>>>,
    tokenizer: OnceLock<Option<Tokenizer>>,
}

impl JaCorrectorService {
    pub fn new(models_dir: &Path) -> Self {
        Self {
            model_dir: models_dir.join("nlp").join("deberta_ja_char_wwm"),
            inner: OnceLock::new(),
            tokenizer: OnceLock::new(),
        }
    }

    fn get_tokenizer(&self) -> Option<&Tokenizer> {
        self.tokenizer
            .get_or_init(|| {
                load_dictionary_from_kind(DictionaryKind::IPADIC).ok().map(|dict| {
                    let segmenter = Segmenter::new(Mode::Normal, dict, None);
                    Tokenizer::new(segmenter)
                })
            })
            .as_ref()
    }

    pub fn is_available(&self) -> bool {
        self.model_dir.join("model_int8.onnx").is_file()
            && self.model_dir.join("vocab.json").is_file()
            && self.model_dir.join("config.json").is_file()
    }

    fn get_inner(&self) -> Option<&Mutex<DebertaMlmInner>> {
        self.inner
            .get_or_init(|| match DebertaMlmInner::load(&self.model_dir) {
                Ok(m) => Some(Mutex::new(m)),
                Err(_) => None,
            })
            .as_ref()
    }

    /// Sửa một dòng text OCR tiếng Nhật (chạy nhẹ nhàng, tự fallback giữ nguyên nếu không có model).
    pub fn correct_line(&self, text: &str) -> String {
        if text.trim().is_empty() {
            return text.to_string();
        }

        // Bước 1: Chuẩn hóa chuỗi dấu chấm nhiễu OCR (.... -> ...)
        let normalized = normalize_multi_dots(text);

        // Nếu không chứa ký tự tiếng Nhật hoặc quá ngắn thì bỏ qua
        let mut chars: Vec<char> = normalized.chars().collect();
        if chars.len() < 3 || chars.len() > MAX_SEQ_CHARS || !chars.iter().any(|&c| is_japanese_char(c)) {
            return normalized;
        }

        let Some(mutex) = self.get_inner() else {
            return normalized;
        };
        let Ok(mut mlm) = mutex.lock() else {
            return normalized;
        };

        let tokenizer = self.get_tokenizer();
        let max_edits = (chars.len() / 12).clamp(2, 4);
        let mut edited_positions: Vec<usize> = Vec::new();

        for _ in 0..max_edits {
            let candidates = collect_candidates(&chars, &edited_positions);
            if candidates.is_empty() {
                break;
            }
            if let Some((pos, replacement, _score)) =
                mlm.find_best_edit(&chars, &candidates, tokenizer)
            {
                chars[pos] = replacement;
                edited_positions.push(pos);
            } else {
                break;
            }
        }

        chars.into_iter().collect()
    }

    pub fn correct_lines(&self, lines: &[String]) -> Vec<String> {
        lines.iter().map(|s| self.correct_line(s)).collect()
    }
}

fn normalize_multi_dots(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut dot_run = 0usize;
    for ch in s.chars() {
        if ch == '.' {
            dot_run += 1;
            if dot_run <= 3 {
                out.push('.');
            }
        } else {
            dot_run = 0;
            out.push(ch);
        }
    }
    out
}

fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309F}').contains(&c)
}

fn is_katakana(c: char) -> bool {
    ('\u{30A0}'..='\u{30FF}').contains(&c) || c == 'ー'
}

fn is_kanji(c: char) -> bool {
    ('\u{4E00}'..='\u{9FAF}').contains(&c) || ('\u{3400}'..='\u{4DBF}').contains(&c)
}

fn is_japanese_char(c: char) -> bool {
    is_hiragana(c) || is_katakana(c) || is_kanji(c)
}

fn collect_candidates(chars: &[char], skip_positions: &[usize]) -> Vec<(usize, Vec<char>, bool)> {
    let n = chars.len();
    let mut out = Vec::new();

    for (i, &ch) in chars.iter().enumerate() {
        if skip_positions.contains(&i) {
            continue;
        }
        let prev = if i > 0 { Some(chars[i - 1]) } else { None };
        let next = if i + 1 < n { Some(chars[i + 1]) } else { None };
        let near_kata = prev.is_some_and(is_katakana) && next.is_some_and(is_katakana);
        let adj_kata = prev.is_some_and(is_katakana) || next.is_some_and(is_katakana);
        let adj_hira = prev.is_some_and(is_hiragana) || next.is_some_and(is_hiragana);

        // 1. Ký tự số / Latinh / Kanji nét đơn bị kẹp giữa chuỗi Katakana (vd: ン4ベ -> ンイベ)
        if near_kata {
            if let Some(alts) = embedded_in_kata_confusions(ch) {
                out.push((i, alts.to_vec(), true));
                continue;
            }
        }

        // 2. Nhầm lẫn thị giác Hiragana
        if let Some(alts) = hiragana_confusions(ch) {
            let mut v = alts.to_vec();
            if adj_kata && ch == 'へ' {
                v.push('ヘ');
            }
            out.push((i, v, false));
            continue;
        }

        // 3. Nhầm lẫn thị giác Katakana (+ lỗi cross-script Katakana lạc vào Hiragana như ありがとラ)
        if let Some(alts) = katakana_confusions(ch) {
            let mut v = alts.to_vec();
            if adj_hira {
                if let Some(cross) = kata_to_hira_ocr_confusions(ch) {
                    v.extend_from_slice(cross);
                }
            }
            out.push((i, v, false));
        }
    }

    out
}

fn embedded_in_kata_confusions(ch: char) -> Option<&'static [char]> {
    match ch {
        '4' => Some(&['イ', 'ム', 'レ', 'ヤ', 'ナ']),
        '1' | 'l' | '|' => Some(&['イ', 'ー', 'リ', 'ノ', 'ル']),
        'I' => Some(&['イ', 'ー', 'リ', 'ト']),
        '7' => Some(&['ク', 'ワ', 'フ', 'ア', 'ラ', 'ヌ']),
        '0' | 'O' => Some(&['ロ', 'ワ', 'ク', 'コ']),
        '-' | '―' | '一' => Some(&['ー']),
        '2' => Some(&['ス', 'ヌ', 'マ', 'ア', 'ユ']),
        '3' => Some(&['ヨ', 'ミ', 'ラ']),
        '5' => Some(&['ラ', 'チ', 'テ', 'ウ']),
        '6' => Some(&['ム', 'ル', 'モ']),
        '8' => Some(&['ハ', 'バ', 'パ']),
        '9' => Some(&['タ', 'ク', 'ワ']),
        '二' => Some(&['ニ']),
        '力' => Some(&['カ']),
        '口' => Some(&['ロ']),
        '工' => Some(&['エ']),
        '夕' => Some(&['タ']),
        '八' => Some(&['ハ']),
        _ => None,
    }
}

fn hiragana_confusions(ch: char) -> Option<&'static [char]> {
    match ch {
        'あ' => Some(&['お', 'め', 'ぬ']),
        'い' => Some(&['こ', 'り', 'に']),
        'う' => Some(&['ら', 'つ', 'ろ', 'る', 'え']),
        'え' => Some(&['ん', 'う', 'そ']),
        'お' => Some(&['あ', 'す', 'む']),
        'か' => Some(&['が', 'や', 'わ']),
        'が' => Some(&['か']),
        'き' => Some(&['さ', 'ぎ', 'ま', 'ち']),
        'ぎ' => Some(&['き', 'ざ']),
        'く' => Some(&['へ', 'ぐ', 'つ']),
        'ぐ' => Some(&['く']),
        'け' => Some(&['げ', 'は', 'に', 'い']),
        'げ' => Some(&['け']),
        'こ' => Some(&['い', 'に', 'ご', 'た']),
        'ご' => Some(&['こ', 'で']),
        'さ' => Some(&['き', 'ち', 'ざ', 'せ']),
        'ざ' => Some(&['さ', 'ぎ']),
        'し' => Some(&['じ', 'も', 'つ', 'く']),
        'じ' => Some(&['し', 'ご']),
        'す' => Some(&['ち', 'ず', 'お', 'あ', 'む']),
        'ず' => Some(&['す']),
        'せ' => Some(&['ぜ', 'さ', 'や']),
        'ぜ' => Some(&['せ']),
        'そ' => Some(&['ぞ', 'て', 'え', 'ろ']),
        'ぞ' => Some(&['そ']),
        'た' => Some(&['に', 'だ', 'な', 'ち', 'こ']),
        'だ' => Some(&['た']),
        'ち' => Some(&['す', 'ら', 'さ', 'た', 'を']),
        'ぢ' => Some(&['ち', 'す']),
        'つ' => Some(&['っ', 'う', 'づ', 'く', 'し']),
        'っ' => Some(&['つ', 'う']),
        'づ' => Some(&['つ']),
        'て' => Some(&['で', 'と', 'そ']),
        'で' => Some(&['て', 'ご']),
        'と' => Some(&['ど', 'て', 'こ']),
        'ど' => Some(&['と']),
        'な' => Some(&['た', 'は', 'よ', 'ぬ']),
        'に' => Some(&['こ', 'た', 'は', 'り', 'け']),
        'ぬ' => Some(&['め', 'ね', 'の', 'れ', 'わ']),
        'ね' => Some(&['れ', 'わ', 'ぬ']),
        'の' => Some(&['め', 'ぬ', 'お']),
        'は' => Some(&['ほ', 'ば', 'ぱ', 'け', 'に']),
        'ば' => Some(&['は', 'ぱ', 'ぼ']),
        'ぱ' => Some(&['は', 'ば', 'ぽ']),
        'ひ' => Some(&['び', 'ぴ', 'て']),
        'び' => Some(&['ひ', 'ぴ']),
        'ぴ' => Some(&['ひ', 'び']),
        'ふ' => Some(&['ぶ', 'ぷ', 'る']),
        'ぶ' => Some(&['ふ', 'ぷ']),
        'ぷ' => Some(&['ふ', 'ぶ']),
        'へ' => Some(&['く', 'べ', 'ぺ']),
        'べ' => Some(&['へ', 'ぺ']),
        'ぺ' => Some(&['へ', 'べ']),
        'ほ' => Some(&['は', 'ぼ', 'ぽ', 'ま']),
        'ぼ' => Some(&['ほ', 'ぽ', 'ば']),
        'ぽ' => Some(&['ほ', 'ぼ', 'ぱ']),
        'ま' => Some(&['も', 'ほ', 'よ', 'き', 'さ']),
        'み' => Some(&['よ', 'ぬ', 'め']),
        'む' => Some(&['お', 'す', 'も']),
        'め' => Some(&['ぬ', 'の', 'あ', 'お']),
        'も' => Some(&['ま', 'し', 'む']),
        'や' => Some(&['ゃ', 'か', 'せ']),
        'ゃ' => Some(&['や']),
        'ゆ' => Some(&['ゅ', 'め', 'ぬ']),
        'ゅ' => Some(&['ゆ']),
        'よ' => Some(&['ょ', 'ま', 'な']),
        'ょ' => Some(&['よ']),
        'ら' => Some(&['ち', 'う', 'ろ', 'る']),
        'り' => Some(&['い', 'に', 'け']),
        'る' => Some(&['ろ', 'ふ', 'う']),
        'れ' => Some(&['ね', 'わ', 'ぬ', 'ん']),
        'ろ' => Some(&['る', 'う', 'ら', 'そ']),
        'わ' => Some(&['ね', 'れ', 'ぬ']),
        'を' => Some(&['ち', 'お', 'と']),
        'ん' => Some(&['え', 'れ', 'し']),
        _ => None,
    }
}

fn katakana_confusions(ch: char) -> Option<&'static [char]> {
    match ch {
        'ユ' => Some(&['イ', 'コ', 'ニ', 'エ', 'ヨ', 'ュ']),
        'イ' => Some(&['ユ', 'ト', 'リ', 'ノ', 'ィ']),
        'シ' => Some(&['ツ', 'ン', 'ソ', 'ジ', 'ミ']),
        'ツ' => Some(&['シ', 'ッ', 'ソ', 'ン', 'ヅ']),
        'ッ' => Some(&['ツ', 'シ', 'ソ', 'ン']),
        'ソ' => Some(&['ン', 'リ', 'ノ', 'ツ', 'シ']),
        'ン' => Some(&['ソ', 'シ', 'ツ', 'ノ', 'ニ']),
        'ロ' => Some(&['コ', 'ヨ', 'ワ', 'ク']),
        'コ' => Some(&['ロ', 'ユ', 'ニ', 'ヨ', 'ゴ']),
        'ニ' => Some(&['コ', 'ユ', 'ミ', 'エ', 'ー']),
        'エ' => Some(&['ユ', 'ニ', 'ェ']),
        'ク' => Some(&['ワ', 'ケ', 'タ', 'グ', 'フ']),
        'ワ' => Some(&['ク', 'フ', 'ウ', 'ラ']),
        'フ' => Some(&['ワ', 'ク', 'ラ', 'ブ', 'プ']),
        'ラ' => Some(&['フ', 'ヲ', 'テ', 'チ']),
        'タ' => Some(&['ク', 'ヌ', 'ダ']),
        'ヌ' => Some(&['タ', 'ス', 'メ', 'マ']),
        'ス' => Some(&['ヌ', 'マ', 'ズ', 'ア']),
        'メ' => Some(&['ナ', 'ヌ', 'ノ']),
        'ナ' => Some(&['メ', 'チ', 'テ', 'サ']),
        'リ' => Some(&['イ', 'ソ', 'ル', 'レ']),
        'ル' => Some(&['レ', 'リ', 'ム']),
        'レ' => Some(&['ル', 'ム', 'イ']),
        'ト' => Some(&['イ', 'ド']),
        'ハ' => Some(&['バ', 'パ', 'ノ']),
        'ヘ' => Some(&['ベ', 'ペ', 'へ']),
        'ア' => Some(&['マ', 'ヤ', 'ァ']),
        'マ' => Some(&['ア', 'ス', 'ム']),
        'ム' => Some(&['レ', 'ル', 'マ']),
        'ウ' => Some(&['ワ', 'ク', 'ラ', 'ゥ']),
        'オ' => Some(&['ホ', 'ネ', 'ォ']),
        'ホ' => Some(&['オ', 'ボ', 'ポ']),
        'テ' => Some(&['チ', 'ラ', 'デ']),
        'チ' => Some(&['テ', 'ナ', 'ラ']),
        'サ' => Some(&['セ', 'ザ', 'ナ']),
        'セ' => Some(&['サ', 'ゼ', 'ヒ']),
        'カ' => Some(&['ガ', 'ク']),
        'キ' => Some(&['ギ', 'チ', 'モ']),
        'ケ' => Some(&['ク', 'ゲ', 'タ']),
        'ヤ' => Some(&['ャ', 'ア', 'セ']),
        'ヨ' => Some(&['ョ', 'コ', 'ユ']),
        'ャ' => Some(&['ヤ']),
        'ュ' => Some(&['ユ', 'イ']),
        'ョ' => Some(&['ヨ']),
        'ァ' => Some(&['ア']),
        'ィ' => Some(&['イ']),
        'ゥ' => Some(&['ウ']),
        'ェ' => Some(&['エ']),
        'ォ' => Some(&['オ']),
        _ => None,
    }
}

fn kata_to_hira_ocr_confusions(ch: char) -> Option<&'static [char]> {
    match ch {
        'ラ' => Some(&['う', 'ら', 'ち']),
        'レ' => Some(&['し']),
        'ニ' => Some(&['こ', 'に']),
        'リ' => Some(&['り', 'い']),
        'ヘ' => Some(&['へ']),
        'ハ' => Some(&['い', 'は']),
        'ロ' => Some(&['ろ']),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_models_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")
    }

    #[test]
    fn corrects_japanese_ocr_errors_and_preserves_valid_sentences() {
        let svc = JaCorrectorService::new(&test_models_dir());
        assert!(svc.is_available(), "DeBERTa INT8 ONNX model should exist in backend/models/nlp/");

        let cases = [
            ("毎朝パンをたべまち。", "毎朝パンをたべます。"),
            ("オフラユンイベント", "オフラインイベント"),
            ("オフラユン4ベント", "オフラインイベント"),
            ("こんにちぱ、元気ですか？", "こんにちは、元気ですか？"),
            ("ありがとラございます。", "ありがとうございます。"),
            ("毎朝パンをたべます。", "毎朝パンをたべます。"),
            ("日本語の勉強をしています。", "日本語の勉強をしています。"),
            ("今日はいい天気ですね。", "今日はいい天気ですね。"),
        ];
        let mut failures = 0usize;
        for (inp, exp) in cases {
            let got = svc.correct_line(inp);
            println!("{inp} -> {got} (expected: {exp})");
            if got != exp {
                failures += 1;
            }
        }
        assert_eq!(failures, 0, "{failures} test case(s) did not match expected output");
    }
}
