/// CTC Greedy Decoder matching `backend/recognizers/ctc_decoder.py`.
/// Index `0` is CTC blank; `chars[i]` maps to index `i + 1`.
pub fn ctc_greedy_decode(logits: &[f32], t_steps: usize, num_classes: usize, chars: &[char]) -> (String, f32) {
    if t_steps == 0 || num_classes == 0 || logits.len() < t_steps * num_classes {
        return (String::new(), 0.0);
    }

    let mut out = String::new();
    let mut confs: Vec<f32> = Vec::new();
    let mut prev: usize = 0;

    for t in 0..t_steps {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let mut max_v = f32::NEG_INFINITY;
        let mut argmax = 0usize;
        for (c, &v) in row.iter().enumerate() {
            if v > max_v {
                max_v = v;
                argmax = c;
            }
        }
        let mut sum_exp = 0.0f32;
        for &v in row {
            sum_exp += (v - max_v).exp();
        }
        let prob = 1.0 / sum_exp.max(1e-12);

        if argmax != 0 && argmax != prev {
            if let Some(&ch) = chars.get(argmax - 1) {
                out.push(ch);
                confs.push(prob);
            }
        }
        prev = argmax;
    }

    if confs.is_empty() {
        (String::new(), 0.0)
    } else {
        let mean_conf = confs.iter().sum::<f32>() / confs.len() as f32;
        (out, mean_conf)
    }
}

#[derive(Debug, Clone)]
pub struct CtcStepDetail {
    pub step: usize,
    pub token: String,
    pub is_blank: bool,
    pub is_duplicate: bool,
    pub is_emitted: bool,
    pub prob: f32,
    pub second_token: String,
    pub second_prob: f32,
}

#[derive(Debug, Clone)]
pub struct CtcDetailedDecode {
    pub text: String,
    pub confidence: f32,
    pub t_steps: usize,
    pub num_classes: usize,
    pub steps: Vec<CtcStepDetail>,
}

/// Detailed CTC Greedy Decoder returning per-timestep softmax probabilities,
/// runner-up candidates, and CTC collapse flags (blank / duplicate / emitted)
/// for visual inspection & teaching demonstrations.
pub fn ctc_greedy_decode_detailed(
    logits: &[f32],
    t_steps: usize,
    num_classes: usize,
    chars: &[char],
) -> CtcDetailedDecode {
    if t_steps == 0 || num_classes == 0 || logits.len() < t_steps * num_classes {
        return CtcDetailedDecode {
            text: String::new(),
            confidence: 0.0,
            t_steps,
            num_classes,
            steps: Vec::new(),
        };
    }

    let idx_to_token = |idx: usize| -> String {
        if idx == 0 {
            "ε".to_string()
        } else {
            chars
                .get(idx - 1)
                .map(|c| c.to_string())
                .unwrap_or_else(|| "?".to_string())
        }
    };

    let mut out = String::new();
    let mut confs: Vec<f32> = Vec::new();
    let mut steps = Vec::with_capacity(t_steps);
    let mut prev: usize = 0;

    for t in 0..t_steps {
        let row = &logits[t * num_classes..(t + 1) * num_classes];
        let mut max_v = f32::NEG_INFINITY;
        let mut argmax = 0usize;
        let mut second_v = f32::NEG_INFINITY;
        let mut second_idx = 0usize;

        for (c, &v) in row.iter().enumerate() {
            if v > max_v {
                second_v = max_v;
                second_idx = argmax;
                max_v = v;
                argmax = c;
            } else if v > second_v {
                second_v = v;
                second_idx = c;
            }
        }

        let mut sum_exp = 0.0f32;
        for &v in row {
            sum_exp += (v - max_v).exp();
        }
        let denom = sum_exp.max(1e-12);
        let prob = 1.0 / denom;
        let second_prob = if second_v.is_finite() {
            (second_v - max_v).exp() / denom
        } else {
            0.0
        };

        let is_blank = argmax == 0;
        let is_duplicate = !is_blank && argmax == prev;
        let is_emitted = !is_blank && !is_duplicate;

        let token = idx_to_token(argmax);
        if is_emitted {
            if let Some(&ch) = chars.get(argmax - 1) {
                out.push(ch);
                confs.push(prob);
            }
        }
        steps.push(CtcStepDetail {
            step: t,
            token,
            is_blank,
            is_duplicate,
            is_emitted,
            prob,
            second_token: idx_to_token(second_idx),
            second_prob,
        });
        prev = argmax;
    }

    let confidence = if confs.is_empty() {
        0.0
    } else {
        confs.iter().sum::<f32>() / confs.len() as f32
    };

    CtcDetailedDecode {
        text: out,
        confidence,
        t_steps,
        num_classes,
        steps,
    }
}

/// Split a 1D boolean ink mask into contiguous `(start, end)` spans with gap merging.
pub fn split_1d_runs(mask: &[bool], min_gap: usize, min_len: usize) -> Vec<(usize, usize)> {
    let mut raw: Vec<(usize, usize)> = Vec::new();
    let mut in_run = false;
    let mut start = 0usize;
    for (i, &val) in mask.iter().enumerate() {
        if val && !in_run {
            in_run = true;
            start = i;
        } else if !val && in_run {
            in_run = false;
            raw.push((start, i));
        }
    }
    if in_run {
        raw.push((start, mask.len()));
    }

    // Merge runs separated by <= min_gap
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in raw {
        if let Some(last) = merged.last_mut() {
            if s.saturating_sub(last.1) <= min_gap {
                last.1 = e;
                continue;
            }
        }
        merged.push((s, e));
    }

    merged
        .into_iter()
        .filter(|&(s, e)| e.saturating_sub(s) >= min_len)
        .collect()
}
