//! Full Production Token Sampler (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`).
//! Zero external crates: uses deterministic `xorshift64*` PRNG and supports BOTH full-vocab logits
//! AND sparse `SpectralLMHead` exact candidates (`M = 1,536` — zero full-vocab CPU copy!).

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            repeat_penalty: 1.05,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

pub struct Sampler {
    pub params: SamplingParams,
    rng_state: u64,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = if params.seed == 0 {
            0x9e3779b97f4a7c15
        } else {
            params.seed
        };
        Self {
            params,
            rng_state: seed,
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545F4914F6CDD1D);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Sample from a dense logit slice `[vocab_size]`.
    pub fn sample_dense(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let p = &self.params;
        let recent_start = history.len().saturating_sub(p.repeat_last_n);
        let recent = &history[recent_start..];

        // Greedy fast-path
        if p.temperature <= 1e-4 {
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                let mut v = raw;
                if p.repeat_penalty > 1.0 && recent.contains(&(i as u32)) {
                    v = if v > 0.0 { v / p.repeat_penalty } else { v * p.repeat_penalty };
                }
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            return best_i;
        }

        // Keep top-K (capped to 256 for speed) before softmax + top_p + min_p
        let k_keep = if p.top_k > 0 { p.top_k.min(256) } else { 128 };
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(k_keep + 1);
        let mut min_in_heap = f32::NEG_INFINITY;

        for (i, &raw) in logits.iter().enumerate() {
            let mut v = raw;
            if p.repeat_penalty > 1.0 && recent.contains(&(i as u32)) {
                v = if v > 0.0 { v / p.repeat_penalty } else { v * p.repeat_penalty };
            }
            if cands.len() < k_keep || v > min_in_heap {
                cands.push((i as u32, v));
                if cands.len() > k_keep * 2 {
                    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                    cands.truncate(k_keep);
                    min_in_heap = cands.last().map(|x| x.1).unwrap_or(f32::NEG_INFINITY);
                }
            }
        }
        self.sample_pairs(&mut cands, history, false)
    }

    /// Sample directly from sparse `(cand_ids, exact_logits)` pairs (e.g., `SpectralLMHead` M=1,536!).
    pub fn sample_sparse(&mut self, cand_ids: &[u32], cand_logits: &[f32], history: &[u32]) -> u32 {
        let mut pairs: Vec<(u32, f32)> = cand_ids
            .iter()
            .copied()
            .zip(cand_logits.iter().copied())
            .collect();
        self.sample_pairs(&mut pairs, history, true)
    }

    fn sample_pairs(&mut self, pairs: &mut Vec<(u32, f32)>, history: &[u32], apply_rep: bool) -> u32 {
        if pairs.is_empty() {
            return 0;
        }
        let p = &self.params;
        if apply_rep && p.repeat_penalty > 1.0 {
            let recent_start = history.len().saturating_sub(p.repeat_last_n);
            let recent = &history[recent_start..];
            for (id, v) in pairs.iter_mut() {
                if recent.contains(id) {
                    *v = if *v > 0.0 { *v / p.repeat_penalty } else { *v * p.repeat_penalty };
                }
            }
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        // Deduplicate in case strided buckets or caller repeated an ID
        pairs.dedup_by_key(|x| x.0);

        if p.temperature <= 1e-4 {
            return pairs[0].0;
        }
        if p.top_k > 0 && pairs.len() > p.top_k {
            pairs.truncate(p.top_k);
        }

        let inv_t = 1.0 / p.temperature;
        let max_l = pairs[0].1 * inv_t;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
        let mut sum = 0.0f32;
        for &(id, l) in pairs.iter() {
            let pr = ((l * inv_t) - max_l).exp();
            probs.push((id, pr));
            sum += pr;
        }
        if sum <= 1e-12 {
            return pairs[0].0;
        }
        for (_, pr) in &mut probs {
            *pr /= sum;
        }

        // min_p filter relative to top-1 probability
        if p.min_p > 0.0 {
            let thresh = probs[0].1 * p.min_p;
            let keep = probs
                .iter()
                .position(|&(_, pr)| pr < thresh)
                .unwrap_or(probs.len())
                .max(1);
            probs.truncate(keep);
        }

        // top_p nucleus filter
        if p.top_p > 0.0 && p.top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = probs.len();
            for (idx, &(_, pr)) in probs.iter().enumerate() {
                cum += pr;
                if cum >= p.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            probs.truncate(keep.max(1));
        }

        let total: f32 = probs.iter().map(|x| x.1).sum();
        let mut r = self.next_f32() * total;
        for &(id, pr) in &probs {
            r -= pr;
            if r <= 0.0 {
                return id;
            }
        }
        probs[0].0
    }
}
