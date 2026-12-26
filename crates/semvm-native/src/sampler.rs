//! Full Production Token Sampler (`temperature`, `top_k`, `top_p`, `min_p`, `repeat_penalty`, `seed`).
//! Zero external crates: uses deterministic `xorshift64*` PRNG, O(1) bitset repetition penalty,
//! exact `top_k` (`0` = full vocabulary, no artificial 256 cap!), and deterministic ID tie-breaking.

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
    rep_bitset: Vec<u64>,
}

/// NaN logits (corrupt head output, +inf-inf in spectral path, ...) must
/// never win: rank them as -inf. `total_cmp` alone puts NaN above +inf.
#[inline]
fn clean_logit(v: f32) -> f32 {
    if v.is_nan() {
        f32::NEG_INFINITY
    } else {
        v
    }
}

#[inline]
fn cmp_cand_desc(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    clean_logit(b.1).total_cmp(&clean_logit(a.1)).then_with(|| a.0.cmp(&b.0))
}

impl Sampler {
    pub fn new(mut params: SamplingParams) -> Self {
        let seed = if params.seed == 0 {
            0x9e3779b97f4a7c15
        } else {
            params.seed
        };
        // A NaN/infinite temperature would poison every probability
        // (1/NaN); degrade to greedy argmax instead.
        if !params.temperature.is_finite() {
            params.temperature = 0.0;
        }
        Self {
            params,
            rng_state: seed,
            rep_bitset: Vec::new(),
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

    #[inline]
    fn mark_recent(&mut self, max_id: usize, recent: &[u32]) {
        // Cap the bitset: a history token id near u32::MAX must not force
        // a giant allocation (ids beyond the cap simply skip penalty).
        let words = (((max_id + 64) / 64).min(1 << 20)).max(1);
        if self.rep_bitset.len() < words {
            self.rep_bitset.resize(words, 0);
        }
        for &id in recent {
            let idx = (id as usize) >> 6;
            if idx < self.rep_bitset.len() {
                self.rep_bitset[idx] |= 1u64 << (id & 63);
            }
        }
    }

    #[inline]
    fn clear_recent(&mut self, recent: &[u32]) {
        for &id in recent {
            let idx = (id as usize) >> 6;
            if idx < self.rep_bitset.len() {
                self.rep_bitset[idx] = 0;
            }
        }
    }

    #[inline]
    fn is_recent_set(bitset: &[u64], id: u32) -> bool {
        let idx = (id as usize) >> 6;
        idx < bitset.len() && ((bitset[idx] >> (id & 63)) & 1) != 0
    }

    /// Sample from a dense logit slice `[vocab_size]` with exact `top_k` (`0` = full vocab, no 256 cap)
    /// and O(1) bitset repetition penalty (SAM-01, SAM-02).
    pub fn sample_dense(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let temp = self.params.temperature;
        let rep = self.params.repeat_penalty;
        let top_k = self.params.top_k;
        let top_p = self.params.top_p;
        let min_p = self.params.min_p;
        let recent_start = history.len().saturating_sub(self.params.repeat_last_n);
        let recent = &history[recent_start..];
        let use_rep = rep > 1.0 && !recent.is_empty();

        if use_rep {
            self.mark_recent(logits.len(), recent);
        }

        // Greedy fast-path (O(V) with O(1) bitset lookup!)
        if temp <= 1e-4 {
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                let mut v = clean_logit(raw);
                if use_rep && Self::is_recent_set(&self.rep_bitset, i as u32) {
                    v = if v > 0.0 { v / rep } else { v * rep };
                }
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            if use_rep {
                self.clear_recent(recent);
            }
            return best_i;
        }

        // Build penalized candidate list cleanly without pre-softmax min_p distortion (SAM-01).
        // Order matches `sample_sparse` 100% identically:
        //   rep_penalty -> top_k -> softmax -> min_p + renormalize -> top_p + renormalize -> sample
        let mut cands = Vec::with_capacity(logits.len());
        for (i, &raw) in logits.iter().enumerate() {
            let mut v = clean_logit(raw);
            if use_rep && Self::is_recent_set(&self.rep_bitset, i as u32) {
                v = if v > 0.0 { v / rep } else { v * rep };
            }
            cands.push((i as u32, v));
        }
        if top_k > 0 && top_k < cands.len() {
            // Linear-time exact O(V) selection of true top-K without any 256 cap!
            cands.select_nth_unstable_by(top_k - 1, cmp_cand_desc);
            cands.truncate(top_k);
        }

        if use_rep {
            self.clear_recent(recent);
        }

        let _ = (top_p, min_p);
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

    fn build_probs_from_pairs(
        &mut self,
        pairs: &mut Vec<(u32, f32)>,
        history: &[u32],
        apply_rep: bool,
    ) -> Vec<(u32, f32)> {
        if pairs.is_empty() {
            return Vec::new();
        }
        let temp = self.params.temperature;
        let rep = self.params.repeat_penalty;
        let top_k = self.params.top_k;
        let top_p = self.params.top_p;
        let min_p = self.params.min_p;

        if apply_rep && rep > 1.0 {
            let recent_start = history.len().saturating_sub(self.params.repeat_last_n);
            let recent = &history[recent_start..];
            if !recent.is_empty() {
                let max_id = pairs
                    .iter()
                    .map(|x| x.0 as usize)
                    .chain(recent.iter().map(|&x| x as usize))
                    .max()
                    .unwrap_or(0);
                self.mark_recent(max_id + 1, recent);
                for (id, v) in pairs.iter_mut() {
                    if Self::is_recent_set(&self.rep_bitset, *id) {
                        *v = if *v > 0.0 { *v / rep } else { *v * rep };
                    }
                }
                self.clear_recent(recent);
            }
        }

        pairs.sort_unstable_by(cmp_cand_desc);
        if apply_rep {
            let mut seen = std::collections::HashSet::with_capacity(pairs.len());
            pairs.retain(|(id, _)| seen.insert(*id));
        }

        if temp <= 1e-4 {
            return vec![(pairs[0].0, 1.0)];
        }
        if top_k > 0 && pairs.len() > top_k {
            pairs.truncate(top_k);
        }

        let inv_t = 1.0 / temp;
        let max_l = pairs[0].1 * inv_t;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(pairs.len());
        let mut sum = 0.0f32;
        for &(id, l) in pairs.iter() {
            let pr = ((clean_logit(l) * inv_t) - max_l).exp();
            probs.push((id, pr));
            sum += pr;
        }
        if sum <= 1e-12 || !sum.is_finite() {
            return vec![(pairs[0].0, 1.0)];
        }
        for (_, pr) in &mut probs {
            *pr /= sum;
        }

        if min_p > 0.0 {
            let thresh = probs[0].1 * min_p;
            let keep = probs
                .iter()
                .position(|&(_, pr)| pr < thresh)
                .unwrap_or(probs.len())
                .max(1);
            probs.truncate(keep);
            let min_p_sum: f32 = probs.iter().map(|x| x.1).sum();
            if min_p_sum > 1e-12 && min_p_sum.is_finite() {
                for (_, pr) in &mut probs {
                    *pr /= min_p_sum;
                }
            }
        }

        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut keep = probs.len();
            for (idx, &(_, pr)) in probs.iter().enumerate() {
                cum += pr;
                if cum >= top_p {
                    keep = idx + 1;
                    break;
                }
            }
            probs.truncate(keep.max(1));
            let p_sum: f32 = probs.iter().map(|x| x.1).sum();
            if p_sum > 1e-12 && p_sum.is_finite() {
                for (_, pr) in &mut probs {
                    *pr /= p_sum;
                }
            }
        }
        probs
    }

    fn build_probs_dense(&mut self, logits: &[f32], history: &[u32]) -> Vec<(u32, f32)> {
        if logits.is_empty() {
            return Vec::new();
        }
        let temp = self.params.temperature;
        let rep = self.params.repeat_penalty;
        let top_k = self.params.top_k;
        let recent_start = history.len().saturating_sub(self.params.repeat_last_n);
        let recent = &history[recent_start..];
        let use_rep = rep > 1.0 && !recent.is_empty();

        if use_rep {
            self.mark_recent(logits.len(), recent);
        }
        if temp <= 1e-4 {
            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &raw) in logits.iter().enumerate() {
                let mut v = clean_logit(raw);
                if use_rep && Self::is_recent_set(&self.rep_bitset, i as u32) {
                    v = if v > 0.0 { v / rep } else { v * rep };
                }
                if v > best_v {
                    best_v = v;
                    best_i = i as u32;
                }
            }
            if use_rep {
                self.clear_recent(recent);
            }
            return vec![(best_i, 1.0)];
        }
        let mut cands = Vec::with_capacity(logits.len());
        for (i, &raw) in logits.iter().enumerate() {
            let mut v = clean_logit(raw);
            if use_rep && Self::is_recent_set(&self.rep_bitset, i as u32) {
                v = if v > 0.0 { v / rep } else { v * rep };
            }
            cands.push((i as u32, v));
        }
        if top_k > 0 && top_k < cands.len() {
            cands.select_nth_unstable_by(top_k - 1, cmp_cand_desc);
            cands.truncate(top_k);
        }
        if use_rep {
            self.clear_recent(recent);
        }
        self.build_probs_from_pairs(&mut cands, history, false)
    }

    /// Mathematically exact speculative verification for a deterministic point-mass draft token:
    /// - Greedy (`temperature <= 1e-4`): accepts iff `argmax == draft_tok` (100% bit-identical).
    /// - Stochastic (`temperature > 1e-4`): accepts `draft_tok` with probability `p(draft_tok)`;
    ///   on reject, samples from `p(x) * 1[x != draft_tok] / (1 - p(draft_tok))`.
    /// Marginal output distribution equals `sample_dense(logits, history)` identically!
    pub fn sample_speculative_verify(
        &mut self,
        logits: &[f32],
        history: &[u32],
        draft_tok: u32,
    ) -> (u32, bool) {
        if self.params.temperature <= 1e-4 {
            let best = self.sample_dense(logits, history);
            return (best, best == draft_tok);
        }
        let probs = self.build_probs_dense(logits, history);
        if probs.is_empty() {
            return (0, false);
        }
        let p_draft = probs
            .iter()
            .find(|&&(id, _)| id == draft_tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        if p_draft >= 1.0 - 1e-7 {
            return (draft_tok, true);
        }
        let u = self.next_f32();
        if u < p_draft {
            return (draft_tok, true);
        }
        let rem_sum = (1.0 - p_draft).max(1e-12);
        let r = self.next_f32() * rem_sum;
        let mut acc = 0.0f32;
        let mut fallback = probs[0].0;
        for &(id, pr) in &probs {
            if id == draft_tok {
                continue;
            }
            fallback = id;
            acc += pr;
            if r <= acc {
                return (id, false);
            }
        }
        (fallback, false)
    }

    fn sample_pairs(&mut self, pairs: &mut Vec<(u32, f32)>, history: &[u32], apply_rep: bool) -> u32 {
        let probs = self.build_probs_from_pairs(pairs, history, apply_rep);
        if probs.is_empty() {
            return 0;
        }
        if probs.len() == 1 {
            return probs[0].0;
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

/// Zero-Weight Prompt-Lookup / Suffix-Match draft proposer (`O(W)` backwards scan, `< 5 us` in Rust).
/// Finds the most recent exact 4-gram (fallback 3-gram) match of the trailing history in the prompt/context
/// and proposes up to `max_draft` continuation tokens (stopping before special/EOS tokens).
pub fn propose_prompt_lookup<F>(history: &[u32], max_draft: usize, is_stop: F) -> Vec<u32>
where
    F: Fn(u32) -> bool,
{
    let n = history.len();
    if n < 12 || max_draft == 0 {
        return Vec::new();
    }
    let window_start = n.saturating_sub(32_768);
    for ngram in [4usize, 3usize] {
        if n <= ngram + 2 {
            continue;
        }
        let needle = &history[n - ngram..n];
        let search_end = n - ngram;
        let mut i = search_end;
        while i > window_start {
            i -= 1;
            if &history[i..i + ngram] == needle {
                let start = i + ngram;
                let avail = (search_end.saturating_sub(start)).min(max_draft);
                let mut out = Vec::with_capacity(avail);
                for &tok in &history[start..start + avail] {
                    if is_stop(tok) {
                        break;
                    }
                    out.push(tok);
                }
                if out.len() >= 2 {
                    return out;
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_logit_never_wins() {
        let mut s = Sampler::new(SamplingParams::default());
        for _ in 0..200 {
            let id = s.sample_dense(&[f32::NAN, 0.0, -1.0], &[]);
            assert_ne!(id, 0, "NaN logit at index 0 must never be sampled");
        }
        // Greedy with NaN present still picks the finite argmax.
        let mut g = Sampler::new(SamplingParams {
            temperature: 0.0,
            ..Default::default()
        });
        assert_eq!(g.sample_dense(&[f32::NAN, 1.0, 0.0], &[]), 1);
        assert_eq!(g.sample_dense(&[0.0, f32::NAN, 2.0], &[]), 2);
    }

    #[test]
    fn nan_temperature_degrades_to_greedy() {
        let mut s = Sampler::new(SamplingParams {
            temperature: f32::NAN,
            ..Default::default()
        });
        assert_eq!(s.params.temperature, 0.0);
        assert_eq!(s.sample_dense(&[0.0, 3.0, 1.0], &[]), 1);
        assert_eq!(s.sample_dense(&[0.0, 3.0, 1.0], &[]), 1);
    }

    #[test]
    fn extreme_history_id_does_not_force_huge_bitset() {
        let mut s = Sampler::new(SamplingParams {
            repeat_penalty: 1.5,
            ..Default::default()
        });
        let id = s.sample_dense(&[0.0, 1.0], &[u32::MAX]);
        assert!(id <= 1);
        assert!(s.rep_bitset.len() <= (1 << 20));
    }
}
