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
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    /// DRY (Don't Repeat Yourself) exponential n-gram repetition penalty (`0.0` = disabled).
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: usize,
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
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 1024,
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

    /// Collect per-token additive logit penalties from OpenAI `frequency_penalty`/`presence_penalty`
    /// and DRY (Don't Repeat Yourself) exponential n-gram suffix matching (`< 5 us` on 1024 tokens).
    fn collect_additive_penalties(&self, history: &[u32]) -> std::collections::HashMap<u32, f32> {
        let mut pen: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        if history.is_empty() {
            return pen;
        }
        if self.params.frequency_penalty != 0.0 || self.params.presence_penalty != 0.0 {
            let recent_start = history.len().saturating_sub(self.params.repeat_last_n.max(1));
            let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            for &id in &history[recent_start..] {
                *counts.entry(id).or_insert(0) += 1;
            }
            for (id, cnt) in counts {
                let p = self.params.presence_penalty + self.params.frequency_penalty * (cnt as f32);
                if p.is_finite() && p != 0.0 {
                    *pen.entry(id).or_insert(0.0) += p;
                }
            }
        }
        if self.params.dry_multiplier > 0.0 && self.params.dry_base > 1.0 && history.len() >= 2 {
            let allowed = self.params.dry_allowed_length.max(1);
            let win_len = self.params.dry_penalty_last_n.max(64);
            let win = &history[history.len().saturating_sub(win_len)..];
            let n = win.len();
            if n > allowed {
                let last = win[n - 1];
                let mut best_len: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
                for i in 0..(n - 1) {
                    if win[i] == last {
                        let mut m = 1usize;
                        let max_m = i.min(n - 1).min(64);
                        while m <= max_m && win[i - m] == win[n - 1 - m] {
                            m += 1;
                        }
                        if m >= allowed {
                            let next_tok = win[i + 1];
                            let e = best_len.entry(next_tok).or_insert(0);
                            if m > *e {
                                *e = m;
                            }
                        }
                    }
                }
                for (tok, m) in best_len {
                    let exp = (m - allowed).min(24) as i32;
                    let p = self.params.dry_multiplier * self.params.dry_base.powi(exp);
                    if p.is_finite() && p > 0.0 {
                        *pen.entry(tok).or_insert(0.0) += p;
                    }
                }
            }
        }
        pen
    }

    /// Sample from a dense logit slice `[vocab_size]` with exact `top_k` (`0` = full vocab, no 256 cap)
    /// and O(1) bitset repetition penalty + DRY n-gram anti-loop (SAM-01, SAM-02).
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
        let add_pen = self.collect_additive_penalties(history);
        let use_add = !add_pen.is_empty();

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
                if use_add {
                    if let Some(&dp) = add_pen.get(&(i as u32)) {
                        v -= dp;
                    }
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
        //   rep_penalty + DRY/freq/pres -> top_k -> softmax -> min_p + renormalize -> top_p + renormalize -> sample
        let mut cands = Vec::with_capacity(logits.len());
        for (i, &raw) in logits.iter().enumerate() {
            let mut v = clean_logit(raw);
            if use_rep && Self::is_recent_set(&self.rep_bitset, i as u32) {
                v = if v > 0.0 { v / rep } else { v * rep };
            }
            if use_add {
                if let Some(&dp) = add_pen.get(&(i as u32)) {
                    v -= dp;
                }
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

        if apply_rep {
            if rep > 1.0 {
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
            let add_pen = self.collect_additive_penalties(history);
            if !add_pen.is_empty() {
                for (id, v) in pairs.iter_mut() {
                    if let Some(&dp) = add_pen.get(id) {
                        *v -= dp;
                    }
                }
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
        let add_pen = self.collect_additive_penalties(history);
        let use_add = !add_pen.is_empty();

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
                if use_add {
                    if let Some(&dp) = add_pen.get(&(i as u32)) {
                        v -= dp;
                    }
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
            if use_add {
                if let Some(&dp) = add_pen.get(&(i as u32)) {
                    v -= dp;
                }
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

/// Zero-Weight Prompt-Lookup / Suffix-Match draft proposer (`O(W)` backwards scan, `< 15 us` in Rust).
/// Scans longer high-confidence n-grams first down to `min_ngram` and skips matches shorter than
/// `min_draft` so short trailing stubs never shadow a longer earlier continuation.
pub fn propose_prompt_lookup_ext<F>(
    history: &[u32],
    min_ngram: usize,
    min_draft: usize,
    max_draft: usize,
    is_stop: F,
) -> Vec<u32>
where
    F: Fn(u32) -> bool,
{
    let n = history.len();
    let req = min_draft.max(1);
    let floor_ng = min_ngram.max(3);
    if n < 12 || max_draft < req {
        return Vec::new();
    }
    let window_start = n.saturating_sub(32_768);
    for ngram in [8usize, 6usize, 5usize, 4usize, 3usize] {
        if ngram < floor_ng || n <= ngram + req {
            continue;
        }
        let needle = &history[n - ngram..n];
        let first = needle[0];
        let last = needle[ngram - 1];
        let search_end = n - ngram;
        let mut i = search_end;
        while i > window_start {
            i -= 1;
            if history[i] == first
                && history[i + ngram - 1] == last
                && &history[i..i + ngram] == needle
            {
                let start = i + ngram;
                let avail = (search_end.saturating_sub(start)).min(max_draft);
                if avail < req {
                    continue;
                }
                let mut out = Vec::with_capacity(avail);
                for &tok in &history[start..start + avail] {
                    if is_stop(tok) {
                        break;
                    }
                    out.push(tok);
                }
                if out.len() >= req {
                    return out;
                }
            }
        }
    }
    Vec::new()
}

/// Zero-Weight Prompt-Lookup / Suffix-Match draft proposer (`min_ngram = 3`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn propose_prompt_lookup_min<F>(
    history: &[u32],
    min_draft: usize,
    max_draft: usize,
    is_stop: F,
) -> Vec<u32>
where
    F: Fn(u32) -> bool,
{
    propose_prompt_lookup_ext(history, 3, min_draft, max_draft, is_stop)
}

/// Zero-Weight Prompt-Lookup / Suffix-Match draft proposer (default `min_draft = 2`).
#[cfg_attr(not(test), allow(dead_code))]
pub fn propose_prompt_lookup<F>(history: &[u32], max_draft: usize, is_stop: F) -> Vec<u32>
where
    F: Fn(u32) -> bool,
{
    propose_prompt_lookup_ext(history, 3, 2, max_draft, is_stop)
}

/// Adaptive online gate for Prompt-Lookup Speculative Decoding.
/// Eliminates latency regressions on non-repetitive prose and high-cost MoE layers by:
/// - requiring stronger matches on MoE (`min_ngram=4`, `min_draft=4`) vs dense (`min_ngram=3`, `min_draft=3`),
/// - tightening `min_ngram` to `5` after a single low-acceptance probe, and
/// - applying exponential token cooldown (`8/16/32` dense, `12/24/48` MoE) after consecutive misses,
///   resetting immediately on the first productive verification.
pub struct SpecLookupGate {
    enabled: bool,
    is_moe: bool,
    cooldown: usize,
    miss_streak: u32,
}

impl SpecLookupGate {
    pub fn new(enabled: bool, is_moe: bool) -> Self {
        Self {
            enabled,
            is_moe,
            cooldown: 0,
            miss_streak: 0,
        }
    }

    pub fn min_draft(&self) -> usize {
        if self.is_moe { 4 } else { 3 }
    }

    /// Propose up to `(rem_budget - 1).min(7)` draft tokens, or empty if disabled / cooling down.
    pub fn propose<F>(&mut self, history: &[u32], rem_budget: usize, is_stop: F) -> Vec<u32>
    where
        F: Fn(u32) -> bool,
    {
        let min_d = self.min_draft();
        if !self.enabled || rem_budget < min_d + 1 {
            return Vec::new();
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return Vec::new();
        }
        let base_ng = if self.is_moe { 4 } else { 3 };
        let min_ng = if self.miss_streak > 0 { 5 } else { base_ng };
        propose_prompt_lookup_ext(history, min_ng, min_d, (rem_budget - 1).min(7), is_stop)
    }

    /// Record verification outcome to adaptively pause on unproductive text or recover instantly.
    pub fn observe(&mut self, accepted: usize) {
        let break_even = if self.is_moe { 3 } else { 1 };
        let strong_hit = if self.is_moe { 3 } else { 2 };
        if accepted >= strong_hit {
            self.miss_streak = 0;
            self.cooldown = 0;
        } else if accepted < break_even {
            self.miss_streak = self.miss_streak.saturating_add(1);
            if self.miss_streak >= 2 {
                let shift = (self.miss_streak - 2).min(2);
                let base_cd = if self.is_moe { 12usize } else { 8usize };
                self.cooldown = base_cd << shift;
            }
        }
    }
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

    #[test]
    fn dry_and_frequency_penalties_break_short_and_block_loops() {
        // 2-token oscillation [10, 20, 10, 20, 10, 20, 10, 20]:
        // token 10 has strong logit 20.0 vs alternative token 30 at 14.0.
        // Plain repeat_penalty=1.05 yields 20.0/1.05 = 19.05 > 14.0 (stuck forever!).
        let hist = vec![1, 2, 3, 10, 20, 10, 20, 10, 20, 10, 20];
        let mut logits = vec![0.0f32; 40];
        logits[10] = 20.0;
        logits[30] = 14.0;

        let mut plain = Sampler::new(SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.05,
            repeat_last_n: 256,
            ..Default::default()
        });
        assert_eq!(plain.sample_dense(&logits, &hist), 10);

        let mut dry = Sampler::new(SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.05,
            repeat_last_n: 256,
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: 1024,
            ..Default::default()
        });
        // Match length m = 6 ("10,20,10,20,10,20") -> penalty = 0.8 * 1.75^4 = 7.50 -> 19.05 - 7.50 = 11.55 < 14.0!
        assert_eq!(dry.sample_dense(&logits, &hist), 30);

        // Non-repeating suffix must receive zero DRY penalty.
        let clean_hist = vec![1, 2, 3, 4, 5, 6];
        assert!(dry.collect_additive_penalties(&clean_hist).is_empty());

        // Frequency penalty scales linearly with occurrence count.
        let freq_s = Sampler::new(SamplingParams {
            frequency_penalty: 0.5,
            presence_penalty: 0.25,
            repeat_last_n: 64,
            ..Default::default()
        });
        let p = freq_s.collect_additive_penalties(&[7, 7, 7, 9]);
        assert!((p[&7] - 1.75).abs() < 1e-6);
        assert!((p[&9] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn spec_lookup_gate_adapts_for_dense_and_moe() {
        let hist_3g = vec![1, 2, 3, 20, 21, 22, 23, 90, 91, 92, 93, 1, 2, 3];
        let hist_5g = vec![1, 2, 3, 4, 5, 30, 31, 32, 33, 34, 90, 91, 1, 2, 3, 4, 5];

        // Dense gate: starts at min_ngram=3, tightens to 5 after 1 miss, cools down 8 tokens after 2 misses.
        let mut dg = SpecLookupGate::new(true, false);
        assert!(dg.propose(&hist_3g, 16, |_| false).starts_with(&[20, 21, 22, 23]));
        dg.observe(0);
        assert!(dg.propose(&hist_3g, 16, |_| false).is_empty(), "tightened to 5-gram after 1 miss");
        assert!(dg.propose(&hist_5g, 16, |_| false).starts_with(&[30, 31, 32, 33, 34]));
        dg.observe(0);
        for _ in 0..8 {
            assert!(dg.propose(&hist_5g, 16, |_| false).is_empty(), "8-token cooldown active");
        }
        assert!(dg.propose(&hist_5g, 16, |_| false).starts_with(&[30, 31, 32, 33, 34]));
        dg.observe(3);
        assert!(dg.propose(&hist_3g, 16, |_| false).starts_with(&[20, 21, 22, 23]), "recovered immediately on hit");

        // MoE gate: rejects 3-gram matches and requires >=4-draft, cools down 12 tokens on low accept.
        let mut mg = SpecLookupGate::new(true, true);
        assert!(mg.propose(&hist_3g, 16, |_| false).is_empty());
        assert!(mg.propose(&hist_5g, 16, |_| false).starts_with(&[30, 31, 32, 33, 34]));
        mg.observe(1);
        mg.observe(2);
        for _ in 0..12 {
            assert!(mg.propose(&hist_5g, 16, |_| false).is_empty(), "12-token MoE cooldown active");
        }
        assert!(mg.propose(&hist_5g, 16, |_| false).starts_with(&[30, 31, 32, 33, 34]));
    }
}
