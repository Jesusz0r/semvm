//! Rejection-Mass (`R_t`) Backtracking & Entropy-Guided Semantic Search Engine.
//!
//! Core mathematical signals at decoding step `t`:
//! - Semantic Friction (Rejection Mass): `R_t = 1 - sum_{v in M_t} p_t(v)`
//! - Constrained Entropy: `H_t = -sum_{v in M_t} p~_t(v) ln p~_t(v)`
//! - True base-model path score identity:
//!     `sum_t ln p_t(y_t) = sum_t (ln p~_t(y_t) + ln(1 - R_t))`
//!
//! High `H_t` records a lightweight checkpoint `(step, vm_snapshot, alt_tokens)`.
//! Dead ends (`M_t = empty`) or sustained high semantic friction (`R_t > threshold`)
//! trigger automatic rewind to the highest-scoring unexplored checkpoint, escaping
//! garden paths without regenerating from scratch.

use crate::effects::{DefCache, VerifyRecord};
use crate::trie::{TokenMask, TokenTrie};
use crate::vm::{
    MaskConfig, MaskEngine, MaskTelemetry, SemanticDecision, SemanticVM, VmCapabilities,
};

#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    pub temperature: f32,
    /// Minimum constrained entropy `H_t` (nats) to save a branching checkpoint.
    pub entropy_checkpoint_threshold: f32,
    /// Single-step friction `R_t` considered "high friction" (model fighting the VM).
    pub friction_step_threshold: f32,
    /// Cumulative friction penalty `sum(-ln(1 - R_t))` since last checkpoint that
    /// triggers automatic backtracking to escape a garden path.
    pub friction_budget_before_backtrack: f32,
    /// Maximum alternative valid tokens stored per checkpoint.
    pub max_alternatives_per_checkpoint: usize,
    /// Maximum total mid-generation backtracks allowed per generation.
    pub max_backtracks: usize,
    /// Maximum number of stored checkpoints on the stack.
    pub max_checkpoints: usize,
    pub max_steps: usize,
    pub mask_config: MaskConfig,
    /// Relay T1.2: when true, each step additionally classifies the current
    /// slot on a scratch mask (exact slots only) and counts would-be forced
    /// steps. Measurement only: decisions are never changed by observing.
    pub observe_semantic_decisions: bool,
    /// Relay T1.3: when true, certified `ForcedToken` steps may skip the
    /// `lm_head` evaluation entirely (see `plan_forced_burst`). Still gated
    /// by the friction-backtracking check in the controller: policies that
    /// need the discarded probability mass never skip.
    pub skip_head_for_forced: bool,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            entropy_checkpoint_threshold: 0.35,
            friction_step_threshold: 0.85,
            friction_budget_before_backtrack: 4.5,
            max_alternatives_per_checkpoint: 3,
            max_backtracks: 6,
            max_checkpoints: 16,
            max_steps: 256,
            mask_config: MaskConfig::default(),
            observe_semantic_decisions: false,
            skip_head_for_forced: false,
        }
    }
}

#[derive(Debug, Clone)]
struct Checkpoint<V: SemanticVM> {
    /// Sequence length BEFORE emitting the branched token (KV cache rewind target).
    step: usize,
    vm_snapshot: V,
    cumulative_base_logprob: f32,
    /// Remaining unexplored `(token_id, base_logprob, constrained_prob)` sorted best-first.
    alternatives: Vec<(u32, f32, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BacktrackReason {
    DeadEnd,
    HighSemanticFriction,
    ContractFailed,
}

#[derive(Debug, Clone)]
pub enum StepDecision {
    /// Emit `token_id` and continue decoding forward.
    Emit {
        token_id: u32,
        base_logprob: f32,
        friction_r: f32,
        entropy_h: f32,
        telemetry: MaskTelemetry,
    },
    /// Rewind KV cache to `rewind_to_step`, replace the tail starting with `next_token_id`.
    Backtrack {
        rewind_to_step: usize,
        next_token_id: u32,
        reason: BacktrackReason,
        friction_r: f32,
    },
    /// Decoding reached valid EOS (`vm.is_complete()`).
    Finish {
        eos_token_id: u32,
        total_base_logprob: f32,
        avg_friction: f32,
        backtracks: usize,
    },
    /// Exhausted steps or dead end with no remaining checkpoints.
    Failed { reason: String },
}

#[derive(Debug, Clone, Default)]
pub struct SearchStats {
    pub steps_executed: usize,
    pub tier1_hits: usize,
    pub tier2_fallbacks: usize,
    pub backtracks: usize,
    pub checkpoints_created: usize,
    pub sum_friction: f32,
    pub max_friction: f32,
    // Relay T0 instrumentation (docs/RELAY-APLICADO-A-SEMVM.md §8, entrega 0):
    // counters over Tier-2 mask evaluations only. Tier-1 masks are speculative
    // subsets of the top-K and are deliberately NOT counted here, so a singleton
    // Tier-2 mask is never confused with an exhaustive frontier. One event is
    // recorded per `compute_tier2_mask` call whose result drives a decision
    // (`step_logits`, `step_topk_gpu` fallback, `prepare_sparse_mask`).
    pub tier2_mask_steps: usize,
    pub mask_singleton_steps: usize,
    pub mask_empty_steps: usize,
    pub mask_total_len: usize,
    pub mask_max_len: usize,
    pub exact_slot_steps: usize,
    // Relay T1.2 observation counters (only move when
    // `SearchConfig.observe_semantic_decisions` is enabled).
    pub obs_steps: usize,
    pub obs_forced_steps: usize,
    pub obs_impossible_steps: usize,
    pub obs_forced_current_streak: usize,
    pub obs_forced_max_streak: usize,
    // Relay T1.3: head evaluations avoided on certified forced steps.
    pub forced_accepted_steps: usize,
    pub forced_burst_tokens: usize,
}

/// Relay T1.3: a certified run of forced tokens planned on a controller clone.
/// `ends_with_forced_eos` means the token after `tokens` is a forced EOS
/// finish (never materialized into the backbone / emitted stream).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForcedBurst {
    pub tokens: Vec<u32>,
    pub ends_with_forced_eos: bool,
}

#[derive(Clone)]
pub struct SearchController<V: SemanticVM> {
    pub vm: V,
    pub config: SearchConfig,
    mask_engine: MaskEngine,
    mask: TokenMask,
    /// Scratch mask for observation/planning; never aliases `mask` so
    /// observing cannot perturb the operative decision mask.
    obs_mask: TokenMask,
    emitted_tokens: Vec<u32>,
    checkpoints: Vec<Checkpoint<V>>,
    cumulative_base_logprob: f32,
    friction_since_checkpoint: f32,
    /// When true, mid-generation friction backtracking is active.
    /// EGTS can keep Candidate 1 greedy-first and activate friction escape after rejection.
    pub friction_backtrack_enabled: bool,
    /// Blood-inspired definition-addressed verification cache (sub-microsecond candidate memoization).
    pub def_cache: DefCache,
    pub stats: SearchStats,
}

impl<V: SemanticVM> SearchController<V> {
    pub fn new(vm: V, vocab_size: usize, config: SearchConfig) -> Self {
        let mask_engine = MaskEngine::new(config.mask_config);
        Self {
            vm,
            config,
            mask_engine,
            mask: TokenMask::new(vocab_size),
            obs_mask: TokenMask::new(vocab_size),
            emitted_tokens: Vec::with_capacity(config.max_steps),
            checkpoints: Vec::with_capacity(config.max_checkpoints),
            cumulative_base_logprob: 0.0,
            friction_since_checkpoint: 0.0,
            friction_backtrack_enabled: config.max_backtracks > 0,
            def_cache: DefCache::new(1024),
            stats: SearchStats::default(),
        }
    }

    /// Definition-addressed cached candidate verification for EGTS loops.
    /// T0: record one Tier-2 mask evaluation from the operative `self.mask`.
    fn note_tier2_mask(&mut self) {
        let len = self.mask.len();
        self.stats.tier2_mask_steps += 1;
        if self.vm.is_exact_sparse_slot() {
            self.stats.exact_slot_steps += 1;
        }
        match len {
            0 => self.stats.mask_empty_steps += 1,
            1 => self.stats.mask_singleton_steps += 1,
            _ => {}
        }
        self.stats.mask_total_len += len;
        if len > self.stats.mask_max_len {
            self.stats.mask_max_len = len;
        }
    }

    /// Relay §2 planner (v1 certification rule, shared by T1.2 observation
    /// and T1.3 head-skipping): a slot is certified only when the VM declares
    /// the `EXACT_FRONTIER` capability (T6: single contract, also gating
    /// `prepare_sparse_mask`). The
    /// Tier-2 mask is then computed on the scratch `obs_mask` (the operative
    /// mask and VM state are untouched) and classified as a complete set.
    /// Tier2 == slow-oracle equality on such slots is pinned by T1.1 tests
    /// for TypedPipeVM/SqlVM representative cursors; slots the VM does not
    /// declare exact (e.g. TypedPipe `AfterValue`, SqlVM `WhereRhs`) always
    /// classify as `Unrestricted` here.
    pub fn plan_semantic_decision(&mut self, trie: &TokenTrie) -> SemanticDecision {
        if !self.vm.capabilities().contains(VmCapabilities::EXACT_FRONTIER) {
            return SemanticDecision::Unrestricted;
        }
        let _ = self
            .mask_engine
            .compute_tier2_mask(&self.vm, trie, &mut self.obs_mask);
        SemanticDecision::from_exact_set(self.obs_mask.allowed_ids())
    }

    /// T1.2: when observation is enabled, classify the current slot and update
    /// forced-streak counters. Never mutates the VM or the operative mask.
    fn observe_current(&mut self, trie: &TokenTrie) {
        if !self.config.observe_semantic_decisions {
            return;
        }
        self.stats.obs_steps += 1;
        match self.plan_semantic_decision(trie) {
            SemanticDecision::ForcedToken(_) => {
                self.stats.obs_forced_steps += 1;
                self.stats.obs_forced_current_streak += 1;
                if self.stats.obs_forced_current_streak > self.stats.obs_forced_max_streak {
                    self.stats.obs_forced_max_streak = self.stats.obs_forced_current_streak;
                }
            }
            SemanticDecision::Impossible => {
                self.stats.obs_impossible_steps += 1;
                self.stats.obs_forced_current_streak = 0;
            }
            _ => {
                self.stats.obs_forced_current_streak = 0;
            }
        }
    }

    /// Relay T1.3 gates shared by single-step and burst planning. Fail-closed:
    /// any gate closed means "use the conventional logits path".
    fn forced_skip_allowed(&self) -> bool {
        self.config.skip_head_for_forced
            && !self.friction_backtrack_enabled
            && self.emitted_tokens.len() < self.config.max_steps
    }

    /// Accept one certified forced token without any logits input. Mirrors the
    /// `decide_from_candidates` observable effects for a singleton candidate
    /// set: EOS -> `Finish` (token never emitted), otherwise advance the VM,
    /// append to `emitted_tokens`, return `Emit`. Unknown base log-prob (no
    /// head was evaluated) is recorded as `0.0`; callers must not enable this
    /// when accumulated log-probs or friction mass drive the search (gated by
    /// `forced_skip_allowed`).
    pub fn accept_forced(&mut self, token_id: u32, trie: &TokenTrie) -> StepDecision {
        if self.emitted_tokens.len() >= self.config.max_steps {
            return StepDecision::Failed {
                reason: "max_steps reached before valid program completion".into(),
            };
        }
        self.stats.steps_executed += 1;
        if token_id == trie.eos_token_id() {
            if !self.vm.is_complete() {
                return StepDecision::Failed {
                    reason: "forced EOS rejected: VM is not complete".into(),
                };
            }
            self.stats.forced_accepted_steps += 1;
            let avg_friction = if self.stats.steps_executed > 0 {
                self.stats.sum_friction / self.stats.steps_executed as f32
            } else {
                0.0
            };
            return StepDecision::Finish {
                eos_token_id: token_id,
                total_base_logprob: self.cumulative_base_logprob,
                avg_friction,
                backtracks: self.stats.backtracks,
            };
        }
        let bytes = trie.token_bytes(token_id);
        if bytes.is_empty() {
            return StepDecision::Failed {
                reason: format!("forced token {} has empty bytes", token_id),
            };
        }
        if let Err(e) = self.vm.advance_bytes(bytes) {
            return StepDecision::Failed {
                reason: format!("VM advance invariant violated on forced token {}: {}", token_id, e),
            };
        }
        self.emitted_tokens.push(token_id);
        self.stats.forced_accepted_steps += 1;
        StepDecision::Emit {
            token_id,
            base_logprob: 0.0,
            friction_r: 0.0,
            entropy_h: 0.0,
            telemetry: MaskTelemetry::default(),
        }
    }

    /// Single certified forced step, or `None` when any gate is closed or the
    /// current slot is not a certified singleton. Counts as one observed step
    /// when observation is enabled (exactly like the logits entry points).
    pub fn try_forced_step(&mut self, trie: &TokenTrie) -> Option<StepDecision> {
        if !self.forced_skip_allowed() {
            return None;
        }
        self.observe_current(trie);
        match self.plan_semantic_decision(trie) {
            SemanticDecision::ForcedToken(k) => Some(self.accept_forced(k, trie)),
            _ => None,
        }
    }

    /// Plan a certified forced burst on a clone of this controller (Relay §2
    /// paso 4): repeatedly accept forced tokens on the probe until a
    /// non-forced slot, the step/burst budget, or a forced EOS. The real
    /// controller is untouched; call `commit_forced_burst` only AFTER the
    /// backbone has materialized `tokens` successfully. Returns `None` when
    /// no certified step exists (caller uses the conventional path).
    pub fn plan_forced_burst(&mut self, trie: &TokenTrie, max_tokens: usize) -> Option<ForcedBurst> {
        if !self.forced_skip_allowed() {
            return None;
        }
        let mut probe = self.clone();
        let mut tokens: Vec<u32> = Vec::new();
        let mut ends_with_forced_eos = false;
        loop {
            if probe.emitted_tokens.len() >= probe.config.max_steps {
                break;
            }
            match probe.plan_semantic_decision(trie) {
                SemanticDecision::ForcedToken(k) if k == trie.eos_token_id() => {
                    if probe.vm.is_complete() {
                        ends_with_forced_eos = true;
                    }
                    break;
                }
                SemanticDecision::ForcedToken(k) => {
                    if tokens.len() >= max_tokens {
                        break;
                    }
                    match probe.accept_forced(k, trie) {
                        StepDecision::Emit { .. } => tokens.push(k),
                        // Invariant broke on the probe: fail closed to logits path.
                        _ => return None,
                    }
                }
                _ => break,
            }
        }
        if tokens.is_empty() && !ends_with_forced_eos {
            return None;
        }
        Some(ForcedBurst {
            tokens,
            ends_with_forced_eos,
        })
    }

    /// Commit a previously planned burst after backbone success. Re-verifies
    /// every token against the live controller (divergence -> `Failed`),
    /// replays `accept_forced`, and returns the last `Emit` (or `Finish` for
    /// a forced-EOS burst). Partial-cancellation recovery is the caller's
    /// responsibility: on backbone error the burst must NOT be committed
    /// (Relay §2 paso 5; recurrent state is not restored by `kv_rewind`).
    pub fn commit_forced_burst(&mut self, burst: &ForcedBurst, trie: &TokenTrie) -> StepDecision {
        let mut last: Option<StepDecision> = None;
        for &tok in &burst.tokens {
            if self.plan_semantic_decision(trie) != SemanticDecision::ForcedToken(tok) {
                return StepDecision::Failed {
                    reason: format!("forced burst diverged at token {}", tok),
                };
            }
            match self.accept_forced(tok, trie) {
                d @ StepDecision::Emit { .. } => {
                    self.stats.forced_burst_tokens += 1;
                    last = Some(d);
                }
                other => return other,
            }
        }
        if burst.ends_with_forced_eos {
            let eos = trie.eos_token_id();
            if self.plan_semantic_decision(trie) != SemanticDecision::ForcedToken(eos) {
                return StepDecision::Failed {
                    reason: "forced burst diverged at EOS".into(),
                };
            }
            return self.accept_forced(eos, trie);
        }
        match last {
            Some(d) => d,
            None => StepDecision::Failed {
                reason: "empty forced burst".into(),
            },
        }
    }

    pub fn verify_candidate_cached<F>(&mut self, canonical_def: &str, check: F) -> VerifyRecord
    where
        F: FnOnce() -> Result<(), String>,
    {
        self.def_cache.verify_or_insert(canonical_def, check)
    }

    pub fn emitted_tokens(&self) -> &[u32] {
        &self.emitted_tokens
    }

    /// Process raw float32 logits `[vocab_size]` from the LLM and decide next token or backtrack.
    pub fn step_logits(&mut self, logits: &[f32], trie: &TokenTrie) -> StepDecision {
        if self.emitted_tokens.len() >= self.config.max_steps {
            return StepDecision::Failed {
                reason: "max_steps reached before valid program completion".into(),
            };
        }
        self.observe_current(trie);

        let inv_temp = if self.config.temperature > 1e-5 {
            1.0 / self.config.temperature
        } else {
            1.0
        };

        // 1. Numerically stable log-partition + top-K extraction in a single pass.
        let mut max_logit = f32::NEG_INFINITY;
        for &z in logits {
            let s = z * inv_temp;
            if s > max_logit {
                max_logit = s;
            }
        }

        let k = self.config.mask_config.speculative_top_k.max(16);
        let mut top_k: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        let mut sum_exp = 0.0f64;

        for (i, &z) in logits.iter().enumerate() {
            let shifted = (z * inv_temp - max_logit) as f64;
            let e = shifted.exp();
            sum_exp += e;
            let e32 = e as f32;
            if top_k.len() < k || e32 > top_k[top_k.len() - 1].1 {
                let pos = top_k
                    .iter()
                    .position(|&(_, v)| e32 > v)
                    .unwrap_or(top_k.len());
                top_k.insert(pos, (i as u32, e32));
                if top_k.len() > k {
                    top_k.pop();
                }
            }
        }
        let log_z = max_logit as f64 + sum_exp.ln();
        let inv_sum_exp = (1.0 / sum_exp) as f32;
        for (_, v) in &mut top_k {
            *v *= inv_sum_exp;
        }

        // 2. Two-tier semantic masking: Tier-1 speculative top-K -> Tier-2 exact Trie projection.
        let telemetry = if let Some(t1) =
            self.mask_engine
                .try_tier1_top_k(&self.vm, trie, &top_k, &mut self.mask)
        {
            self.stats.tier1_hits += 1;
            t1
        } else {
            self.stats.tier2_fallbacks += 1;
            let t2 = self
                .mask_engine
                .compute_tier2_mask(&self.vm, trie, &mut self.mask);
            self.note_tier2_mask();
            t2
        };

        let mut candidates: Vec<(u32, f32, f64)> = Vec::with_capacity(self.mask.len().min(64));
        for &tok_id in self.mask.allowed_ids() {
            let z = logits[tok_id as usize] * inv_temp;
            let base_lp = (z as f64 - log_z) as f32;
            let p = (base_lp as f64).exp();
            candidates.push((tok_id, base_lp, p));
        }

        self.decide_from_candidates(candidates, telemetry, trie)
    }

    /// Zero-Copy GPU Fast-Path (Tier-1): accepts only the top-K `(token_id, scaled_logit)`
    /// pairs and scalar `log_z = logsumexp(logits / temp)` computed on GPU (516 bytes vs 606 KB!).
    ///
    /// Returns `Some(StepDecision)` on Tier-1 hit (~88% of steps, < 10 us!).
    /// Returns `None` on Tier-2 fallback after populating `self.mask` with the exact valid
    /// `allowed_ids` so the caller can fetch ONLY `logits[allowed_ids]` on GPU and invoke
    /// `step_with_masked_logits`.
    pub fn step_topk_gpu(
        &mut self,
        top_ids: &[u32],
        top_scaled_logits: &[f32],
        log_z: f64,
        trie: &TokenTrie,
    ) -> Option<StepDecision> {
        if self.emitted_tokens.len() >= self.config.max_steps {
            return Some(StepDecision::Failed {
                reason: "max_steps reached before valid program completion".into(),
            });
        }
        self.observe_current(trie);

        let n = top_ids.len().min(top_scaled_logits.len());
        let mut top_k: Vec<(u32, f32)> = Vec::with_capacity(n);
        for i in 0..n {
            let p = ((top_scaled_logits[i] as f64 - log_z).exp()) as f32;
            top_k.push((top_ids[i], p));
        }

        if let Some(t1) = self
            .mask_engine
            .try_tier1_top_k(&self.vm, trie, &top_k, &mut self.mask)
        {
            self.stats.tier1_hits += 1;
            let mut candidates: Vec<(u32, f32, f64)> = Vec::with_capacity(self.mask.len());
            for i in 0..n {
                let tid = top_ids[i];
                if self.mask.contains(tid) {
                    let base_lp = (top_scaled_logits[i] as f64 - log_z) as f32;
                    let p = (base_lp as f64).exp();
                    candidates.push((tid, base_lp, p));
                }
            }
            return Some(self.decide_from_candidates(candidates, t1, trie));
        }

        // Tier-2 fallback: compute exact mask in ~4 us and let GPU gather ONLY `allowed_ids`!
        self.stats.tier2_fallbacks += 1;
        let _ = self
            .mask_engine
            .compute_tier2_mask(&self.vm, trie, &mut self.mask);
        self.note_tier2_mask();
        None
    }

    /// Borrow the exact Tier-2 allowed token IDs computed by the last `step_topk_gpu` fallback.
    #[inline]
    pub fn current_allowed_ids(&self) -> &[u32] {
        self.mask.allowed_ids()
    }

    /// Complete a Tier-2 step given ONLY the scaled logits corresponding to `current_allowed_ids()`.
    pub fn step_with_masked_logits(
        &mut self,
        masked_scaled_logits: &[f32],
        log_z: f64,
        trie: &TokenTrie,
    ) -> StepDecision {
        let allowed = self.mask.allowed_ids();
        let n = allowed.len().min(masked_scaled_logits.len());
        let mut candidates: Vec<(u32, f32, f64)> = Vec::with_capacity(n);
        for i in 0..n {
            let base_lp = (masked_scaled_logits[i] as f64 - log_z) as f32;
            let p = (base_lp as f64).exp();
            candidates.push((allowed[i], base_lp, p));
        }
        let telemetry = MaskTelemetry {
            used_tier1_fastpath: false,
            valid_token_count: allowed.len(),
            overshoot_probes: 0,
            frontier_symbols: 0,
        };
        self.decide_from_candidates(candidates, telemetry, trie)
    }

    /// Co-Design L1 x L3: Precompute the exact semantic mask in ~3 us BEFORE running `lm_head`.
    /// Returns `|allowed_ids|`. If `<= max_sparse` (e.g. 4096), caller skips dense 122 MB `lm_head`
    /// completely and runs Metal `sparse_lm_head_q4` ONLY on `current_allowed_ids()`!
    pub fn prepare_sparse_mask(&mut self, trie: &TokenTrie) -> usize {
        if self.emitted_tokens.len() >= self.config.max_steps
            || !self.vm.capabilities().contains(VmCapabilities::EXACT_FRONTIER)
        {
            self.mask.clear();
            return 0;
        }
        let _ = self
            .mask_engine
            .compute_tier2_mask(&self.vm, trie, &mut self.mask);
        self.note_tier2_mask();
        self.mask.len()
    }

    /// Step directly from raw unscaled logits returned by Metal `sparse_lm_head_q4` over
    /// `current_allowed_ids()` — NEVER computing or touching the other 151,900 vocab logits!
    pub fn step_sparse_head(&mut self, raw_sparse_logits: &[f32], trie: &TokenTrie) -> StepDecision {
        if self.emitted_tokens.len() >= self.config.max_steps {
            return StepDecision::Failed {
                reason: "max_steps reached before valid program completion".into(),
            };
        }
        self.observe_current(trie);
        let allowed = self.mask.allowed_ids();
        let n = allowed.len().min(raw_sparse_logits.len());
        if n == 0 {
            return self.try_backtrack(trie, BacktrackReason::DeadEnd, 1.0);
        }
        let inv_temp = if self.config.temperature > 1e-5 {
            1.0 / self.config.temperature
        } else {
            1.0
        };
        let mut max_s = f32::NEG_INFINITY;
        for &z in &raw_sparse_logits[..n] {
            let s = z * inv_temp;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_exp = 0.0f64;
        for &z in &raw_sparse_logits[..n] {
            sum_exp += ((z * inv_temp - max_s) as f64).exp();
        }
        let log_z = max_s as f64 + sum_exp.ln();

        let mut candidates: Vec<(u32, f32, f64)> = Vec::with_capacity(n);
        for i in 0..n {
            let base_lp = ((raw_sparse_logits[i] * inv_temp) as f64 - log_z) as f32;
            let p = (base_lp as f64).exp();
            candidates.push((allowed[i], base_lp, p));
        }
        let telemetry = MaskTelemetry {
            used_tier1_fastpath: true,
            valid_token_count: n,
            overshoot_probes: 0,
            frontier_symbols: 0,
        };
        self.decide_from_candidates(candidates, telemetry, trie)
    }

    /// Zero-Draft-Model Semantic Speculative Burst Drafter!
    /// Recursively chains `vm.draft_semantic_hint()` + `trie.greedy_encode()` on a cloned VM
    /// to propose up to `max_tokens` 100%-semantically-valid tokens in ~15 us for ONE parallel
    /// verification pass on Apple M4 GPU (100% lossless exact equivalence!).
    pub fn draft_semantic_burst(&self, trie: &TokenTrie, max_tokens: usize) -> Vec<u32> {
        let mut probe = self.vm.clone();
        let mut out = Vec::with_capacity(max_tokens);
        while out.len() < max_tokens {
            if probe.is_complete() {
                break;
            }
            let Some(hint) = probe.draft_semantic_hint() else {
                break;
            };
            let toks = trie.greedy_encode(hint.as_bytes(), max_tokens - out.len());
            if toks.is_empty() {
                break;
            }
            let mut progressed = false;
            for tid in toks {
                let b = trie.token_bytes(tid);
                if !b.is_empty() && probe.advance_bytes(b).is_ok() {
                    out.push(tid);
                    progressed = true;
                    if out.len() >= max_tokens {
                        break;
                    }
                } else {
                    break;
                }
            }
            if !progressed {
                break;
            }
        }
        out
    }

    fn decide_from_candidates(
        &mut self,
        mut candidates: Vec<(u32, f32, f64)>,
        telemetry: MaskTelemetry,
        trie: &TokenTrie,
    ) -> StepDecision {
        self.stats.steps_executed += 1;

        // Dead end check -> backtrack immediately if possible.
        if candidates.is_empty() {
            return self.try_backtrack(trie, BacktrackReason::DeadEnd, 1.0);
        }

        let mut valid_mass = 0.0f64;
        for &(_, _, p) in &candidates {
            valid_mass += p;
        }

        let friction_r = (1.0 - valid_mass).clamp(0.0, 1.0) as f32;
        self.stats.sum_friction += friction_r;
        if friction_r > self.stats.max_friction {
            self.stats.max_friction = friction_r;
        }

        // Constrained entropy H_t over valid tokens.
        let mut entropy_h = 0.0f64;
        if valid_mass > 1e-30 {
            for &(_, _, p) in &candidates {
                let p_tilde = p / valid_mass;
                if p_tilde > 1e-12 {
                    entropy_h -= p_tilde * p_tilde.ln();
                }
            }
        }
        let entropy_h = entropy_h as f32;

        // Sort valid candidates by descending base log-prob.
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1));

        let is_sem_slot = self.vm.is_semantic_choice();

        // Friction-triggered backtracking check (ONLY on genuine semantic slots).
        if is_sem_slot && friction_r >= self.config.friction_step_threshold {
            let penalty = -((1.0 - friction_r).max(1e-6)).ln();
            self.friction_since_checkpoint += penalty;
        } else if is_sem_slot {
            self.friction_since_checkpoint *= 0.7;
        }

        if self.friction_backtrack_enabled
            && is_sem_slot
            && self.friction_since_checkpoint >= self.config.friction_budget_before_backtrack
            && self.stats.backtracks < self.config.max_backtracks
            && !self.checkpoints.is_empty()
        {
            return self.try_backtrack(trie, BacktrackReason::HighSemanticFriction, friction_r);
        }

        // Pick best valid token; record unexplored alternatives ONLY at semantic slots.
        let (best_tok, best_lp, _) = candidates[0];

        if is_sem_slot && entropy_h >= self.config.entropy_checkpoint_threshold && candidates.len() > 1
        {
            let mut alts = Vec::new();
            let best_trimmed = trie.token_bytes(best_tok).trim_ascii();
            for &(tid, lp, p) in candidates.iter().skip(1) {
                if alts.len() >= self.config.max_alternatives_per_checkpoint {
                    break;
                }
                let alt_bytes = trie.token_bytes(tid);
                let alt_trimmed = alt_bytes.trim_ascii();
                if alt_trimmed.is_empty() || alt_trimmed == best_trimmed {
                    continue;
                }
                let p_tilde = if valid_mass > 1e-30 {
                    (p / valid_mass) as f32
                } else {
                    0.0
                };
                if p_tilde >= 0.08 {
                    alts.push((tid, lp, p_tilde));
                }
            }
            if !alts.is_empty() {
                if self.checkpoints.len() >= self.config.max_checkpoints {
                    self.checkpoints.remove(0);
                }
                self.checkpoints.push(Checkpoint {
                    step: self.emitted_tokens.len(),
                    vm_snapshot: self.vm.clone(),
                    cumulative_base_logprob: self.cumulative_base_logprob,
                    alternatives: alts,
                });
                self.stats.checkpoints_created += 1;
            }
        }

        // Commit best token (or finish on EOS).
        if best_tok == trie.eos_token_id() && self.vm.is_complete() {
            let avg_friction = if self.stats.steps_executed > 0 {
                self.stats.sum_friction / self.stats.steps_executed as f32
            } else {
                0.0
            };
            return StepDecision::Finish {
                eos_token_id: best_tok,
                total_base_logprob: self.cumulative_base_logprob + best_lp,
                avg_friction,
                backtracks: self.stats.backtracks,
            };
        }

        let bytes = trie.token_bytes(best_tok);
        if let Err(e) = self.vm.advance_bytes(bytes) {
            return StepDecision::Failed {
                reason: format!("VM advance invariant violated on token {}: {}", best_tok, e),
            };
        }

        self.emitted_tokens.push(best_tok);
        self.cumulative_base_logprob += best_lp;

        StepDecision::Emit {
            token_id: best_tok,
            base_logprob: best_lp,
            friction_r,
            entropy_h,
            telemetry,
        }
    }

    /// Reject the completed (or stuck) candidate after an external runtime contract/example
    /// check failed, rewinding best-first to the highest-scoring unexplored ancestor checkpoint.
    pub fn reject_candidate(&mut self, trie: &TokenTrie) -> StepDecision {
        // Once Candidate 1 is rejected, enable mid-generation friction escape for subsequent
        // fallback branches so they can escape loops cleanly.
        self.friction_backtrack_enabled = true;
        self.try_backtrack(trie, BacktrackReason::ContractFailed, 0.0)
    }

    fn try_backtrack(
        &mut self,
        trie: &TokenTrie,
        reason: BacktrackReason,
        friction_r: f32,
    ) -> StepDecision {
        // Keep mid-generation friction backtracks strictly bounded by `max_backtracks`,
        // while allowing EGTS `ContractFailed` rejections to always use remaining checkpoints!
        if reason != BacktrackReason::ContractFailed
            && self.stats.backtracks >= self.config.max_backtracks
        {
            return StepDecision::Failed {
                reason: format!("backtrack budget ({}) exhausted", self.config.max_backtracks),
            };
        }

        // Best-first selection for ContractFailed (pick the unexplored ancestor branch with
        // highest base-model log-prob); LIFO for mid-generation DeadEnd/HighFriction.
        while !self.checkpoints.is_empty() {
            let pick_idx = if reason == BacktrackReason::ContractFailed {
                self.checkpoints
                    .iter()
                    .enumerate()
                    .filter(|(_, cp)| !cp.alternatives.is_empty())
                    .max_by(|(_, a), (_, b)| {
                        let sa = a.cumulative_base_logprob + a.alternatives[0].1;
                        let sb = b.cumulative_base_logprob + b.alternatives[0].1;
                        sa.total_cmp(&sb)
                    })
                    .map(|(i, _)| i)
            } else {
                Some(self.checkpoints.len() - 1)
            };

            let Some(idx) = pick_idx else {
                self.checkpoints.clear();
                break;
            };
            let mut cp = self.checkpoints.remove(idx);
            if cp.alternatives.is_empty() {
                continue;
            }
            let (next_tok, next_lp, _) = cp.alternatives.remove(0);
            let rewind_step = cp.step;
            debug_assert!(rewind_step <= self.emitted_tokens.len());
            let mut next_vm = cp.vm_snapshot.clone();
            let next_bytes = trie.token_bytes(next_tok);
            if next_tok != trie.eos_token_id() && next_vm.advance_bytes(next_bytes).is_err() {
                if !cp.alternatives.is_empty() {
                    self.checkpoints.push(cp);
                }
                continue;
            }

            // CRITICAL INVARIANT: prune all checkpoints deeper than `rewind_step` from the
            // abandoned branch so every live checkpoint remains a strict prefix of `emitted_tokens`
            // and of the KV cache. Prevents cross-branch token splicing!
            self.checkpoints.retain(|other| other.step < rewind_step);

            if !cp.alternatives.is_empty() {
                self.checkpoints.push(cp.clone());
            }

            self.vm = next_vm;
            self.emitted_tokens.truncate(rewind_step);
            self.emitted_tokens.push(next_tok);
            self.cumulative_base_logprob = cp.cumulative_base_logprob + next_lp;
            self.friction_since_checkpoint = 0.0;
            self.stats.backtracks += 1;

            return StepDecision::Backtrack {
                rewind_to_step: rewind_step,
                next_token_id: next_tok,
                reason,
                friction_r,
            };
        }

        StepDecision::Failed {
            reason: format!("dead end ({:?}) with no remaining checkpoints", reason),
        }
    }
}
