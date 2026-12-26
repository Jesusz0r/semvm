//! Core `SemanticVM` trait and Two-Tier (Speculative Top-K + Trie Projection) Mask Engine.

use crate::trie::{TokenMask, TokenTrie};

/// Open-ended lexical classes that a VM may permit at the current cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenClass {
    Whitespace,
    NewIdentStart,
    WsIdentStart,
    NewIdentCont,
    IntLiteral,
    FloatLiteralStart,
    FloatLiteralCont,
    StringBody,
    StringClose,
}

/// Exact valid semantic frontier emitted by a `SemanticVM` at its current state.
#[derive(Debug, Clone, Default)]
pub struct SemanticFrontier {
    /// Exact remaining byte sequences valid from the current cursor.
    /// Already sliced past any partial prefix currently being typed.
    pub exact_completions: Vec<String>,
    /// Whether optional leading whitespace (` `, `\n`, `\t`) is allowed before completions.
    pub allow_leading_ws: bool,
    /// Open-ended lexical classes allowed right now.
    pub open_classes: Vec<OpenClass>,
    /// Whether EOS is semantically valid at the current state.
    pub allow_eos: bool,
    /// Whether to inspect bounded trie descendants after exact completions to allow
    /// BPE overshoot tokens (e.g., `"user."`, `"name,"`, `"true);"`).
    pub check_overshoot: bool,
}

/// Pluggable Semantic Virtual Machine interface.
///
/// Any domain-specific semantic validator (bidirectional type-checker, SQL schema resolver,
/// stateful planner, contract checker) implements this trait to plug directly into
/// `semvm`'s sub-millisecond trie masking and `R_t`-backtracking search engine.
pub trait SemanticVM: Clone {
    /// Advance the VM state by feeding raw bytes (typically one BPE token).
    /// Must leave the VM unchanged or callers will operate on a cloned probe.
    fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), String>;

    /// Non-mutating validity check for a candidate token's bytes.
    #[inline]
    fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut probe = self.clone();
        probe.advance_bytes(bytes).is_ok()
    }

    /// Compute the exact valid semantic frontier from the current cursor.
    fn frontier(&self) -> SemanticFrontier;

    /// True iff the current state is a complete, semantically sound artifact.
    fn is_complete(&self) -> bool;

    /// True iff the current cursor is at a genuine semantic decision point (choosing a
    /// variable, struct field, function, or type) rather than a forced syntactic delimiter
    /// (`;`, `:`, `=`, `,`, `)`). Used so `R_t` friction and branching checkpoints ignore
    /// harmless punctuation misses (like forgetting a semicolon).
    fn is_semantic_choice(&self) -> bool {
        true
    }

    /// True iff `frontier()` + `TokenTrie` projection is guaranteed 100% exhaustive
    /// (closed finite slot with no multi-token compound BPE surprises), making it safe
    /// to skip dense `lm_head` completely via Metal `sparse_lm_head_q4` with ZERO accuracy loss.
    fn is_exact_sparse_slot(&self) -> bool {
        false
    }

    /// Optional progress score in `[0.0, 1.0]` used to break ties between branches.
    fn progress_score(&self) -> f32 {
        if self.is_complete() {
            1.0
        } else {
            0.0
        }
    }

    /// Zero-Draft-Model Semantic Speculative Drafter!
    /// Proposes a short, 100%-semantically-valid byte continuation string from the current
    /// VM state (forced punctuation, unique field/variable chains, `else {`, closing delimiters,
    /// or `return <latest_goal_var>;`) for parallel multi-token verification on GPU.
    /// Returns `None` when the current slot is genuinely open-ended.
    fn draft_semantic_hint(&self) -> Option<String> {
        None
    }
}

/// Configuration for the Two-Tier Mask Engine.
#[derive(Debug, Clone, Copy)]
pub struct MaskConfig {
    /// Number of top-logit tokens probed speculatively in Tier-1 before running Trie projection.
    pub speculative_top_k: usize,
    /// If Tier-1 finds valid tokens covering at least this fraction of top-K probability mass
    /// AND at least `min_tier1_valid` valid tokens, skip full Tier-2 projection (fast path).
    pub tier1_mass_threshold: f32,
    pub min_tier1_valid: usize,
    /// Maximum additional bytes explored under a terminal trie node for BPE overshoot tokens.
    pub overshoot_max_depth: usize,
    /// Maximum overshoot tokens checked per exact completion string.
    pub overshoot_max_tokens: usize,
}

impl Default for MaskConfig {
    fn default() -> Self {
        Self {
            speculative_top_k: 32,
            tier1_mass_threshold: 0.92,
            min_tier1_valid: 1,
            overshoot_max_depth: 8,
            overshoot_max_tokens: 32,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MaskTelemetry {
    pub used_tier1_fastpath: bool,
    pub valid_token_count: usize,
    pub overshoot_probes: usize,
    pub frontier_symbols: usize,
}

/// Projects a `SemanticVM`'s live frontier onto a `TokenTrie` in sub-millisecond time.
pub struct MaskEngine {
    pub config: MaskConfig,
}

impl MaskEngine {
    pub fn new(config: MaskConfig) -> Self {
        Self { config }
    }

    /// Tier-1 fast path: verify only a pre-selected slice of `(token_id, prob)` top-K candidates.
    ///
    /// Returns `Some(telemetry)` if Tier-1 accepted enough valid probability mass to skip Tier-2.
    pub fn try_tier1_top_k<V: SemanticVM>(
        &self,
        vm: &V,
        trie: &TokenTrie,
        top_k: &[(u32, f32)],
        mask: &mut TokenMask,
    ) -> Option<MaskTelemetry> {
        mask.clear();
        let mut valid_mass = 0.0f32;
        let eos = trie.eos_token_id();
        let is_complete = vm.is_complete();

        for &(tok_id, prob) in top_k.iter().take(self.config.speculative_top_k) {
            let ok = if tok_id == eos {
                is_complete
            } else {
                let bytes = trie.token_bytes(tok_id);
                !bytes.is_empty() && vm.can_accept_bytes(bytes)
            };
            if ok {
                mask.insert(tok_id);
                valid_mass += prob;
            }
        }

        if mask.len() >= self.config.min_tier1_valid
            && valid_mass >= self.config.tier1_mass_threshold
        {
            Some(MaskTelemetry {
                used_tier1_fastpath: true,
                valid_token_count: mask.len(),
                overshoot_probes: 0,
                frontier_symbols: 0,
            })
        } else {
            None
        }
    }

    /// Tier-2 exact Trie projection: builds the complete valid token mask from `vm.frontier()`.
    pub fn compute_tier2_mask<V: SemanticVM>(
        &self,
        vm: &V,
        trie: &TokenTrie,
        mask: &mut TokenMask,
    ) -> MaskTelemetry {
        mask.clear();
        let frontier = vm.frontier();
        let mut overshoot_probes = 0usize;

        if frontier.allow_eos {
            mask.insert(trie.eos_token_id());
        }

        if frontier.allow_leading_ws {
            for &tok in &trie.buckets.pure_ws {
                mask.insert(tok);
            }
        }

        // Reusable scratch buffer for `" " + completion` leading-space BPE tokens.
        let mut ws_buf = Vec::with_capacity(64);

        for sym in &frontier.exact_completions {
            let sym_bytes = sym.as_bytes();
            if let Some(term_node) = trie.walk_prefix_tokens(sym_bytes, mask) {
                if frontier.check_overshoot {
                    self.probe_overshoot(vm, trie, term_node, mask, &mut overshoot_probes);
                }
            }
            if frontier.allow_leading_ws && !sym_bytes.is_empty() && sym_bytes[0] != b' ' {
                ws_buf.clear();
                ws_buf.push(b' ');
                ws_buf.extend_from_slice(sym_bytes);
                if let Some(term_node) = trie.walk_prefix_tokens(&ws_buf, mask) {
                    if frontier.check_overshoot {
                        self.probe_overshoot(vm, trie, term_node, mask, &mut overshoot_probes);
                    }
                }
            }
        }

        // Stamp pre-bucketed open-ended lexical classes.
        for &class in &frontier.open_classes {
            match class {
                OpenClass::Whitespace => {
                    for &tok in &trie.buckets.pure_ws {
                        mask.insert(tok);
                    }
                }
                OpenClass::NewIdentStart => {
                    for &tok in &trie.buckets.ident_start {
                        mask.insert(tok);
                    }
                    if frontier.allow_leading_ws {
                        for &tok in &trie.buckets.ws_ident_start {
                            mask.insert(tok);
                        }
                    }
                }
                OpenClass::WsIdentStart => {
                    for &tok in &trie.buckets.ws_ident_start {
                        mask.insert(tok);
                    }
                }
                OpenClass::NewIdentCont => {
                    let long_ok = vm.can_accept_bytes(b"aaaaaaaaaaaaaaaa");
                    for &tok in &trie.buckets.ident_cont {
                        let bytes = trie.token_bytes(tok);
                        if (long_ok && bytes.len() <= 16) || vm.can_accept_bytes(bytes) {
                            mask.insert(tok);
                        }
                    }
                }
                OpenClass::IntLiteral => {
                    let long_ok = vm.can_accept_bytes(b"1111111111111111");
                    for &tok in &trie.buckets.digits {
                        let bytes = trie.token_bytes(tok);
                        if (long_ok && bytes.len() <= 16) || vm.can_accept_bytes(bytes) {
                            mask.insert(tok);
                        }
                    }
                    if frontier.allow_leading_ws {
                        let ws_long_ok = vm.can_accept_bytes(b" 1111111111111111");
                        for &tok in &trie.buckets.ws_digits {
                            let bytes = trie.token_bytes(tok);
                            if (ws_long_ok && bytes.len() <= 17) || vm.can_accept_bytes(bytes) {
                                mask.insert(tok);
                            }
                        }
                    }
                }
                OpenClass::FloatLiteralStart => {
                    for &tok in &trie.buckets.float_start {
                        if vm.can_accept_bytes(trie.token_bytes(tok)) {
                            mask.insert(tok);
                        }
                    }
                    if frontier.allow_leading_ws {
                        for &tok in &trie.buckets.ws_float_start {
                            if vm.can_accept_bytes(trie.token_bytes(tok)) {
                                mask.insert(tok);
                            }
                        }
                    }
                }
                OpenClass::FloatLiteralCont => {
                    for &tok in &trie.buckets.float_cont {
                        if vm.can_accept_bytes(trie.token_bytes(tok)) {
                            mask.insert(tok);
                        }
                    }
                }
                OpenClass::StringBody => {
                    // Soundness guard (SQL-02 / TOOL-02): fast-path pure printable ASCII ONLY when
                    // the VM accepts at least 16 more plain bytes AND the token is <= 16 bytes;
                    // near length caps (e.g. 64-byte SqlVM strings) or for special chars, verify
                    // exact `vm.can_accept_bytes(bytes)` so `mask ⊆ acceptable_tokens` ALWAYS holds!
                    let plain_ascii_ok = vm.can_accept_bytes(b"a")
                        && vm.can_accept_bytes(b"z")
                        && vm.can_accept_bytes(b"0")
                        && vm.can_accept_bytes(b" ");
                    let long_ascii_ok = plain_ascii_ok && vm.can_accept_bytes(b"aaaaaaaaaaaaaaaa");
                    for &tok in &trie.buckets.string_body {
                        let bytes = trie.token_bytes(tok);
                        let is_plain = long_ascii_ok
                            && bytes.len() <= 16
                            && bytes
                                .iter()
                                .all(|&b| (0x20..=0x7E).contains(&b) && !matches!(b, b'\'' | b'"' | b'\\'));
                        if is_plain || vm.can_accept_bytes(bytes) {
                            mask.insert(tok);
                        }
                    }
                }
                OpenClass::StringClose => {
                    for &tok in &trie.buckets.string_close {
                        if vm.can_accept_bytes(trie.token_bytes(tok)) {
                            mask.insert(tok);
                        }
                    }
                }
            }
        }

        MaskTelemetry {
            used_tier1_fastpath: false,
            valid_token_count: mask.len(),
            overshoot_probes,
            frontier_symbols: frontier.exact_completions.len(),
        }
    }

    fn probe_overshoot<V: SemanticVM>(
        &self,
        vm: &V,
        trie: &TokenTrie,
        term_node: u32,
        mask: &mut TokenMask,
        probes: &mut usize,
    ) {
        trie.visit_descendant_tokens(
            term_node,
            self.config.overshoot_max_depth,
            self.config.overshoot_max_tokens,
            &mut |tok_id| {
                *probes += 1;
                let bytes = trie.token_bytes(tok_id);
                if vm.can_accept_bytes(bytes) {
                    mask.insert(tok_id);
                }
            },
        );
    }
}
