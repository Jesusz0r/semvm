//! Core `SemanticVM` trait and Two-Tier (Speculative Top-K + Trie Projection) Mask Engine.

use crate::trie::{TokenMask, TokenTrie};

/// Open-ended lexical classes that a VM may permit at the current cursor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpenClass {
    Whitespace,
    NewIdentStart,
    WsIdentStart,
    NewIdentCont,
    /// Identifier-continuation tokens that also cross a terminator byte
    /// inside the same token (bucket-verified per token in MaskEngine).
    NewIdentContTerm,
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

/// Relay §2 classification of what a `SemanticVM` permits at the current cursor.
///
/// `Impossible` / `ForcedToken` / `ExactCandidates` are statements about the
/// *complete* set of admissible token IDs (after every active restriction).
/// `SuggestedSequence` only proves a byte sequence is reachable, not unique
/// (e.g. `draft_semantic_burst` hints). `Unrestricted` means the caller must
/// use the conventional logits path. Never confuse "Mask not computed" with
/// `Impossible`, nor a Tier-1 speculative subset with an exact set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticDecision {
    /// Exact admissible set is empty: dead end, needs backtrack/failure handling.
    Impossible,
    /// Exact admissible set is exactly `{k}`: `P(k | M) = 1` under a policy that
    /// only chooses among admissible IDs, so evaluating `lm_head` to *choose*
    /// is redundant (Relay T1.3). Invalid if the search policy needs the
    /// discarded probability mass (friction, accumulated log-probs, logprobs API).
    ForcedToken(u32),
    /// Complete admissible ID set, all legal IDs (not mere suggestions).
    ExactCandidates(Vec<u32>),
    /// A reachable byte sequence (tokenized); requires verification, not unique.
    SuggestedSequence(Vec<u32>),
    /// No certified restriction at this slot: use the conventional path.
    Unrestricted,
}

impl SemanticDecision {
    /// Classify a *complete* admissible ID set. Input need not be sorted/deduped.
    pub fn from_exact_set(ids: &[u32]) -> Self {
        let mut ids: Vec<u32> = ids.to_vec();
        ids.sort_unstable();
        ids.dedup();
        match ids.len() {
            0 => SemanticDecision::Impossible,
            1 => SemanticDecision::ForcedToken(ids[0]),
            _ => SemanticDecision::ExactCandidates(ids),
        }
    }

    pub fn forced_token(&self) -> Option<u32> {
        match self {
            SemanticDecision::ForcedToken(k) => Some(*k),
            _ => None,
        }
    }

    /// True only for variants that assert a complete admissible set.
    pub fn is_exact(&self) -> bool {
        matches!(
            self,
            SemanticDecision::Impossible
                | SemanticDecision::ForcedToken(_)
                | SemanticDecision::ExactCandidates(_)
        )
    }
}

/// Slow oracle (Relay §2 step 1): brute-force the *complete* admissible token
/// set by cloning the VM and feeding every vocabulary token's full bytes.
/// Includes EOS iff `vm.is_complete()`; skips empty-bytes tokens (special/
/// unknown IDs carry no byte content and must never be certified by an
/// `advance_bytes(b"")` that spuriously succeeds).
///
/// Cost is `O(|V|)` VM clones: tests/diagnostics only, never the hot path.
pub fn oracle_acceptable_ids_slow<V: SemanticVM>(vm: &V, trie: &TokenTrie) -> Vec<u32> {
    let eos = trie.eos_token_id();
    let complete = vm.is_complete();
    let mut out = Vec::new();
    for id in 0..trie.vocab_size() as u32 {
        if id == eos {
            if complete {
                out.push(id);
            }
            continue;
        }
        let bytes = trie.token_bytes(id);
        if bytes.is_empty() {
            continue;
        }
        if vm.can_accept_bytes(bytes) {
            out.push(id);
        }
    }
    out
}

/// `SemanticDecision` from the slow oracle over the full vocabulary.
pub fn oracle_decision_slow<V: SemanticVM>(vm: &V, trie: &TokenTrie) -> SemanticDecision {
    SemanticDecision::from_exact_set(&oracle_acceptable_ids_slow(vm, trie))
}

/// Relay §7 capability contract (extracted in T6 once two real paths —
/// TypedPipe/SqlVM sparse-head gating and the shared semantic planner —
/// proved to rely on the same exhaustiveness claim). A VM declares
/// `EXACT_FRONTIER` only where its Tier-2 frontier is provably the complete
/// admissible set (oracle-validated per cursor class in T1.1 tests);
/// everywhere else it is `OPAQUE` and planners must use the dense path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VmCapabilities {
    bits: u32,
}

impl VmCapabilities {
    /// No certified frontier: dense/conventional path only.
    pub const OPAQUE: Self = Self { bits: 0 };
    /// `frontier()` is exhaustive at the current cursor: Tier-2 masks may
    /// be treated as the complete admissible set (sparse head, forced-skip).
    pub const EXACT_FRONTIER: Self = Self { bits: 1 << 0 };

    pub fn contains(&self, other: Self) -> bool {
        self.bits & other.bits == other.bits
    }

    pub fn is_opaque(&self) -> bool {
        self.bits == 0
    }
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

    /// Relay §7 capabilities. Default derivation: the exact-slot claim
    /// (`is_exact_sparse_slot`) is the single source for `EXACT_FRONTIER`.
    /// VMs may override to declare finer-grained capabilities later.
    fn capabilities(&self) -> VmCapabilities {
        if self.is_exact_sparse_slot() {
            VmCapabilities::EXACT_FRONTIER
        } else {
            VmCapabilities::OPAQUE
        }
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
#[derive(Clone)]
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
                // Soundness: walk the space-prefixed variant only when the VM
                // accepts the whole byte string (then every prefix token on
                // the path is acceptable too). Without this check, a "="
                // completion leaked " =" into masks that reject it
                // (relay_t7 sweep, SqlVM WhereOp after '>').
                if !vm.can_accept_bytes(&ws_buf) {
                    continue;
                }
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
                OpenClass::NewIdentContTerm => {
                    // No fast path: the terminator byte's validity is
                    // state-specific, so every candidate is verified.
                    for &tok in &trie.buckets.ident_cont_term {
                        if vm.can_accept_bytes(trie.token_bytes(tok)) {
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
                    // Pure-whitespace tokens classify into `pure_ws`, not
                    // `string_body`, yet inside a string literal they are
                    // ordinary body bytes (relay_t7 sweep: SqlVM WhereRhsStr
                    // missed " " / "  "). Verify each against the VM.
                    for &tok in &trie.buckets.pure_ws {
                        if vm.can_accept_bytes(trie.token_bytes(tok)) {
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
