# `semvm` — Next-Generation Local AI Architecture (Apple M4 / 24 GB)

`semvm` is a modular research & engineering engine attacking the three physical and algorithmic ceilings of local AI on consumer unified-memory hardware (target baseline: **Apple M4, 24 GB RAM, ~120 GB/s bandwidth**).

---

## Unified Three-Layer Roadmap

```
┌──────────────────────────────────────────────────────────────────────┐
│ Layer 3 (Phase 1 — Active) · Semantic VM Coupled to Logits (Rust)    │
│   Incremental bidirectional type/state VM + TokenTrie projection     │
│   + Rejection-Mass (R_t) Backtracking & KV-Prefix Branching          │
├──────────────────────────────────────────────────────────────────────┤
│ Layer 2 (Phase 2 — Planned) · O(1) Fast-Weights Memory (Delta Rule)  │
│   W_t = λ W_{t-1} + η (v_t - W_{t-1} k_t) k_t^T                      │
│   Surprise-gated online parametric memory replacing linear KV growth │
├──────────────────────────────────────────────────────────────────────┤
│ Layer 1 (Phase 3 — Planned) · Sparsity Compiler & Metal Runtime      │
│   Neuron co-activation graph partitioning + per-layer micro-predictor│
│   reading only 15–25% of FFN weights per token to break 120 GB/s     │
└──────────────────────────────────────────────────────────────────────┘
```

### Cross-Layer Interface Contracts
- **Layer 1 -> Layer 2/3:** Exposes `forward_step(token_id, kv_handle) -> logits[|V|]` plus `kv_fork(handle)` and `kv_rewind(handle, pos)` so Layer 3 can backtrack/branch with shared KV prefixes at near-zero memory cost.
- **Layer 2 -> Layer 3:** Exposes `memory_checkpoint()` and `memory_restore()` alongside `update_on_surprise(k, v)` so semantic facts learned in a session persist across turns in $O(1)$ RAM.
- **Layer 3 -> User / Evaluator:** Exposes `SemanticVM` trait + C-ABI (`libsemvm_core.dylib`) callable from MLX/Python, C++, or Metal.

---

## Phase 1: Core Algorithmic Innovations

### 1. Why Existing Constrained Decoding Hits a Ceiling
Libraries such as Outlines, XGrammar, and LLGuidance enforce **Context-Free Grammars (CFGs)** or regular expressions. A CFG guarantees syntactic well-formedness, but cannot enforce **context-sensitive semantics**:
- Variable declaration & lexical scoping (`x` must exist in scope).
- Bidirectional type soundness (`expr` must unify with expected type $\tau$).
- Multi-hop struct field reachability (`user.org.name` is valid for expected `Str`, while `user.age` is provably dead before even emitting `age`).
- Function arity, parameter types, and return-type compatibility.

### 2. Type Reachability Graph (Compile-Time Closure over Schema)
Given a schema of types $\mathcal{T}$, struct field edges $(T_a \xrightarrow{\text{field}} T_b)$, and operator/coercion edges $(T_a \xrightarrow{\text{op}} T_b)$, we precompute two boolean transitive-closure matrices in $O(|\mathcal{T}|^3)$ once per task:
- $F^*(T_a, T_b)$: whether a value of type $T_a$ can reach type $T_b$ via $\ge 1$ struct field projections (`.f1.f2...`).
- $R^*(T_a, T_b)$: whether a value of type $T_a$ can reach type $T_b$ via $\ge 0$ field projections followed by valid infix operators (e.g., `Int -> Bool` via `>`, `==`; `Int -> Int` via `+`, `*`).

At any expression hole expecting type $\tau$:
- An in-scope variable $x : \sigma$ is **semantically admissible** iff $\sigma = \tau \lor R^*(\sigma, \tau)$.
- Once $x : \sigma$ is emitted, if $\sigma \neq \tau$, statement terminators (`;`, `,`, `)`) are **immediately masked out**, forcing continuation via `.` (if $F^*(\sigma, \tau)$) or a valid operator (if operator-reachable).
- Immediately after `.`, only struct fields $f : \sigma_f$ satisfying $\sigma_f = \tau \lor R^*(\sigma_f, \tau)$ are admissible.

This makes ill-typed expressions, hallucinated fields, and dead-end chains **mathematically unrepresentable** at token generation time.

### 3. Two-Tier Sub-Millisecond Masking over $|V| \approx 152\text{k}$ BPE Tokens
Scanning all $|V| \approx 151{,}936$ tokens through a type-checker per decoding step is prohibitive. We eliminate $O(|V|)$ scans via a two-tier architecture backed by a frozen CSR **Byte Token Trie**:

- **Tier 1 (Speculative Top-$K$ Verification, $O(K)$):**
  Check the top-$K$ (e.g., $K=32$) highest-logit tokens directly via `vm.can_accept_bytes(token_bytes)`. When the model's top candidates are valid and total top-$K$ valid mass exceeds threshold, return immediately in **< 50 $\mu$s**.
- **Tier 2 (Trie-Projected Semantic Frontier, $O(\sum_{s \in \mathcal{F}} |s|)$):**
  The VM emits its exact **Valid Semantic Frontier** $\mathcal{F}$ (finite set of valid symbols, keywords, operators, and literal classes at the current cursor, accounting for any partial token prefix already emitted).
  For each string $s \in \mathcal{F}$ (and optionally `" " + s` for leading-space BPE tokens):
  1. **Prefix walk:** Walk down `TokenTrie` along bytes of $s$; every node visited with an exact token ID is a valid subword prefix continuation.
  2. **Boundary overshoot check:** At the terminal node of $s$, check the small set of immediate descendant tokens $s \mathbin{\|} \text{tail}$ (e.g., `"user_id."`, `"name,"`, `"true);"`) by feeding `tail` into a cloned/reverted VM state.
  Result: an exact mask over 151,936 BPE tokens in **< 0.5 ms** in pure Rust.

### 4. Rejection-Mass ($R_t$) Guided Semantic Backtracking
Greedy constrained decoding suffers from **garden paths**: locally valid prefixes that lead into semantic corners where the model strongly wants to emit invalid tokens.

At step $t$, with base probabilities $p_t = \text{softmax}(z_t / \tau)$ and valid mask $M_t$:
- **Semantic Friction (Rejection Mass):**
  $$R_t = 1 - \sum_{v \in M_t} p_t(v)$$
- **Constrained Entropy:**
  $$H_t = -\sum_{v \in M_t} \tilde{p}_t(v) \log \tilde{p}_t(v), \quad \tilde{p}_t(v) = \frac{p_t(v)}{1 - R_t}$$
- **Exact Unnormalized Path Score Identity:**
  $$\sum_{t=1}^{T} \log p_t(y_t) = \sum_{t=1}^{T} \Big(\log \tilde{p}_t(y_t) + \log(1 - R_t)\Big)$$

Scoring branches by true base-model log-probability $\sum \log p_t(y_t)$ automatically penalizes high-friction paths (where the VM had to fight the model's prior).
- High $H_t$ records a lightweight **Checkpoint** `(step, vm_snapshot, alternative_valid_tokens, score)`.
- Dead ends ($M_t = \emptyset$) or sustained friction ($R_t > R_{\text{crit}}$) trigger **automatic rewind** to the best unexplored checkpoint, pruning the garden path without regenerating from scratch.

---

## Falsifiable Hypothesis (Phase 1 Benchmark)
On a suite of multi-table / multi-struct typed program synthesis tasks with hidden execution test cases:
1. **Latency:** Tier-1/Tier-2 semantic masking over $|V| = 151{,}936$ tokens adds **< 1.0 ms median overhead per token** on Apple M4 (negligible vs. ~15–40 ms/token inference time).
2. **Soundness:** 100% compile/type/scope validity vs. unconstrained and syntax-only baselines.
3. **Functional Accuracy:** A small local model (1.5B–3B) equipped with `semvm` + $R_t$-backtracking achieves **significantly higher functional execution pass rate** than the same model unconstrained or syntax-constrained, closing the gap to models 5×–10× larger.
