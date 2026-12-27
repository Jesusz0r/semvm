# `semvm` — Pure Rust + Apple Silicon Metal Local AI Engine

**A `2.7 MB` standalone native binary (`semvm-native`) — 100% model-agnostic, zero Python, zero `.venv`, zero MLX, zero `llama.cpp`, zero external Rust crates — built from first principles to break the physical ceilings of local LLM inference on Apple Silicon.**

Validated on an **Apple M4 (24 GB unified RAM, `17.76 GB` Metal recommended working set, ~120 GB/s memory bandwidth, ~3.5 GB/s NVMe SSD)** — and designed with a **hardware-relative memory planner** so the exact same architecture scales from 30B–57B (`32.18 GB` checkpoints) on a 24 GB Mac to 200B–670B+ on a 128 GB+ Mac.

Runs **BOTH** HuggingFace/MLX `.safetensors` checkpoints **AND** single/multi-shard `.gguf` files (dense **and** MoE, across **22 native GGML & OCP Microscaling quant formats**: `F32`/`F16`/`BF16`, `Q4_0`/`Q5_0`/`Q8_0`, `Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`, `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`, `MXFP4`/`NVFP4`/`F8_E4M3`/`MXFP8`) directly with **zero conversion, zero `config.json`, and zero `tokenizer.json`**.

---

## Why `semvm` Exists (and What Makes It Different)

Local AI on consumer unified-memory hardware hits three hard walls:

1. **The Relative Memory Wall ("Beyond-RAM Execution"):** Once a model's quantized weights cross the host's Metal working set (e.g., `Qwen4-35B-A3B-4bit`'s `32.18 GB` checkpoint — 56.8B total parameters including 20.5B PLE N-gram tables — on a 24 GB Mac, or `200 GB+` on a 128 GB Mac), standard runtimes (`mlx-lm`, naive OS swap, layer-by-layer offloading) either OOM or collapse to **`< 1 tok/s`** under macOS swap thrashing.
2. **The Memory-Bandwidth Wall (Autoregressive Decode = DRAM-Bound):** Single-token decoding reads billions of weights per token (`lm_head` alone reads `122 MB–672 MB` per token on 150k–248k vocabularies; dense SwiGLU FFNs waste ~55% of memory traffic on near-zero activations).
3. **The Reliability & Memory Wall:** Long contexts blow up KV-cache linearly in RAM, and small/quantized local models hallucinate schemas, swap units/arguments, and produce invalid SQL/tool calls even when they "know" the logic.

`semvm` attacks all three walls natively in a **single `2.7 MB` model-agnostic Rust + Objective-C++/Metal binary** with a built-in **OpenAI + Ollama compatible HTTP server** (verified with coding agents like **Pi** and **OpenCode**).

```mermaid
flowchart LR
    Client["OpenAI / Ollama / Pi / OpenCode / CLI"] --> Server["semvm-native serve (HTTP + SSE Keepalive/Cancel + Persistent Sessions + DRY Anti-Loop)"]
    Server --> Engine["Universal Composable Metal Engine (Safetensors + 22-Quant Multi-Shard GGUF, GQA/MLA/CSA2+YaRN, CED, GDN, Mamba-2, HyperConnection, Disk Engram/PLE)"]
    Engine --> BeyondRAM["Beyond-RAM Engine: Zero-Disk GPU RHT-64 Q2/Q3 + Single-CmdBuf MTLSharedEvent NVMe Arena (Safetensors & Native GGUF MoE)"]
    Engine --> KV["Causal Sink-Anchored Centered-RHT-KV (k_mu = k[0]) + MLA Latent KV + Ring-Buffer SW"]
    Engine --> Layer1["Layer 1: Adaptive-RMS Sparse SwiGLU + SpectralLMHead (Strided-Bucket Top-3)"]
    Engine --> Layer2["Layer 2: Persistent O(1) Sherman-Morrison RLS Parametric Memory (v2)"]
    Engine --> Layer3["Layer 3: Rust CSR TokenTrie + Algebraic Effects & Capabilities + Byte-Level DFA Refinements + DefCache"]
```

---

## Key Mathematical & Systems Discoveries

Every component in `semvm` went through a strict scientific cycle: **Mathematical Hypothesis → Real-Weight Falsification Test → Native Metal/Rust Implementation → End-to-End Hardware Measurement.**

### What Worked (Verified on Real Weights & Apple M4 Silicon)

1. **Zero-RAM MMAP/NVMe Per-Layer Embedding (`PLE`) N-Gram Lookup (`~11.5 GB → 0 MB GPU RAM`):**
   - *Problem:* Modern hybrid MoE models such as `Qwen4-35B-A3B-4bit` (`32.18 GB` on disk, 56.8B total parameters) attach massive per-layer hashed N-gram embedding tables (`~20.5B` parameters, `~11.5 GB` quantized) that blow past 24 GB RAM before a single MoE expert is loaded.
   - *Breakthrough:* Because each token only touches a handful of hashed N-gram rows per PLE layer, `semvm-native` maps those tables out-of-core via `pread()` directly from disk and dequantizes only the active rows per token into a tiny staging buffer — cutting **`~11.5 GB` of PLE weights to `0 MB` of Metal GPU RAM** while preserving exact numerical output.

2. **Single-Command-Buffer Bidirectional `MTLSharedEvent` Handshake (`GPU ↔ CPU ↔ NVMe`):**
   - *Problem:* Streaming MoE experts from NVMe in Python/MLX forces 40 full CPU↔GPU command-queue flushes (`mx.eval`) + intermediate `Vec<u8>` copies + `mx.stack` per token (~`72 ms/tok` of pure sync bubble).
   - *Breakthrough:* All 40 MoE layers live in **1 contiguous `MTLBuffer` (`StorageModeShared`) per layer** and execute inside **1 single `MTLCommandBuffer` per token** using two `MTLSharedEvent`s (`gpu_ready_ev` and `cpu_ready_ev`). After each layer's router runs on GPU, it signals `gpu_ready_ev` without ending the command buffer; CPU spin-polls in **~200 ns**, fires bounded Lookahead Prefetch for layer `l+1` via direct `pread()` **straight into `MTLBuffer` slots (zero `Vec<u8>`, zero `memcpy`)**, resolves layer `l`'s transactional all-or-nothing O(1) LRU slots, and signals `cpu_ready_ev` (with safe GPU abort cleanup on any I/O error).
   - *Measured Result (`Qwen4-35B-A3B-4bit`, `32.18 GB` checkpoint running in **`5.54 GB` Metal RAM** — `5.81×` compression, **`0 bytes` extra on disk**!):* **`5.24 tok/s`** directly from original `.safetensors` (`1.59 s` cold load, `86.9%` cache hit, exact **`PPL = 1.2703`**; or `7.83 tok/s` with optional pre-packed `.slab`).

3. **Zero-Disk On-The-Fly GPU `RHT-64` (`FWHT-64`) + Gaussian Clipping (`1.85σ`) for Both MoE & Dense MLPs:**
   - *Math:* Rotating weight blocks by an orthogonal Walsh-Hadamard matrix $Q_{64} = \mathrm{diag}(s) H_{64}$ spreads heavy-tailed weight outliers into near-Gaussian distributions before 2-bit / 3-bit affine quantization, while $W Q_{64} (x Q_{64})^\top = W x^\top$ holds identically. Our zero-barrier SIMD-warp Metal kernel (`repack_expert_to_rht_affine`, `32` lanes, `0 bytes` threadgroup memory) repacks MoE experts **and dense SwiGLU/GeGLU MLPs** on-the-fly during cold load directly from the original `.safetensors` (**`0 bytes` duplicated on disk**!).
   - *Measured Results (**zero `.semvm_cache/`**):*
     - **`Qwen4-35B-A3B-4bit` `RHT-Q3` (`14.84 GB` Metal, `2.18 GB` RSS):** **`26.85 tok/s`** decode / **`49.11 tok/s`** prefill, held-out **`PPL = 1.3051`**.
     - **`Qwen4-35B-A3B-4bit` `RHT-Q2` (`11.09 GB` Metal, `2.18 GB` RSS):** **`28.12–28.87 tok/s`** decode / **`50.84–72.4 tok/s`** prefill (`PASS/PASS/PASS` NIAH @ 1K), held-out **`PPL = 1.4205`** (`6.7 GB` Metal headroom on a 24 GB Mac!).
     - **`Ornith-1.5-9B-MLX-4bit` `RHT-Q3` (`4.21 GB` Metal, `-560 MB` vs Q4):** **`22.52 tok/s`** decode (`+7.9%` vs Q4), **`72.75 tok/s`** prefill, `1.86 s` load, **`PPL = 1.3620`**.

4. **Causal Sink-Anchored Orthogonal KV-Cache Compression (`Centered-RHT-KV`, `k_mu = k[0]`) + Monotonic Ring-Buffer Sliding Window:**
   - *Discovery & Theorem:* Naive Hadamard / Polar / TurboQuant KV-cache rotation **catastrophically fails on real models** (`PPL = 8,754.96` on `Qwen2.5-1.5B`!) because Layer 0 keys carry a massive common-mode channel bias (`||μ|| = 888.2`), which rotation smears into every coordinate. Averaging `k_mu` over the first prefill chunk fixes PPL but breaks causal partition invariance (`16` vs `8+8`).
   - *Our Exact Causal Identity:* Anchor the shift vector solely to the **position-0 attention sink** ($\mu_h \equiv k_{h,0}$):
     $$\mathrm{softmax}_t\!\left(\frac{q^\top k_t}{\sqrt{d}}\right) \equiv \mathrm{softmax}_t\!\left(\frac{q^\top (k_t - k_0)}{\sqrt{d}}\right) = \mathrm{softmax}_t\!\left(\frac{(Hq)^\top H(k_t - k_0)}{\sqrt{d}}\right)$$
     This is **100% causal**, **bit-for-bit partition-invariant** (`16` vs `8+8` and `4+12` = **`0.000000` max diff**), **rewind-safe**, and **mathematically lossless (`0.0` error) on the position-0 attention sink**! After centering + FWHT, a fixed **1D Lloyd-Max Gaussian Quantizer** (`LM4_LUT` / `LM2_LUT`) needs only **1 FP16 RMS scale** per head vector, and attention scans `K` and `V` directly in the Hadamard domain with a single inverse FWHT on the final output.
   - *Measured Result (`ctx=2048`, `NIAH=1024`, unseen Rust code PPL):*
     - **`Qwen3-1.7B-Q4_K_M.gguf` `rht4` (`57.9 MB`, `3.87×` smaller than FP16):** **`PPL = 1.7830`** (**beats `fp16` `1.8550` and `q8` `1.8049`!**), **`PASS/PASS/PASS`** NIAH (10%/50%/90%).
     - **`Qwen2.5-Coder-1.5B` `rht2` (`7.5 MB`, `7.47×` smaller than FP16 / `15×` vs FP32!):** **`PPL = 1.9396`** (**beats `fp16` `1.9517`!**), **`85.03 t/s` decode**, **`PASS/PASS/PASS`** NIAH!
     - **30B Model at 16K Context (`Muse-Glimmer-1.5-30B`):** `rht4` + Ring-Buffer Sliding Window fits **16,384 tokens in just `73.8 MB` KV RAM** (`22×` smaller than FP32) with persistent monotonic `oldest_resident` rewind safety.

5. **100% Composable Universal Batched Prefill (`B=64`), Zero-CPU-Sync Expert-Grouped `SwitchGLU` & Recurrent Prefix Snapshots:**
   - Factoring out `s` and `b` per 16-weight chunk ($\sum (q_k s + b) x_k = s \sum q_k x_k + b \sum x_k$) with high-occupancy fused kernels (`qmv_q4_multi4`, `gdn_conv1d_silu_norm_qk`, half-warp `hc_up_mix_q4_fused`, branch-free `switch_down_weighted_add_tmpl`), cooperative `simdgroup_half8x8` tiled prefill (`BM=64, BN=64, BK=32`), and tiled `BQ=16 × BKV=32` Online FlashAttention directly over `FP16` / `Q8` / `RHT4` / `RHT2` KV-caches.
   - **100% Composable `B=64` Batched Prefill (Zero Model-Specific Branches):** Composes EVERY resident building block in `UniversalEngine` — `Attention` (incl. `q_fused_gate`), `GatedDeltaNet`, multi-stream `HyperConnection` (`hc_count >= 1`), Zero-RAM `PLE` (register-buffered dilated Conv1d across the full chunk in 1 dispatch), `Dense` FFNs, AND **Zero-CPU-Sync GPU Expert-Grouped Weight-Reuse `SwitchGLU`** (groups `B × top_k` token-expert pairs on GPU without CPU sync and loads each active expert's packed weights ONCE per 4 tokens in `gate/up` and ONCE per 8 tokens in `down`!).
   - *Measured Prefill Jumps (Exact 4-Decimal PPL Parity):*
     - **`Qwen4-35B-A3B-4bit` (`fast`):** `30.36 →` **`50.84 t/s`** (41 tok) and **`72.4 t/s`** @ 1K ctx (**`2.4×`**, `28.87 t/s` decode@1K, `PASS/PASS/PASS` NIAH, exact `PPL = 1.4205`)!
     - **`Qwen4-35B-A3B-4bit` (`quality`):** `30.34 →` **`49.11 t/s`** (**`+62%`**, exact `PPL = 1.3051`)!
     - **`Ornith-1.5-9B-MLX-4bit` (`exact`):** `23.54 →` **`105.55 t/s`** (41 tok) and **`156.8–162.8 t/s`** @ 1K ctx (**`6.7×`–`6.9×`**, `21.89 t/s` decode@1K, exact `PPL = 1.2747`)!
   - **Recurrent Prefix Snapshots (`EngineStateSnapshot`):** Snapshots and restores `GatedDeltaNet` `conv_state` + `rec_state` and `PLE` history/conv state in `< 1 ms`, unlocking instant multi-turn system-prompt and conversation prefix reuse on hybrid models (`Ornith-1.5-9B`, `Qwen4-35B`) alongside early SSE keepalive headers and immediate client-disconnect cancellation.

6. **Universal Composable Engine (Multi-Shard 22-Quant GGUF + Native GGUF MoE, MLA/CSA2 + YaRN, CED, Mamba-2 SSD, Disk Engram/PLE & Pure-Rust Jinja2 AST):**
   - Zero hardcoded model branches: detects and composes `GatedDeltaNet`, **fused FP16-state `Mamba-2` + `simdgroup_half8x8` SSD chunked prefill**, `GQA` / `MHA`, **composable `MLA / CSA2` attention + YaRN RoPE** (`inv_freq` + `mscale`, weight absorption, FP16/FP32 latent KV-cache, Full/Reindex/Reuse sparse top-K indexer, coalesced `half4` `mla_project_v`), **Asymmetric Causal Encoder-Decoder (`CED`)** global latent KV projection, `HyperConnection` multi-stream residual mixing, storage-agnostic disk-backed `Engram / PLE` conditional memory (Safetensors & GGUF), `SwitchGLU` / ReLU² MoE, **persistent cold-resume `--session` checkpoints**, and **model-agnostic DRY n-gram anti-loop + OpenAI frequency/presence penalties**.
   - **Multi-Shard GGUF + 22 GGML & OCP Microscaling Quants + Zero-Conversion GGUF MoE:** Streams single or multi-shard `.gguf` files directly (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, vectorized `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, vectorized `IQ4_XS`, `MXFP4`, `NVFP4`, `F8_E4M3`, `MXFP8`), executing stacked 3D `*_exps` and per-expert MoE layouts (3-proj SwiGLU/GeGLU & 2-proj ReLU², mixed per-layer/per-projection types) in **BOTH Resident GPU and Zero-Copy NVMe Streaming LRU (`0 B` extra on disk)**!
   - Pure-Rust strict Jinja2 AST evaluator (`src/jinja.rs`, zero crates) executes real 2026 templates including **Qwen4-35B's 227-line template**, **Ornith-1.5-9B's Qwen3.5 template**, **Nemotron-Cascade-3**, **Meta Muse-Glimmer-30B's 290-line macro/namespace template**, `DeepSeek-V2`, `Qwen2.5`, and `Qwen3` GGUF.

7. **FlashDecoding Split-KV (`eff_len >= 4096`) & Zero-Weight Prompt-Lookup Speculative Decoding (`qmm_simd_q4_bm8` + Exact GPU Recurrent Rollback):**
   - **FlashDecoding Split-KV (`gqa_attn_decode_compressed_splitk` + `gqa_attn_splitk_reduce`):** At long contexts (`>= 4K`), standard 1-TG-per-head decode leaves Apple M4's 10 GPU cores under-utilized and exposes `rht4` LUT ALU latency. Splitting the KV time axis across `split_k = 8` (`16` at `>= 16K`) threadgroups per head with exact log-sum-exp reduction and a single inverse FWHT lifts **`12K`-context decode by `+29.0%` on `fp16` (`39.30 → 50.69 t/s`) and `+51.7%` on `rht4` (`31.29 → 47.47 t/s`)** with **`0.0000` PPL delta** (`PASS/PASS/PASS` NIAH)!
   - **Zero-Weight Prompt-Lookup Speculative Decoding + `qmm_simd_q4_bm8`:** Scans trailing context in `< 5 µs` (4-gram / fallback 3-gram) to propose up to `7` draft tokens (no draft model, 0 extra weights!) and verifies all `1 + K <= 8` tokens in a single hardware **`simdgroup_half8x8` `BM=8 × BN=32` tile (`3.9 KB` SRAM)** with mathematically exact greedy/stochastic rejection sampling, `O(1)` Attention `kv_rewind`, and `< 1.5 ms` bit-exact GPU state rollback for **`GatedDeltaNet` + `PLE`** (without re-running the backbone!).
   - *Measured End-to-End Speedups on Code Refactoring (**100% Bit-Exact Identical Output** across all 3 architectures!):*
     - **`Qwen2.5-Coder-1.5B-4bit`:** `94.30 →` **`174.63 t/s`** (**`1.85×` / `+85.2%`**, `184/251` accepted).
     - **`Ornith-1.5-9B-4bit` (Hybrid GDN):** `20.78 →` **`36.18 t/s`** (**`1.74×` / `+74.1%`**, `181/334` accepted — **breaking Apple M4's physical 1-token DRAM bandwidth ceiling of ~24 t/s!**).
     - **`Qwen4-35B-A3B-4bit` (Hybrid MoE):** `28.00 →` **`34.03 t/s`** (**`1.22×` / `+21.5%`**, `180/334` accepted).

8. **Layer 1 (`SpectralLMHead` + `Adaptive-RMS`), Layer 2 (Versioned $O(1)$ RLS), and Layer 3 (Algebraic Effects, Capability Policies & Byte-Level DFA Refinements):**
   - **Layer 1:** Activation-PCA `SpectralLMHead` (`Strided-Bucket Top-3`, zero atomics, versioned metadata validation) + sensitivity-calibrated `Adaptive-RMS` SwiGLU compaction (`106.72 t/s` decode on `Qwen2.5-1.5B`).
   - **Layer 2:** Shared-covariance Sherman-Morrison RLS with spectral gate ($q^\top P q < 1.0$), case-sensitive UTF-8 identity, atomic `.safetensors` + `.json` v2 persistence with automatic v1 migration, **100% recall** (`500/500`, `0/200` unseen FP in `2.00 MB` matrices, `1.57 ms` reload).
   - **Layer 3:** Frozen CSR `TokenTrie` + `TypedPipeVM` (**95% = `19/20`** vs `10% = 2/20` unconstrained), live SQLite `SqlVM` (**100% = `12/12`**), and OpenAI `ToolCallVM` (**100% = `6/6`** vs `0/6` unconstrained) upgraded with **algebraic effect sets** (`x-effects` / `x-fails`, `--capabilities` / `X-SemVM-Capabilities` zero-cost compile-time pruning of forbidden tools), **byte-level DFA parameter refinements** (`NoPathTraversal` incl. `\u002e\u002e` decode, `RequiredPrefix` zero-draft bursting, `MaxLen`, sound `i128` `IntRange`), **`ToolInvariant` friction triggers**, and **`DefCache`** content-addressed schema compilation.

### Falsified Hypotheses (Documented Honestly)

| Hypothesis Tested | Real Hardware Outcome | Why It Failed |
|---|---|---|
| **Exact Cauchy-Schwarz branch-and-bound pruning on `lm_head` / `W_gate`** | Rejected | High effective spectral rank in mid-layers and `lm_head` keeps worst-case residual bounds too wide. Replaced by `SpectralLMHead` (`Strided-Bucket Top-3`, 99.69% Top-1). |
| **Linear Ridge+SVD predictors for FFN neuron sparsity** | Rejected | Low recall on top-activation SwiGLU neurons and worse perplexity than direct `Adaptive-RMS`. |
| **2-row-per-SIMD-group unrolling inside Q3 `SwitchGLU`** | Rejected (`34.8 → 26.7 t/s`) | Register spill on Apple M4 10-core GPU. Reverting to 1 row/SIMD group + `template<BITS, IS_BF16>` maximized occupancy. |
| **Unbounded background NVMe Lookahead Prefetch queue** | Rejected (`1.62 GB/s` SSD) | Stale prefetches saturated NVMe and starved demand reads. Bounding queue depth (`<= 4`) + demand priority lifted streaming bandwidth to `5.45 GB/s` effective resolve rate. |
| **Uncentered Hadamard / PolarQuant / TurboQuant KV-cache rotation (`K @ R`)** | Rejected (`PPL = 8,754.96` on Qwen2.5!) | Layer 0 keys carry a huge common-mode bias (`||μ|| = 888.2`). Fixed by **Causal Sink-Anchored `Centered-RHT-KV`** (`k_mu = k[0]`, `PPL 8,754.96 → 1.96`, `16 vs 8+8 = 0.000000`). |
| **First-chunk mean `k_mu` for `Centered-RHT-KV`** | Rejected (`16 vs 8+8 = 6.11` logit diff) | Mean over first chunk depends on batch boundary and breaks causality. Replaced by `k_mu = k[0]` (`max_diff = 0.000000`, lossless sink, beats FP16 PPL on Qwen3-1.7B). |
| **Pure 2-bit `Centered-RHT-Q2` on QK-Norm models (`Qwen3-1.7B`)** | Mixed (`Qwen2.5`: `PPL=1.94`, 3/3 NIAH vs `Qwen3`: `PPL=138.2`, 0/3 NIAH) | Per-head QK-norm in Qwen3 creates sharper logit distributions sensitive to 2-bit noise; **`rht4`** (`3.87×` vs FP16) beats FP16 on BOTH (`1.7830` vs `1.8550`) and is what `--kv-cache auto` selects. |
| **`mmap` + `memcpy` weight loading for 15–32 GB checkpoints on 24 GB Mac** | Rejected (`43.9 s` load, swap pressure) | `mmap` populates macOS Unified Buffer Cache while `MTLBuffer` allocates another copy. `fcntl(F_NOCACHE)` + `pread()` cut cold load **`3.5×`**. |
| **32-Threadgroup fused `GatedDeltaNet` + `RMSNormGated` kernel** | Rejected (`20.0 → 16.5 t/s` on Ornith-9B) | `rec_state` (`2 MB/layer × 24–30 layers`) exceeds Apple M4's 8 MB SLC and is DRAM-latency-bound; cutting dispatch from `1,024` TGs to `32` TGs starved GPU latency hiding. Kept 1,024-TG recurrence + high-occupancy fusions instead. |
| **Zero-Disk GPU `RHT-Q2` (2-bit) on dense 9B MLPs (`Ornith-1.5-9B`)** | Mixed (`PPL 1.27 → 2.58`, repetitive code) | Unlike sparse 256-expert MoE where 2-bit RHT stays coherent (`Qwen4-35B` `PPL 1.4205`), dense 9B MLPs lose capacity at 2 bits; **`RHT-Q3`** (`4.21 GB`, `22.52 t/s`, `PPL 1.3620`) is the sweet spot for dense compression. |
| **Persistent microblock `GatedDeltaNet` (`micro=64`) on M4 prefill** | Rejected (`-35%` to `-47%` prefill on Ornith-9B) | 1-layer `rec_state` (`2 MB`) already fits inside M4's 8 MB SLC while sequential `qkv_act` (`32 KB`) stays 100% L1-hot; `micro=64` thrashed L1 across `2 MB` of `qkv_act_b`. Removed entirely (kernel, `SEMVM_GDN_MICROBLOCK` env flag and scratch retired); the sequential SLC-hot path is the only prefill recurrence. |
| **FlashDecoding `split_k=8` at short `1K` context** | Rejected (`21.89 → 13.15 t/s` on Ornith@1K) | Running `8×` `rht_forward_tg` + LSE reduction costs more than scanning 1K tokens directly. Raising activation threshold to `eff_len >= 4096` kept short context untouched while delivering **`+51.7%`** at `12K`. |
| **Scalar nibble-unpacking `qmv_q4_b2..b6` for speculative verification** | Rejected (`4.88×` per `B=5` step on Ornith) | Unpacking the same Q4 nibbles `B` times in scalar ALU became compute-bound (~130B ALU ops). Replacing it with hardware **`simdgroup_half8x8` `qmm_simd_q4_bm8`** (`BM=8 × BN=32`, 3.9 KB SRAM) cut verify latency in half (`2.53×` for up to 8 tokens) and unlocked **`1.22×–1.85×`** real speedup. |

---

## Verified Hardware Benchmarks (Apple M4, 24 GB RAM / `17.76 GB` Metal Working Set)

### 1. Beyond-RAM 35B MoE — `Qwen4-35B-A3B-4bit` (`32.18 GB` on disk, 56.8B total params: ~35B MoE + ~20.5B PLE N-gram + ViT)

Checkpoint is **`1.81×` larger than the host's `17.76 GB` Metal working set** (`~11.5 GB` PLE N-gram tables kept at **`0 MB` GPU RAM** via Zero-RAM MMAP/NVMe lookup, and **`0 bytes` duplicated on disk** — runs directly from original `.safetensors` with no `.semvm_cache/`!):

| Profile | Extra Disk | Cold Load | KV-Cache | Metal RAM | Peak RSS | Prefill | Decode | Held-Out PPL |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`fast` (`RHT-Q2` Zero-Disk GPU, 256/256)** | **`0 B`** | `13.17 s` | `rht4` (73 MB) | **`11.09 GB`** | **`2.18 GB`** | **`50.84 t/s`** *(**`72.4 t/s`** @ 1K, `3/3` NIAH)* | **`28.12–28.87 t/s`** | `1.4205` |
| **`quality` (`RHT-Q3` Zero-Disk GPU, 256/256)** | **`0 B`** | `12.81 s` | `rht4` (73 MB) | **`14.84 GB`** | **`2.18 GB`** | **`49.11 t/s`** | **`26.85 t/s`** | **`1.3051`** |
| **`exact` (Direct Safetensors Q4, 60/256, `--ram-budget 6.0`)** | **`0 B`** | **`1.59 s`** | `rht4` (73 MB) | **`5.54 GB`** | `6.00 GB` | `4.80 t/s` | **`5.24 t/s`** (`86.9%` hit) | **`1.2703`** |

*(Full raw logs in [benchmarks/results_native_qwen4_35b.txt](benchmarks/results_native_qwen4_35b.txt) and [benchmarks/results_beyond_ram_35b.json](benchmarks/results_beyond_ram_35b.json).)*

### 2. Dense 9B Hybrid (`GatedDeltaNet` + `Gated Attention`) — `Ornith-1.5-9B-MLX-4bit` (`4.7 GiB`, `32` Layers, `0 B` Extra Disk)

Showcases **Universal Composable Batched Prefill (`B=64`)**, **Zero-Disk GPU `RHT-Q3` Dense MLPs**, and **Causal Sink-Anchored `Centered-RHT-KV`** on a modern 9B hybrid architecture:

| Profile / KV Mode | Extra Disk | Cold Load | KV-Cache | Metal RAM | Peak RSS | Prefill (41 tok) | Decode (64 tok) | Held-Out PPL |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`exact` (`Q4` + `rht4`, Recommended)** | **`0 B`** | `1.93 s` | `rht4` (66.5 MB) | **`4.84 GB`** | `4.99 GB` | **`105.55 t/s`** | **`20.29 t/s`** | **`1.2747`** *(beats FP16!)* |
| **`exact` (`Q4` + `fp16`)** | **`0 B`** | `0.94 s` *(warm)* | `fp16` (114.2 MB) | `4.82 GB` | `5.04 GB` | **`92.81 t/s`** | **`21.12 t/s`** | `1.2793` |
| **`quality` (`RHT-Q3` Zero-Disk GPU + `rht4`)** | **`0 B`** | `1.86 s` | `rht4` (66.5 MB) | **`4.21 GB`** *(-560 MB)* | `4.49 GB` | `72.75 t/s` | **`22.52 t/s`** *(+7.9%)* | `1.3620` |
| `fast` (`RHT-Q2` Zero-Disk GPU + `rht4`) | `0 B` | `1.85 s` | `rht4` (66.5 MB) | `3.65 GB` | `3.93 GB` | `71.32 t/s` | `23.21 t/s` | `2.5770` *(dense 2-bit limit)* |

**Long-Context Hybrid `kv-bench` (`ctx=2048`, `NIAH=1024`, Unseen Rust Code PPL):**

| KV Mode | Total State + KV RAM | Metal RAM | Prefill (~1K tok) | Decode@ctx | Unseen PPL | NIAH (10% / 50% / 90%) |
|---|---:|---:|---:|---:|---:|---|
| `fp16` | `114.2 MB` | `5,004.8 MB` | **`162.8 t/s`** | `21.48 t/s` | `1.7097` | `PASS / PASS / PASS` |
| `q8` | `82.5 MB` | `4,901.2 MB` | `89.8 t/s` | `18.64 t/s` | `1.7110` | `PASS / PASS / PASS` |
| **`rht4`** | **`66.5 MB`** *(attn KV: `64 → 16.5 MB`, `3.88×`)* | **`4,957.0 MB`** | **`156.8 t/s`** | **`21.89 t/s`** | **`1.6708`** *(beats FP16 & Q8!)* | **`PASS / PASS / PASS`** |

*(Full raw log in [benchmarks/results_native_ornith_9b.txt](benchmarks/results_native_ornith_9b.txt) and [benchmarks/results_ornith_9b.json](benchmarks/results_ornith_9b.json).)*

### 3. Dense 30B (Meta 2026) — `Muse-Glimmer-1.5-30B-MLX-4bit` (`17.40 GB`, `52` Layers, `1,037` Mixed-Precision Per-Tensor Overrides)

| Engine / Mode | Runtime | Peak Metal RAM | KV-Cache | Prefill | Decode | Held-Out PPL | Notes |
|---|---|---:|---|---:|---:|---:|---|
| Official `mlx-lm` (`stream_generate`) | Python + MLX | `16.17 GB` | `fp16` | `3.78 t/s` | `3.97 t/s` | `1.3353` | Metal working-set pressure on 24 GB Mac |
| **`semvm-native` Universal (`ctx=4096`)** | **`2.0 MB` Rust+Metal** | **`14.73 GB`** | **`rht4` (`36.1 MB`)** | **`27.62 t/s`** | **`5.21–6.26 t/s`** | **`1.3421`** (`1.3350` fp16) | **`+31%–58%` faster decode, `7.3×` faster prefill, `-1.44 GB` RAM, `73.8 MB` KV at 16K ctx!** |

*(Raw logs in [benchmarks/results_native_glimmer30b.txt](benchmarks/results_native_glimmer30b.txt) and [benchmarks/results_mlx_glimmer30b.txt](benchmarks/results_mlx_glimmer30b.txt).)*

### 4. Dense 1.5B / 1.7B Models (MLX Safetensors + Native GGUF)

Exact numerical parity vs `mlx-lm` on `Qwen2.5-Coder-1.5B-4bit`: **`32/32` (100.0%) bit-identical greedy tokens**, top-1 logit relative error **`3.1 × 10⁻⁴`**.

| Model / Mode | Runtime | Cold Load | Metal RAM | Prefill | Decode | Held-Out PPL |
|---|---|---:|---:|---:|---:|---:|
| Stock `mlx-lm` Q4 (`Qwen2.5-1.5B`) | Python + MLX | `~2,500 ms` | `~950 MB` | `~190 t/s` (40 tok) | `80.40 t/s` | `1.5270` |
| **`semvm-native` `Qwen2.5-1.5B` Dense + Spectral** | **`2.0 MB` Rust+Metal** | `2.10 s` *(0.17s warm)* | **`930 MB`** | **`495.67 t/s`** | **`105.58 t/s`** (`+31.3%`) | **`1.5270`** |
| **`semvm-native` `Qwen2.5-1.5B` Full L1 (`α=0.60` + Spectral)** | **`2.0 MB` Rust+Metal** | **`420 ms`** | **`900 MB`** | `115.70 t/s` | **`106.72 t/s`** (`+32.7%`) | `2.1262` |
| **`semvm-native` `Qwen3-1.7B-Q4_K_M.gguf` (Native GGUF)** | **`2.0 MB` Rust+Metal** | **`560 ms`** | **`1.27 GB`** | **`382.19 t/s`** | **`69.10 t/s`** | **`1.4924`** |

- **Layer 2 Native RLS (`N=500`):** `500/500 (100.0%)` recall, `0/200` FP, `2.00 MB` fixed matrices, `6.8 ms` write, **`1.57 ms`** reload.
- **Layer 3 20-Task Nominal `TypedPipe`:** `19/20 (95%)` hidden tests vs `2/20 (10%)` unconstrained (`92.6 t/s`).
- **Layer 3 12-Task Live SQLite (`SemVM-SQL`):** `12/12 (100%)` exact results (`1.17×` faster than unconstrained).
- **Layer 3 OpenAI `ToolCallVM` (`tool-bench`, `rht4` KV):** **`6/6 (100.0%)`** vs `0/6 (0.0%)` unconstrained on BOTH MLX Safetensors and Native GGUF!

### 5. Causal Sink-Anchored `Centered-RHT-KV` (`k_mu = k[0]`, `ctx=2048`, `NIAH=1024`, Unseen Rust Code PPL)

Partition invariance (`16` vs `8+8` & `4+12` on `Qwen3-1.7B-Q4_K_M.gguf`): **`max_diff = 0.000000`** across `fp16`, `q8`, and `rht4`!

| Model | KV Mode | KV RAM | Total Metal | Prefill | Decode@ctx | Unseen PPL | NIAH (10% / 50% / 90%) |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen2.5-Coder-1.5B` | `fp16` (16b) | `56.0 MB` | `922.5 MB` | `833.6 t/s` | `88.43 t/s` | `1.9517` | `PASS / PASS / PASS` |
| `Qwen2.5-Coder-1.5B` | `q8` (8b) | `28.4 MB` | `894.9 MB` | `819.2 t/s` | `87.21 t/s` | `1.9336` | `PASS / PASS / PASS` |
| `Qwen2.5-Coder-1.5B` | `rht4` (4b, `3.86×`) | `14.5 MB` | `881.0 MB` | `770.5 t/s` | `87.93 t/s` | `1.9641` | `PASS / PASS / PASS` |
| **`Qwen2.5-Coder-1.5B`** | **`rht2` (2b, `7.47×`)** | **`7.5 MB`** | **`874.0 MB`** | **`785.5 t/s`** | **`85.03 t/s`** | **`1.9396`** | **`PASS / PASS / PASS` (beats FP16!)** |
| `Qwen3-1.7B-Q4_K_M.gguf` | `fp16` (16b) | `224.0 MB` | `1,303.6 MB` | `582.3 t/s` | `64.36 t/s` | `1.8550` | `PASS / PASS / PASS` |
| `Qwen3-1.7B-Q4_K_M.gguf` | `q8` (8b) | `113.8 MB` | `1,193.4 MB` | `577.5 t/s` | `63.46 t/s` | `1.8049` | `PASS / PASS / PASS` |
| **`Qwen3-1.7B-Q4_K_M.gguf`** | **`rht4` (4b, `3.87×`)** | **`57.9 MB`** | **`1,137.5 MB`** | **`545.7 t/s`** | **`60.19 t/s`** | **`1.7830`** | **`PASS / PASS / PASS` (beats FP16 & Q8!)** |
| `Qwen3-1.7B-Q4_K_M.gguf` | `rht2` (2b, `7.49×`) | `29.9 MB` | `1,109.5 MB` | `539.3 t/s` | `58.57 t/s` | `138.18` | `FAIL / FAIL / FAIL` *(QK-norm 2-bit limit)* |

### 6. FlashDecoding Split-KV (`12K` Context) & Zero-Weight Prompt-Lookup Speculative Decoding (100% Bit-Exact)

**A. FlashDecoding Split-KV at `12,288` tokens (`Qwen2.5-Coder-1.5B-4bit`, `ctx=16384`, `eff_len >= 4096`):**

| KV Mode | KV RAM | Single-Pass Decode@12K | FlashDecoding Split-KV Decode@12K | Speedup | Unseen PPL | NIAH (10% / 50% / 90%) |
|---|---:|---:|---:|---:|---:|---|
| `fp16` | `448.0 MB` | `39.30 t/s` | **`50.69 t/s`** | **`1.29×` (`+29.0%`)** | `1.9188` *(exact)* | `PASS / PASS / PASS` |
| **`rht4`** | **`115.5 MB`** (`3.88×`) | `31.29 t/s` | **`47.47 t/s`** | **`1.52×` (`+51.7%`)** | **`1.9259`** *(exact)* | **`PASS / PASS / PASS`** |

**B. Zero-Weight Prompt-Lookup Speculative Decoding (`qmm_simd_q4_bm8` + `draft <= 7`, Rust Code Refactor, `temp=0.0`, `rht4` KV):**

| Model (Architecture) | Baseline Decode | Prompt-Lookup Speculative | Real Speedup | Accepted Drafts | Bit-Exact Output | Extra Metal RAM |
|---|---:|---:|---:|---:|:---:|---:|
| **`Qwen2.5-Coder-1.5B-4bit`** (Pure Attention Dense) | `94.30 t/s` (`2.95s`) | **`174.63 t/s`** (`1.81s`) | **`1.85×` (`+85.2%`)** | `184/251` (`73.3%`) | **YES (100%)** | `+4.7 MB` |
| **`Ornith-1.5-9B-4bit`** (Hybrid GDN + GQA Dense) | `20.78 t/s` (`14.38s`) | **`36.18 t/s`** (`9.12s`) | **`1.74×` (`+74.1%`)** | `181/334` (`54.2%`) | **YES (100%)** | `+64.0 MB` |
| **`Qwen4-35B-A3B-4bit`** (Hybrid GDN + 256-Expert MoE) | `28.00 t/s` (`15.85s`) | **`34.03 t/s`** (`13.10s`) | **`1.22×` (`+21.5%`)** | `180/334` (`53.9%`) | **YES (100%)** | `+78.6 MB` |

*(Full structured metrics in [benchmarks/results_flashdecoding_speculative.json](benchmarks/results_flashdecoding_speculative.json).)*

### 7. Native GGUF MoE (Resident + NVMe Streaming), MLA + YaRN & Dynamic Non-Linear Quants (`ctx=4096`)

**A. `Qwen3-30B-A3B-UD-IQ2_XXS.gguf` (30.5B MoE, 48L, 128 Experts / Top-8, QK-Norm, 10 Mixed GGML Types incl. `IQ2_XXS`/`IQ2_XS`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`Q2_K`–`Q6_K`, `9.65 GiB`):**

| Mode | KV-Cache | Extra Disk | Cold Load | Metal RAM | Prefill (40 tok) | Decode (128 tok) | Held-Out PPL | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Resident** `[128/128]` | `fp16` (`384.0 MB`) | **`0 B`** | `4.96 s` | `10.07 GB` (`1.12 GB` RSS) | `74.62 t/s` | **`38.41 t/s`** | **`1.5836`** | Clean Dijkstra code; 1.83× faster than 8B dense at matching PPL! |
| **Resident** `[128/128]` | `rht4` (`99.1 MB`, `3.87×`) | **`0 B`** | `4.78 s` | **`9.79 GB`** | **`74.82 t/s`** | `37.84 t/s` (`36.69` chat) | `1.6503` | `3.87×` smaller KV cache |
| **NVMe Stream** `[64/128]` | `rht4` (`99.1 MB`) | **`0 B`** | **`0.41 s`** | **`5.38 GB`** (`-45%`) | `10.90 t/s` | **`12.84 t/s`** | **`1.6503`** *(bit-exact!)* | **`97.3%` arena hit** (`47,454` hits / `1,314` misses), **`5.07 GB/s`** NVMe |

**B. `DeepSeek-V2-Lite-Chat` (15.7B MoE, 27L, 64 Experts / Top-6, MLA + YaRN, `121.5 MB` FP16 Latent KV-Cache):**

| Format / Mode | Extra Disk | Cold Load | Metal RAM | Prefill (44 tok) | Decode (128 tok) | Held-Out PPL | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **MLX Safetensors 4-bit** (Resident) | `0 B` | — | `~9.1 GB` | — | **`45.11 t/s`** | `1.6166` | Weight-absorbed MLA + YaRN |
| **GGUF `Q4_K_M` Resident** `[64/64]` | **`0 B`** | `4.35 s` | `9.95 GB` | **`90.51 t/s`** | **`37.15 t/s`** (`37.62` chat) | **`1.5513`** | Native mixed `Q4_K`/`Q5_0`/`Q6_K`/`Q8_0` (beats MLX 4-bit PPL!) |
| **GGUF `Q4_K_M` NVMe Stream** `[32/64]` | **`0 B`** | **`0.40 s`** | **`5.41 GB`** (`-45.6%`) | `10.21 t/s` | `7.48 t/s` | **`1.5513`** *(bit-exact!)* | `86.1%` arena hit, **`7.35 GB/s`** effective NVMe resolve, heterogeneous per-layer `record_bytes` |

**C. Native GGUF Dynamic & Non-Linear Quants (Dense Qwen3, `ctx=4096`):**

| Model / Quant Format | Mode | Decode | Effective DRAM BW | Held-Out PPL |
|---|---|---:|---:|---:|
| **`Qwen3-4B-Instruct-2507-IQ4_NL.gguf`** (`IQ4_NL`) | `gguf-resident` | **`37.76 t/s`** | `~85 GB/s` | **`1.4912`** |
| **`Qwen3-4B-Instruct-2507-UD-IQ2_XXS.gguf`** (Dynamic mixed ultra-low-bit) | `gguf-resident` | **`35.44 t/s`** | — | `2.7317` |
| **`Qwen3-8B-IQ4_NL.gguf`** (`IQ4_NL`) | `gguf-resident` | **`20.99 t/s`** | **`93.6 GB/s`** *(78% of M4 peak!)* | **`1.5863`** |

*(Full structured metrics in [benchmarks/results_gguf_quants_mla_moe.json](benchmarks/results_gguf_quants_mla_moe.json).)*

---

## Feature & Architecture Comparison (`semvm-native` vs `mlx-lm` vs `Ollama` / `llama.cpp`)

| Capability | `semvm-native` | `mlx-lm` | `Ollama` (`llama.cpp`) |
|---|---|---|---|
| **Runtime Footprint** | **`2.7 MB` single binary** (0 Python, 0 `.venv`, 0 crates) | Python 3.12 + `.venv` + MLX (~400+ MB) | Go daemon + C++ runtime (~80+ MB) |
| **Cold Start (1.5B)** | **`170–560 ms`** | `~2,500 ms` | `~600–1,200 ms` (daemon) |
| **Weight Format** | **BOTH** HuggingFace/MLX `.safetensors` (mixed `FP16`/`BF16` + `Q2`–`Q8`) **AND** single/multi-shard `.gguf` dense & MoE across **22 GGML & OCP quants** (`Q2_K`–`Q6_K`, `Q5_0`, `IQ2_XXS`/`XS`/`S`, `IQ3_XXS`/`S`, `IQ4_NL`/`XS`, `MXFP4`, `NVFP4`, `F8_E4M3`, `MXFP8`) | Native MLX `.safetensors` | Requires GGUF conversion |
| **Prefill Engine** | **100% Composable `B=64` MMA GEMM + FlashAttention (`hd<=256`) + MLA/CSA2 + Mamba-2 SSD Chunked Scan + `GatedDeltaNet` + `HyperConnection`/`PLE` + GPU Expert-Grouped `SwitchGLU` MMA** (`861 t/s` @ 1K dense, `163 t/s` @ 1K 9B hybrid, `72 t/s` @ 1K 35B MoE) | Batched GEMM (`900 t/s` @ 1K) | Batched GEMM + FlashAttention |
| **KV-Cache Compression** | **Causal Sink-Anchored `Centered-RHT-Q4` (`3.87×`, beats FP16/Q8 PPL) & `RHT-Q2` (`7.5×`)** + MLA/CSA2 Latent KV + Ring-Buffer SW + Persistent `--session` Snapshots | Uniform Q8 / Q4 | Uniform Q8 / Q4 |
| **Beyond-RAM MoE (Safetensors & GGUF) on 24 GB** | **`38.4 t/s` (`Qwen3-30B-A3B UD-IQ2_XXS`, `10.1 GB`), `28.9 t/s` (`Qwen4-35B RHT-Q2`, `11.1 GB`), `5.2–12.8 t/s` Zero-Copy NVMe Streaming (Safetensors Q4 & Native GGUF MoE in `5.4–5.5 GB`, `0.40 s` load, exact PPL)** — **Zero-Disk (`0 B` extra)** + Zero-RAM Engram/PLE | OOM / `< 1 t/s` (macOS swap thrash) | OS `mmap` paging (~1–4 t/s under heavy swap) |
| **Vocabulary, FFN & Speculative Acceleration** | Built-in **`SpectralLMHead`** (`4.5×–9×`) + **`Adaptive-RMS`** + Zero-Disk GPU `RHT-Q3` dense MLPs + **Zero-Weight Prompt-Lookup Speculative Decoding (`qmm_simd_q4_bm8` + `< 1.5 ms` GPU Hybrid GDN/PLE Rollback: `1.22×–1.85×` bit-exact)** + **FlashDecoding Split-KV (`+51.7%` @ 12K `rht4`)** | Draft-model speculative | Draft-model / n-gram speculative |
| **Persistent $O(1)$ Memory** | Built-in **Sherman-Morrison RLS v2** (`.safetensors`, `1.5 ms` reload, zero KV growth) | External RAG | External RAG |
| **Semantic Execution VM** | Built-in Rust **`TypedPipeVM` + live `SqlVM` + OpenAI `ToolCallVM`** (algebraic effects, capability policies, byte-level DFA refinements, `DefCache`, `O(1)` `kv_rewind`) | External grammar only | GBNF syntax grammar only |
| **HTTP Server & Chat Templates** | **OpenAI (`/v1/*` incl. XML+JSON `tools` & capabilities) + Ollama (`/api/*`) + Pure-Rust Jinja2 AST + Recurrent Prefix Snapshots + SSE Keepalive/Cancel** | OpenAI (`/v1/*`) + Python Jinja2 | Ollama + OpenAI + Go templates |
| **Known Trade-offs** | Apple Silicon Metal only; single-stream serving (no multi-user continuous batching yet); vision/MTP heads not yet wired | Broadest Python VLM/LoRA ecosystem | Cross-platform (CUDA/Vulkan/CPU/Metal) + GUI/registry |

---

## Quick Start (`semvm-native`)

### 1. Build (Zero External Dependencies, ~10 Seconds)

Requires macOS on Apple Silicon (Xcode Command Line Tools + Rust toolchain).

```bash
cargo build --release -p semvm-native
# Offline build using bundled workspace cargo home:
CARGO_HOME=.cargo_home cargo build --release --offline -p semvm-native
```

### 2. Start the OpenAI + Ollama Compatible Chat Server

```bash
# Serve any Dense or GGUF model with configurable context window & causal RHT-KV
./target/release/semvm-native serve models/qwen2.5-coder-1.5b-4bit \
    --host 127.0.0.1 --port 8080 --ctx-size 8192 --kv-cache rht4

# Serve Ornith-1.5-9B (hybrid GatedDeltaNet + Gated Attention, 4.84 GB Metal, ~157–163 t/s prefill, ~22 t/s decode)
./target/release/semvm-native serve models/ornith-1.5-9b-4bit \
    --host 127.0.0.1 --port 8080 --ctx-size 32768 --kv-cache rht4

# Serve Qwen4-35B-A3B-4bit (32.18 GB on disk!) on a 24 GB Mac (~29 t/s decode, ~72 t/s prefill in 11.1 GB; or ~27 t/s RHT-Q3 in 14.8 GB!)
./target/release/semvm-native serve models/qwen4-35b-a3b-4bit \
    --port 8080 --ctx-size 32768 --profile fast --kv-cache rht4 --capabilities fs_read,db_read
```

Query with **any OpenAI SDK, Pi, OpenCode, Cursor, Open WebUI, or `curl`** (SSE streaming + keepalive + automatic multi-turn Prefix KV-Cache & recurrent snapshot reuse):

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write Dijkstra in Python."}],
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.05,
    "stream": true
  }'
```

Or using the **Ollama `/api/chat` format**:

```bash
curl http://127.0.0.1:8080/api/chat \
  -d '{"model":"local","messages":[{"role":"user","content":"Hello!"}],"stream":false,"options":{"num_ctx":4096,"temperature":0.2,"num_predict":128}}'
```

### 3. CLI Commands (Zero Python)

```bash
# Hardware auto-detection & relative Beyond-RAM plan (24 GB / 64 GB / 128 GB+)
./target/release/semvm-native inspect models/qwen4-35b-a3b-4bit

# Zero-Python AOT compiler: compile ANY MoE checkpoint (FP16/BF16/Q4/Q8) to Beyond-RAM .slab
./target/release/semvm-native compile models/qwen4-35b-a3b-4bit --mode rht_q2   # or rht_q3 | q4

# Direct inference on MLX safetensors OR standalone .gguf files with Causal Centered-RHT-KV!
./target/release/semvm-native run models/qwen4-35b-a3b-4bit --profile quality --chat --prompt "Explain Hadamard transforms." --max-tokens 128
./target/release/semvm-native run models/gguf/Qwen3-1.7B-Q4_K_M.gguf --chat --kv-cache rht4 --prompt "Explain Hadamard transforms." --max-tokens 128

# Native KV-cache compression benchmark (RAM + Prefill + Decode@ctx + Unseen PPL + 3-depth NIAH!)
./target/release/semvm-native kv-bench models/qwen2.5-coder-1.5b-4bit --ctx-size 2048 --niah-len 1024 --kv-cache fp16,q8,rht4,rht2
./target/release/semvm-native kv-bench models/gguf/Qwen3-1.7B-Q4_K_M.gguf --ctx-size 2048 --niah-len 1024 --kv-cache fp16,q8,rht4,rht2

# Live schema-aware SQLite agent (direct C-ABI to macOS libsqlite3)
./target/release/semvm-native sql models/qwen2.5-coder-1.5b-4bit --question "Top US users by total spend"

# Persistent O(1) Layer 2 RLS parametric memory (v2)
./target/release/semvm-native memory ./session_mem write "db_port" "6432"
./target/release/semvm-native memory ./session_mem recall "db_port"
./target/release/semvm-native memory ./session_mem bench 500

# Pure-Rust SemVM Tool-Calling benchmark (unconstrained vs ToolCallVM on Safetensors or GGUF)
./target/release/semvm-native tool-bench models/qwen2.5-coder-1.5b-4bit --kv-cache rht4
./target/release/semvm-native tool-bench models/gguf/Qwen3-1.7B-Q4_K_M.gguf --kv-cache rht4

# Reproducible benchmarks + numerical parity check against mlx-lm
./target/release/semvm-native parity models/qwen2.5-coder-1.5b-4bit --max-tokens 32
./target/release/semvm-native bench models/qwen4-35b-a3b-4bit --profile fast --ppl --max-tokens 64
```

---

## Verification Suite

```bash
# 100% pure-Rust unit, integration & live Metal GPU regression suite (92/92 passing, 0 warnings)
CARGO_HOME=.cargo_home cargo test --workspace --offline -- --test-threads=1

# End-to-end SemVM Tool-Calling verification (Safetensors + Native GGUF, 0 Python)
./target/release/semvm-native tool-bench models/qwen2.5-coder-1.5b-4bit --kv-cache rht4
./target/release/semvm-native tool-bench models/gguf/Qwen3-1.7B-Q4_K_M.gguf --kv-cache rht4
```

---

## Repository Layout

- [`crates/semvm-native/`](crates/semvm-native/) — Standalone `2.7 MB` model-agnostic Rust + Metal binary (`metal_bridge.mm`, `kernels.metal`, `universal.rs`, `gguf.rs`, `jinja.rs`, `json.rs`, `nvme_arena.rs`, `compiler.rs`, `server.rs`, `sampler.rs`, `tokenizer.rs`, `safetensors.rs`, `memory.rs`, `sqlite.rs`).
- [`crates/semvm-core/`](crates/semvm-core/) — Zero-dependency pure-Rust CSR `TokenTrie`, `TypedPipeVM`, `SqlVM`, `ToolCallVM`, `effects.rs` (algebraic effects, capability policies, byte-level DFA refinements, `DefCache`), `SearchController` (EGTS + `SemVM-Burst`), `SlabReader`, and `ZeroCopyArena`.
- [`benchmarks/`](benchmarks/) — Raw verified hardware benchmark logs and JSON result tables (including `Qwen4-35B-A3B-4bit`, `DeepSeek-V2-Lite-Chat` MLX & GGUF Resident/Streaming, `Qwen3-4B/8B` `IQ4_NL`/`UD-IQ2_XXS`, `Ornith-1.5-9B-MLX-4bit`, `Muse-Glimmer-1.5-30B-4bit`, `Qwen3-1.7B-Q4_K_M.gguf`, and `Qwen2.5-Coder-1.5B-4bit`).
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Deep architectural specification.
