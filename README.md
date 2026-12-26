# `semvm` — Pure Rust + Apple Silicon Metal Local AI Engine

**A `1.5 MB` standalone native binary (`semvm-native`) — 100% model-agnostic, zero Python, zero `.venv`, zero MLX, zero `llama.cpp`, zero external Rust crates — built from first principles to break the physical ceilings of local LLM inference on Apple Silicon.**

Validated on an **Apple M4 (24 GB unified RAM, `17.76 GB` Metal recommended working set, ~120 GB/s memory bandwidth, ~3.5 GB/s NVMe SSD)** — and designed with a **hardware-relative memory planner** so the exact same architecture scales from 30B–35B on a 24 GB Mac to 200B–670B+ on a 128 GB+ Mac.

Runs **BOTH** HuggingFace/MLX `.safetensors` checkpoints **AND** standalone `.gguf` files (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q3_K`, `IQ4_XS`, `Q8_0`, `Q4_0`, `F16`/`BF16`/`F32`) directly with **zero conversion, zero `config.json`, and zero `tokenizer.json`**.

---

## Why `semvm` Exists (and What Makes It Different)

Local AI on consumer unified-memory hardware hits three hard walls:

1. **The Relative Memory Wall ("Beyond-RAM Execution"):** Once a model's quantized weights cross the host's Metal working set (e.g., `20.39 GB` on a 24 GB Mac, or `200 GB+` on a 128 GB Mac), standard runtimes (`mlx-lm`, naive OS swap, layer-by-layer offloading) collapse from ~40 tok/s to **`< 0.8 tok/s`** due to macOS swap thrashing.
2. **The Memory-Bandwidth Wall (Autoregressive Decode = DRAM-Bound):** Single-token decoding reads billions of weights per token (`lm_head` alone reads `122 MB–672 MB` per token on 150k–248k vocabularies; dense SwiGLU FFNs waste ~55% of memory traffic on near-zero activations).
3. **The Reliability & Memory Wall:** Long contexts blow up KV-cache linearly in RAM, and small/quantized local models hallucinate schemas, swap units/arguments, and produce invalid SQL/code even when they "know" the logic.

`semvm` attacks all three walls natively in a **single `1.5 MB` model-agnostic Rust + Objective-C++/Metal binary** with a built-in **OpenAI + Ollama compatible HTTP server**.

```mermaid
flowchart LR
    Client["OpenAI / Ollama Client / CLI"] --> Server["semvm-native serve (HTTP + SSE/NDJSON + Prefix KV-Cache)"]
    Server --> Engine["Universal Composable Metal Engine (FP16/BF16 & Q2-Q8 Mixed-Precision)"]
    Engine --> BeyondRAM["Beyond-RAM Engine: RHT-64 Q2/Q3 + Single-CmdBuf MTLSharedEvent NVMe Arena"]
    Engine --> Layer1["Layer 1: Adaptive-RMS Sparse SwiGLU + SpectralLMHead (Strided-Bucket Top-3)"]
    Engine --> Layer2["Layer 2: Persistent O(1) Sherman-Morrison RLS Parametric Memory"]
    Engine --> Layer3["Layer 3: Rust CSR TokenTrie + Nominal Types + Live SQLite SqlVM + SemVM-Burst"]
```

---

## Key Mathematical & Systems Discoveries

Every component in `semvm` went through a strict scientific cycle: **Mathematical Hypothesis → Real-Weight Falsification Test → Native Metal/Rust Implementation → End-to-End Hardware Measurement.**

### What Worked (Verified on Real Weights & Apple M4 Silicon)

1. **Single-Command-Buffer Bidirectional `MTLSharedEvent` Handshake (`GPU ↔ CPU ↔ NVMe`):**
   - *Problem:* Streaming MoE experts from NVMe in Python/MLX forces 40 full CPU↔GPU command-queue flushes (`mx.eval`) + intermediate `Vec<u8>` copies + `mx.stack` per token (~`72 ms/tok` of pure sync bubble).
   - *Breakthrough:* All 40 MoE layers live in **1 contiguous `MTLBuffer` (`StorageModeShared`) per layer** and execute inside **1 single `MTLCommandBuffer` per token** using two `MTLSharedEvent`s (`gpu_ready_ev` and `cpu_ready_ev`). After each layer's router runs on GPU, it signals `gpu_ready_ev` without ending the command buffer; CPU spin-polls in **~200 ns** (vs `~1,800 µs` OS semaphore wakeup), fires bounded Lookahead Prefetch for layer `l+1` via direct `pread()` **straight into `MTLBuffer` slots (zero `Vec<u8>`, zero `memcpy`)**, resolves layer `l`'s intrusive O(1) LRU slots, and signals `cpu_ready_ev`.
   - *Measured Result (`Qwen3.5-35B-A3B` Exact Q4 in `5.65 GB` RAM):* **`10.09 tok/s`** (`+65%` faster than Python+MLX `6.12 tok/s`, `620 MB` less RAM, `90.4%` cache hit, `2.71 GB/s` NVMe, exact `PPL = 1.3780`).

2. **Fast Walsh-Hadamard Randomized Rotation (`RHT-64` / `FWHT-64`) + Gaussian Clipping (`1.85σ`):**
   - *Math:* Rotating weight blocks by an orthogonal Walsh-Hadamard matrix $Q_{64} = \mathrm{diag}(s) H_{64}$ spreads heavy-tailed weight outliers into near-Gaussian distributions before 2-bit / 3-bit affine quantization, while $W Q_{64} (x Q_{64})^\top = W x^\top$ holds identically. In Metal, `rotate_rht64` runs as a 6-stage butterfly in `threadgroup` memory in **`< 2 µs`** with zero extra matrix storage.
   - *Measured Result (`Qwen3.5-35B-A3B`, `20.39 GB` on disk):*
     - **`RHT-64 Q3` (`14.55 GB` Metal):** **`41.39 tok/s`**, held-out **`PPL = 1.3876`** (`ΔPPL = +0.0045` vs lossless Q4 `1.3831` — **>50× faster** than stock `mlx-lm < 0.8 tok/s`).
     - **`RHT-64 Q2` (`10.80 GB` Metal):** **`42.39 tok/s`**, held-out **`PPL = 1.4275`**, cutting RAM by **47%** (`7+ GB` headroom on 24 GB Mac).

3. **Algebraic Scale/Bias Factoring in Q4 Metal QMV (`qmv_q4`):**
   - *Math:* Instead of dequantizing each nibble with `fma(q, s, b) * x` (16 ALU ops per 8 weights), factor out `s` and `b` per 16-weight chunk:
     $$\sum_{k} (q_k \cdot s + b) x_k = s \sum_{k} q_k x_k + b \sum_{k} x_k$$
     Combined with 2-row-per-SIMD-group register sharing of `x` (`uint2` coalesced 64-bit loads) and compile-time `template <uint BITS, bool IS_BF16>` specialization for `SwitchGLU`, this beats stock `mlx-lm` even on exact dense Q4 (`91.89 tok/s` vs `80.40 tok/s` on `Qwen2.5-Coder-1.5B`).

4. **Universal `SpectralLMHead` (`Strided-Bucket Top-3`, Zero Atomics, Zero `argpartition`):**
   - *Discovery:* Offline Activation-PCA basis $V_r$ (`r = 320`) compresses `U_r = W_{lm} V_r` to Q4 (`27.3 MB` vs `122 MB` on 1.5B; `44.7 MB` vs `286 MB` on 35B). At runtime, a specialized 1-thread-per-row `qmv_q4_small_k` computes `approx = U_r (V_r^\top h)`, then `B = 512` coalesced strided buckets (`row = b, b+B, ...`) break BPE frequency clustering and emit `M = 1,536` candidates with **zero atomics and zero sorting**, followed by exact Q4 evaluation on those `1,536` rows (**99.69% exact Top-1**, **4.5×–9.1×** faster `lm_head`).

5. **Sensitivity-Calibrated `Adaptive-RMS` Sparse SwiGLU + Disk-Cached `W_down_T`:**
   - Single-pass RMS threshold compaction (`silu_rms_compact`, zero register spill at 512 threads on M4) + neuron-major transposed `W_down_T` (cached in `.semvm_cache/` for **`167 ms`** cold load) prunes ~50–55% of dead FFN neurons dynamically per token.

6. **Layer 2 Persistent $O(1)$ Sherman-Morrison RLS Parametric Memory (`q^\top P q < 1.0`):**
   - Maintains shared inverse-covariance matrices $P_b$ and fast weights $W_b$ across hashed banks with exact rank-1 Sherman-Morrison updates and an exact spectral novelty gate ($q^\top P q < 1.0$ for known facts vs $\gg 1.0$ for unseen queries). Achieves **100.0% recall** (`500/500`, `0/200` unseen FP in `2.00 MB` fixed RAM; `2,000/2,000` in `6.5 MB`), **`1.57 ms`** reload from disk, zero KV-cache growth.

7. **Layer 3 In-Process Rust Semantic VM (`TypedPipeVM`, Live `SqlVM` over `-lsqlite3`, OpenAI `ToolCallVM`, `SemVM-Burst`):**
   - Frozen CSR `TokenTrie` + Nominal Unit Types + Floyd-Warshall type reachability + Execution-Guided Tree Search (EGTS) + Zero-Draft Semantic Bursting + O(1) `kv_rewind`. Raises `Qwen2.5-Coder-1.5B` hidden-test accuracy on 20 nominal-type tasks from **`10% (2/20)` → `95% (19/20)`** while running *faster* (`2,437 ms` vs `2,669 ms`), and enforces **100% schema-valid OpenAI Tool-Calling (`12/12` vs `0/12` unconstrained)** across both MLX Safetensors and Native GGUF!

8. **Shift-Invariant Centered Orthogonal KV-Cache Compression (`Centered-RHT-KV`) + Ring-Buffer Sliding Window:**
   - *Discovery & Theorem:* Naive Hadamard / Polar / TurboQuant KV-cache rotation **catastrophically fails on real models** (`PPL = 8,754.96` on `Qwen2.5-1.5B`!) because Layer 0 keys carry a massive common-mode channel bias (`||μ|| = 888.2` from `k_proj.bias`), which rotation smears into every coordinate so quantization noise overwhelms the true signal.
   - *Our Exact Identity:* Because softmax attention is strictly shift-invariant in key space, for **any** fixed common-mode vector $\mu_h \in \mathbb{R}^d$ (estimated causally from the first prefix chunk, excluding BOS sink `t=0`), and orthogonal randomized Walsh-Hadamard transform $H = H_d \mathrm{diag}(s) / \sqrt{d}$:
     $$\mathrm{softmax}_t\!\left(\frac{q^\top k_t}{\sqrt{d}}\right) \equiv \mathrm{softmax}_t\!\left(\frac{q^\top (k_t - \mu_h)}{\sqrt{d}}\right) = \mathrm{softmax}_t\!\left(\frac{(Hq)^\top H(k_t - \mu_h)}{\sqrt{d}}\right)$$
     **Subtracting $\mu_h$ cancels out of softmax identically with ZERO de-centering cost in attention!** After centering + FWHT, coordinate kurtosis drops from **`12.69` (max `21.45`) → `2.79`** (isotropic Gaussian $\mathcal{N}(0,\sigma^2)$), so a fixed **1D Lloyd-Max Optimal Gaussian Quantizer** (`LM4_LUT` / `LM2_LUT` in Metal `constant float` registers) needs **ONLY 1 FP16 RMS scale $\sigma$ per head vector**! During attention, $Q$ is rotated ONCE, `K` and `V` are scanned directly in the Hadamard domain (coalesced 16-bit `ushort` / 8-bit `uchar` per lane), and ONE inverse FWHT runs on the final output vector.
   - *Measured Result (`16,384` context on `Qwen2.5-1.5B`, 4K NIAH + unseen Rust code PPL):*
     - **`Centered-RHT-Q4` (`rht4`, `115.5 MB` = `3.88×` smaller than FP16, `7.76×` smaller than FP32, `2.0×` smaller than Q8):** **`PPL = 1.8887`** (vs `1.8886` FP16 — **beats `Q8`'s `1.8981` at HALF the RAM!**), **`60.4 t/s` decode@4K**, **3/3 (100%) NIAH PASS**!
     - **`Centered-RHT-Q2` (`rht2`, `59.5 MB` = `7.53×` smaller than FP16, `15.1×` smaller than FP32):** **`PPL = 1.9810`**, **`61.9 t/s` decode@4K**, **3/3 (100%) NIAH PASS**!
     - **30B Model at 16K Context (`Muse-Glimmer-1.5-30B`):** Combining `Centered-RHT-Q4` + Ring-Buffer Sliding Window fits **16,384 tokens in just `73.8 MB` KV RAM** (`22×` smaller than FP32)!

9. **Apple Silicon `simdgroup_half8x8` Fused Dequant GEMM (`BM=64, BN=64, BK=32`) + Hardware-MMA Online FlashAttention-Metal:**
   - Cooperative 256-thread tile dequantizer (`1 uint32` Q4 word per thread, `half4` vectorized FMA) feeding Apple M4's hardware `simdgroup_half8x8` MMA units (`16` floats/lane, ZERO register spill!) + tiled `BQ=16 × BKV=32` `simdgroup_half8x8` Online FlashAttention-Metal directly over `FP16` / `Q8` / `Centered-RHT-Q4` / `Centered-RHT-Q2` KV-cache (ZERO $O(T^2)$ memory!).
   - Jumps `Qwen2.5-1.5B` 1K prefill **`10.1×`** (`~85 t/s → 860.8 t/s`, matching `mlx-lm`'s `899.7 t/s` while using **`2.05×–3.04×` LESS Metal RAM**!).

10. **Unified GGUF Quantization Algebra + Zero-Dependency Pure-Rust Jinja2 AST Engine + `F_NOCACHE` Direct-to-`MTLBuffer` Loading:**
    - Loads `.gguf` files directly (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`) feeding both 2-row X-sharing `qmv_gguf` and hardware-MMA `qmm_simd_gguf`, with embedded tokenizer & Jinja2 template!
    - Pure-Rust Jinja2 AST evaluator (`src/jinja.rs`, zero crates) executes real 2026 templates including **Meta `Muse-Glimmer-1.5-30B`'s 290-line macro/namespace template**, `Qwen2.5`, and `Qwen3` GGUF!
    - macOS `F_NOCACHE` + `pread()` direct into `MTLBuffer` eliminates 17+ GB UBC page-cache double-buffering on large models, cutting `Muse-Glimmer-30B` cold load **`3.5×` (`43.9 s → 12.5 s`)**!

### Falsified Hypotheses (Documented Honestly So Nobody Wastes Time Repeating Them)

| Hypothesis Tested | Real Hardware Outcome | Why It Failed |
|---|---|---|
| **Exact Cauchy-Schwarz branch-and-bound pruning on `lm_head` / `W_gate`** | Rejected | Real mid-layer weights and `lm_head` have high effective spectral rank; worst-case residual norm $\|e_i\|_2 \|h_\perp\|_2$ stays too wide to prune tightly. Replaced by `SpectralLMHead` (`Strided-Bucket Top-3`, 99.69% Top-1). |
| **Linear Ridge+SVD predictors for FFN neuron sparsity** | Rejected | Low recall on top-activation SwiGLU neurons and worse perplexity than direct `W_gate` RMS thresholding (`Adaptive-RMS`). |
| **2-row-per-SIMD-group unrolling inside Q3 `SwitchGLU`** | Rejected (`34.8 → 26.7 t/s`) | Holding two rows of Q3 unpack pointers + `s/b` live simultaneously caused register spill on Apple M4 10-core GPU. Reverting to 1 row/SIMD group + compile-time `template<BITS, IS_BF16>` jumped `RHT-Q3` to **`41.39 tok/s`**. |
| **Unbounded background NVMe Lookahead Prefetch queue** | Rejected (`1.62 GB/s` SSD) | Unbounded prefetches from stale layers `l-2, l-1` saturated NVMe and starved demand reads. Bounding queue depth (`<= 4`) + high-priority front insertion lifted Q4 streaming to **`10.09 tok/s`** (`2.71 GB/s`). |
| **Zero-initializing 10–14 GB weight `MTLBuffer`s via `memset`** | Rejected (`+3–4 s` cold load) | Single-threaded CPU `memset` before `pread()` wasted seconds. Adding `sm_buf_alloc_uninit` cut cold load dramatically. |
| **Weight-SVD (`W^\top W`) for `SpectralLMHead` on ultra-wide `H = 6,656` (`Muse-Glimmer-30B`)** | Rejected (output drift at `r=320`) | Weight-SVD spreads basis capacity across all 202k vocab rows (mostly rare/non-English tokens) instead of the real activation manifold; at `r = 320` (`4.8%` of `6,656`) Top-1 accuracy drops sharply. `SpectralLMHead` **must** use Activation-PCA ($E[hh^\top]$). |
| **Aggressive `Adaptive-RMS` (`α = 0.60`) before `post_feedforward_layernorm` (sandwich norms)** | Rejected on `Muse-Glimmer-30B` | On architectures with post-FFN RMSNorm (`CenteredRMSNorm`, `eps=1e-8`), pruning ~50% of neurons alters the RMS denominator and amplifies residual noise across 48 layers. Works cleanly on standard pre-norm SwiGLU (`Qwen2.5`), requires exact FFN or much lower `α` on sandwich-norm models. |
| **Uncentered Hadamard / PolarQuant / TurboQuant KV-cache rotation (`K @ R`)** | Rejected (`PPL = 8,754.96` on Qwen2.5!) | Layer 0 keys carry a massive common-mode channel bias (`||μ|| = 888.2`); rotating without centering smears `μ` across all 128 dims so quantization noise destroys softmax. Fixed completely by **Shift-Invariant `Centered-RHT-KV`** (`PPL 8,754.96 → 1.8887`). |
| **Pure 2-bit `Centered-RHT-Q2` on QK-Norm models (`Qwen3-1.7B`)** | Mixed (`Qwen2.5`: 3/3 NIAH, `PPL=1.98` vs `Qwen3`: 1/3 NIAH, `PPL=33.2`) | Per-head `q_norm`/`k_norm` in Qwen3 creates sharper logit distributions sensitive to 2-bit noise; **`Centered-RHT-Q4` (`rht4`, 4-bit, `3.88×` vs FP16)** is 100% lossless on BOTH (`PPL 1.3500` vs `1.3935` FP16, 3/3 NIAH PASS) and is therefore what `--kv-cache auto` selects. |
| **`mmap` + `memcpy` weight loading for 15–20 GB checkpoints on 24 GB Mac** | Rejected (`43.9 s` load, swap pressure) | `mmap` populates 17 GB of macOS Unified Buffer Cache while `MTLBuffer` allocates another 15 GB (= 32 GB peak demand). Switching shards `> 1 GB` to `fcntl(F_NOCACHE)` + `pread()` cut cold load **`3.5×` (`43.9 s → 12.5 s`)**. |

---

## Verified Hardware Benchmarks (Apple M4, 24 GB Unified RAM / `17.76 GB` Metal Working Set)

### 1. Beyond-RAM 35B MoE — `Qwen3.5-35B-A3B-4bit` (`20.39 GB` on disk > `17.76 GB` Metal limit)

| Engine / Profile | Runtime | Cold Load | Metal RAM | Prefill | Decode | Held-Out PPL | Speedup vs Stock `mlx-lm` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Stock `mlx-lm` Q4 (baseline)** | Python + MLX | `31.13 s` | `19.78 GB` | — | `< 0.80 t/s` | `1.3831` | `1.0×` (swap thrash) |
| `semvm` Python+MLX `RHT-Q2 + Spectral` | Python + MLX | `6.59 s` | `11.94 GB` | — | `40.54 t/s` | `1.4303` | `~50×` |
| `semvm` Python+MLX `RHT-Q3` | Python + MLX | `8.23 s` | `15.93 GB` | — | `33.68 t/s` | `1.3860` | `~42×` |
| `semvm` Python+MLX `HyperSlab Q4` (6.3 GB) | Python + MLX | `2.23 s` | `6.27 GB` | `15.0 t/s` | `6.12 t/s` | `1.3831` | `~7.6×` |
| **`semvm-native` `fast` (`RHT-Q2 + Spectral`)** | **`1.2 MB` Rust+Metal** | **`7.51 s`** | **`10.80 GB`** | **`45.85 t/s`** | **`42.39 t/s`** | **`1.4275`** | **`> 53×` (`-1.14 GB` vs MLX)** |
| **`semvm-native` `quality` (`RHT-Q3 + Spectral`)** | **`1.2 MB` Rust+Metal** | `10.08 s` | **`14.55 GB`** | **`43.78 t/s`** | **`41.39 t/s`** | **`1.3876`** | **`> 51×` (`+22.9%` vs MLX, `-1.38 GB`)** |
| **`semvm-native` `stream_q4` (Exact Q4, 64/256)** | **`1.2 MB` Rust+Metal** | **`2.28 s`** | **`5.65 GB`** | `8.31 t/s` | **`10.09 t/s`** | **`1.3780`** | **`> 12.6×` (`+65%` vs MLX, `3.5×` less RAM)** |
| **`semvm-native` `stream_q2` (`RHT-Q2`, 112/256)** | **`1.2 MB` Rust+Metal** | **`1.55 s`** | **`5.53 GB`** | `9.57 t/s` | **`14.58 t/s`** | **`1.4275`** | **`> 18×` (`3.6×` less RAM)** |

*(Full raw logs in [benchmarks/results_native_qwen35.txt](benchmarks/results_native_qwen35.txt).)*

### 2. Dense Engine + All 3 Layers — `Qwen2.5-Coder-1.5B-4bit` (`0.81 GB`)

Exact numerical parity vs `mlx-lm`: **`32/32` (100.0%) bit-identical greedy tokens**, top-1 logit relative error **`3.1 × 10⁻⁴`**.

| Engine / Mode | Runtime | Cold Load | Metal RAM | Decode | Notes |
|---|---|---:|---:|---:|---|
| Stock `mlx-lm` Q4 (Python) | Python + MLX | `~2,500 ms` | `~950 MB` | `80.40 t/s` | Official baseline |
| **`semvm-native` Dense Exact** | **`1.2 MB` Rust+Metal** | **`132.1 ms`** | **`889.4 MB`** | **`91.89 t/s`** | **`+14.3%` faster, `~19×` faster cold load** |
| **`semvm-native` + `SpectralLMHead`** | **`1.2 MB` Rust+Metal** | **`127.6 ms`** | **`916.4 MB`** | **`101.32 t/s`** | `qmv_q4_small_k` + Strided-Bucket Top-3 |
| **`semvm-native` Full L1 (`Adaptive-RMS 0.60 + Spectral`)** | **`1.2 MB` Rust+Metal** | **`167.0 ms`** | `1,094 MB` | **`102.40 t/s`** | Cached `W_down_T` on disk |
| **`semvm-native --universal`** | **`1.2 MB` Rust+Metal** | `2,055 ms` | `944.6 MB` | **`94.68 t/s`** | Composable universal engine (32/32 exact match) |

- **Layer 2 Native RLS (`N=500`):** `500/500 (100.0%)` recall, `0/200` FP, `2.00 MB` fixed RAM, `6.8 ms` write, **`1.57 ms`** reload.
- **Layer 3 20-Task Nominal `TypedPipe`:** `19/20 (95%)` hidden tests vs `2/20 (10%)` unconstrained (`92.6 t/s`, `2,437 ms` vs `2,669 ms`).
- **Layer 3 12-Task Live SQLite (`SemVM-SQL`):** `12/12 (100%)` exact results, `535.7 ms` avg vs `624.7 ms` unconstrained (`1.17×` faster, `0` dense `lm_head` calls).

### 3. Dense 30B (Meta 2026) — `Muse-Glimmer-1.5-30B-MLX-4bit` (`17.40 GB`, `52` Layers, `1,037` Mixed-Precision Per-Tensor Overrides)

Real-world validation of `semvm-native`'s **Universal Composable Engine** on Meta's 2026 dense 30B model (`lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit`: `418` `Q4 g=64` + `200` `Q4 g=32` + `100` `Q8 g=32` mixed-precision text tensors, scaleless embed RMSNorm, scaleless QK-norm × `3.87`, `[3 sliding(2048)+RoPE, 1 full+NoPE]`, sigmoid attention output gate, 4 `CenteredRMSNorm` per layer, `logit_softcap = 20`):

| Engine / Mode | Runtime | Peak Metal RAM | Prefill | Decode | Held-Out PPL | Notes |
|---|---|---:|---:|---:|---:|---|
| **Official `mlx-lm` (`stream_generate`)** | Python + MLX | `16.17 GB` | `3.78 t/s` | `3.97 t/s` | `1.3353` | Hits Metal working-set pressure on 24 GB Mac |
| **`semvm-native` Universal Exact (warmed)** | **`1.2 MB` Rust+Metal** | **`14.81 GB`** | **`6.36 t/s`** | **`6.26 t/s`** | **`1.3350`** | **`+57.7%` faster decode, `+68.3%` faster prefill, `-1.36 GB` RAM, exact PPL parity (`Δ=0.0003`), `92.7 GB/s` sustained** |
| **`semvm-native serve` (`--ctx-size 2048`)** | **`1.2 MB` Rust+Metal** | `15.16 GB` | `5.45 t/s` (Turn 2) | `3.94 t/s` (Turn 2) | `1.3350` | Live OpenAI `/v1/chat/completions` multi-turn chat verified on 24 GB Mac |

*(Raw outputs saved in [benchmarks/results_native_glimmer30b.txt](benchmarks/results_native_glimmer30b.txt) and [benchmarks/results_mlx_glimmer30b.txt](benchmarks/results_mlx_glimmer30b.txt).)*

### 4. Hardware-MMA Prefill & `Centered-RHT-KV` Long-Context Benchmarks (`16K / 32K` Context, 4K NIAH, Unseen Code PPL)

#### Prefill Head-to-Head (`Qwen2.5-Coder-1.5B-4bit`, `simdgroup_half8x8` + MMA FlashAttention vs `mlx-lm`)

| Prompt Length | `mlx-lm` Prefill | `mlx-lm` Peak Metal | `semvm-native` (`fp16`) | `semvm-native` (`rht4`) | Metal RAM (`semvm` vs `mlx-lm`) |
|---:|---:|---:|---:|---:|---|
| `128 tok` | `889.5 t/s` (`144 ms`) | `1,175 MB` | `626.7 t/s` (`179 ms`) | **`724.2 t/s` (`155 ms`)** | **`881 MB` vs `1,175 MB` (`-25%`)** |
| `1,024 tok` | `899.7 t/s` (`1.14 s`) | `1,893 MB` | **`860.8 t/s` (`1.17 s`)** | **`820.0 t/s` (`1.23 s`)** | **`881–923 MB` vs `1,893 MB` (`2.1×` less RAM!)** |
| `4,096 tok` | `825.8 t/s` (`4.96 s`) | `2,733 MB` | **`683.0 t/s` (`5.90 s`)** | **`629.3 t/s` (`6.41 s`)** | **`900–993 MB` vs `2,733 MB` (`2.8×–3.0×` less RAM!)** |

#### Native KV-Cache Compression (`ctx_size = 16,384`, 4K NIAH at 10%/50%/90% Depth, Unseen Rust Code PPL `1024→1152`)

| Model | KV Mode | KV RAM (`16K` / `4K`) | Total Metal | Prefill | Decode@ctx | Unseen PPL | NIAH (10% / 50% / 90%) |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen2.5-Coder-1.5B` (`ctx=16K`, `NIAH=4K`) | `fp16` (16b) | `448.0 MB` | `1,314.5 MB` | `685.1 t/s` | `68.66 t/s` | `1.8886` | `PASS / PASS / PASS` |
| `Qwen2.5-Coder-1.5B` (`ctx=16K`, `NIAH=4K`) | `q8` (8b baseline) | `227.5 MB` | `1,094.0 MB` | `648.6 t/s` | `65.47 t/s` | `1.8981` | `PASS / PASS / PASS` |
| **`Qwen2.5-Coder-1.5B` (`ctx=16K`, `NIAH=4K`)** | **`rht4` (`Centered-RHT-Q4`)** | **`115.5 MB` (`3.88×` vs FP16)** | **`982.0 MB`** | **`604.9 t/s`** | **`60.40 t/s`** | **`1.8887`** | **`PASS / PASS / PASS` (beats Q8 at ½ RAM!)** |
| **`Qwen2.5-Coder-1.5B` (`ctx=16K`, `NIAH=4K`)** | **`rht2` (`Centered-RHT-Q2`)** | **`59.5 MB` (`7.53×` vs FP16)** | **`926.0 MB`** | **`587.0 t/s`** | **`61.93 t/s`** | **`1.9810`** | **`PASS / PASS / PASS`** |
| `Qwen2.5-Coder-1.5B` (`ctx=32K`) | `rht4` / `rht2` | **`231 MB` / `119 MB`** | `1,098 / 986 MB` | — | **`94.5 / 94.4 t/s`** | — | Verified 32K capacity |
| `Muse-Glimmer-1.5-30B` (`ctx=16K`) | `rht4` + Ring-Buffer SW | **`73.8 MB` (`22×` vs FP32!)** | `15.05 GB` | — | — | — | Coherent 30B @ 16K ctx (`load = 12.5 s` via `F_NOCACHE`) |
| **`Qwen3-1.7B-Q4_K_M.gguf` (Native GGUF, `ctx=4K`, `NIAH=1K`)** | `fp16` (16b) | `448.0 MB` | `1,527.6 MB` | **`590.7 t/s`** | `40.18 t/s` | `1.3935` | `PASS / PASS / PASS` |
| **`Qwen3-1.7B-Q4_K_M.gguf` (Native GGUF, `ctx=4K`, `NIAH=1K`)** | **`rht4` (`Centered-RHT-Q4`)** | **`115.6 MB`** | **`1,195.2 MB`** | **`548.1 t/s`** | **`40.21 t/s`** | **`1.3500`** | **`PASS / PASS / PASS`** |
| `Qwen3-1.7B-Q4_K_M.gguf` (Native GGUF, `ctx=4K`, `NIAH=1K`) | `rht2` (`Centered-RHT-Q2`) | `59.6 MB` | `1,140.2 MB` | `532.0 t/s` | `40.37 t/s` | `33.1571` | `FAIL / FAIL / PASS` (QK-norm sensitive at 2-bit) |

### 5. End-to-End OpenAI HTTP `/v1/chat/completions` SemVM Tool-Calling (`ToolCallVM`)

6 real multi-tool JSON-Schema tasks (`get_weather`, `transfer_funds`, `schedule_job` with strict `string`, `integer`, `number`, `boolean`, `enum`, and `required` key constraints) executed via `semvm-native tool-bench` and over live HTTP `/v1/chat/completions`:

| Model & Format | Unconstrained (`tool_choice: "auto"`) | Layer 3 SemVM `ToolCallVM` (`tool_choice: "required"`) | Multi-Turn Prefix KV Reuse |
|---|---:|---:|---|
| `Qwen2.5-Coder-1.5B-4bit` (MLX Safetensors) | `0 / 6 (0.0%)` | **`6 / 6 (100.0%)`** (`0` backtracks) | Verified (`25` prompt tokens reused) |
| **`Qwen3-1.7B-Q4_K_M.gguf` (Native GGUF, zero config/tokenizer files)** | `0 / 6 (0.0%)` | **`6 / 6 (100.0%)`** (`0` backtracks) | Verified (`26` prompt tokens reused) |

*(Full raw v2 logs in [benchmarks/results_v2_prefill_kv.txt](benchmarks/results_v2_prefill_kv.txt), [benchmarks/results_v2_kv_16k_qwen25.txt](benchmarks/results_v2_kv_16k_qwen25.txt), [benchmarks/results_v2_gguf_qwen3.txt](benchmarks/results_v2_gguf_qwen3.txt), and [benchmarks/results_v2_tool_calling_http.txt](benchmarks/results_v2_tool_calling_http.txt).)*

---

## Feature & Architecture Comparison (`semvm-native` vs `mlx-lm` vs `Ollama` / `llama.cpp`)

| Capability | `semvm-native` | `mlx-lm` | `Ollama` (`llama.cpp`) |
|---|---|---|---|
| **Runtime Footprint** | **`1.5 MB` single binary** (0 Python, 0 `.venv`, 0 crates) | Python 3.12 + `.venv` + MLX (~400+ MB) | Go daemon + C++ runtime (~80+ MB) |
| **Cold Start (1.5B)** | **`128–167 ms`** (`764 ms` GGUF) | `~2,500 ms` | `~600–1,200 ms` (daemon) |
| **Weight Format** | **BOTH** HuggingFace/MLX `.safetensors` (mixed `FP16`/`BF16` + `Q2`–`Q8`) **AND** native `.gguf` (`Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q3_K`, `IQ4_XS`, `Q8_0`, `Q4_0`) | Native MLX `.safetensors` | Requires GGUF conversion |
| **Prefill Engine** | **`simdgroup_half8x8` MMA GEMM + Online FlashAttention-Metal** (`861 t/s` @ 1K, `2–3×` less RAM than MLX) | Batched GEMM (`900 t/s` @ 1K) | Batched GEMM + FlashAttention |
| **KV-Cache Compression** | **`Centered-RHT-Q4` (`3.88×` vs FP16, beats Q8 PPL) & `RHT-Q2` (`7.53×` vs FP16)** + Ring-Buffer SW | Uniform Q8 / Q4 | Uniform Q8 / Q4 |
| **Beyond-RAM 35B on 24 GB** | **`42.4 t/s` (`RHT-Q2`), `41.4 t/s` (`RHT-Q3`), `10.1 t/s` exact Q4 in `5.65 GB`** via Single-CmdBuf `MTLSharedEvent` NVMe Arena | `< 0.8 t/s` (macOS swap thrash) | OS `mmap` paging (~1–4 t/s under heavy swap) |
| **Vocabulary & FFN Acceleration** | Built-in **`SpectralLMHead`** (`4.5×–9×`) + **`Adaptive-RMS`** dynamic compaction | Dense | Dense |
| **Persistent $O(1)$ Memory** | Built-in **Sherman-Morrison RLS** (`.safetensors`, `1.5 ms` reload, zero KV growth) | External RAG | External RAG |
| **Semantic Execution VM** | Built-in Rust **`TypedPipeVM` + live `SqlVM` + OpenAI `ToolCallVM`** (`100%` typed schema guarantee + O(1) `kv_rewind`) | External grammar only | GBNF syntax grammar only |
| **HTTP Server & Chat Templates** | **OpenAI (`/v1/*` incl. `tools`) + Ollama (`/api/*`) + Pure-Rust Jinja2 AST + Prefix KV-Cache** | OpenAI (`/v1/*`) + Python Jinja2 | Ollama + OpenAI + Go templates |
| **Known Trade-offs** | Apple Silicon Metal only; single-stream serving (no multi-user continuous batching yet); vision/MLA/Mamba-2 not yet wired | Broadest Python VLM/LoRA ecosystem | Cross-platform (CUDA/Vulkan/CPU/Metal) + GUI/registry |

---

## Quick Start (`semvm-native`)

### 1. Build (Zero External Dependencies, ~5 Seconds)

Requires macOS on Apple Silicon (Xcode Command Line Tools + Rust toolchain).

```bash
cargo build --release -p semvm-native
# Offline build using bundled workspace cargo home:
CARGO_HOME=.cargo_home cargo build --release --offline -p semvm-native
```

### 2. Start the OpenAI + Ollama Compatible Chat Server

```bash
# Serve any Dense or Beyond-RAM MoE model with configurable context window & Prefix KV-Cache
./target/release/semvm-native serve models/qwen2.5-coder-1.5b-4bit \
    --host 127.0.0.1 --port 8080 --ctx-size 8192 --sparse-alpha 0.60

# Serve a 35B Beyond-RAM MoE model on a 24 GB Mac (42 tok/s in 10.8 GB or 10 tok/s exact Q4 in 5.65 GB!)
./target/release/semvm-native serve models/qwen3.5-35b-a3b-4bit \
    --port 8080 --ctx-size 4096 --profile fast
```

Query with **any OpenAI SDK, Cursor, Open WebUI, or `curl`** (SSE streaming + automatic multi-turn Prefix KV-Cache reuse):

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
./target/release/semvm-native inspect models/qwen2.5-coder-1.5b-4bit

# Zero-Python AOT compiler: compile ANY MoE checkpoint (FP16/BF16/Q4/Q8) to Beyond-RAM .slab
./target/release/semvm-native compile /path/to/any-moe-model --mode rht_q2   # or rht_q3 | q4

# Direct inference on MLX safetensors OR standalone .gguf files with Centered-RHT-KV!
./target/release/semvm-native run models/qwen2.5-coder-1.5b-4bit --ctx-size 16384 --kv-cache rht4 --prompt "def quicksort(arr):" --max-tokens 96
./target/release/semvm-native run models/gguf/Qwen3-1.7B-Q4_K_M.gguf --chat --kv-cache rht4 --prompt "Explain Hadamard transforms." --max-tokens 128

# Native KV-cache compression benchmark (RAM + Prefill + Decode@ctx + Unseen PPL + 3-depth NIAH!)
./target/release/semvm-native kv-bench models/qwen2.5-coder-1.5b-4bit --ctx-size 16384 --niah-len 4096 --kv-cache fp16,q8,rht4,rht2
./target/release/semvm-native kv-bench models/gguf/Qwen3-1.7B-Q4_K_M.gguf --ctx-size 4096 --niah-len 1024 --kv-cache fp16,rht4,rht2

# Serve a standalone .gguf file with OpenAI Tool-Calling guaranteed by Layer 3 SemVM ToolCallVM!
./target/release/semvm-native serve models/gguf/Qwen3-1.7B-Q4_K_M.gguf --port 8080 --ctx-size 8192 --kv-cache rht4

# Live schema-aware SQLite agent (direct C-ABI to macOS libsqlite3)
./target/release/semvm-native sql models/qwen2.5-coder-1.5b-4bit --question "Top US users by total spend"

# Persistent O(1) Layer 2 RLS parametric memory
./target/release/semvm-native memory ./session_mem write "db_port" "6432"
./target/release/semvm-native memory ./session_mem recall "db_port"
./target/release/semvm-native memory ./session_mem bench 500

# Pure-Rust SemVM Tool-Calling benchmark (unconstrained vs ToolCallVM on Safetensors or GGUF)
./target/release/semvm-native tool-bench models/qwen2.5-coder-1.5b-4bit
./target/release/semvm-native tool-bench models/gguf/Qwen3-1.7B-Q4_K_M.gguf

# Reproducible benchmarks + numerical parity check against mlx-lm
./target/release/semvm-native parity models/qwen2.5-coder-1.5b-4bit --max-tokens 32
./target/release/semvm-native bench models/qwen2.5-coder-1.5b-4bit --sparse-alpha 0.60 --max-tokens 128
```

---

## Verification Suite

```bash
# 100% pure-Rust unit & integration test suite (19/19 tests passing, 0 warnings)
CARGO_HOME=.cargo_home cargo test --offline

# End-to-end SemVM Tool-Calling verification (Safetensors + Native GGUF, 0 Python)
./target/release/semvm-native tool-bench models/qwen2.5-coder-1.5b-4bit
./target/release/semvm-native tool-bench models/gguf/Qwen3-1.7B-Q4_K_M.gguf
```

---

## Repository Layout

- [`crates/semvm-native/`](crates/semvm-native/) — Standalone `1.5 MB` model-agnostic Rust + Metal binary (`metal_bridge.mm`, `kernels.metal`, `universal.rs`, `gguf.rs`, `jinja.rs`, `nvme_arena.rs`, `compiler.rs`, `server.rs`, `sampler.rs`, `tokenizer.rs`, `safetensors.rs`, `memory.rs`, `sqlite.rs`).
- [`crates/semvm-core/`](crates/semvm-core/) — Zero-dependency pure-Rust CSR `TokenTrie`, `TypedPipeVM`, `SqlVM`, `ToolCallVM`, `SearchController` (EGTS + `SemVM-Burst`), `SlabReader`, and `ZeroCopyArena`.
- [`benchmarks/`](benchmarks/) — Raw verified hardware benchmark logs and JSON result tables.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Deep architectural specification.
