# `semvm` — Pure Rust + Apple Silicon Metal Local AI Engine

**A `1.2 MB` standalone native binary (`semvm-native`) — zero Python, zero `.venv`, zero MLX, zero external Rust crates — built from first principles to break the three physical ceilings of local LLM inference on Apple Silicon.**

Validated on an **Apple M4 (24 GB unified RAM, `17.76 GB` Metal recommended working set, ~120 GB/s memory bandwidth, ~3.5 GB/s NVMe SSD)** — and designed with a **hardware-relative memory planner** so the exact same architecture scales from 30B–35B on a 24 GB Mac to 200B–670B+ on a 128 GB+ Mac.

---

## Why `semvm` Exists (and What Makes It Different)

Local AI on consumer unified-memory hardware hits three hard walls:

1. **The Relative Memory Wall ("Beyond-RAM Execution"):** Once a model's quantized weights cross the host's Metal working set (e.g., `20.39 GB` on a 24 GB Mac, or `200 GB+` on a 128 GB Mac), standard runtimes (`mlx-lm`, naive OS swap, layer-by-layer offloading) collapse from ~40 tok/s to **`< 0.8 tok/s`** due to macOS swap thrashing.
2. **The Memory-Bandwidth Wall (Autoregressive Decode = DRAM-Bound):** Single-token decoding reads billions of weights per token (`lm_head` alone reads `122 MB–672 MB` per token on 150k–248k vocabularies; dense SwiGLU FFNs waste ~55% of memory traffic on near-zero activations).
3. **The Reliability & Memory Wall:** Long contexts blow up KV-cache linearly in RAM, and small/quantized local models hallucinate schemas, swap units/arguments, and produce invalid SQL/code even when they "know" the logic.

`semvm` attacks all three walls natively in a **single `1.2 MB` Rust + Objective-C++/Metal binary** with a built-in **OpenAI + Ollama compatible HTTP server**.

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

7. **Layer 3 In-Process Rust Semantic VM (`TypedPipeVM`, Live `SqlVM` over `-lsqlite3`, `SemVM-Burst`):**
   - Frozen CSR `TokenTrie` + Nominal Unit Types + Floyd-Warshall type reachability + Execution-Guided Tree Search (EGTS) + Zero-Draft Semantic Bursting + O(1) `kv_rewind`. Raises `Qwen2.5-Coder-1.5B` hidden-test accuracy on 20 nominal-type tasks from **`10% (2/20)` → `95% (19/20)`** while running *faster* (`2,437 ms` vs `2,669 ms`).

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

---

## Feature & Architecture Comparison (`semvm-native` vs `mlx-lm` vs `Ollama` / `llama.cpp`)

| Capability | `semvm-native` | `mlx-lm` | `Ollama` (`llama.cpp`) |
|---|---|---|---|
| **Runtime Footprint** | **`1.2 MB` single binary** (0 Python, 0 `.venv`, 0 crates) | Python 3.12 + `.venv` + MLX (~400+ MB) | Go daemon + C++ runtime (~80+ MB) |
| **Cold Start (1.5B)** | **`128–167 ms`** | `~2,500 ms` | `~600–1,200 ms` (daemon) |
| **Weight Format** | Native HuggingFace / MLX `.safetensors` (mixed `FP16`/`BF16` + `Q2`–`Q8`, zero GGUF conversion) | Native MLX `.safetensors` | Requires GGUF conversion |
| **Beyond-RAM 35B on 24 GB** | **`42.4 t/s` (`RHT-Q2`), `41.4 t/s` (`RHT-Q3`), `10.1 t/s` exact Q4 in `5.65 GB`** via Single-CmdBuf `MTLSharedEvent` NVMe Arena | `< 0.8 t/s` (macOS swap thrash) | OS `mmap` paging (~1–4 t/s under heavy swap) |
| **Vocabulary Acceleration** | Built-in **`SpectralLMHead`** (`Strided-Bucket Top-3`, 4.5×–9× faster `lm_head`) | Dense `lm_head` | Dense `lm_head` |
| **SwiGLU Neuron Sparsity** | Built-in **`Adaptive-RMS`** dynamic Metal compaction | Dense FFN | Dense FFN |
| **Persistent $O(1)$ Memory** | Built-in **Sherman-Morrison RLS** (`.safetensors`, `1.5 ms` reload, zero KV growth) | External RAG | External RAG |
| **Semantic Execution VM** | Built-in Rust **`TypedPipeVM` + live `SqlVM` (`-lsqlite3`)** + O(1) `kv_rewind` | External grammar only | GBNF syntax grammar only |
| **HTTP Server API** | **OpenAI (`/v1/*`) + Ollama (`/api/*`) + SSE/NDJSON + Prefix KV-Cache** | OpenAI (`/v1/*`) | Ollama (`/api/*`) + OpenAI (`/v1/*`) |
| **Known Trade-offs** | Apple Silicon Metal only; prefill is sequential per token (batched GEMM prefill kernel `qmm_q4_b8` added for next wiring); MLA & Mamba-2 SSM not yet wired | Broadest 100+ Python model library; batched GEMM prefill | Cross-platform (CUDA/Vulkan/CPU/Metal); huge GGUF ecosystem |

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

# Direct inference (auto-detects Qwen2, Qwen3.5, Muse-Glimmer, Qwen3, Gemma, Llama, etc.)
./target/release/semvm-native run models/qwen2.5-coder-1.5b-4bit --prompt "def quicksort(arr):" --max-tokens 96
./target/release/semvm-native run /path/to/any-model --universal --ctx-size 4096 --prompt "Hello"

# Live schema-aware SQLite agent (direct C-ABI to macOS libsqlite3)
./target/release/semvm-native sql models/qwen2.5-coder-1.5b-4bit --question "Top US users by total spend"

# Persistent O(1) Layer 2 RLS parametric memory
./target/release/semvm-native memory ./session_mem write "db_port" "6432"
./target/release/semvm-native memory ./session_mem recall "db_port"
./target/release/semvm-native memory ./session_mem bench 500

# Reproducible benchmarks + numerical parity check against mlx-lm
./target/release/semvm-native parity models/qwen2.5-coder-1.5b-4bit --max-tokens 32
./target/release/semvm-native bench models/qwen2.5-coder-1.5b-4bit --max-tokens 128
```

---

## Verification Suite

```bash
# Rust core + native binary (17/17 tests passing, 0 warnings)
CARGO_HOME=.cargo_home cargo test --offline

# Optional Python reference SDK & benchmark suite (11/11 tests passing)
pytest -v tests/
```

---

## Repository Layout

- [`crates/semvm-native/`](crates/semvm-native/) — Standalone `1.2 MB` Rust + Metal binary (`metal_bridge.mm`, `kernels.metal`, `universal.rs`, `qwen2.rs`, `qwen35.rs`, `nvme_arena.rs`, `compiler.rs`, `server.rs`, `sampler.rs`, `tokenizer.rs`, `safetensors.rs`, `memory.rs`, `sqlite.rs`).
- [`crates/semvm-core/`](crates/semvm-core/) — Zero-dependency Rust CSR `TokenTrie`, `TypedPipeVM`, `SqlVM`, `SearchController` (EGTS + `SemVM-Burst`), `SlabReader`, and `ZeroCopyArena`.
- [`src/semvm/`](src/semvm/) & [`layer1_sparsity/`](layer1_sparsity/) & [`layer2_memory/`](layer2_memory/) — Reference Python+MLX research prototypes, calibration compilers, and verification oracles.
- [`benchmarks/`](benchmarks/) — Reproducible benchmark scripts and raw verified outputs.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Deep architectural specification.
