# `semvm` — Production Architecture Specification (Apple Silicon Metal + Pure Rust)

`semvm-native` is a **single `2.7 MB` model-agnostic native binary** written in pure Rust + Objective-C++/MSL (zero Python, zero MLX, zero external crates) designed to break three physical ceilings of local AI on unified-memory Apple Silicon:

1. **Beyond-RAM Execution** (relative to host RAM: e.g., `32.18 GB` `Qwen4-35B-A3B-4bit` on a 24 GB Mac, or zero-copy NVMe-streamed native GGUF MoE directly from single/multi-shard `.gguf` files, scaling to 200B–670B+ on 128 GB+ Macs).
2. **Memory-Bandwidth & Prefill Efficiency** (100% composable `B=64` batched prefill across `Attention`, `MLA/CSA2`, `CED`, `GatedDeltaNet`, `Mamba-2` SSD chunked scan, `HyperConnection`, `Engram/PLE`, `Dense`, and Zero-CPU-Sync GPU Expert-Grouped `SwitchGLU` MMA / native `switch_gguf_*` MoE; `simdgroup_half8x8` MMA prefill & `BM=8` speculative verification `qmm_simd_q4_bm8`; Zero-Weight Prompt-Lookup Speculative Decoding with `< 1.5 ms` bit-exact GPU recurrent rollback; FlashDecoding Split-KV at `>= 4K` context; Zero-Disk GPU `RHT-Q3` dense & MoE MLPs; causal sink-anchored `Centered-RHT-KV`; `SpectralLMHead`; and `Adaptive-RMS` sparse SwiGLU).
3. **O(1) Persistent Memory & Verified Semantic Execution** (versioned Sherman-Morrison RLS + persistent cold-resume `--session` state + in-process Rust `TypedPipeVM`, live SQLite `SqlVM`, and OpenAI `ToolCallVM` with algebraic effects, capability policies, byte-level DFA refinements, and `DefCache`).

---

## System Overview

```mermaid
flowchart TB
    subgraph Interface["CLI & HTTP Server (crates/semvm-native)"]
        CLI["main.rs: inspect | compile | run | serve | bench | kv-bench | tool-bench | sql | memory | parity"]
        HTTP["server.rs: OpenAI /v1/* (XML+JSON tools, capabilities) + Ollama /api/* + SSE Keepalive/Cancel + Recurrent Prefix Snapshots"]
        JINJA["jinja.rs + json.rs: Zero-Dep Strict Jinja2 AST + Lossless BigNum JSON"]
        TOK["tokenizer.rs: ByteLevel BPE / Metaspace BPE / Unigram"]
    end

    subgraph Runtime["Universal Composable Metal Engine (universal.rs + metal.rs + kernels.metal)"]
        LOAD["Weight Loaders: Safetensors (mmap / F_NOCACHE pread) + Multi-Shard Native GGUF v2/v3 (22 GGML/OCP Quants)"]
        MIX["Layer Mixers: GQA/MHA | MLA/CSA2+YaRN | CED | GatedDeltaNet | Mamba-2 (SSD) | HyperConnection"]
        FFN["FFN / MoE: Dense SwiGLU/GeGLU/ReLU^2 | Adaptive-RMS | SwitchGLU (RHT-Q2/Q3/Q4) | Native GGUF MoE | Disk Engram/PLE"]
        KV["KV-Cache: FP32 / FP16 / Q8 / Causal Centered-RHT-Q4 & Q2 + MLA Latent KV + Ring-Buffer + Cold Sessions"]
        ARENA["nvme_arena.rs: Single-CmdBuf MTLSharedEvent Direct NVMe->MTLBuffer Arena (Safetensors & Native GGUF MoE)"]
        HEAD["Output Head: Dense QMV | Activation-PCA SpectralLMHead (Strided-Bucket Top-3) | Sparse Q4"]
        SAMP["sampler.rs: Unified top_k -> softmax -> min_p -> top_p + DRY N-Gram Anti-Loop + Freq/Pres + O(1) Bitset Rep"]
    end

    subgraph Core["Layers 2 & 3 (memory.rs + crates/semvm-core)"]
        L2["Layer 2: PersistentMemoryStore (Sherman-Morrison RLS + q^T P q < 1.0, Atomic v2)"]
        TRIE["Layer 3: Frozen CSR TokenTrie + Two-Tier MaskEngine (mask ⊆ acceptable_tokens)"]
        VMS["SemanticVMs: TypedPipeVM | SqlVM (libsqlite3) | ToolCallVM (RFC 8259 + effects.rs + DefCache)"]
        CTRL["SearchController: R_t Friction Backtracking + EGTS + SemVM-Burst + O(1) kv_rewind"]
    end

    CLI --> HTTP
    CLI --> Runtime
    HTTP --> JINJA --> TOK --> Runtime
    Runtime --> L2
    Runtime --> CTRL --> TRIE --> VMS
```

---

## 1. Universal Composable Metal Engine (`crates/semvm-native/src/universal.rs`)

Instead of per-model code paths, `ModelSpec::detect()` (for Safetensors) and `GgufFile::build_model_spec()` (for `.gguf`) inspect weight tensors and config metadata to assemble each transformer layer out of orthogonal building blocks:

- **Norms & Residuals (`LayerNormKind`):** Standard `RMSNorm`, Gemma `+1` offset `CenteredRMSNorm`, sandwich `post_attention_layernorm` / `post_feedforward_layernorm`, and multi-stream `HyperConnection` (`hc_count > 1` with `hc_mix_streams` / `hc_inject_streams`, used by Qwen4).
- **Sequence Mixers (`LayerMixer`):**
  - `Attention`: GQA/MHA with optional `q_norm`/`k_norm`, scaleless QK-norm, `partial_rotary_factor` (`rot_dim <= head_dim`), `NoPE` layers, `sliding_window` per layer, `attn_logit_softcapping`, and sigmoid attention output gates (`q_fused_gate` or `attn_gate_proj`).
  - `MlaCsa2` + `CED`: Composable Multi-Head Latent Attention & CSA2 sparse top-K indexer (Full/Reindex/Reuse) with weight absorption, FP16/FP32 latent KV-cache (`kv_lora_rank + qk_rope_dim`), YaRN/linear RoPE (`inv_freq` + `mscale` + `attn_scale_mult`), contiguous `kv_b` split, coalesced `half4` `mla_project_v`, and optional Asymmetric Causal Encoder-Decoder (`CED`) global latent KV boundary projection.
  - `GatedDeltaNet`: Causal `conv1d` + fused `gdn_conv1d_silu_norm_qk` + `RMSNormGated` + recurrent delta-rule update (with strictly typed `F32`/`BF16`/`F16` parameter loaders, optional sigmoid gate, `B=64` batched projection prefill, and `< 1 ms` `EngineStateSnapshot` save/restore for multi-turn prefix reuse).
  - `Mamba2`: Single-kernel fused FP16-state decode (`mamba2_fused_step`) paired with `simdgroup_half8x8` SSD chunked scan prefill (`3.4×–5×` faster prefill).
- **Feed-Forward & MoE (`LayerFfn`):**
  - Dense SwiGLU / GeGLU / ReLU² (native Q4/GGUF, Zero-Disk GPU `RHT-Q3`/`RHT-Q2` via `UniversalLinear::repack_rht_gpu`, or optional `Adaptive-RMS` dynamic neuron compaction + disk-cached `W_down_T`).
  - Sparse MoE `SwitchGLU` / ReLU² (`SlabMoe` for Safetensors RHT-Q2/Q3/Q4 with BM=16 MMA prefill and 2-row/SG decode; **`GgufMoe`** for native zero-conversion stacked 3D `*_exps` and per-expert GGUF MoE across all 22 GGML/OCP formats in both Resident GPU and Zero-Copy NVMe Streaming LRU via `switch_gguf_gate_up_act` + `switch_gguf_down_accum`).
- **Storage-Agnostic Zero-RAM Disk-Backed `Engram / PLE` Conditional Memory:**
  - Models with hashed per-layer N-gram embedding tables (Safetensors or GGUF, e.g., `Qwen4-35B-A3B-4bit`'s `~20.5B` PLE parameters = `~11.5 GB`) read only the active hashed rows per token directly from disk via `pread()`, keeping GPU RAM overhead at **`0 MB`**.
- **Command-Buffer Lifecycle Safety (`metal.rs`, `metal_bridge.mm`):**
  - `MetalCmd::drop` calls `sm_cmd_discard` (ends the compute encoder and releases without `waitUntilCompleted`), preventing deadlocks if an error occurs prior to submission; `PendingCmd::drop` waits for committed GPU work. `prefill()` validates all positions (`kv_len + tokens.len() <= max_seq`) and vocabulary IDs upfront and commits `kv_len` only after GPU completion.

---

## 2. Beyond-RAM Execution Engine (`compiler.rs`, `nvme_arena.rs`, `crates/semvm-core/src/slab.rs`)

### Zero-Disk Hardware-Relative Planner (`plan_direct_moe_profile`)
Automatically queries macOS RAM and Metal `recommendedMaxWorkingSetSize` (`17.76 GB` on 24 GB M4, scaling identically to 64 GB / 128 GB / 512 GB Macs) and runs **directly from the original `.safetensors` with `0 bytes` duplicated on disk** (no `.semvm_cache/` required):
- **`fast` (`RHT-Q2` Zero-Disk GPU):** Streams 1 layer at a time from `.safetensors` through the zero-barrier SIMD-warp Metal kernel `repack_expert_to_rht_affine` straight into **`11.09 GB` Metal** (`2.18 GB` RSS, `28.12–28.87 t/s` decode, `50.84–72.4 t/s` prefill, `3/3` NIAH @ 1K, `PPL 1.4205`).
- **`quality` (`RHT-Q3` Zero-Disk GPU):** Same on-the-fly GPU repack into **`14.84 GB` Metal** (`2.18 GB` RSS, `26.85 t/s` decode, `49.11 t/s` prefill, `PPL 1.3051`); also works on dense MLPs (`Ornith-1.5-9B`: `4.21 GB` Metal, `22.52 t/s`, `PPL 1.3620`).
- **`exact` / `--ram-budget` (Direct Safetensors Q4 & Native GGUF MoE NVMe Streaming):** Streams exact expert slices straight from original `.safetensors` shards (`Qwen4-35B`: `5.54 GB` Metal, `60/256` slots, `1.59 s` load, `5.24 t/s`, `86.9%` hit, `PPL 1.2703`) OR directly from single/multi-shard `.gguf` files with heterogeneous per-layer `record_bytes` (`DeepSeek-V2-Lite-Chat.Q4_K_M`: `5.41 GB` Metal, `32/64` slots, `0.40 s` load, `7.48 t/s`, `86.1%` hit, `7.35 GB/s` effective resolve, bit-exact `PPL 1.5513`). Pre-packed `.slab` files remain supported via explicit `--slab-manifest`.

### Single-Command-Buffer `MTLSharedEvent` Direct NVMe Arena
1. Each MoE layer owns one fixed `StorageModeShared` `MTLBuffer` slot arena (`[capacity, record_stride]`).
2. A single `MTLCommandBuffer` encodes all layers of a decode step. After layer `l`'s router runs on GPU, it signals `gpu_ready_ev` and stalls on `cpu_ready_ev`.
3. CPU spin-polls `gpu_ready_ev` (~200 ns), performs an **all-or-nothing transactional `resolve_and_pin`** (`count_evictable_slots()` pre-check prevents leaked `Loading` slots on exhaustion), fires bounded Lookahead Prefetch for layer `l+1` via direct `pread()` straight into `MTLBuffer` slots (zero `Vec<u8>`, zero `memcpy`), and signals `cpu_ready_ev`.
4. On any I/O error, the engine zeroes `slot_ids_all` and `top_w` before signaling the final event sequence so GPU kernels complete safely with zero out-of-bounds reads, waits for completion, and unpins all slots.

---

## 3. Causal Sink-Anchored `Centered-RHT-KV` & Hardware-MMA Prefill

### Causal Orthogonal KV-Cache Compression (`kernels.metal`, `universal.rs`)
- **Causal Centering (`k_mu = k[0]`):** On `pos == 0`, `kv_init_k_mean(batch=1, start_b=0)` anchors `k_mu[h]` to the position-0 attention sink key vector $k_{h,0}$. Because softmax is shift-invariant in key space, subtracting $k_{h,0}$ before applying the orthogonal randomized Walsh-Hadamard transform (`rht_forward_tg`) removes heavy-tailed channel DC offsets while guaranteeing:
  - **100% causality** and **bit-exact partition invariance** (`16` vs `8+8` & `4+12`: `max_diff = 0.000000`).
  - **Lossless (`0.0` error) position-0 attention sink** (`k[0] - k_mu = 0`).
  - **3.87×–7.5× KV RAM reduction** via 1D Lloyd-Max Gaussian quantization (`LM4_LUT` / `LM2_LUT`, 1 FP16 scale per vector), scanned directly in the Hadamard domain during attention with a single `rht_inverse_tg` on the output.
- **Persistent Monotonic Ring-Buffer Rewind Safety:** Each `Attention` layer maintains a monotonic `oldest_resident` index updated on every advance and checked by `can_rewind_to()`, preventing cumulative ring-buffer rewind corruption across sliding-window layers (`W + B - 1` capacity).

### Hardware-MMA Composable `B=64` Prefill & Unified GGUF Algebra (`gguf.rs`, `kernels.metal`)
- **`simdgroup_half8x8` Fused Dequant GEMM (`qmm_simd_q4_bm64`, `qmm_simd_q4_bm8`, `qmm_simd_universal`, `qmm_simd_gguf`)** + **Online FlashAttention-Metal (`flash_attn_simd_prefill`, `flash_attn_simd_compressed`, `flash_attn_compressed_hd256`)** + **FlashDecoding Split-KV (`gqa_attn_decode_compressed_splitk` + `gqa_attn_splitk_reduce`, `eff_len >= 4096`)** + **100% Composable `B=64` Prefill** (covering `Attention`, `GatedDeltaNet`, `HyperConnection`, register-buffered `PLE` Conv1d, `Dense`, and Zero-CPU-Sync GPU Expert-Grouped `SwitchGLU` MoE) eliminate $O(T^2)$ attention buffers, lift `12K` `rht4` decode by `+51.7%`, and run prefill at up to `860.8 t/s` @ 1K dense, `162.8 t/s` @ 1K 9B hybrid, and `72.4 t/s` @ 1K 35B MoE.
- **Zero-Weight Prompt-Lookup Speculative Decoding (`sampler.rs`, `universal.rs`, `server.rs`):** `propose_prompt_lookup` scans trailing context (4-gram / fallback 3-gram) in `< 5 µs` to propose `3..=7` draft tokens, verified in a single `qmm_simd_q4_bm8` (`BM=8 × BN=32`, 3.9 KB SRAM) batched forward pass (`verify_draft_batch`) with exact greedy/stochastic rejection sampling, `O(1)` Attention `kv_rewind`, and `< 1.5 ms` bit-exact GPU state rollback (`copy_f32_vec4` + saved `qkv`/`a`/`b`/`ple_norm_conv` projections) for `GatedDeltaNet` + `PLE` layers (zero backbone replay, `1.22×–1.85×` real speedup, 100% bit-exact output).
- **Multi-Shard Native GGUF v2/v3 Loader (`gguf.rs`):** Automatic multi-shard discovery (`*-XXXXX-of-YYYYY.gguf` or directory), bounded incremental header parsing (`<= 256 MiB`, capped metadata arrays/strings, checked cursor arithmetic, strict block divisibility, offset alignment, and per-head/MLA/MoE/YaRN metadata validation) loading **22 native GGML & OCP Microscaling quant formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, vectorized `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, vectorized `IQ4_XS`, `MXFP4`, `NVFP4`, `F8_E4M3`, `MXFP8`) directly into Metal buffers via `F_NOCACHE` `pread()`.

---

## 4. Layer 1, Layer 2, Layer 3 & HTTP Serving

- **Layer 1 (`SpectralLMHead` + `Adaptive-RMS`):** Versioned Activation-PCA basis `V_r` + Q4 `U_r` with atomic-free `Strided-Bucket Top-3` (`512` buckets → `1,536` exact Q4 candidates) and `silu_rms_compact` + disk-cached `W_down_T` (atomic `.tmp` + `rename` publication).
- **Layer 2 (`memory.rs`):** Shared-covariance Sherman-Morrison RLS (`P_b`, `W_b`) with spectral novelty gate $q^\top P q < 1.0$, exact closed-form rank-1 overwrites (`W += (P k)(v_new - v_old)^T`), case-sensitive UTF-8 key identity, single-pass hybrid `recall()`, and atomic `format_version: 2` `.safetensors` + `.json` persistence with automatic v1 migration.
- **Layer 3 (`crates/semvm-core`):**
  - Frozen CSR `TokenTrie` + two-tier `MaskEngine` with length-bounded soundness checks (`mask ⊆ acceptable_tokens` across all open classes).
  - `TypedPipeVM` (Floyd-Warshall type reachability + Nominal Unit Types), `SqlVM` (live SQLite schema introspection, strict alias scoping & SQL clause ordering), and `ToolCallVM` (RFC 8259 JSON + escaped identifiers/enums + strict positive-allowlist JSON-Schema compiler + final post-validation).
  - `effects.rs`: Algebraic `EffectSet` bitmask + `CapabilityPolicy` (`--capabilities` / `X-SemVM-Capabilities` zero-cost compile-time pruning of forbidden tools), byte-level DFA `ParamRefinement` (`NoPathTraversal` incl. `\u002e\u002e` decode, `RequiredPrefix` zero-draft bursting, `MaxLen`, sound `i128` `IntRange`), `ToolInvariant` friction triggers, and content-addressed `DefCache`.
  - `SearchController` ($R_t$ semantic-friction backtracking, EGTS, `SemVM-Burst`, and `O(1)` `kv_rewind`).
- **Sampling & Serving (`sampler.rs`, `server.rs`, `jinja.rs`):**
  - Unified deterministic sampling order (`repeat_penalty` bitset → `top_k` → `softmax` → `min_p` + renormalize → `top_p` + renormalize) identical across dense (`K=0`, `K=V`) and sparse paths.
  - OpenAI `/v1/chat/completions` (incl. XML+JSON tool-call parsing for coding agents like Pi/OpenCode, chunked HTTP, early SSE headers with `: prefill` keepalive & disconnect abort) + Ollama `/api/chat` server with `StreamEmitter`, multi-turn Prefix KV-Cache & `EngineStateSnapshot` recurrent prefix reuse, strict `tool_choice` validation, and zero-dependency full-spec Jinja2 AST engine.
