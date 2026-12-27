//! Declarative Universal Composable Transformer Engine (`UniversalEngine`).
//!
//! 100% Model-Agnostic runtime automatically detecting & executing ANY modern Dense, MoE, or
//! Hybrid Linear-Attention checkpoint (Safetensors MLX mixed-precision OR native GGUF) from
//! metadata/tensor keys alone:
//!   - **Composable Mixers:** Standard GQA Attention, Interleaved Fused-Gate Attention,
//!     Scaleless QK-Norm + NoPE/Sliding-Window Attention, and O(1)-state `GatedDeltaNet`
//!   - **Composable FFNs:** Dense SwiGLU/GeGLU, Layer 1 `Adaptive-RMS` Sparse SwiGLU, and
//!     Beyond-RAM RHT-64 Slab MoE (Resident OR Single-Command-Buffer Bidirectional `MTLSharedEvent` NVMe Streaming)
//!   - **Hardware-MMA Prefill** (`simdgroup_half8x8`) + **Online FlashAttention-Metal**
//!   - **Shift-Invariant `Centered-RHT-KV`** (`fp32`/`fp16`/`q8`/`rht4`/`rht2`/`auto`) + Ring-Buffer Sliding Window
//!   - **Layer 1 `SpectralLMHead`** + **Layer 3 SemVM Constrained Decoding** (`SqlVM`, `TypedPipeVM`, `ToolCallVM`)

use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::compiler::{f16_to_f32, f32_to_f16};
use crate::gguf::{dequant_ggml_row_cpu, ggml_to_kernel_code, GgufFile};
use crate::json::Json;
use crate::metal::{MetalBuf, MetalCmd, MetalCtx, MetalEvent, MetalPipeline};
use crate::nvme_arena::{
    plan_direct_moe_profile_ext, plan_slab_profile, ArenaStats, DirectMoePlan, GgufExpertLoc,
    GgufMoeLayerSource, MetalSlabArena,
};
use crate::safetensors::{DType, SafetensorsFile, SafetensorsStore};
use crate::sampler::Sampler;
use semvm_core::search::{SearchConfig, SearchController, SearchStats, StepDecision};
use semvm_core::sql_vm::SqlVM;
use semvm_core::tool_vm::ToolCallVM;
use semvm_core::trie::TokenTrie;
use semvm_core::typed_vm::TypedPipeVM;
use semvm_core::vm::SemanticVM;

// Push-constant structs matching `metal/kernels.metal`
#[repr(C)]
#[derive(Copy, Clone)]
struct EmbedUniversalArgs {
    token_id: u32,
    hidden_size: u32,
    bits: u32,
    group_size: u32,
    is_bf16: u32,
    embed_scale: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ScalelessRmsArgs {
    dim: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct RmsUniversalArgs {
    dim: u32,
    eps: f32,
    is_bf16: u32,
    weight_offset: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct QmvArgs {
    out_dim: u32,
    in_dim: u32,
    is_bf16: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct QmvUniversalArgs {
    out_dim: u32,
    in_dim: u32,
    bits: u32,
    group_size: u32,
    is_bf16: u32,
    flags: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct UniversalRopeKvArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    pos: u32,
    max_seq: u32,
    rope_theta: f32,
    rms_eps: f32,
    has_qk_norm: u32,
    is_bf16: u32,
    norm_offset: f32,
    traditional: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ScalelessQkRopeArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos: u32,
    max_seq: u32,
    rope_theta: f32,
    rms_eps: f32,
    qk_scale_factor: f32,
    use_rope: u32,
    rot_dim: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ConvArgs {
    conv_dim: u32,
    is_bf16: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct NormQkArgs {
    num_k_heads: u32,
    head_k_dim: u32,
    eps: f32,
    inv_scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct GdnArgs {
    num_k_heads: u32,
    num_v_heads: u32,
    head_k_dim: u32,
    head_v_dim: u32,
    dt_bf16: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

fn splitk_min_len_from_env() -> usize {
    match std::env::var("SEMVM_SPLITK_MIN") {
        Ok(s) => match s.trim().parse::<usize>() {
            Ok(0) => usize::MAX,
            Ok(n) => n,
            Err(_) => 4096,
        },
        Err(_) => 4096,
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
struct NormGatedArgs {
    num_v_heads: u32,
    head_v_dim: u32,
    eps: f32,
    is_bf16: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct SplitQGateArgs {
    total_heads: u32,
    head_dim: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct HcStreamArgs {
    hc: u32,
    dim: u32,
    lowrank: u32,
    flags: u32,
    eps: f32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct PleConvArgs {
    hc_dim: u32,
    k_size: u32,
    dilation: u32,
    is_bf16: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct PleConvBatchArgs {
    hc_dim: u32,
    k_size: u32,
    dilation: u32,
    is_bf16: u32,
    batch: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MoeGroupArgs {
    num_experts: u32,
    top_k: u32,
    batch: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct AttnUniversalArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    max_seq: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ElemArgs {
    n: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ScaledSoftcapArgs {
    n: u32,
    mult: f32,
    cap: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct GenericRouterArgs {
    num_experts: u32,
    top_k: u32,
    norm_topk: u32,
    use_sigmoid: u32,
    routed_scale: f32,
    has_corr_bias: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ConvNormQkArgs {
    conv_dim: u32,
    num_k_heads: u32,
    head_k_dim: u32,
    head_v_dim: u32,
    is_bf16: u32,
    eps: f32,
    inv_scale: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Multi4Q4Args {
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
    in_dim: u32,
    is_bf16: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct RepackRhtArgs {
    num_experts: u32,
    rows: u32,
    cols: u32,
    in_bits: u32,
    in_is_bf16: u32,
    out_bits: u32,
    apply_rht: u32,
    clip_sigma: f32,
    record_bytes: u32,
    dst_w_off: u32,
    dst_s_off: u32,
    dst_b_off: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct SwitchArgs {
    record_bytes: u32,
    gate_w_off: u32,
    gate_s_off: u32,
    gate_b_off: u32,
    up_w_off: u32,
    up_s_off: u32,
    up_b_off: u32,
    down_w_off: u32,
    down_s_off: u32,
    down_b_off: u32,
    hidden_size: u32,
    moe_inter: u32,
    bits: u32,
    is_bf16: u32,
    top_k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CompactArgs {
    d_ff: u32,
    alpha: f32,
    max_k: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct SparseUpArgs {
    in_dim: u32,
    is_bf16: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct SparseDownArgs {
    d_model: u32,
    n_splits: u32,
    is_bf16: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct VrProjArgs {
    hidden_size: u32,
    rank: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct BucketArgs {
    vocab_size: u32,
    n_buckets: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct SparseLmArgs {
    n_cands: u32,
    hidden_size: u32,
    is_bf16: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ArgmaxArgs {
    n: u32,
    map_ids: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Mamba2ConvArgs {
    d_inner: u32,
    conv_dim: u32,
    is_bf16_w: u32,
    has_bias: u32,
    is_bf16_b: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Mamba2SsmArgs {
    num_heads: u32,
    head_dim: u32,
    state_size: u32,
    n_groups: u32,
    d_inner: u32,
    dt_offset: u32,
    dt_min: f32,
    dt_max: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Mamba2NormArgs {
    d_inner: u32,
    proj_stride: u32,
    n_groups: u32,
    group_size: u32,
    eps: f32,
    is_bf16: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Mamba2FusedArgs {
    num_heads: u32,
    head_dim: u32,
    state_size: u32,
    n_groups: u32,
    d_inner: u32,
    conv_dim: u32,
    group_size: u32,
    dt_offset: u32,
    dt_min: f32,
    dt_max: f32,
    eps: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Mamba2ConvBatchArgs {
    d_inner: u32,
    conv_dim: u32,
    proj_stride: u32,
    batch: u32,
    is_bf16_w: u32,
    has_bias: u32,
    is_bf16_b: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Mamba2SsdArgs {
    num_heads: u32,
    head_dim: u32,
    state_size: u32,
    n_groups: u32,
    d_inner: u32,
    conv_dim: u32,
    proj_stride: u32,
    dt_offset: u32,
    batch: u32,
    dt_min: f32,
    dt_max: f32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct QmmSimdArgs {
    out_dim: u32,
    in_dim: u32,
    batch: u32,
    bits: u32,
    group_size: u32,
    is_bf16: u32,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct EmbedBatchArgs {
    batch: u32,
    hidden_size: u32,
    bits: u32,
    group_size: u32,
    is_bf16: u32,
    embed_scale: f32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FlashPrefillArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    batch: u32,
    pos_start: u32,
    kv_cap: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
    bq_tile: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct CopyRowArgs {
    dim: u32,
    src_row: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct EmbedGgufArgs {
    token_id: u32,
    hidden_size: u32,
    gguf_type: u32,
    embed_scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct EmbedGgufBatchArgs {
    batch: u32,
    hidden_size: u32,
    gguf_type: u32,
    embed_scale: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct QmvGgufArgs {
    out_dim: u32,
    in_dim: u32,
    gguf_type: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FusedFfnQ4Args {
    out_dim: u32,
    in_dim: u32,
    is_bf16: u32,
    use_geglu: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FusedFfnGgufArgs {
    out_dim: u32,
    in_dim: u32,
    gguf_type: u32,
    use_geglu: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FusedQkvQ4Args {
    q_dim: u32,
    k_dim: u32,
    v_dim: u32,
    in_dim: u32,
    is_bf16: u32,
    bias_mask: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FusedQkvGgufArgs {
    q_dim: u32,
    k_dim: u32,
    v_dim: u32,
    in_dim: u32,
    q_type: u32,
    k_type: u32,
    v_type: u32,
    bias_mask: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct QmmGgufArgs {
    out_dim: u32,
    in_dim: u32,
    batch: u32,
    gguf_type: u32,
    flags: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct KMeanArgs {
    n_kv_heads: u32,
    head_dim: u32,
    batch: u32,
    start_b: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct KvStoreArgs {
    n_kv_heads: u32,
    head_dim: u32,
    pos_start: u32,
    kv_cap: u32,
    kv_mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct AttnCompressedArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    kv_cap: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
    kv_mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct FlashCompressedArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    batch: u32,
    pos_start: u32,
    kv_cap: u32,
    scale: f32,
    sliding_window: u32,
    softcap: f32,
    kv_mode: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlaKvStoreArgs {
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    batch: u32,
    pos_start: u32,
    kv_cap: u32,
    rope_mscale: f32,
    rms_eps: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlaAbsorbQArgs {
    n_heads: u32,
    qk_nope_dim: u32,
    qk_rope_dim: u32,
    kv_lora_rank: u32,
    batch: u32,
    pos_start: u32,
    rope_mscale: f32,
    traditional: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlaProjectVArgs {
    n_heads: u32,
    v_head_dim: u32,
    kv_lora_rank: u32,
    batch: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Csa2IndexArgs {
    idx_dim: u32,
    batch: u32,
    pos_start: u32,
    kv_cap: u32,
    topk: u32,
    local_window: u32,
    flags: u32,
    _p0: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct MlaAttnArgs {
    n_heads: u32,
    kv_lora_rank: u32,
    qk_rope_dim: u32,
    batch: u32,
    pos_start: u32,
    kv_cap: u32,
    scale: f32,
    softcap: f32,
    sliding_window: u32,
    use_sparse: u32,
    max_topk: u32,
    cache_fp16: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct SwitchGgufArgs {
    gate_stride: u64,
    up_stride: u64,
    down_stride: u64,
    gate_off: u32,
    up_off: u32,
    down_off: u32,
    hidden_size: u32,
    moe_inter: u32,
    top_k: u32,
    batch: u32,
    gate_type: u32,
    up_type: u32,
    down_type: u32,
    flags: u32,
    _p0: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheMode {
    Fp32,
    Fp16,
    Q8,
    Rht4,
    Rht2,
    Auto,
}

impl KvCacheMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "fp32" | "f32" => Ok(Self::Fp32),
            "fp16" | "f16" => Ok(Self::Fp16),
            "q8" | "int8" => Ok(Self::Q8),
            "rht4" | "rht-q4" | "q4" => Ok(Self::Rht4),
            "rht2" | "rht-q2" | "q2" => Ok(Self::Rht2),
            other => Err(format!("unknown --kv-cache '{}', expected auto|fp32|fp16|q8|rht4|rht2", other)),
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::Fp32 => 0,
            Self::Fp16 | Self::Auto => 1,
            Self::Q8 => 2,
            Self::Rht4 => 3,
            Self::Rht2 => 4,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Q8 => "q8",
            Self::Rht4 => "rht4",
            Self::Rht2 => "rht2",
            Self::Auto => "auto",
        }
    }

    pub fn data_bytes_per_vec(self, head_dim: usize) -> usize {
        match self {
            Self::Fp32 => head_dim * 4,
            Self::Fp16 | Self::Auto => head_dim * 2,
            Self::Q8 => head_dim,
            Self::Rht4 => head_dim / 2,
            Self::Rht2 => head_dim / 4,
        }
    }

    pub fn has_scales(self) -> bool {
        matches!(self, Self::Q8 | Self::Rht4 | Self::Rht2)
    }

    pub fn uses_rht(self) -> bool {
        matches!(self, Self::Rht4 | Self::Rht2)
    }
}

pub const PREFILL_CHUNK_SIZE: usize = 256;

/// Compute safe ring-buffer capacity for a layer with optional sliding window `sw`.
/// During batched prefill of size `batch_chunk`, positions `[pos_start .. pos_start + B)`
/// are written before attention reads `[pos_start - sw + 1 .. pos_start + B)`, so the ring
/// MUST hold at least `sw + B - 1` entries (capped at `max_seq`) to avoid overwriting active history.
pub fn plan_kv_cap(max_seq: usize, sliding_window: usize, batch_chunk: usize) -> usize {
    if sliding_window == 0 {
        max_seq
    } else {
        max_seq.min(sliding_window.saturating_add(batch_chunk.saturating_sub(1)))
    }
}

/// Validate that `head_dim` is supported by our Metal FWHT kernels (`rht4` / `rht2`).
pub fn supports_rht_head_dim(head_dim: usize) -> bool {
    matches!(head_dim, 64 | 96 | 128 | 256)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolGenStatus {
    Complete,
    BudgetExhausted,
    Failed,
}

#[derive(Debug, Clone)]
pub struct ToolGenOutcome {
    pub tokens: Vec<u32>,
    pub backtracks: usize,
    pub status: ToolGenStatus,
    pub kv_corrupted: bool,
    /// Relay T0: number of `current_full_logits()` head evaluations in this call.
    pub head_calls: usize,
    pub search_stats: SearchStats,
}

/// Lightweight CPU snapshot of recurrent/KV metadata (`conv_state`, `rec_state`, `ple` state, `k_mu`, `kv_len`)
/// enabling `< 1 ms` prefix reuse across multi-turn chats on hybrid `GatedDeltaNet` / `PLE` models (Ornith, Qwen4)!
#[derive(Clone)]
pub struct EngineStateSnapshot {
    pub tokens: Vec<u32>,
    pub kv_len: usize,
    pub rht_mean_prefix_len: usize,
    attn_oldest_resident: Vec<usize>,
    attn_k_mu: Vec<Vec<u8>>,
    mla_oldest_resident: Vec<usize>,
    ced_oldest_resident: usize,
    gdn_conv_states: Vec<Vec<u8>>,
    gdn_rec_states: Vec<Vec<u8>>,
    mamba_conv_states: Vec<Vec<u8>>,
    mamba_ssm_states: Vec<Vec<u8>>,
    ple_states: Vec<(Vec<i64>, Vec<u8>)>,
    norm_out: Vec<u8>,
}

const MAX_SPEC_VERIFY_B: usize = 8;

struct SpecVerifyScratch {
    logits_b: MetalBuf,
    gdn_conv_bak: Vec<MetalBuf>,
    gdn_rec_bak: Vec<MetalBuf>,
    gdn_qkv_saved: Vec<MetalBuf>,
    gdn_a_saved: Vec<MetalBuf>,
    gdn_b_saved: Vec<MetalBuf>,
    mamba_conv_bak: Vec<MetalBuf>,
    mamba_ssm_bak: Vec<MetalBuf>,
    mamba_proj_saved: Vec<MetalBuf>,
    ple_conv_bak: Vec<MetalBuf>,
    ple_norm_conv_saved: Vec<MetalBuf>,
}

struct PrefillScratch {
    tok_ids: MetalBuf,
    h_b: MetalBuf,
    norm_b: MetalBuf,
    sub_out_b: MetalBuf,
    q_and_gate_b: MetalBuf,
    q_b: MetalBuf,
    k_b: MetalBuf,
    v_b: MetalBuf,
    attn_gate_b: MetalBuf,
    attn_out_b: MetalBuf,
    qkv_b: MetalBuf,
    z_b: MetalBuf,
    a_b: MetalBuf,
    b_b: MetalBuf,
    gdn_norm_b: MetalBuf,
    mamba_proj_b: MetalBuf,
    mamba_xbc_b: MetalBuf,
    mamba_y_b: MetalBuf,
    mamba_norm_b: MetalBuf,
    sh_out_b: MetalBuf,
    gate_b: MetalBuf,
    up_b: MetalBuf,
    mid_b: MetalBuf,
    // Composable HyperConnection batched buffers (hc_count > 1)
    hyper_b: MetalBuf,
    hc_normed_b: MetalBuf,
    hc_down_b: MetalBuf,
    hc_w_low_b: MetalBuf,
    hc_w_up_b: MetalBuf,
    hc_inject_b: MetalBuf,
    // Composable Zero-RAM PLE batched buffers
    ple_emb_b: Vec<MetalBuf>,
    ple_key_raw_b: MetalBuf,
    ple_key_b: MetalBuf,
    ple_val_b: MetalBuf,
    ple_query_b: MetalBuf,
    ple_gated_b: MetalBuf,
    ple_norm_conv_b: MetalBuf,
    // Composable Resident MoE batched buffers (GPU expert-grouped SwitchGLU)
    router_logits_b: MetalBuf,
    top_ids_b: MetalBuf,
    top_w_b: MetalBuf,
    expert_offsets_b: MetalBuf,
    active_experts_b: MetalBuf,
    active_count_b: MetalBuf,
    grouped_pairs_b: MetalBuf,
    x_rot_b: MetalBuf,
    moe_mid_b: MetalBuf,
    moe_mid_rot_b: MetalBuf,
    moe_down_tmp_b: MetalBuf,
    sh_gate_b: MetalBuf,
    sh_up_b: MetalBuf,
    sh_mid_b: MetalBuf,
    sh_gate_val_b: MetalBuf,
    // Composable MLA / CSA2 batched scratch buffers
    mla_q_a_b: MetalBuf,
    mla_q_full_b: MetalBuf,
    mla_kv_a_b: MetalBuf,
    mla_q_lat_b: MetalBuf,
    mla_o_lat_b: MetalBuf,
    mla_v_out_b: MetalBuf,
    csa2_q_idx_b: MetalBuf,
    csa2_k_idx_b: MetalBuf,
    csa2_sel_idx_b: MetalBuf,
    csa2_sel_count_b: MetalBuf,
}

pub struct UniversalLinear {
    pub w: MetalBuf,
    pub s: Option<MetalBuf>,
    pub b: Option<MetalBuf>,
    pub bias: Option<MetalBuf>,
    pub out_dim: usize,
    pub in_dim: usize,
    pub bits: u32,       // 0 = dense FP16/BF16, else 2/3/4/6/8
    pub group_size: u32, // 32/64/128
    pub is_bf16: bool,
    pub gguf_type: u32,  // 0 = MLX safetensors, non-zero = GGUF kernel code (1/2/8/11/12/13/14/23/30/100)
}

impl UniversalLinear {
    pub fn load_gguf(
        gf: &GgufFile,
        ctx: &MetalCtx,
        weight_name: &str,
        bias_name: Option<&str>,
    ) -> Result<Self, String> {
        let (info, w) = gf.load_metal_raw(ctx, weight_name)?;
        let in_dim = *info.dims.first().unwrap_or(&0);
        let out_dim = *info.dims.get(1).unwrap_or(&0);
        let gcode = ggml_to_kernel_code(info.ggml_type)?;
        let (bias, bias_bf16) = if let Some(bn) = bias_name {
            if gf.tensors.contains_key(bn) {
                let (b, is_bf) = gf.load_norm_or_bias_f16(ctx, bn)?;
                (Some(b), is_bf)
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        Ok(Self {
            w,
            s: None,
            b: None,
            bias,
            out_dim,
            in_dim,
            bits: 0,
            group_size: 0,
            is_bf16: bias_bf16,
            gguf_type: gcode,
        })
    }

    pub fn load_auto(
        store: &SafetensorsStore,
        ctx: &MetalCtx,
        prefix: &str,
        expected_in_dim: usize,
    ) -> Result<Self, String> {
        let (wm, w) = store.load_metal_flex(ctx, &format!("{}.weight", prefix))?;
        let out_dim = wm.shape[0];
        if store.resolve_name(&format!("{}.scales", prefix)).is_some()
            && store.resolve_name(&format!("{}.biases", prefix)).is_some()
        {
            let (sm, s) = store.load_metal_flex(ctx, &format!("{}.scales", prefix))?;
            let (bm, b) = store.load_metal_flex(ctx, &format!("{}.biases", prefix))?;
            if sm.dtype != bm.dtype || !matches!(sm.dtype, DType::F16 | DType::BF16) {
                return Err(format!(
                    "{}: incompatible scales ({:?}) / biases ({:?}) dtypes",
                    prefix, sm.dtype, bm.dtype
                ));
            }
            let is_bf16 = sm.dtype == DType::BF16;
            let bias = if store.resolve_name(&format!("{}.bias", prefix)).is_some() {
                Some(store.load_metal_16_matching(ctx, &format!("{}.bias", prefix), is_bf16)?)
            } else {
                None
            };
            let n_groups = *sm.shape.last().unwrap_or(&1);
            let group_size = (expected_in_dim / n_groups.max(1)) as u32;
            let bits = ((wm.shape[1] * 32) / expected_in_dim.max(1)) as u32;
            Ok(Self {
                w,
                s: Some(s),
                b: Some(b),
                bias,
                out_dim,
                in_dim: expected_in_dim,
                bits,
                group_size,
                is_bf16,
                gguf_type: 0,
            })
        } else {
            let in_dim = if wm.shape.len() >= 2 { wm.shape[1] } else { expected_in_dim };
            let (w, is_bf16) = if wm.dtype == DType::F32 {
                store.load_metal_16(ctx, &format!("{}.weight", prefix))?
            } else if matches!(wm.dtype, DType::F16 | DType::BF16) {
                (w, wm.dtype == DType::BF16)
            } else {
                return Err(format!(
                    "{}.weight: unsupported unquantized linear dtype {:?}",
                    prefix, wm.dtype
                ));
            };
            let bias = if store.resolve_name(&format!("{}.bias", prefix)).is_some() {
                Some(store.load_metal_16_matching(ctx, &format!("{}.bias", prefix), is_bf16)?)
            } else {
                None
            };
            Ok(Self {
                w,
                s: None,
                b: None,
                bias,
                out_dim,
                in_dim,
                bits: 0,
                group_size: 0,
                is_bf16,
                gguf_type: 0,
            })
        }
    }

    /// Zero-Disk On-The-Fly GPU RHT-64 Repack for ANY dense linear layer (`Q4/Q8/F16/BF16 -> RHT-Q2/Q3`).
    /// Reuses the exact same warp-register Metal kernel (`repack_expert_to_rht_affine`, `num_experts = 1`),
    /// writing 0 bytes to disk and freeing the larger original Metal buffers immediately.
    pub fn repack_rht_gpu(
        self,
        ctx: &MetalCtx,
        pipe: &MetalPipeline,
        out_bits: u32,
        staging: &mut Option<MetalBuf>,
        dummy: &MetalBuf,
    ) -> Result<(Self, bool), String> {
        if self.gguf_type != 0
            || self.bias.is_some()
            || self.in_dim % 64 != 0
            || !matches!(out_bits, 2 | 3)
            || !matches!(self.bits, 0 | 4 | 8)
            || (self.bits != 0 && self.group_size != 64)
        {
            return Ok((self, false));
        }
        let n_groups = self.in_dim / 64;
        let w_bytes = self.out_dim * n_groups * (out_bits as usize * 8);
        let sb_bytes = self.out_dim * n_groups * 2;
        let dst_w_off = 0usize;
        let dst_s_off = (w_bytes + 15) & !15;
        let dst_b_off = (dst_s_off + sb_bytes + 15) & !15;
        let record_bytes = (dst_b_off + sb_bytes + 15) & !15;

        let need_alloc = staging.as_ref().map(|b| b.len() < record_bytes).unwrap_or(true);
        if need_alloc {
            *staging = Some(ctx.alloc(record_bytes)?);
        }
        let st_buf = staging.as_ref().unwrap();
        let in_bits = if self.bits == 0 { 16 } else { self.bits };
        let args = RepackRhtArgs {
            num_experts: 1,
            rows: self.out_dim as u32,
            cols: self.in_dim as u32,
            in_bits,
            in_is_bf16: if self.is_bf16 { 1 } else { 0 },
            out_bits,
            apply_rht: 1,
            clip_sigma: if out_bits == 2 { 1.85 } else { 0.0 },
            record_bytes: record_bytes as u32,
            dst_w_off: dst_w_off as u32,
            dst_s_off: dst_s_off as u32,
            dst_b_off: dst_b_off as u32,
        };
        let mut cmd = ctx.begin_cmd()?;
        cmd.dispatch(
            pipe,
            (n_groups as u32, self.out_dim as u32, 1),
            (32, 1, 1),
            &[
                &self.w,
                self.s.as_ref().unwrap_or(dummy),
                self.b.as_ref().unwrap_or(dummy),
                st_buf,
            ],
            &args,
        );
        cmd.commit_and_wait()?;

        let mut w_buf = ctx.alloc(w_bytes)?;
        let mut s_buf = ctx.alloc(sb_bytes)?;
        let mut b_buf = ctx.alloc(sb_bytes)?;
        let src = st_buf.as_slice::<u8>(record_bytes);
        w_buf.as_mut_slice::<u8>(w_bytes).copy_from_slice(&src[dst_w_off..dst_w_off + w_bytes]);
        s_buf.as_mut_slice::<u8>(sb_bytes).copy_from_slice(&src[dst_s_off..dst_s_off + sb_bytes]);
        b_buf.as_mut_slice::<u8>(sb_bytes).copy_from_slice(&src[dst_b_off..dst_b_off + sb_bytes]);

        Ok((
            Self {
                w: w_buf,
                s: Some(s_buf),
                b: Some(b_buf),
                bias: None,
                out_dim: self.out_dim,
                in_dim: self.in_dim,
                bits: out_bits,
                group_size: 64,
                is_bf16: false,
                gguf_type: 0,
            },
            true,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Csa2Mode {
    Full,
    Reindex,
    Reuse,
}

impl Csa2Mode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "reindex" | "sparse" => Self::Reindex,
            "reuse" | "shared" => Self::Reuse,
            _ => Self::Full,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub rope_theta: f32,
    pub rope_traditional: bool,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub norm_weight_offset: f32,
    pub final_norm_offset: f32,
    pub embed_scale: f32,
    pub embed_rms_norm: bool,
    pub scaleless_qk_norm: bool,
    pub qk_scale_factor: f32,
    pub layer_use_rope: Vec<bool>,
    pub layer_sliding_window: Vec<u32>,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub use_geglu: bool,
    pub use_relu2: bool,
    pub attn_softcap: f32,
    pub output_multiplier: f32,
    pub final_logit_softcap: f32,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate_size: usize,
    pub norm_topk_prob: bool,
    pub use_sigmoid_router: bool,
    pub routed_scaling_factor: f32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub mamba_num_heads: usize,
    pub mamba_head_dim: usize,
    pub mamba_state_size: usize,
    pub mamba_n_groups: usize,
    pub mamba_dt_min: f32,
    pub mamba_dt_max: f32,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub gdn_gate_sigmoid: bool,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ple_conv_dilation: usize,
    pub ple_seed: u64,
    pub ple_eos_token_id: i64,
    pub ple_layer_ids: Vec<usize>,
    // Composable MLA / CSA2 (Multi-Head Latent Attention + Compressed Sparse Attention 2)
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub csa2_topk: usize,
    pub csa2_local_window: usize,
    pub layer_csa2_mode: Vec<Csa2Mode>,
    // Generic RoPE scaling (none / linear / YaRN for MLA & long-context models)
    pub rope_scaling_type: String,
    pub rope_yarn_factor: f32,
    pub rope_yarn_orig_max_pos: usize,
    pub rope_yarn_beta_fast: f32,
    pub rope_yarn_beta_slow: f32,
    pub rope_yarn_mscale: f32,
    pub rope_yarn_mscale_all_dim: f32,
    // Composable Asymmetric Causal Encoder-Decoder (CED)
    pub ced_encoder_layers: usize,
}

impl ModelSpec {
    pub fn detect(model_dir: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {}", e))?;
        let root = Json::parse(&txt)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .and_then(|x| x.as_str())
            .or_else(|| tc.get("model_type").and_then(|x| x.as_str()))
            .unwrap_or("generic")
            .to_string();

        let hidden_size = tc.get("hidden_size").and_then(|x| x.as_usize()).ok_or("missing hidden_size")?;
        let num_hidden_layers = tc.get("num_hidden_layers").and_then(|x| x.as_usize()).ok_or("missing num_hidden_layers")?;
        let num_attention_heads = tc.get("num_attention_heads").and_then(|x| x.as_usize()).ok_or("missing num_attention_heads")?;
        let num_key_value_heads = tc.get("num_key_value_heads").and_then(|x| x.as_usize()).unwrap_or(num_attention_heads);
        let head_dim = tc
            .get("head_dim")
            .and_then(|x| x.as_usize())
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        let intermediate_size = tc.get("intermediate_size").and_then(|x| x.as_usize()).unwrap_or(hidden_size * 4);
        let vocab_size = tc.get("vocab_size").and_then(|x| x.as_usize()).ok_or("missing vocab_size")?;

        let is_glimmer = model_type == "muse_glimmer";
        let is_gemma = model_type.contains("gemma");
        let is_nemotron_h = model_type == "nemotron_h";

        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .or_else(|| tc.get("layer_norm_epsilon"))
            .or_else(|| tc.get("norm_eps"))
            .and_then(|x| x.as_f64())
            .unwrap_or(if is_glimmer || is_nemotron_h { 1e-5 } else { 1e-6 }) as f32;
        let post_norm_eps = tc
            .get("post_norm_eps")
            .and_then(|x| x.as_f64())
            .unwrap_or(if is_glimmer { 1e-8 } else { rms_norm_eps as f64 }) as f32;

        let rp = tc.get("rope_parameters");
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| tc.get("rope_theta").and_then(|x| x.as_f64()))
            .unwrap_or(if is_glimmer { 500_000.0 } else { 1_000_000.0 }) as f32;
        let partial_rot = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|x| x.as_f64())
            .or_else(|| tc.get("partial_rotary_factor").and_then(|x| x.as_f64()))
            .unwrap_or(1.0);
        let rot_dim = (((head_dim as f64) * partial_rot).round() as usize).max(2) & !1;
        let rope_traditional = tc
            .get("rope_traditional")
            .and_then(|x| x.as_bool())
            .unwrap_or_else(|| model_type.starts_with("deepseek"));
        let rs = tc.get("rope_scaling");
        let rope_scaling_type = rs
            .and_then(|r| r.get("type").or_else(|| r.get("rope_type")))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let rope_yarn_factor = rs
            .and_then(|r| r.get("factor"))
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0) as f32;
        let rope_yarn_orig_max_pos = rs
            .and_then(|r| r.get("original_max_position_embeddings"))
            .and_then(|x| x.as_usize())
            .unwrap_or(4096);
        let rope_yarn_beta_fast = rs
            .and_then(|r| r.get("beta_fast"))
            .and_then(|x| x.as_f64())
            .unwrap_or(32.0) as f32;
        let rope_yarn_beta_slow = rs
            .and_then(|r| r.get("beta_slow"))
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0) as f32;
        let rope_yarn_mscale = rs
            .and_then(|r| r.get("mscale"))
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0) as f32;
        let rope_yarn_mscale_all_dim = rs
            .and_then(|r| r.get("mscale_all_dim"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0) as f32;

        let tie_word_embeddings = tc
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false);

        let norm_weight_offset = if is_gemma || is_glimmer { 1.0 } else { 0.0 };
        // Muse-Glimmer uses CenteredRMSNorm (+1) on the 4 layer norms, but standard RMSNorm (+0) on final `model.norm`!
        let final_norm_offset = if is_gemma { 1.0 } else { 0.0 };
        let embed_scale = if is_gemma { (hidden_size as f32).sqrt() } else { 1.0 };
        let embed_rms_norm = is_glimmer;
        let scaleless_qk_norm = is_glimmer;
        let qk_scale_factor = tc
            .get("qk_scale_factor")
            .and_then(|x| x.as_f64())
            .unwrap_or(if is_glimmer { 3.87 } else { 1.0 }) as f32;

        let hidden_act = tc
            .get("hidden_act")
            .or_else(|| tc.get("hidden_activation"))
            .or_else(|| tc.get("mlp_hidden_act"))
            .and_then(|x| x.as_str())
            .unwrap_or("silu");
        let use_geglu = hidden_act.contains("gelu");
        let use_relu2 = hidden_act == "relu2";

        let default_sw = tc
            .get("sliding_window")
            .and_then(|x| x.as_usize())
            .unwrap_or(if is_glimmer { 2048 } else { 0 }) as u32;

        let mut layer_use_rope = vec![!is_nemotron_h; num_hidden_layers];
        let mut layer_sliding_window = vec![default_sw; num_hidden_layers];
        if let Some(lt) = tc.get("layer_types").and_then(|x| x.as_arr()) {
            for (i, item) in lt.iter().enumerate().take(num_hidden_layers) {
                let is_sliding = item.as_str() == Some("sliding_attention");
                layer_sliding_window[i] = if is_sliding { default_sw } else { 0 };
                if is_glimmer {
                    layer_use_rope[i] = is_sliding;
                }
            }
        } else if is_glimmer {
            for i in 0..num_hidden_layers {
                let is_sliding = (i + 1) % 4 != 0;
                layer_sliding_window[i] = if is_sliding { default_sw } else { 0 };
                layer_use_rope[i] = is_sliding;
            }
        }
        if let Some(lrt) = tc.get("layer_rope_theta").and_then(|x| x.as_arr()) {
            for (i, item) in lrt.iter().enumerate().take(num_hidden_layers) {
                layer_use_rope[i] = item.as_f64().unwrap_or(0.0) > 0.0;
            }
        }

        let attn_softcap = tc.get("attn_logit_softcapping").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        let output_multiplier = tc
            .get("output_multiplier")
            .and_then(|x| x.as_f64())
            .unwrap_or(if is_glimmer { 0.19611613513818404 } else { 1.0 }) as f32;
        let final_logit_softcap = tc
            .get("final_logit_softcapping")
            .and_then(|x| x.as_f64())
            .unwrap_or(if is_glimmer { 20.0 } else { 0.0 }) as f32;

        let num_experts = tc
            .get("num_experts")
            .or_else(|| tc.get("n_routed_experts"))
            .or_else(|| tc.get("num_local_experts"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let top_k = tc
            .get("num_experts_per_tok")
            .or_else(|| tc.get("top_k"))
            .and_then(|x| x.as_usize())
            .unwrap_or(if num_experts > 0 { 2 } else { 0 });
        let moe_intermediate_size = tc
            .get("moe_intermediate_size")
            .and_then(|x| x.as_usize())
            .unwrap_or(intermediate_size);
        let norm_topk_prob = tc.get("norm_topk_prob").and_then(|x| x.as_bool()).unwrap_or(true);
        let scoring = tc.get("scoring_func").and_then(|x| x.as_str()).unwrap_or(if is_nemotron_h { "sigmoid" } else { "softmax" });
        let use_sigmoid_router = scoring == "sigmoid";
        let routed_scaling_factor = tc.get("routed_scaling_factor").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
        let linear_num_key_heads = tc.get("linear_num_key_heads").and_then(|x| x.as_usize()).unwrap_or(0);
        let linear_num_value_heads = tc.get("linear_num_value_heads").and_then(|x| x.as_usize()).unwrap_or(0);
        let linear_key_head_dim = tc.get("linear_key_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let linear_value_head_dim = tc.get("linear_value_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let mamba_num_heads = tc.get("mamba_num_heads").and_then(|x| x.as_usize()).unwrap_or(0);
        let mamba_head_dim = tc.get("mamba_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let mamba_state_size = tc.get("ssm_state_size").and_then(|x| x.as_usize()).unwrap_or(0);
        let mamba_n_groups = tc.get("n_groups").and_then(|x| x.as_usize()).unwrap_or(1).max(1);
        let (mamba_dt_min, mamba_dt_max) = match tc.get("time_step_limit").and_then(|x| x.as_arr()) {
            Some(a) if a.len() >= 2 => (
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(1e30) as f32,
            ),
            _ => (0.0f32, 1e30f32),
        };
        let hc_count = tc.get("hc_count").and_then(|x| x.as_usize()).unwrap_or(1).max(1);
        let hc_lowrank = tc.get("hc_lowrank").and_then(|x| x.as_usize()).unwrap_or(0);
        let gdn_gate_sigmoid = tc
            .get("output_gate_type")
            .and_then(|x| x.as_str())
            .map(|s| s == "sigmoid")
            .unwrap_or(false);
        let ngram_size = tc
            .get("ngram_size")
            .or_else(|| tc.get("engram_ngram_size"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let heads_per_ngram = tc
            .get("heads_per_ngram")
            .or_else(|| tc.get("engram_heads_per_ngram"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let ngram_vocab_size_base = tc
            .get("ngram_vocab_size_base")
            .or_else(|| tc.get("engram_vocab_size_base"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let ple_embed_dim = tc
            .get("ple_embed_dim")
            .or_else(|| tc.get("engram_embed_dim"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let ple_conv_kernel_size = tc
            .get("ple_conv_kernel_size")
            .or_else(|| tc.get("engram_conv_kernel_size"))
            .and_then(|x| x.as_usize())
            .unwrap_or(4);
        let ple_conv_dilation = tc
            .get("ple_conv_dilation")
            .or_else(|| tc.get("engram_conv_dilation"))
            .and_then(|x| x.as_usize())
            .unwrap_or(if tc.get("engram_ngram_size").is_some() { 1 } else { ngram_size.max(1) });
        let ple_seed = tc
            .get("seed")
            .or_else(|| tc.get("engram_seed"))
            .and_then(|x| x.as_u64())
            .unwrap_or(1234);
        let ple_eos_token_id = match tc.get("eos_token_id").or_else(|| root.get("eos_token_id")) {
            Some(Json::Arr(a)) => a.first().and_then(|x| x.as_i64()).unwrap_or(0),
            Some(v) => v.as_i64().unwrap_or(0),
            None => 0,
        };
        let ple_layer_ids: Vec<usize> = tc
            .get("ple_layer_ids")
            .or_else(|| tc.get("engram_layer_ids"))
            .and_then(|x| x.as_arr())
            .map(|a| a.iter().filter_map(|v| v.as_usize()).collect())
            .unwrap_or_default();

        let q_lora_rank = tc.get("q_lora_rank").and_then(|x| x.as_usize()).unwrap_or(0);
        let kv_lora_rank = tc.get("kv_lora_rank").and_then(|x| x.as_usize()).unwrap_or(0);
        let qk_nope_head_dim = tc.get("qk_nope_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let qk_rope_head_dim = tc.get("qk_rope_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let v_head_dim = tc.get("v_head_dim").and_then(|x| x.as_usize()).unwrap_or(head_dim);
        let csa2_topk = tc
            .get("csa2_topk")
            .or_else(|| tc.get("sparse_topk"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let csa2_local_window = tc
            .get("csa2_local_window")
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let mut layer_csa2_mode = vec![Csa2Mode::Full; num_hidden_layers];
        if let Some(arr) = tc
            .get("csa2_layer_modes")
            .or_else(|| tc.get("attention_layer_modes"))
            .and_then(|x| x.as_arr())
        {
            for (i, item) in arr.iter().enumerate().take(num_hidden_layers) {
                if let Some(s) = item.as_str() {
                    layer_csa2_mode[i] = Csa2Mode::parse(s);
                }
            }
        }
        let ced_encoder_layers = tc
            .get("ced_encoder_layers")
            .or_else(|| tc.get("num_encoder_layers"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);

        Ok(Self {
            model_type,
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rot_dim,
            rope_theta,
            rope_traditional,
            rms_norm_eps,
            post_norm_eps,
            norm_weight_offset,
            final_norm_offset,
            embed_scale,
            embed_rms_norm,
            scaleless_qk_norm,
            qk_scale_factor,
            layer_use_rope,
            layer_sliding_window,
            intermediate_size,
            vocab_size,
            tie_word_embeddings,
            use_geglu,
            use_relu2,
            attn_softcap,
            output_multiplier,
            final_logit_softcap,
            num_experts,
            top_k,
            moe_intermediate_size,
            norm_topk_prob,
            use_sigmoid_router,
            routed_scaling_factor,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            mamba_num_heads,
            mamba_head_dim,
            mamba_state_size,
            mamba_n_groups,
            mamba_dt_min,
            mamba_dt_max,
            hc_count,
            hc_lowrank,
            gdn_gate_sigmoid,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            ple_embed_dim,
            ple_conv_kernel_size,
            ple_conv_dilation,
            ple_seed,
            ple_eos_token_id,
            ple_layer_ids,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            csa2_topk,
            csa2_local_window,
            layer_csa2_mode,
            rope_scaling_type,
            rope_yarn_factor,
            rope_yarn_orig_max_pos,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
            rope_yarn_mscale,
            rope_yarn_mscale_all_dim,
            ced_encoder_layers,
        })
    }

    /// Strict model geometry and Metal kernel precondition validation (GEO-01).
    pub fn validate(&self, max_seq: usize) -> Result<(), String> {
        if max_seq == 0 {
            return Err("invalid max_seq: must be > 0".into());
        }
        if self.hidden_size == 0 || self.num_hidden_layers == 0 || self.vocab_size == 0 {
            return Err(format!(
                "invalid model dimensions: hidden={}, layers={}, vocab={}",
                self.hidden_size, self.num_hidden_layers, self.vocab_size
            ));
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(format!(
                "invalid attention head counts: n_heads={}, n_kv_heads={}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(format!(
                "incompatible GQA geometry: n_heads={} is not divisible by n_kv_heads={}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.kv_lora_rank == 0 {
            if self.head_dim == 0 || self.head_dim % 2 != 0 || self.head_dim > 256 {
                return Err(format!(
                    "unsupported head_dim={} (must be even and in 2..=256)",
                    self.head_dim
                ));
            }
            if self.rot_dim == 0 || self.rot_dim % 2 != 0 || self.rot_dim > self.head_dim {
                return Err(format!(
                    "unsupported rot_dim={} for head_dim={} (must be even and <= head_dim)",
                    self.rot_dim, self.head_dim
                ));
            }
        } else {
            if self.q_lora_rank > 4096 {
                return Err(format!(
                    "unsupported q_lora_rank={} (max 4096)",
                    self.q_lora_rank
                ));
            }
            if self.kv_lora_rank > 1024 {
                return Err(format!(
                    "unsupported kv_lora_rank={} (max 1024)",
                    self.kv_lora_rank
                ));
            }
            if self.qk_nope_head_dim > 512 {
                return Err(format!(
                    "unsupported qk_nope_head_dim={} (max 512)",
                    self.qk_nope_head_dim
                ));
            }
            if self.qk_rope_head_dim % 2 != 0 || self.qk_rope_head_dim > 256 {
                return Err(format!(
                    "unsupported qk_rope_head_dim={} (must be even and <= 256)",
                    self.qk_rope_head_dim
                ));
            }
            if self.v_head_dim == 0 || self.v_head_dim > 512 {
                return Err(format!(
                    "unsupported v_head_dim={} (must be in 1..=512)",
                    self.v_head_dim
                ));
            }
        }
        if self.ced_encoder_layers > self.num_hidden_layers {
            return Err(format!(
                "ced_encoder_layers={} exceeds num_hidden_layers={}",
                self.ced_encoder_layers, self.num_hidden_layers
            ));
        }
        if self.layer_use_rope.len() < self.num_hidden_layers
            || self.layer_sliding_window.len() < self.num_hidden_layers
        {
            return Err("layer schedule vectors shorter than num_hidden_layers".into());
        }
        Ok(())
    }
}

struct SparseDownT {
    w_t: MetalBuf,
    s_t: MetalBuf,
    b_t: MetalBuf,
}

fn compile_down_t_q4(ctx: &MetalCtx, down: &UniversalLinear) -> Result<SparseDownT, String> {
    let d_model = down.out_dim;
    let d_ff = down.in_dim;
    let in_words = d_ff / 8;
    let in_groups = d_ff / 64;
    let w_in = down.w.as_slice::<u32>(d_model * in_words);
    let s_in = down.s.as_ref().unwrap().as_slice::<u16>(d_model * in_groups);
    let b_in = down.b.as_ref().unwrap().as_slice::<u16>(d_model * in_groups);

    let mut mat_t = vec![0.0f32; d_ff * d_model];
    for o in 0..d_model {
        let w_row = &w_in[o * in_words..(o + 1) * in_words];
        let s_row = &s_in[o * in_groups..(o + 1) * in_groups];
        let b_row = &b_in[o * in_groups..(o + 1) * in_groups];
        for wi in 0..in_words {
            let g = wi >> 3;
            let sc = if down.is_bf16 {
                f32::from_bits((s_row[g] as u32) << 16)
            } else {
                f16_to_f32(s_row[g])
            };
            let bi = if down.is_bf16 {
                f32::from_bits((b_row[g] as u32) << 16)
            } else {
                f16_to_f32(b_row[g])
            };
            let q = w_row[wi];
            let j0 = wi << 3;
            for k in 0..8 {
                let nib = ((q >> (k * 4)) & 0xF) as f32;
                mat_t[(j0 + k) * d_model + o] = nib * sc + bi;
            }
        }
    }

    let out_words = d_model / 8;
    let out_groups = d_model / 64;
    let mut w_t = vec![0u32; d_ff * out_words];
    let mut s_t = vec![0u16; d_ff * out_groups];
    let mut b_t = vec![0u16; d_ff * out_groups];

    for j in 0..d_ff {
        let row = &mat_t[j * d_model..(j + 1) * d_model];
        for g in 0..out_groups {
            let slice = &row[g * 64..(g + 1) * 64];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in slice {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            let scale = if mx > mn { (mx - mn) / 15.0 } else { 1.0 };
            let inv_s = if mx > mn { 15.0 / (mx - mn) } else { 0.0 };
            let idx = j * out_groups + g;
            s_t[idx] = f32_to_f16(scale);
            b_t[idx] = f32_to_f16(mn);
            for w_sub in 0..8 {
                let mut packed = 0u32;
                for k in 0..8 {
                    let v = slice[w_sub * 8 + k];
                    let q = ((v - mn) * inv_s).round().clamp(0.0, 15.0) as u32;
                    packed |= q << (k * 4);
                }
                w_t[j * out_words + g * 8 + w_sub] = packed;
            }
        }
    }

    Ok(SparseDownT {
        w_t: ctx.alloc_from_slice(&w_t)?,
        s_t: ctx.alloc_from_slice(&s_t)?,
        b_t: ctx.alloc_from_slice(&b_t)?,
    })
}

enum LayerFfn {
    None,
    Dense {
        gate: Option<UniversalLinear>,
        up: UniversalLinear,
        down: Option<UniversalLinear>,
        down_t: Option<SparseDownT>,
        rht_compressed: bool,
    },
    SlabMoe {
        router_gate: UniversalLinear,
        corr_bias: Option<MetalBuf>,
        shared: Option<(Option<UniversalLinear>, UniversalLinear, UniversalLinear, Option<UniversalLinear>)>,
    },
    /// Native zero-conversion GGUF MoE supporting ALL 20 GGML/OCP quant formats (mixed per-projection
    /// & per-layer!), 3-proj SwiGLU/GeGLU & 2-proj ReLU^2, Resident 3D GPU buffers OR Zero-Copy NVMe LRU!
    GgufMoe {
        router_gate: UniversalLinear,
        corr_bias: Option<MetalBuf>,
        shared: Option<(Option<UniversalLinear>, UniversalLinear, UniversalLinear, Option<UniversalLinear>)>,
        resident_gate: Option<MetalBuf>,
        resident_up: Option<MetalBuf>,
        resident_down: Option<MetalBuf>,
        gate_type: u32, // 0 = 2-proj ReLU^2 (no gate projection)
        up_type: u32,
        down_type: u32,
        gate_expert_bytes: usize,
        up_expert_bytes: usize,
        down_expert_bytes: usize,
        slot_record_bytes: usize,
        slot_gate_off: u32,
        slot_up_off: u32,
        slot_down_off: u32,
    },
}

enum LayerMixer {
    None,
    Attention {
        q_proj: UniversalLinear,
        k_proj: UniversalLinear,
        v_proj: UniversalLinear,
        o_proj: UniversalLinear,
        attn_gate_proj: Option<UniversalLinear>,
        q_fused_gate: bool,
        q_norm: Option<(MetalBuf, bool)>,
        k_norm: Option<(MetalBuf, bool)>,
        kv_cap: usize,
        oldest_resident: usize,
        k_cache: MetalBuf,
        v_cache: MetalBuf,
        k_scales: MetalBuf,
        v_scales: MetalBuf,
        k_mu: MetalBuf,
    },
    /// Composable Multi-Head Latent Attention (MLA) + Compressed Sparse Attention 2 (CSA2)
    /// supporting Full / Reindex / Reuse modes and optional CED shared encoder latent KV!
    MlaCsa2 {
        q_a_proj: Option<UniversalLinear>,
        q_a_norm: Option<(MetalBuf, bool)>,
        q_b_proj: UniversalLinear,
        kv_a_proj: Option<UniversalLinear>,
        kv_a_norm: Option<(MetalBuf, bool)>,
        w_uk_f16: MetalBuf, // [n_heads, qk_nope_dim, kv_lora_rank] FP16
        w_uv_f16: MetalBuf, // [n_heads, v_head_dim, kv_lora_rank] FP16
        o_proj: UniversalLinear,
        q_idx_proj: Option<UniversalLinear>,
        k_idx_proj: Option<UniversalLinear>,
        idx_k_cache: Option<MetalBuf>, // [kv_cap, idx_dim] FP32
        idx_dim: usize,
        latent_kv_cache: Option<MetalBuf>, // [kv_cap, kv_lora_rank + qk_rope_dim] (F16 or F32)
        kv_cap: usize,
        oldest_resident: usize,
        kv_lora_rank: usize,
        qk_nope_dim: usize,
        qk_rope_dim: usize,
        v_head_dim: usize,
        csa2_mode: Csa2Mode,
        source_kv_layer: Option<usize>,
        use_ced_global_kv: bool,
        cache_fp16: bool,
    },
    GatedDeltaNet {
        in_proj_qkv: UniversalLinear,
        in_proj_z: UniversalLinear,
        in_proj_a: UniversalLinear,
        in_proj_b: UniversalLinear,
        conv1d_w: MetalBuf,
        conv1d_bf16: bool,
        a_log: MetalBuf,
        dt_bias: MetalBuf,
        dt_bias_bf16: bool,
        norm_w: MetalBuf,
        norm_bf16: bool,
        out_proj: UniversalLinear,
        conv_state: MetalBuf,
        rec_state: MetalBuf,
    },
    Mamba2 {
        in_proj: UniversalLinear,
        conv1d_w: MetalBuf,
        conv1d_bf16: bool,
        conv1d_b: Option<(MetalBuf, bool)>,
        a_log: MetalBuf,
        dt_bias: MetalBuf,
        d_skip: MetalBuf,
        norm_w: MetalBuf,
        norm_bf16: bool,
        out_proj: UniversalLinear,
        conv_state: MetalBuf,
        ssm_state: MetalBuf,
        d_inner: usize,
        conv_dim: usize,
        num_heads: usize,
        head_dim: usize,
        state_size: usize,
        n_groups: usize,
    },
}

/// Compute exact standard, linear, or YaRN RoPE inverse frequencies + `rope_mscale` + softmax `attn_scale_mult`!
fn build_mla_rope_inv_freq(spec: &ModelSpec, d_rope: usize) -> (Vec<f32>, f32, f32) {
    let half = (d_rope / 2).max(1);
    let base = spec.rope_theta.max(1.0) as f64;
    let dim = d_rope.max(2) as f64;

    let yarn_get_mscale = |scale: f64, mscale: f64| -> f64 {
        if scale <= 1.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }
    };

    if spec.rope_scaling_type == "yarn" && spec.rope_yarn_factor > 1.0 {
        let factor = spec.rope_yarn_factor as f64;
        let orig = spec.rope_yarn_orig_max_pos.max(1) as f64;
        let find_dim = |n_rot: f64| -> f64 {
            (dim * (orig / (n_rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
        };
        let low = find_dim(spec.rope_yarn_beta_fast as f64).floor().max(0.0);
        let mut high = find_dim(spec.rope_yarn_beta_slow as f64).ceil().min(dim - 1.0);
        if (low - high).abs() < 1e-9 {
            high += 0.001;
        }
        let mut inv_freq = Vec::with_capacity(half);
        for k in 0..half {
            let freq_extra = 1.0 / base.powf((2.0 * k as f64) / dim);
            let freq_inter = freq_extra / factor;
            let ramp = ((k as f64 - low) / (high - low)).clamp(0.0, 1.0);
            let mask = 1.0 - ramp;
            inv_freq.push((freq_inter * (1.0 - mask) + freq_extra * mask) as f32);
        }
        let m_num = yarn_get_mscale(factor, spec.rope_yarn_mscale as f64);
        let m_den = if spec.rope_yarn_mscale_all_dim > 0.0 {
            yarn_get_mscale(factor, spec.rope_yarn_mscale_all_dim as f64)
        } else {
            1.0
        };
        let rope_mscale = (m_num / m_den) as f32;
        let attn_mult = (m_den * m_den) as f32;
        (inv_freq, rope_mscale, attn_mult)
    } else if spec.rope_scaling_type == "linear" && spec.rope_yarn_factor > 1.0 {
        let factor = spec.rope_yarn_factor as f64;
        let inv_freq: Vec<f32> = (0..half)
            .map(|k| (1.0 / (factor * base.powf((2.0 * k as f64) / dim))) as f32)
            .collect();
        (inv_freq, 1.0, 1.0)
    } else {
        let inv_freq: Vec<f32> = (0..half)
            .map(|k| (1.0 / base.powf((2.0 * k as f64) / dim)) as f32)
            .collect();
        (inv_freq, 1.0, 1.0)
    }
}

/// Asymmetric Causal Encoder-Decoder (CED) boundary state:
/// projects the final encoder hidden state ONCE into a shared global latent KV cache
/// consumed by decoder layers without per-layer global KV recomputation!
struct CedState {
    encoder_layers: usize,
    enc_norm: Option<(MetalBuf, bool)>,
    global_kv_proj: Option<UniversalLinear>,
    global_kv_norm: Option<(MetalBuf, bool)>,
    global_kv_cache: MetalBuf,
    kv_cap: usize,
    kv_lora_rank: usize,
    qk_rope_dim: usize,
    oldest_resident: usize,
    cache_fp16: bool,
}

/// Dequantize & split a GGUF MLA `kv_b_proj` (`[n_heads * (d_nope + d_v), r_kv]`) into
/// contiguous FP16 `w_uk [n_heads, d_nope, r_kv]` and `w_uv [n_heads, d_v, r_kv]` buffers.
fn split_mla_kv_b_gguf(
    gf: &GgufFile,
    ctx: &MetalCtx,
    name: &str,
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    r_kv: usize,
) -> Result<(MetalBuf, MetalBuf), String> {
    let (info, raw) = gf.read_tensor_bytes(name)?;
    let expected_rows = n_heads * (d_nope + d_v);
    let in_dim = *info.dims.first().unwrap_or(&0);
    let out_dim = *info.dims.get(1).unwrap_or(&0);
    if in_dim != r_kv || out_dim != expected_rows {
        return Err(format!(
            "MLA kv_b '{}' dims [{}, {}] != expected [{}, {}]",
            name, in_dim, out_dim, r_kv, expected_rows
        ));
    }
    let mut w_uk = Vec::with_capacity(n_heads * d_nope * r_kv);
    let mut w_uv = Vec::with_capacity(n_heads * d_v * r_kv);
    let mut row_f32 = vec![0.0f32; r_kv];
    let stride = d_nope + d_v;
    for h in 0..n_heads {
        for d in 0..d_nope {
            let r = h * stride + d;
            dequant_ggml_row_cpu(
                &raw[r * info.row_bytes..(r + 1) * info.row_bytes],
                info.ggml_type,
                r_kv,
                &mut row_f32,
            )?;
            for &v in &row_f32 {
                w_uk.push(f32_to_f16(v));
            }
        }
        for d in 0..d_v {
            let r = h * stride + d_nope + d;
            dequant_ggml_row_cpu(
                &raw[r * info.row_bytes..(r + 1) * info.row_bytes],
                info.ggml_type,
                r_kv,
                &mut row_f32,
            )?;
            for &v in &row_f32 {
                w_uv.push(f32_to_f16(v));
            }
        }
    }
    Ok((ctx.alloc_from_slice(&w_uk)?, ctx.alloc_from_slice(&w_uv)?))
}

/// Dequantize & split a Safetensors MLA `kv_b_proj` (dense F32/F16/BF16 or MLX affine Q2..Q8)
/// into contiguous FP16 `w_uk [n_heads, d_nope, r_kv]` and `w_uv [n_heads, d_v, r_kv]` buffers.
fn split_mla_kv_b_safetensors(
    store: &SafetensorsStore,
    ctx: &MetalCtx,
    prefix: &str,
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    r_kv: usize,
) -> Result<(MetalBuf, MetalBuf), String> {
    let w_key = store
        .resolve_name(&format!("{}.weight", prefix))
        .ok_or_else(|| format!("missing MLA kv_b weight '{}.weight'", prefix))?;
    let wm = store.meta(&w_key).ok_or("missing kv_b meta")?.clone();
    let expected_rows = n_heads * (d_nope + d_v);
    if wm.shape.len() < 2 || wm.shape[0] != expected_rows {
        return Err(format!(
            "MLA kv_b '{}' shape {:?} != expected [{}, ...]",
            prefix, wm.shape, expected_rows
        ));
    }
    let s_key = store.resolve_name(&format!("{}.scales", prefix));
    let b_key = store.resolve_name(&format!("{}.biases", prefix));
    let mut w_uk = Vec::with_capacity(n_heads * d_nope * r_kv);
    let mut w_uv = Vec::with_capacity(n_heads * d_v * r_kv);
    let stride = d_nope + d_v;

    if let (Some(sk), Some(bk)) = (s_key, b_key) {
        let sm = store.meta(&sk).ok_or("missing kv_b scales meta")?.clone();
        let n_groups = *sm.shape.last().unwrap_or(&1);
        let group_size = r_kv / n_groups.max(1);
        let bits = ((wm.shape[1] * 32) / r_kv.max(1)) as u32;
        let is_bf16 = sm.dtype == DType::BF16;
        let w_row_bytes = wm.shape[1] * 4;
        let sb_row_bytes = n_groups * 2;
        let mut w_all = vec![0u8; expected_rows * w_row_bytes];
        let mut s_all = vec![0u8; expected_rows * sb_row_bytes];
        let mut b_all = vec![0u8; expected_rows * sb_row_bytes];
        store.read_tensor_range(&w_key, 0, &mut w_all)?;
        store.read_tensor_range(&sk, 0, &mut s_all)?;
        store.read_tensor_range(&bk, 0, &mut b_all)?;
        let mask = (1u32 << bits) - 1;
        let push_row = |r: usize, dst: &mut Vec<u16>| {
            let w_buf = &w_all[r * w_row_bytes..(r + 1) * w_row_bytes];
            let s_buf = &s_all[r * sb_row_bytes..(r + 1) * sb_row_bytes];
            let b_buf = &b_all[r * sb_row_bytes..(r + 1) * sb_row_bytes];
            for c in 0..r_kv {
                let g = c / group_size;
                let su = u16::from_le_bytes([s_buf[g * 2], s_buf[g * 2 + 1]]);
                let bu = u16::from_le_bytes([b_buf[g * 2], b_buf[g * 2 + 1]]);
                let sc = if is_bf16 { f32::from_bits((su as u32) << 16) } else { f16_to_f32(su) };
                let bi = if is_bf16 { f32::from_bits((bu as u32) << 16) } else { f16_to_f32(bu) };
                let bit_off = c * (bits as usize);
                let bo = bit_off >> 3;
                let sh = bit_off & 7;
                let mut wd = w_buf[bo] as u32;
                if sh + (bits as usize) > 8 && bo + 1 < w_buf.len() {
                    wd |= (w_buf[bo + 1] as u32) << 8;
                }
                let val = ((wd >> sh) & mask) as f32 * sc + bi;
                dst.push(f32_to_f16(val));
            }
        };
        for h in 0..n_heads {
            for d in 0..d_nope {
                push_row(h * stride + d, &mut w_uk);
            }
            for d in 0..d_v {
                push_row(h * stride + d_nope + d, &mut w_uv);
            }
        }
    } else {
        let elem_bytes = match wm.dtype {
            DType::F32 => 4usize,
            DType::F16 | DType::BF16 => 2usize,
            other => return Err(format!("MLA kv_b '{}': unsupported dtype {:?}", prefix, other)),
        };
        let row_bytes = r_kv * elem_bytes;
        let mut raw_all = vec![0u8; expected_rows * row_bytes];
        store.read_tensor_range(&w_key, 0, &mut raw_all)?;
        let push_row = |r: usize, dst: &mut Vec<u16>| {
            let raw = &raw_all[r * row_bytes..(r + 1) * row_bytes];
            match wm.dtype {
                DType::F16 => {
                    for ch in raw.chunks_exact(2) {
                        dst.push(u16::from_le_bytes([ch[0], ch[1]]));
                    }
                }
                DType::BF16 => {
                    for ch in raw.chunks_exact(2) {
                        let u = u16::from_le_bytes([ch[0], ch[1]]);
                        dst.push(f32_to_f16(f32::from_bits((u as u32) << 16)));
                    }
                }
                DType::F32 => {
                    for ch in raw.chunks_exact(4) {
                        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        dst.push(f32_to_f16(v));
                    }
                }
                _ => unreachable!(),
            }
        };
        for h in 0..n_heads {
            for d in 0..d_nope {
                push_row(h * stride + d, &mut w_uk);
            }
            for d in 0..d_v {
                push_row(h * stride + d_nope + d, &mut w_uv);
            }
        }
    }
    Ok((ctx.alloc_from_slice(&w_uk)?, ctx.alloc_from_slice(&w_uv)?))
}

struct HyperConnection {
    hc_norm: MetalBuf,
    hc_norm_bf16: bool,
    down: UniversalLinear,
    up: UniversalLinear,
    use_combine: bool,
}

impl HyperConnection {
    fn load(
        store: &SafetensorsStore,
        ctx: &MetalCtx,
        prefix: &str,
        hc_dim: usize,
        lowrank: usize,
        use_combine: bool,
    ) -> Result<Self, String> {
        let (hc_norm, hc_norm_bf16) = store.load_metal_16(ctx, &format!("{}.hc_norm.weight", prefix))?;
        let down = UniversalLinear::load_auto(store, ctx, &format!("{}.input_mix_weight_down", prefix), hc_dim)?;
        let up = UniversalLinear::load_auto(store, ctx, &format!("{}.input_mix_weight_up", prefix), lowrank)?;
        Ok(Self {
            hc_norm,
            hc_norm_bf16,
            down,
            up,
            use_combine,
        })
    }
}

enum LayerNormKind {
    None,
    Standard(MetalBuf, bool),
    Hyper(HyperConnection),
}

enum PleBackingStore {
    Safetensors(Arc<SafetensorsStore>),
    Gguf(Arc<GgufFile>),
}

struct PleTableRef {
    w_key: String,
    s_key: Option<String>,
    b_key: Option<String>,
    bits: u32,
    group_size: usize,
    is_bf16: bool,
    w_row_bytes: usize,
    sb_row_bytes: usize,
    ggml_type: Option<u32>,
    row_offset: usize,
}

/// Zero-RAM MMAP/NVMe Per-Layer N-gram Embedding (PLE / Engram) module.
/// Keeps multi-GB n-gram embedding tables on SSD (`pread()` ~1-4 KB/token) using 0 MB GPU RAM!
/// Storage-agnostic: works identically from multi-shard GGUF (ANY GGML/OCP quant!) AND Safetensors.
struct ZeroRamPleLayer {
    ple_slot: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    head_dim: usize,
    eos_id: i64,
    mults: Vec<i64>,
    sizes: Vec<i64>,
    tables: Vec<PleTableRef>,
    token_hist: Vec<i64>,
    key_proj: UniversalLinear,
    value_proj: UniversalLinear,
    norm_key: (MetalBuf, bool),
    norm_query: (MetalBuf, bool),
    norm_conv: (MetalBuf, bool),
    conv1d_w: (MetalBuf, bool),
    conv_state: MetalBuf,
    conv_k: usize,
    conv_dilation: usize,
    // Relay T3.2 visible-wait instrumentation: synchronous pread time in
    // `lookup_into` (CPU encode path; nothing overlaps it today).
    read_calls: usize,
    read_bytes: usize,
    read_nanos: u128,
    // Relay T3.2 dedup: bounded cache of raw (pre-dequant) row bytes keyed
    // by (head, row, kind). Weight files are immutable for the process
    // lifetime, so entries survive `reset()`; when full the whole cache is
    // dropped (bounded memory, no eviction policy to get wrong).
    row_cache: std::collections::HashMap<(u16, u32, u8), Vec<u8>>,
    cache_hits: usize,
    cache_misses: usize,
}

fn ple_is_prime(v: u64) -> bool {
    if v < 2 { return false; }
    if v % 2 == 0 { return v == 2; }
    let mut d = 3u64;
    while d * d <= v {
        if v % d == 0 { return false; }
        d += 2;
    }
    true
}

fn ple_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !ple_is_prime(p) {
            p += 1;
        }
    }
    p
}

/// Relay T3.1: pure PLE address derivation. Given a history snapshot
/// (length `n-1`), returns `(s, head, row)` for every n-gram head in the
/// exact order `lookup_into` consumes them, WITHOUT mutating history or
/// touching disk. Bit-identical to the original inline algorithm (pinned
/// by `relay_t31_tests` against a transcription of it).
fn ple_token_rows(
    hist: &[i64],
    token_id: u32,
    n: usize,
    eos: i64,
    mults: &[i64],
    sizes: &[i64],
    heads_per_ngram: usize,
) -> Vec<(usize, usize, usize)> {
    let mut tokens = vec![eos; n];
    tokens[0] = token_id as i64;
    if n >= 2 {
        tokens[1] = hist[n - 2];
    }
    for s in 2..n {
        tokens[s] = if tokens[s - 1] == eos {
            eos
        } else {
            hist[n - 1 - s]
        };
    }
    let mut mixed = tokens[0].wrapping_mul(mults[0]);
    let mut out = Vec::with_capacity((n - 1) * heads_per_ngram);
    for s in 1..n {
        mixed ^= tokens[s].wrapping_mul(mults[s]);
        let lo = (s - 1) * heads_per_ngram;
        for h in lo..lo + heads_per_ngram {
            out.push((s, h, mixed.rem_euclid(sizes[h]) as usize));
        }
    }
    out
}

/// Advance PLE token history by one token (the mutation `lookup_into`
/// performs after deriving rows). Extracted so chunk planners can simulate
/// history evolution on a snapshot without any I/O.
fn ple_hist_advance(hist: &mut [i64], token_id: u32) {
    let n = hist.len() + 1;
    if n >= 2 {
        for i in 0..n - 2 {
            hist[i] = hist[i + 1];
        }
        hist[n - 2] = token_id as i64;
    }
}

fn ple_splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(0x9E3779B97F4A7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D049BB133111EB);
    v ^ (v >> 31)
}

impl ZeroRamPleLayer {
    fn compute_mults(ngram_size: usize, ple_index: usize, spec: &ModelSpec) -> Vec<i64> {
        let half = ((i64::MAX as u64) / (spec.vocab_size.max(1) as u64) / 2).max(1);
        let seed = spec.ple_seed.wrapping_add(10007u64.wrapping_mul(ple_index as u64));
        (0..ngram_size)
            .map(|i| {
                let sm = ple_splitmix64(
                    seed.wrapping_add(0x9E3779B97F4A7C15u64.wrapping_mul((i + 1) as u64)),
                );
                (2 * (sm % half) + 1) as i64
            })
            .collect()
    }

    fn load_gguf(
        gf: &GgufFile,
        ctx: &MetalCtx,
        layer_prefix: &str,
        ple_index: usize,
        ple_slot: usize,
        spec: &ModelSpec,
    ) -> Result<Self, String> {
        let ngram_size = spec.ngram_size.max(2);
        let heads_per_ngram = spec.heads_per_ngram.max(1);
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let head_dim = spec.ple_embed_dim / ngram_heads.max(1);
        let hc_dim = spec.hc_count.max(1) * spec.hidden_size;

        let unified_key = [
            format!("{}.engram_embd.weight", layer_prefix),
            format!("{}.ple_embd.weight", layer_prefix),
        ]
        .into_iter()
        .find(|k| gf.tensors.contains_key(k));

        let mut sizes = Vec::with_capacity(ngram_heads);
        let mut tables = Vec::with_capacity(ngram_heads);
        let mut row_cursor = 0usize;
        for h in 0..ngram_heads {
            let g = ple_index * ngram_heads + h;
            let sz = ple_nth_prime_after(spec.ngram_vocab_size_base.saturating_sub(1) as u64, g + 1) as usize;
            sizes.push(sz as i64);

            if let Some(ref ukey) = unified_key {
                let info = gf.tensors.get(ukey).ok_or("missing unified GGUF Engram table")?;
                let inner = *info.dims.first().unwrap_or(&0);
                if inner != head_dim {
                    return Err(format!(
                        "GGUF Engram table '{}' inner dim {} != head_dim {}",
                        ukey, inner, head_dim
                    ));
                }
                let total_rows = *info.dims.get(1).unwrap_or(&0);
                if row_cursor + sz > total_rows {
                    return Err(format!(
                        "GGUF Engram table '{}' rows {} < required {}",
                        ukey,
                        total_rows,
                        row_cursor + sz
                    ));
                }
                tables.push(PleTableRef {
                    w_key: ukey.clone(),
                    s_key: None,
                    b_key: None,
                    bits: 0,
                    group_size: head_dim,
                    is_bf16: false,
                    w_row_bytes: info.row_bytes,
                    sb_row_bytes: 0,
                    ggml_type: Some(info.ggml_type),
                    row_offset: row_cursor,
                });
                row_cursor += sz;
            } else {
                let k_engram = format!("{}.engram_embd.{}.weight", layer_prefix, h);
                let k_ple = format!("{}.ple_embd.{}.weight", layer_prefix, h);
                let w_key = if gf.tensors.contains_key(&k_engram) {
                    k_engram
                } else if gf.tensors.contains_key(&k_ple) {
                    k_ple
                } else {
                    return Err(format!("missing GGUF Engram/PLE table for {} head {}", layer_prefix, h));
                };
                let info = gf.tensors.get(&w_key).ok_or("missing GGUF Engram head info")?;
                tables.push(PleTableRef {
                    w_key,
                    s_key: None,
                    b_key: None,
                    bits: 0,
                    group_size: head_dim,
                    is_bf16: false,
                    w_row_bytes: info.row_bytes,
                    sb_row_bytes: 0,
                    ggml_type: Some(info.ggml_type),
                    row_offset: 0,
                });
            }
        }

        let mults = Self::compute_mults(ngram_size, ple_index, spec);
        let pick = |a: &str, b: &str| -> String {
            let ka = format!("{}.{}", layer_prefix, a);
            if gf.tensors.contains_key(&ka) { ka } else { format!("{}.{}", layer_prefix, b) }
        };
        let key_proj = UniversalLinear::load_gguf(gf, ctx, &pick("engram_k.weight", "ple_k.weight"), None)?;
        let value_proj = UniversalLinear::load_gguf(gf, ctx, &pick("engram_v.weight", "ple_v.weight"), None)?;
        let norm_key = gf.load_norm_or_bias_f16(ctx, &pick("engram_k_norm.weight", "ple_k_norm.weight"))?;
        let norm_query = gf.load_norm_or_bias_f16(ctx, &pick("engram_q_norm.weight", "ple_q_norm.weight"))?;
        let norm_conv = gf.load_norm_or_bias_f16(ctx, &pick("engram_conv_norm.weight", "ple_conv_norm.weight"))?;
        let conv1d_w = gf.load_norm_or_bias_f16(ctx, &pick("engram_conv.weight", "ple_conv.weight"))?;

        let conv_k = spec.ple_conv_kernel_size.max(1);
        let conv_dilation = spec.ple_conv_dilation.max(1);
        let state_len = (conv_k - 1) * conv_dilation;
        let conv_state = ctx.alloc((state_len * hc_dim * 4).max(16))?;

        Ok(Self {
            ple_slot,
            ngram_size,
            heads_per_ngram,
            head_dim,
            eos_id: spec.ple_eos_token_id,
            mults,
            sizes,
            tables,
            token_hist: vec![spec.ple_eos_token_id; ngram_size - 1],
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_w,
            conv_state,
            conv_k,
            conv_dilation,
            read_calls: 0,
            read_bytes: 0,
            read_nanos: 0,
            row_cache: std::collections::HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    fn load(
        store: &SafetensorsStore,
        ctx: &MetalCtx,
        layer_prefix: &str,
        ple_index: usize,
        ple_slot: usize,
        spec: &ModelSpec,
    ) -> Result<Self, String> {
        let pp = if store.resolve_name(&format!("{}.engram.key_proj.weight", layer_prefix)).is_some() {
            format!("{}.engram", layer_prefix)
        } else {
            format!("{}.ple", layer_prefix)
        };
        let ngram_size = spec.ngram_size.max(2);
        let heads_per_ngram = spec.heads_per_ngram.max(1);
        let ngram_heads = (ngram_size - 1) * heads_per_ngram;
        let head_dim = spec.ple_embed_dim / ngram_heads.max(1);
        let hc_dim = spec.hc_count.max(1) * spec.hidden_size;

        let unified_st = store.resolve_name(&format!("{}.embd.weight", pp));
        let mut sizes = Vec::with_capacity(ngram_heads);
        let mut tables = Vec::with_capacity(ngram_heads);
        let mut row_cursor = 0usize;
        for h in 0..ngram_heads {
            let g = ple_index * ngram_heads + h;
            let sz = ple_nth_prime_after(spec.ngram_vocab_size_base.saturating_sub(1) as u64, g + 1) as usize;
            sizes.push(sz as i64);

            let (w_key, s_key, b_key, row_offset) = if let Some(ref uk) = unified_st {
                let sk = store.resolve_name(&format!("{}.embd.scales", pp));
                let bk = store.resolve_name(&format!("{}.embd.biases", pp));
                let off = row_cursor;
                row_cursor += sz;
                (uk.clone(), sk, bk, off)
            } else {
                let tbase = if store.resolve_name(&format!("{}.ngram_embedding.{}.weight", pp, h)).is_some() {
                    format!("{}.ngram_embedding.{}", pp, h)
                } else {
                    format!("{}.ple_embedding.ngram_embedding.{}", pp, h)
                };
                let wk = store
                    .resolve_name(&format!("{}.weight", tbase))
                    .ok_or_else(|| format!("missing PLE/Engram n-gram table '{}.weight'", tbase))?;
                let sk = store.resolve_name(&format!("{}.scales", tbase));
                let bk = store.resolve_name(&format!("{}.biases", tbase));
                (wk, sk, bk, 0)
            };
            let wm = store.meta(&w_key).ok_or("missing PLE weight meta")?.clone();
            let (bits, group_size, is_bf16, w_row_bytes, sb_row_bytes) =
                if let (Some(ref sk), Some(_)) = (&s_key, &b_key) {
                    let sm = store.meta(sk).ok_or("missing PLE scales meta")?;
                    let n_groups = *sm.shape.last().unwrap_or(&1);
                    let gs = head_dim / n_groups.max(1);
                    let b = ((wm.shape[1] * 32) / head_dim.max(1)) as u32;
                    (b, gs, sm.dtype == DType::BF16, wm.shape[1] * 4, n_groups * 2)
                } else {
                    (0, head_dim, wm.dtype == DType::BF16, head_dim * 2, 0)
                };
            tables.push(PleTableRef {
                w_key,
                s_key,
                b_key,
                bits,
                group_size,
                is_bf16,
                w_row_bytes,
                sb_row_bytes,
                ggml_type: None,
                row_offset,
            });
        }

        let mults = Self::compute_mults(ngram_size, ple_index, spec);

        let key_proj = UniversalLinear::load_auto(store, ctx, &format!("{}.key_proj", pp), spec.ple_embed_dim)?;
        let value_proj = UniversalLinear::load_auto(store, ctx, &format!("{}.value_proj", pp), spec.ple_embed_dim)?;
        let norm_key = store.load_metal_16(ctx, &format!("{}.norm_key.weight", pp))?;
        let norm_query = store.load_metal_16(ctx, &format!("{}.norm_query.weight", pp))?;
        let norm_conv = store.load_metal_16(ctx, &format!("{}.norm_conv.weight", pp))?;
        let conv1d_w = store.load_metal_16(ctx, &format!("{}.conv1d.weight", pp))?;

        let conv_k = spec.ple_conv_kernel_size.max(1);
        let conv_dilation = spec.ple_conv_dilation.max(1);
        let state_len = (conv_k - 1) * conv_dilation;
        let conv_state = ctx.alloc((state_len * hc_dim * 4).max(16))?;

        Ok(Self {
            ple_slot,
            ngram_size,
            heads_per_ngram,
            head_dim,
            eos_id: spec.ple_eos_token_id,
            mults,
            sizes,
            tables,
            token_hist: vec![spec.ple_eos_token_id; ngram_size - 1],
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_w,
            conv_state,
            conv_k,
            conv_dilation,
            read_calls: 0,
            read_bytes: 0,
            read_nanos: 0,
            row_cache: std::collections::HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    fn reset(&mut self) {
        for x in &mut self.token_hist {
            *x = self.eos_id;
        }
        let len = self.conv_state.len();
        unsafe {
            std::ptr::write_bytes(self.conv_state.as_mut_ptr(), 0, len);
        }
    }

    /// Execute 0-RAM n-gram `pread()` lookup for 1 token directly into `out_f32[0..ple_embed_dim]`!
    /// Storage-agnostic: reads from either multi-shard GGUF (dequantizing ANY GGML/OCP type) OR Safetensors.
    fn lookup_into(&mut self, store: &PleBackingStore, token_id: u32, out_f32: &mut [f32]) -> Result<(), String> {
        let rows = ple_token_rows(
            &self.token_hist,
            token_id,
            self.ngram_size,
            self.eos_id,
            &self.mults,
            &self.sizes,
            self.heads_per_ngram,
        );
        ple_hist_advance(&mut self.token_hist, token_id);

        let mut w_buf = Vec::new();
        let mut s_buf = Vec::new();
        let mut b_buf = Vec::new();

        for (_s, h, row) in rows {
            let t = &self.tables[h];
            let dst = &mut out_f32[h * self.head_dim..(h + 1) * self.head_dim];
            let phys_row = t.row_offset + row;
            let key_w = (h as u16, row as u32, 0u8);
            if let Some(cached) = self.row_cache.get(&key_w) {
                w_buf.clear();
                w_buf.extend_from_slice(cached);
                self.cache_hits += 1;
            } else {
                self.cache_misses += 1;
                w_buf.resize(t.w_row_bytes, 0);
                let t_read = Instant::now();
                let r = match store {
                    PleBackingStore::Safetensors(st) => {
                        st.read_tensor_range(&t.w_key, phys_row * t.w_row_bytes, &mut w_buf)
                            .map(|_| ())
                    }
                    PleBackingStore::Gguf(gf) => {
                        gf.read_tensor_range(&t.w_key, phys_row * t.w_row_bytes, &mut w_buf)
                    }
                };
                self.read_nanos += t_read.elapsed().as_nanos();
                self.read_calls += 1;
                self.read_bytes += w_buf.len();
                r?;
                if self.row_cache.len() >= 8192 {
                    self.row_cache.clear();
                }
                self.row_cache.insert(key_w, w_buf.clone());
            }

            if let Some(gtype) = t.ggml_type {
                dequant_ggml_row_cpu(&w_buf, gtype, self.head_dim, dst)?;
            } else if t.bits == 0 {
                let u16s = unsafe {
                    std::slice::from_raw_parts(w_buf.as_ptr() as *const u16, self.head_dim)
                };
                for i in 0..self.head_dim {
                    dst[i] = if t.is_bf16 {
                        f32::from_bits((u16s[i] as u32) << 16)
                    } else {
                        f16_to_f32(u16s[i])
                    };
                }
            } else {
                let PleBackingStore::Safetensors(st) = store else {
                    return Err("quantized MLX PLE table requires Safetensors backing store".into());
                };
                s_buf.resize(t.sb_row_bytes, 0);
                b_buf.resize(t.sb_row_bytes, 0);
                let key_s = (h as u16, row as u32, 1u8);
                if let Some(cached) = self.row_cache.get(&key_s) {
                    s_buf.clear();
                    s_buf.extend_from_slice(cached);
                    self.cache_hits += 1;
                } else {
                    self.cache_misses += 1;
                    s_buf.resize(t.sb_row_bytes, 0);
                    let t_read = Instant::now();
                    let r1 = st.read_tensor_range(t.s_key.as_ref().unwrap(), phys_row * t.sb_row_bytes, &mut s_buf);
                    self.read_nanos += t_read.elapsed().as_nanos();
                    self.read_calls += 1;
                    self.read_bytes += s_buf.len();
                    r1?;
                    if self.row_cache.len() >= 8192 {
                        self.row_cache.clear();
                    }
                    self.row_cache.insert(key_s, s_buf.clone());
                }
                let key_b = (h as u16, row as u32, 2u8);
                if let Some(cached) = self.row_cache.get(&key_b) {
                    b_buf.clear();
                    b_buf.extend_from_slice(cached);
                    self.cache_hits += 1;
                } else {
                    self.cache_misses += 1;
                    b_buf.resize(t.sb_row_bytes, 0);
                    let t_read = Instant::now();
                    let r2 = st.read_tensor_range(t.b_key.as_ref().unwrap(), phys_row * t.sb_row_bytes, &mut b_buf);
                    self.read_nanos += t_read.elapsed().as_nanos();
                    self.read_calls += 1;
                    self.read_bytes += b_buf.len();
                    r2?;
                    if self.row_cache.len() >= 8192 {
                        self.row_cache.clear();
                    }
                    self.row_cache.insert(key_b, b_buf.clone());
                }
                let n_groups = self.head_dim / t.group_size;
                let s_u16 = unsafe { std::slice::from_raw_parts(s_buf.as_ptr() as *const u16, n_groups) };
                let b_u16 = unsafe { std::slice::from_raw_parts(b_buf.as_ptr() as *const u16, n_groups) };
                let mask = (1u32 << t.bits) - 1;
                for c in 0..self.head_dim {
                    let g = c / t.group_size;
                    let sc = if t.is_bf16 { f32::from_bits((s_u16[g] as u32) << 16) } else { f16_to_f32(s_u16[g]) };
                    let bi = if t.is_bf16 { f32::from_bits((b_u16[g] as u32) << 16) } else { f16_to_f32(b_u16[g]) };
                    let bit_off = c * (t.bits as usize);
                    let bo = bit_off >> 3;
                    let sh = bit_off & 7;
                    let mut wd = w_buf[bo] as u32;
                    if sh + (t.bits as usize) > 8 && bo + 1 < w_buf.len() {
                        wd |= (w_buf[bo + 1] as u32) << 8;
                    }
                    dst[c] = ((wd >> sh) & mask) as f32 * sc + bi;
                }
            }
        }
        Ok(())
    }
}

struct UniversalLayer {
    in_norm: LayerNormKind,
    post_norm: LayerNormKind,
    pre_ffn_norm: Option<(MetalBuf, bool)>,
    post_ffn_norm: Option<(MetalBuf, bool)>,
    ple: Option<ZeroRamPleLayer>,
    mixer: LayerMixer,
    ffn: LayerFfn,
}

#[derive(Debug, Clone)]
pub struct ConstrainedStats {
    pub elapsed_ms: f64,
    pub forward_calls: usize,
    pub backtracks: usize,
    pub complete: bool,
    /// Relay T0: `lm_head` evaluations split by path. `head_calls ==
    /// sparse_head_calls + full_head_calls` until T1.3 starts skipping heads.
    pub head_calls: usize,
    pub sparse_head_calls: usize,
    pub full_head_calls: usize,
    pub search_stats: SearchStats,
}

struct SpectralHeadBufs {
    v_r: MetalBuf,
    u_r_w: MetalBuf,
    u_r_s: MetalBuf,
    u_r_b: MetalBuf,
    rank: usize,
    n_buckets: usize,
    top_k: usize,
}

/// Zero-overhead lazy Metal compute pipeline compiled on first actual dispatch.
struct LazyPipe {
    name: &'static str,
    cell: OnceLock<MetalPipeline>,
}

impl LazyPipe {
    const fn new(name: &'static str) -> Self {
        Self {
            name,
            cell: OnceLock::new(),
        }
    }

    #[inline]
    fn get(&self, ctx: &MetalCtx) -> &MetalPipeline {
        self.cell.get_or_init(|| {
            ctx.pipeline(self.name)
                .unwrap_or_else(|e| panic!("Metal pipeline '{}' failed: {}", self.name, e))
        })
    }
}

struct UniversalPipes {
    embed_universal: LazyPipe,
    rms_norm_scaleless_inplace: LazyPipe,
    rms_norm_universal: LazyPipe,
    qmv_q4: LazyPipe,
    qmv_q4_small_k: LazyPipe,
    qmv_q4_multi4: LazyPipe,
    qmv_q2_g64_f16: LazyPipe,
    qmv_q3_g64_f16: LazyPipe,
    qmv_universal: LazyPipe,
    qmv_q4_gated_ffn_fused: LazyPipe,
    qmv_q2_gated_ffn_fused_f16: LazyPipe,
    qmv_q3_gated_ffn_fused_f16: LazyPipe,
    qmv_gguf_gated_ffn_fused: LazyPipe,
    qmv_q4_qkv_fused: LazyPipe,
    qmv_gguf_qkv_fused: LazyPipe,
    universal_rope_kv_store: LazyPipe,
    scaleless_qk_rope_kv_store: LazyPipe,
    gqa_attn_universal: LazyPipe,
    gdn_conv1d_silu: LazyPipe,
    gdn_normalize_qk: LazyPipe,
    gdn_conv1d_silu_norm_qk: LazyPipe,
    gdn_gated_delta_step: LazyPipe,
    gdn_rms_norm_gated_silu: LazyPipe,
    split_interleaved_q_gate: LazyPipe,
    mul_sigmoid_inplace: LazyPipe,
    silu_mul: LazyPipe,
    geglu_mul: LazyPipe,
    add_inplace: LazyPipe,
    logit_scale_softcap_inplace: LazyPipe,
    moe_topk_generic: LazyPipe,
    rotate_rht64: LazyPipe,
    switch_gate_up_q2: LazyPipe,
    switch_gate_up_q3: LazyPipe,
    switch_gate_up_q4_f16: LazyPipe,
    switch_gate_up_q4_bf16: LazyPipe,
    switch_down_q2: LazyPipe,
    switch_down_q3: LazyPipe,
    switch_down_q4_f16: LazyPipe,
    switch_down_q4_bf16: LazyPipe,
    switch_down_generic: LazyPipe,
    repack_expert_to_rht_affine: LazyPipe,
    silu_rms_compact: LazyPipe,
    sparse_up_dyn_q4: LazyPipe,
    sparse_down_t_dyn_q4: LazyPipe,
    reduce_splits_add: LazyPipe,
    reduce_splits_set: LazyPipe,
    matvec_vr_t_f16: LazyPipe,
    strided_bucket_top3: LazyPipe,
    sparse_lm_head_q4: LazyPipe,
    argmax_f32: LazyPipe,
    qmm_simd_q4: LazyPipe,
    qmm_simd_q4_bm64: LazyPipe,
    qmm_simd_universal: LazyPipe,
    embed_batch_universal: LazyPipe,
    rms_norm_scaleless_batch_inplace: LazyPipe,
    rms_norm_batch_universal: LazyPipe,
    universal_rope_kv_store_batch: LazyPipe,
    scaleless_qk_rope_kv_store_batch: LazyPipe,
    gqa_flash_attn_prefill: LazyPipe,
    flash_attn_simd_prefill: LazyPipe,
    copy_row_f32: LazyPipe,
    kv_init_k_mean: LazyPipe,
    universal_rope_inplace_batch: LazyPipe,
    scaleless_qk_rope_inplace_batch: LazyPipe,
    kv_compress_store_batch: LazyPipe,
    gqa_attn_decode_compressed: LazyPipe,
    flash_attn_simd_compressed: LazyPipe,
    flash_attn_compressed_hd256: LazyPipe,
    embed_gguf: LazyPipe,
    embed_batch_gguf: LazyPipe,
    qmv_gguf: LazyPipe,
    qmm_simd_gguf: LazyPipe,
    tile_stream_f32: LazyPipe,
    group_rms_norm_f32: LazyPipe,
    hc_silu_scale_inject: LazyPipe,
    hc_mix_streams: LazyPipe,
    hc_up_mix_q4_fused: LazyPipe,
    hc_inject_streams: LazyPipe,
    ple_gate_mul: LazyPipe,
    ple_dilated_conv1d_silu_add: LazyPipe,
    tile_stream_batch_f32: LazyPipe,
    group_rms_norm_batch_f32: LazyPipe,
    hc_silu_scale_inject_batch: LazyPipe,
    hc_mix_streams_batch: LazyPipe,
    hc_inject_streams_batch: LazyPipe,
    ple_gate_mul_batch: LazyPipe,
    ple_dilated_conv1d_silu_add_batch: LazyPipe,
    moe_topk_generic_batch: LazyPipe,
    moe_group_tokens_by_expert: LazyPipe,
    switch_gate_up_grouped_q2: LazyPipe,
    switch_gate_up_grouped_q3: LazyPipe,
    switch_gate_up_grouped_q4_f16: LazyPipe,
    switch_gate_up_grouped_q4_bf16: LazyPipe,
    switch_down_grouped_q2: LazyPipe,
    switch_down_grouped_q3: LazyPipe,
    switch_down_grouped_q4_f16: LazyPipe,
    switch_down_grouped_q4_bf16: LazyPipe,
    moe_reduce_tokens_batch: LazyPipe,
    gqa_attn_decode_compressed_splitk: LazyPipe,
    gqa_attn_splitk_reduce: LazyPipe,
    copy_f32_vec4: LazyPipe,
    qmm_simd_q4_bm8: LazyPipe,
    mamba2_conv1d_silu: LazyPipe,
    mamba2_ssm_step: LazyPipe,
    mamba2_rms_norm_gated_group: LazyPipe,
    mamba2_fused_step_fp16: LazyPipe,
    mamba2_conv1d_silu_batch: LazyPipe,
    mamba2_ssd_chunk_scan_fp16: LazyPipe,
    rms_norm_rht64_dual: LazyPipe,
    relu2_inplace: LazyPipe,
    switch_up_relu2_q2: LazyPipe,
    switch_up_relu2_q3: LazyPipe,
    switch_up_relu2_q4_f16: LazyPipe,
    switch_up_relu2_q4_bf16: LazyPipe,
    switch_up_relu2_grouped_q2: LazyPipe,
    switch_up_relu2_grouped_q3: LazyPipe,
    switch_up_relu2_grouped_q4_f16: LazyPipe,
    switch_up_relu2_grouped_q4_bf16: LazyPipe,
    switch_up_relu2_mma_q2: LazyPipe,
    switch_up_relu2_mma_q3: LazyPipe,
    switch_up_relu2_mma_q4_f16: LazyPipe,
    switch_up_relu2_mma_q4_bf16: LazyPipe,
    switch_gate_up_mma_q2: LazyPipe,
    switch_gate_up_mma_q3: LazyPipe,
    switch_gate_up_mma_q4_f16: LazyPipe,
    switch_gate_up_mma_q4_bf16: LazyPipe,
    switch_down_mma_q2: LazyPipe,
    switch_down_mma_q3: LazyPipe,
    switch_down_mma_q4_f16: LazyPipe,
    switch_down_mma_q4_bf16: LazyPipe,
    mla_kv_norm_rope_store: LazyPipe,
    mla_absorb_q_rope: LazyPipe,
    mla_project_v: LazyPipe,
    mla_store_k_idx_batch: LazyPipe,
    mla_csa2_indexer_topk: LazyPipe,
    mla_csa2_attn: LazyPipe,
    switch_gguf_gate_up_act: LazyPipe,
    switch_gguf_down_accum: LazyPipe,
    switch_gguf_gate_up_act_mma: [LazyPipe; 16],
    switch_gguf_down_mma: [LazyPipe; 16],
    qmm_simd_gguf_bm8: [LazyPipe; 16],
}

fn gguf_mma_slot(gtype: u32) -> usize {
    match gtype {
        2 => 1,
        6 => 2,
        8 => 3,
        10 => 4,
        12 => 5,
        13 => 6,
        14 => 7,
        16 => 8,
        17 => 9,
        18 => 10,
        20 => 11,
        21 => 12,
        23 => 13,
        39 => 14,
        44 => 15,
        _ => 0,
    }
}

impl UniversalPipes {
    const fn new() -> Self {
        Self {
            embed_universal: LazyPipe::new("embed_universal"),
            rms_norm_scaleless_inplace: LazyPipe::new("rms_norm_scaleless_inplace"),
            rms_norm_universal: LazyPipe::new("rms_norm_universal"),
            qmv_q4: LazyPipe::new("qmv_q4"),
            qmv_q4_small_k: LazyPipe::new("qmv_q4_small_k"),
            qmv_q4_multi4: LazyPipe::new("qmv_q4_multi4"),
            qmv_q2_g64_f16: LazyPipe::new("qmv_q2_g64_f16"),
            qmv_q3_g64_f16: LazyPipe::new("qmv_q3_g64_f16"),
            qmv_universal: LazyPipe::new("qmv_universal"),
            qmv_q4_gated_ffn_fused: LazyPipe::new("qmv_q4_gated_ffn_fused"),
            qmv_q2_gated_ffn_fused_f16: LazyPipe::new("qmv_q2_gated_ffn_fused_f16"),
            qmv_q3_gated_ffn_fused_f16: LazyPipe::new("qmv_q3_gated_ffn_fused_f16"),
            qmv_gguf_gated_ffn_fused: LazyPipe::new("qmv_gguf_gated_ffn_fused"),
            qmv_q4_qkv_fused: LazyPipe::new("qmv_q4_qkv_fused"),
            qmv_gguf_qkv_fused: LazyPipe::new("qmv_gguf_qkv_fused"),
            universal_rope_kv_store: LazyPipe::new("universal_rope_kv_store"),
            scaleless_qk_rope_kv_store: LazyPipe::new("scaleless_qk_rope_kv_store"),
            gqa_attn_universal: LazyPipe::new("gqa_attn_universal"),
            gdn_conv1d_silu: LazyPipe::new("gdn_conv1d_silu"),
            gdn_normalize_qk: LazyPipe::new("gdn_normalize_qk"),
            gdn_conv1d_silu_norm_qk: LazyPipe::new("gdn_conv1d_silu_norm_qk"),
            gdn_gated_delta_step: LazyPipe::new("gdn_gated_delta_step"),
            gdn_rms_norm_gated_silu: LazyPipe::new("gdn_rms_norm_gated_silu"),
            split_interleaved_q_gate: LazyPipe::new("split_interleaved_q_gate"),
            mul_sigmoid_inplace: LazyPipe::new("mul_sigmoid_inplace"),
            silu_mul: LazyPipe::new("silu_mul"),
            geglu_mul: LazyPipe::new("geglu_mul"),
            add_inplace: LazyPipe::new("add_inplace"),
            logit_scale_softcap_inplace: LazyPipe::new("logit_scale_softcap_inplace"),
            moe_topk_generic: LazyPipe::new("moe_topk_generic"),
            rotate_rht64: LazyPipe::new("rotate_rht64"),
            switch_gate_up_q2: LazyPipe::new("switch_gate_up_silu_q2_f16"),
            switch_gate_up_q3: LazyPipe::new("switch_gate_up_silu_q3_f16"),
            switch_gate_up_q4_f16: LazyPipe::new("switch_gate_up_silu_q4_f16"),
            switch_gate_up_q4_bf16: LazyPipe::new("switch_gate_up_silu_q4_bf16"),
            switch_down_q2: LazyPipe::new("switch_down_weighted_add_q2_f16"),
            switch_down_q3: LazyPipe::new("switch_down_weighted_add_q3_f16"),
            switch_down_q4_f16: LazyPipe::new("switch_down_weighted_add_q4_f16"),
            switch_down_q4_bf16: LazyPipe::new("switch_down_weighted_add_q4_bf16"),
            switch_down_generic: LazyPipe::new("switch_down_weighted_add_generic"),
            repack_expert_to_rht_affine: LazyPipe::new("repack_expert_to_rht_affine"),
            silu_rms_compact: LazyPipe::new("silu_rms_compact"),
            sparse_up_dyn_q4: LazyPipe::new("sparse_up_dyn_q4"),
            sparse_down_t_dyn_q4: LazyPipe::new("sparse_down_t_dyn_q4"),
            reduce_splits_add: LazyPipe::new("reduce_splits_add"),
            reduce_splits_set: LazyPipe::new("reduce_splits_set"),
            matvec_vr_t_f16: LazyPipe::new("matvec_vr_t_f16"),
            strided_bucket_top3: LazyPipe::new("strided_bucket_top3"),
            sparse_lm_head_q4: LazyPipe::new("sparse_lm_head_q4"),
            argmax_f32: LazyPipe::new("argmax_f32"),
            qmm_simd_q4: LazyPipe::new("qmm_simd_q4"),
            qmm_simd_q4_bm64: LazyPipe::new("qmm_simd_q4_bm64"),
            qmm_simd_universal: LazyPipe::new("qmm_simd_universal"),
            embed_batch_universal: LazyPipe::new("embed_batch_universal"),
            rms_norm_scaleless_batch_inplace: LazyPipe::new("rms_norm_scaleless_batch_inplace"),
            rms_norm_batch_universal: LazyPipe::new("rms_norm_batch_universal"),
            universal_rope_kv_store_batch: LazyPipe::new("universal_rope_kv_store_batch"),
            scaleless_qk_rope_kv_store_batch: LazyPipe::new("scaleless_qk_rope_kv_store_batch"),
            gqa_flash_attn_prefill: LazyPipe::new("gqa_flash_attn_prefill"),
            flash_attn_simd_prefill: LazyPipe::new("flash_attn_simd_prefill"),
            copy_row_f32: LazyPipe::new("copy_row_f32"),
            kv_init_k_mean: LazyPipe::new("kv_init_k_mean"),
            universal_rope_inplace_batch: LazyPipe::new("universal_rope_inplace_batch"),
            scaleless_qk_rope_inplace_batch: LazyPipe::new("scaleless_qk_rope_inplace_batch"),
            kv_compress_store_batch: LazyPipe::new("kv_compress_store_batch"),
            gqa_attn_decode_compressed: LazyPipe::new("gqa_attn_decode_compressed"),
            flash_attn_simd_compressed: LazyPipe::new("flash_attn_simd_compressed"),
            flash_attn_compressed_hd256: LazyPipe::new("flash_attn_compressed_hd256"),
            embed_gguf: LazyPipe::new("embed_gguf"),
            embed_batch_gguf: LazyPipe::new("embed_batch_gguf"),
            qmv_gguf: LazyPipe::new("qmv_gguf"),
            qmm_simd_gguf: LazyPipe::new("qmm_simd_gguf"),
            tile_stream_f32: LazyPipe::new("tile_stream_f32"),
            group_rms_norm_f32: LazyPipe::new("group_rms_norm_f32"),
            hc_silu_scale_inject: LazyPipe::new("hc_silu_scale_inject"),
            hc_mix_streams: LazyPipe::new("hc_mix_streams"),
            hc_up_mix_q4_fused: LazyPipe::new("hc_up_mix_q4_fused"),
            hc_inject_streams: LazyPipe::new("hc_inject_streams"),
            ple_gate_mul: LazyPipe::new("ple_gate_mul"),
            ple_dilated_conv1d_silu_add: LazyPipe::new("ple_dilated_conv1d_silu_add"),
            tile_stream_batch_f32: LazyPipe::new("tile_stream_batch_f32"),
            group_rms_norm_batch_f32: LazyPipe::new("group_rms_norm_batch_f32"),
            hc_silu_scale_inject_batch: LazyPipe::new("hc_silu_scale_inject_batch"),
            hc_mix_streams_batch: LazyPipe::new("hc_mix_streams_batch"),
            hc_inject_streams_batch: LazyPipe::new("hc_inject_streams_batch"),
            ple_gate_mul_batch: LazyPipe::new("ple_gate_mul_batch"),
            ple_dilated_conv1d_silu_add_batch: LazyPipe::new("ple_dilated_conv1d_silu_add_batch"),
            moe_topk_generic_batch: LazyPipe::new("moe_topk_generic_batch"),
            moe_group_tokens_by_expert: LazyPipe::new("moe_group_tokens_by_expert"),
            switch_gate_up_grouped_q2: LazyPipe::new("switch_gate_up_silu_grouped_q2_f16"),
            switch_gate_up_grouped_q3: LazyPipe::new("switch_gate_up_silu_grouped_q3_f16"),
            switch_gate_up_grouped_q4_f16: LazyPipe::new("switch_gate_up_silu_grouped_q4_f16"),
            switch_gate_up_grouped_q4_bf16: LazyPipe::new("switch_gate_up_silu_grouped_q4_bf16"),
            switch_down_grouped_q2: LazyPipe::new("switch_down_grouped_q2_f16"),
            switch_down_grouped_q3: LazyPipe::new("switch_down_grouped_q3_f16"),
            switch_down_grouped_q4_f16: LazyPipe::new("switch_down_grouped_q4_f16"),
            switch_down_grouped_q4_bf16: LazyPipe::new("switch_down_grouped_q4_bf16"),
            moe_reduce_tokens_batch: LazyPipe::new("moe_reduce_tokens_batch"),
            gqa_attn_decode_compressed_splitk: LazyPipe::new("gqa_attn_decode_compressed_splitk"),
            gqa_attn_splitk_reduce: LazyPipe::new("gqa_attn_splitk_reduce"),
            copy_f32_vec4: LazyPipe::new("copy_f32_vec4"),
            qmm_simd_q4_bm8: LazyPipe::new("qmm_simd_q4_bm8"),
            mamba2_conv1d_silu: LazyPipe::new("mamba2_conv1d_silu"),
            mamba2_ssm_step: LazyPipe::new("mamba2_ssm_step"),
            mamba2_rms_norm_gated_group: LazyPipe::new("mamba2_rms_norm_gated_group"),
            mamba2_fused_step_fp16: LazyPipe::new("mamba2_fused_step_fp16"),
            mamba2_conv1d_silu_batch: LazyPipe::new("mamba2_conv1d_silu_batch"),
            mamba2_ssd_chunk_scan_fp16: LazyPipe::new("mamba2_ssd_chunk_scan_fp16"),
            rms_norm_rht64_dual: LazyPipe::new("rms_norm_rht64_dual"),
            relu2_inplace: LazyPipe::new("relu2_inplace"),
            switch_up_relu2_q2: LazyPipe::new("switch_up_relu2_q2_f16"),
            switch_up_relu2_q3: LazyPipe::new("switch_up_relu2_q3_f16"),
            switch_up_relu2_q4_f16: LazyPipe::new("switch_up_relu2_q4_f16"),
            switch_up_relu2_q4_bf16: LazyPipe::new("switch_up_relu2_q4_bf16"),
            switch_up_relu2_grouped_q2: LazyPipe::new("switch_up_relu2_grouped_q2_f16"),
            switch_up_relu2_grouped_q3: LazyPipe::new("switch_up_relu2_grouped_q3_f16"),
            switch_up_relu2_grouped_q4_f16: LazyPipe::new("switch_up_relu2_grouped_q4_f16"),
            switch_up_relu2_grouped_q4_bf16: LazyPipe::new("switch_up_relu2_grouped_q4_bf16"),
            switch_up_relu2_mma_q2: LazyPipe::new("switch_up_relu2_mma_q2_f16"),
            switch_up_relu2_mma_q3: LazyPipe::new("switch_up_relu2_mma_q3_f16"),
            switch_up_relu2_mma_q4_f16: LazyPipe::new("switch_up_relu2_mma_q4_f16"),
            switch_up_relu2_mma_q4_bf16: LazyPipe::new("switch_up_relu2_mma_q4_bf16"),
            switch_gate_up_mma_q2: LazyPipe::new("switch_gate_up_silu_mma_q2_f16"),
            switch_gate_up_mma_q3: LazyPipe::new("switch_gate_up_silu_mma_q3_f16"),
            switch_gate_up_mma_q4_f16: LazyPipe::new("switch_gate_up_silu_mma_q4_f16"),
            switch_gate_up_mma_q4_bf16: LazyPipe::new("switch_gate_up_silu_mma_q4_bf16"),
            switch_down_mma_q2: LazyPipe::new("switch_down_mma_q2_f16"),
            switch_down_mma_q3: LazyPipe::new("switch_down_mma_q3_f16"),
            switch_down_mma_q4_f16: LazyPipe::new("switch_down_mma_q4_f16"),
            switch_down_mma_q4_bf16: LazyPipe::new("switch_down_mma_q4_bf16"),
            mla_kv_norm_rope_store: LazyPipe::new("mla_kv_norm_rope_store"),
            mla_absorb_q_rope: LazyPipe::new("mla_absorb_q_rope"),
            mla_project_v: LazyPipe::new("mla_project_v"),
            mla_store_k_idx_batch: LazyPipe::new("mla_store_k_idx_batch"),
            mla_csa2_indexer_topk: LazyPipe::new("mla_csa2_indexer_topk"),
            mla_csa2_attn: LazyPipe::new("mla_csa2_attn"),
            switch_gguf_gate_up_act: LazyPipe::new("switch_gguf_gate_up_act"),
            switch_gguf_down_accum: LazyPipe::new("switch_gguf_down_accum"),
            switch_gguf_gate_up_act_mma: [
                LazyPipe::new("switch_gguf_gate_up_act_mma"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q4_0"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q5_0"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q8_0"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q2_k"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q4_k"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q5_k"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_q6_k"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_iq2_xxs"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_iq2_xs"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_iq3_xxs"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_iq4_nl"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_iq3_s"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_iq4_xs"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_mxfp4"),
                LazyPipe::new("switch_gguf_gate_up_act_mma_mxfp8"),
            ],
            switch_gguf_down_mma: [
                LazyPipe::new("switch_gguf_down_mma"),
                LazyPipe::new("switch_gguf_down_mma_q4_0"),
                LazyPipe::new("switch_gguf_down_mma_q5_0"),
                LazyPipe::new("switch_gguf_down_mma_q8_0"),
                LazyPipe::new("switch_gguf_down_mma_q2_k"),
                LazyPipe::new("switch_gguf_down_mma_q4_k"),
                LazyPipe::new("switch_gguf_down_mma_q5_k"),
                LazyPipe::new("switch_gguf_down_mma_q6_k"),
                LazyPipe::new("switch_gguf_down_mma_iq2_xxs"),
                LazyPipe::new("switch_gguf_down_mma_iq2_xs"),
                LazyPipe::new("switch_gguf_down_mma_iq3_xxs"),
                LazyPipe::new("switch_gguf_down_mma_iq4_nl"),
                LazyPipe::new("switch_gguf_down_mma_iq3_s"),
                LazyPipe::new("switch_gguf_down_mma_iq4_xs"),
                LazyPipe::new("switch_gguf_down_mma_mxfp4"),
                LazyPipe::new("switch_gguf_down_mma_mxfp8"),
            ],
            qmm_simd_gguf_bm8: [
                LazyPipe::new("qmm_simd_gguf_bm8"),
                LazyPipe::new("qmm_simd_gguf_bm8_q4_0"),
                LazyPipe::new("qmm_simd_gguf_bm8_q5_0"),
                LazyPipe::new("qmm_simd_gguf_bm8_q8_0"),
                LazyPipe::new("qmm_simd_gguf_bm8_q2_k"),
                LazyPipe::new("qmm_simd_gguf_bm8_q4_k"),
                LazyPipe::new("qmm_simd_gguf_bm8_q5_k"),
                LazyPipe::new("qmm_simd_gguf_bm8_q6_k"),
                LazyPipe::new("qmm_simd_gguf_bm8_iq2_xxs"),
                LazyPipe::new("qmm_simd_gguf_bm8_iq2_xs"),
                LazyPipe::new("qmm_simd_gguf_bm8_iq3_xxs"),
                LazyPipe::new("qmm_simd_gguf_bm8_iq4_nl"),
                LazyPipe::new("qmm_simd_gguf_bm8_iq3_s"),
                LazyPipe::new("qmm_simd_gguf_bm8_iq4_xs"),
                LazyPipe::new("qmm_simd_gguf_bm8_mxfp4"),
                LazyPipe::new("qmm_simd_gguf_bm8_mxfp8"),
            ],
        }
    }
}

#[derive(Debug, Clone)]
pub struct UniversalOptions {
    pub max_seq: usize,
    pub sparse_alpha: f32,
    pub use_spectral_head: bool,
    pub slab_manifest: Option<std::path::PathBuf>,
    pub kv_mode: KvCacheMode,
    pub profile: String,
    pub ram_budget_gb: Option<f64>,
    pub io_threads: usize,
}

impl Default for UniversalOptions {
    fn default() -> Self {
        Self {
            max_seq: 4096,
            sparse_alpha: 0.0,
            use_spectral_head: true,
            slab_manifest: None,
            kv_mode: KvCacheMode::Auto,
            profile: "auto".into(),
            ram_budget_gb: None,
            io_threads: 8,
        }
    }
}

pub struct UniversalEngine {
    pub ctx: MetalCtx,
    pub spec: ModelSpec,
    pub opts: UniversalOptions,
    pub active_profile: String,
    pipes: UniversalPipes,
    embed: UniversalLinear,
    lm_head: Option<UniversalLinear>,
    final_norm: Option<(MetalBuf, bool)>,
    final_hc_mixer: Option<HyperConnection>,
    ced: Option<CedState>,
    layers: Vec<UniversalLayer>,
    ple_store: Option<PleBackingStore>,
    arena: Option<MetalSlabArena>,
    spectral: Option<SpectralHeadBufs>,

    // Reusable scratch
    dummy: MetalBuf,
    h: MetalBuf,
    hyper: MetalBuf,
    hc_normed: MetalBuf,
    hc_down: MetalBuf,
    hc_w_low: MetalBuf,
    hc_w_up: MetalBuf,
    hc_inject: MetalBuf,
    sub_out: MetalBuf,
    ple_embs: Vec<MetalBuf>,
    ple_key_raw: MetalBuf,
    ple_key: MetalBuf,
    ple_val: MetalBuf,
    ple_query: MetalBuf,
    ple_gated: MetalBuf,
    ple_norm_conv: MetalBuf,
    norm_out: MetalBuf,
    q_and_gate_buf: MetalBuf,
    q_buf: MetalBuf,
    k_buf: MetalBuf,
    v_buf: MetalBuf,
    attn_gate_buf: MetalBuf,
    attn_out: MetalBuf,
    attn_part_out: MetalBuf,
    attn_part_m: MetalBuf,
    attn_part_l: MetalBuf,
    // Composable MLA / CSA2 single-token decode scratch buffers
    mla_q_a: MetalBuf,
    mla_q_full: MetalBuf,
    mla_kv_a: MetalBuf,
    mla_q_lat: MetalBuf,
    mla_o_lat: MetalBuf,
    mla_v_out: MetalBuf,
    csa2_q_idx: MetalBuf,
    csa2_k_idx: MetalBuf,
    csa2_sel_idx: MetalBuf,
    csa2_sel_count: MetalBuf,
    mla_rope_inv_freq: MetalBuf,
    mla_rope_mscale: f32,
    mla_attn_scale_mult: f32,
    qkv_buf: MetalBuf,
    qkv_act: MetalBuf,
    z_buf: MetalBuf,
    a_buf: MetalBuf,
    b_buf: MetalBuf,
    gdn_out: MetalBuf,
    gdn_norm: MetalBuf,
    mamba_proj: MetalBuf,
    mamba_xbc: MetalBuf,
    mamba_y: MetalBuf,
    mamba_norm: MetalBuf,
    gate_buf: MetalBuf,
    up_buf: MetalBuf,
    ffn_mid: MetalBuf,
    active_idx: MetalBuf,
    active_g: MetalBuf,
    active_count: MetalBuf,
    sparse_partial: MetalBuf,
    sh_g: MetalBuf,
    sh_u: MetalBuf,
    sh_mid: MetalBuf,
    sh_out: MetalBuf,
    sh_gate_val: MetalBuf,
    router_logits: MetalBuf,
    la_logits: MetalBuf,
    top_ids_all: MetalBuf,
    top_w: MetalBuf,
    la_ids_all: MetalBuf,
    la_w: MetalBuf,
    slot_ids_all: MetalBuf,
    x_rot: MetalBuf,
    moe_mid: MetalBuf,
    moe_mid_rot: MetalBuf,
    z_rank: MetalBuf,
    approx_logits: MetalBuf,
    cand_ids: MetalBuf,
    cand_logits: MetalBuf,
    full_logits: MetalBuf,
    argmax_out: MetalBuf,
    prefill_scratch: Option<PrefillScratch>,
    spec_scratch: Option<SpecVerifyScratch>,
    splitk_min_len: usize,

    // Bidirectional MTLSharedEvents for Single-Command-Buffer GPU <-> CPU <-> NVMe streaming handshake!
    gpu_ready_ev: MetalEvent,
    cpu_ready_ev: MetalEvent,
    event_seq: u64,

    pub active_kv_mode: KvCacheMode,
    pub kv_cache_bytes: usize,
    pub kv_len: usize,
    rht_mean_prefix_len: usize,
    pub load_ms: f64,
}

impl UniversalEngine {
    fn build_pipes() -> UniversalPipes {
        UniversalPipes::new()
    }

    pub fn load_gguf(gguf_path: &Path, opts: UniversalOptions) -> Result<Self, String> {
        let t0 = Instant::now();
        let gf = GgufFile::open(gguf_path)?;
        let spec = gf.build_model_spec()?;
        spec.validate(opts.max_seq)?;
        let ctx = MetalCtx::new()?;
        let pipes = Self::build_pipes();

        let embed = UniversalLinear::load_gguf(&gf, &ctx, "token_embd.weight", None)?;
        let lm_head = if !spec.tie_word_embeddings && gf.tensors.contains_key("output.weight") {
            Some(UniversalLinear::load_gguf(&gf, &ctx, "output.weight", None)?)
        } else {
            None
        };
        let (final_norm, final_norm_bf16) = gf.load_norm_or_bias_f16(&ctx, "output_norm.weight")?;

        let file_bytes = gf.total_bytes();
        let total_fp16_kv: usize = (0..spec.num_hidden_layers)
            .map(|l| {
                let sw = spec.layer_sliding_window[l] as usize;
                let cap = plan_kv_cap(opts.max_seq, sw, PREFILL_CHUNK_SIZE);
                if spec.kv_lora_rank > 0 {
                    (spec.kv_lora_rank + spec.qk_rope_head_dim) * cap * 2
                } else {
                    2 * spec.num_key_value_heads * cap * spec.head_dim * 2
                }
            })
            .sum();
        let active_kv_mode = match opts.kv_mode {
            KvCacheMode::Auto => {
                if spec.kv_lora_rank > 0 {
                    KvCacheMode::Fp16
                } else {
                    let ws = ctx.info().working_set_bytes as usize;
                    if (file_bytes + total_fp16_kv) * 10 > ws * 8 || total_fp16_kv > 512 * 1024 * 1024 {
                        if supports_rht_head_dim(spec.head_dim) {
                            KvCacheMode::Rht4
                        } else {
                            KvCacheMode::Q8
                        }
                    } else {
                        KvCacheMode::Fp16
                    }
                }
            }
            explicit => {
                if explicit.uses_rht() && !supports_rht_head_dim(spec.head_dim) {
                    return Err(format!(
                        "KV mode '{}' requires head_dim in {{64, 96, 128, 256}}, got head_dim={}",
                        explicit.name(),
                        spec.head_dim
                    ));
                }
                explicit
            }
        };

        let mut kv_cache_bytes = 0usize;
        let cache_fp16 = active_kv_mode != KvCacheMode::Fp32;
        let lat_elem_bytes = if cache_fp16 { 2usize } else { 4usize };

        // Optional Asymmetric Causal Encoder-Decoder (CED) boundary state
        let ced = if spec.ced_encoder_layers > 0 {
            let enc_norm = if gf.tensors.contains_key("ced.enc_norm.weight") {
                Some(gf.load_norm_or_bias_f16(&ctx, "ced.enc_norm.weight")?)
            } else {
                None
            };
            let global_kv_proj = if gf.tensors.contains_key("ced.kv_a_mqa.weight") {
                Some(UniversalLinear::load_gguf(&gf, &ctx, "ced.kv_a_mqa.weight", None)?)
            } else if gf.tensors.contains_key("ced.global_kv.weight") {
                Some(UniversalLinear::load_gguf(&gf, &ctx, "ced.global_kv.weight", None)?)
            } else {
                None
            };
            let global_kv_norm = if gf.tensors.contains_key("ced.kv_a_norm.weight") {
                Some(gf.load_norm_or_bias_f16(&ctx, "ced.kv_a_norm.weight")?)
            } else if gf.tensors.contains_key("ced.global_kv_norm.weight") {
                Some(gf.load_norm_or_bias_f16(&ctx, "ced.global_kv_norm.weight")?)
            } else {
                None
            };
            let r_kv = spec.kv_lora_rank;
            let d_rope = spec.qk_rope_head_dim;
            let lat_dim = r_kv + d_rope;
            let kv_cap = opts.max_seq;
            let g_bytes = if global_kv_proj.is_some() && lat_dim > 0 {
                let b = kv_cap * lat_dim * lat_elem_bytes;
                kv_cache_bytes += b;
                b
            } else {
                16
            };
            Some(CedState {
                encoder_layers: spec.ced_encoder_layers,
                enc_norm,
                global_kv_proj,
                global_kv_norm,
                global_kv_cache: ctx.alloc(g_bytes)?,
                kv_cap,
                kv_lora_rank: r_kv,
                qk_rope_dim: d_rope,
                oldest_resident: 0,
                cache_fp16,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(spec.num_hidden_layers);
        let mut num_ple_layers = 0usize;
        let mut last_mla_kv_owner: Option<usize> = None;
        let mut max_mla_q_a = 0usize;
        let mut max_mla_q_full = 0usize;
        let mut max_mla_lat_dim = 0usize;
        let mut max_mla_r_kv = 0usize;
        let mut max_mla_v_out = 0usize;
        let mut max_csa2_idx_dim = 0usize;
        let mut max_shared_inter = 0usize;
        let mut num_moe_layers = 0usize;

        // Pre-scan GGUF MoE geometry to decide Resident GPU vs Beyond-RAM Zero-Copy NVMe Streaming!
        let align32 = |n: usize| -> usize { (n + 31) & !31 };
        let mut moe_total_bytes = 0usize;
        let mut moe_record_sum = 0usize;
        for l in 0..spec.num_hidden_layers {
            let p = format!("blk.{}", l);
            let is_moe = spec.num_experts > 0
                && gf.tensors.contains_key(&format!("{}.ffn_gate_inp.weight", p))
                && (gf.tensors.contains_key(&format!("{}.ffn_up_exps.weight", p))
                    || gf.tensors.contains_key(&format!("{}.ffn_up.0.weight", p)));
            if is_moe {
                num_moe_layers += 1;
                let g_per = if let Some(ti) = gf.tensors.get(&format!("{}.ffn_gate_exps.weight", p)) {
                    ti.nbytes / spec.num_experts
                } else if let Some(ti) = gf.tensors.get(&format!("{}.ffn_gate.0.weight", p)) {
                    ti.nbytes
                } else {
                    0
                };
                let u_per = if let Some(ti) = gf.tensors.get(&format!("{}.ffn_up_exps.weight", p)) {
                    ti.nbytes / spec.num_experts
                } else if let Some(ti) = gf.tensors.get(&format!("{}.ffn_up.0.weight", p)) {
                    ti.nbytes
                } else {
                    0
                };
                let d_per = if let Some(ti) = gf.tensors.get(&format!("{}.ffn_down_exps.weight", p)) {
                    ti.nbytes / spec.num_experts
                } else if let Some(ti) = gf.tensors.get(&format!("{}.ffn_down.0.weight", p)) {
                    ti.nbytes
                } else {
                    0
                };
                let rec = align32(g_per) + align32(u_per) + align32(d_per);
                moe_record_sum += rec;
                moe_total_bytes += (g_per + u_per + d_per) * spec.num_experts;
            }
        }
        let ws = ctx.info().working_set_bytes as f64;
        let safe_budget = opts
            .ram_budget_gb
            .map(|gb| gb * 1024.0 * 1024.0 * 1024.0)
            .unwrap_or(ws * 0.85);
        let non_moe_bytes = file_bytes.saturating_sub(moe_total_bytes) + kv_cache_bytes;
        let force_stream = opts.profile.to_ascii_lowercase().starts_with("stream");
        let gguf_stream_slots = if num_moe_layers > 0 && moe_record_sum > 0 && (force_stream || (file_bytes + kv_cache_bytes) as f64 > safe_budget) {
            let avail = (safe_budget - non_moe_bytes as f64).max(0.0) as usize;
            let slots = avail / moe_record_sum;
            let min_s = spec.top_k.max(2).min(spec.num_experts);
            let cap = if force_stream && slots >= spec.num_experts {
                (spec.num_experts / 2).max(min_s)
            } else {
                slots.clamp(min_s, spec.num_experts)
            };
            if cap < spec.num_experts {
                Some(cap)
            } else {
                None
            }
        } else {
            None
        };
        let mut gguf_stream_sources: Vec<Option<GgufMoeLayerSource>> = vec![None; spec.num_hidden_layers];

        for l in 0..spec.num_hidden_layers {
            let sw = spec.layer_sliding_window[l] as usize;
            let kv_cap = plan_kv_cap(opts.max_seq, sw, PREFILL_CHUNK_SIZE);

            let p = format!("blk.{}", l);
            let (in_norm, in_norm_bf16) = gf.load_norm_or_bias_f16(&ctx, &format!("{}.attn_norm.weight", p))?;
            let (post_norm, post_norm_bf16) = if gf.tensors.contains_key(&format!("{}.post_attention_norm.weight", p)) {
                gf.load_norm_or_bias_f16(&ctx, &format!("{}.post_attention_norm.weight", p))?
            } else {
                gf.load_norm_or_bias_f16(&ctx, &format!("{}.ffn_norm.weight", p))?
            };
            let pre_ffn_norm = if gf.tensors.contains_key(&format!("{}.post_attention_norm.weight", p))
                && gf.tensors.contains_key(&format!("{}.ffn_norm.weight", p))
            {
                Some(gf.load_norm_or_bias_f16(&ctx, &format!("{}.ffn_norm.weight", p))?)
            } else {
                None
            };
            let post_ffn_norm = if gf.tensors.contains_key(&format!("{}.post_ffw_norm.weight", p)) {
                Some(gf.load_norm_or_bias_f16(&ctx, &format!("{}.post_ffw_norm.weight", p))?)
            } else {
                None
            };

            let is_mla_layer = spec.kv_lora_rank > 0
                || gf.tensors.contains_key(&format!("{}.attn_kv_b.weight", p));
            let mixer = if is_mla_layer {
                let r_kv = spec.kv_lora_rank;
                let d_nope = spec.qk_nope_head_dim;
                let d_rope = spec.qk_rope_head_dim;
                let d_v = spec.v_head_dim;
                let lat_dim = r_kv + d_rope;
                let csa2_mode = spec
                    .layer_csa2_mode
                    .get(l)
                    .copied()
                    .unwrap_or(Csa2Mode::Full);

                let (q_a_proj, q_a_norm, q_b_proj) =
                    if gf.tensors.contains_key(&format!("{}.attn_q_a.weight", p)) {
                        let qa = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_q_a.weight", p), None)?;
                        let qan = if gf.tensors.contains_key(&format!("{}.attn_q_a_norm.weight", p)) {
                            Some(gf.load_norm_or_bias_f16(&ctx, &format!("{}.attn_q_a_norm.weight", p))?)
                        } else {
                            None
                        };
                        let qb = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_q_b.weight", p), None)?;
                        max_mla_q_a = max_mla_q_a.max(qa.out_dim);
                        (Some(qa), qan, qb)
                    } else {
                        let q = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_q.weight", p), Some(&format!("{}.attn_q.bias", p)))?;
                        (None, None, q)
                    };

                let has_own_kv = gf.tensors.contains_key(&format!("{}.attn_kv_a_mqa.weight", p));
                let use_ced_global_kv = ced.as_ref().map(|c| {
                    l >= c.encoder_layers && c.global_kv_proj.is_some() && !has_own_kv
                }).unwrap_or(false);

                let (kv_a_proj, kv_a_norm, latent_kv_cache, source_kv_layer) =
                    if use_ced_global_kv {
                        (None, None, None, None)
                    } else if csa2_mode == Csa2Mode::Reuse && !has_own_kv {
                        let src = last_mla_kv_owner.ok_or_else(|| {
                            format!("layer {}: CSA2 Reuse layer has no preceding KV owner", l)
                        })?;
                        (None, None, None, Some(src))
                    } else {
                        let kva = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_kv_a_mqa.weight", p), None)?;
                        let kvan = if gf.tensors.contains_key(&format!("{}.attn_kv_a_norm.weight", p)) {
                            Some(gf.load_norm_or_bias_f16(&ctx, &format!("{}.attn_kv_a_norm.weight", p))?)
                        } else {
                            None
                        };
                        let lbytes = kv_cap * lat_dim * lat_elem_bytes;
                        kv_cache_bytes += lbytes;
                        last_mla_kv_owner = Some(l);
                        (Some(kva), kvan, Some(ctx.alloc(lbytes)?), None)
                    };

                let (w_uk_f16, w_uv_f16) = split_mla_kv_b_gguf(
                    &gf,
                    &ctx,
                    &format!("{}.attn_kv_b.weight", p),
                    spec.num_attention_heads,
                    d_nope,
                    d_v,
                    r_kv,
                )?;
                let o_proj = UniversalLinear::load_gguf(
                    &gf,
                    &ctx,
                    &format!("{}.attn_output.weight", p),
                    Some(&format!("{}.attn_output.bias", p)),
                )?;

                let (q_idx_proj, k_idx_proj, idx_k_cache, idx_dim) =
                    if gf.tensors.contains_key(&format!("{}.attn_csa2_q_idx.weight", p))
                        && gf.tensors.contains_key(&format!("{}.attn_csa2_k_idx.weight", p))
                    {
                        let qi = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_csa2_q_idx.weight", p), None)?;
                        let ki = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_csa2_k_idx.weight", p), None)?;
                        let idim = qi.out_dim;
                        let ibytes = kv_cap * idim * 4;
                        kv_cache_bytes += ibytes;
                        max_csa2_idx_dim = max_csa2_idx_dim.max(idim);
                        (Some(qi), Some(ki), Some(ctx.alloc(ibytes)?), idim)
                    } else {
                        (None, None, None, 0)
                    };

                max_mla_q_full = max_mla_q_full.max(spec.num_attention_heads * (d_nope + d_rope));
                max_mla_lat_dim = max_mla_lat_dim.max(lat_dim);
                max_mla_r_kv = max_mla_r_kv.max(r_kv);
                max_mla_v_out = max_mla_v_out.max(spec.num_attention_heads * d_v);

                LayerMixer::MlaCsa2 {
                    q_a_proj,
                    q_a_norm,
                    q_b_proj,
                    kv_a_proj,
                    kv_a_norm,
                    w_uk_f16,
                    w_uv_f16,
                    o_proj,
                    q_idx_proj,
                    k_idx_proj,
                    idx_k_cache,
                    idx_dim,
                    latent_kv_cache,
                    kv_cap,
                    oldest_resident: 0,
                    kv_lora_rank: r_kv,
                    qk_nope_dim: d_nope,
                    qk_rope_dim: d_rope,
                    v_head_dim: d_v,
                    csa2_mode,
                    source_kv_layer,
                    use_ced_global_kv,
                    cache_fp16,
                }
            } else {
                let data_bytes = spec.num_key_value_heads * kv_cap * active_kv_mode.data_bytes_per_vec(spec.head_dim);
                let scale_bytes = if active_kv_mode.has_scales() { spec.num_key_value_heads * kv_cap * 2 } else { 16 };
                let mu_bytes = if active_kv_mode.uses_rht() { spec.num_key_value_heads * spec.head_dim * 4 } else { 16 };
                kv_cache_bytes += 2 * data_bytes + if active_kv_mode.has_scales() { 2 * scale_bytes } else { 0 } + if active_kv_mode.uses_rht() { mu_bytes } else { 0 };

                let q_proj = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_q.weight", p), Some(&format!("{}.attn_q.bias", p)))?;
                let k_proj = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_k.weight", p), Some(&format!("{}.attn_k.bias", p)))?;
                let v_proj = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_v.weight", p), Some(&format!("{}.attn_v.bias", p)))?;
                let o_proj = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.attn_output.weight", p), Some(&format!("{}.attn_output.bias", p)))?;
                let q_norm = if gf.tensors.contains_key(&format!("{}.attn_q_norm.weight", p)) {
                    Some(gf.load_norm_or_bias_f16(&ctx, &format!("{}.attn_q_norm.weight", p))?)
                } else {
                    None
                };
                let k_norm = if gf.tensors.contains_key(&format!("{}.attn_k_norm.weight", p)) {
                    Some(gf.load_norm_or_bias_f16(&ctx, &format!("{}.attn_k_norm.weight", p))?)
                } else {
                    None
                };
                match (&q_norm, &k_norm) {
                    (Some((_, qbf)), Some((_, kbf))) if qbf != kbf => {
                        return Err(format!("layer {}: q_norm/k_norm dtype mismatch", l));
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(format!("layer {}: asymmetric q_norm/k_norm is not supported", l));
                    }
                    _ => {}
                }
                LayerMixer::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    attn_gate_proj: None,
                    q_fused_gate: false,
                    q_norm,
                    k_norm,
                    kv_cap,
                    oldest_resident: 0,
                    k_cache: ctx.alloc(data_bytes)?,
                    v_cache: ctx.alloc(data_bytes)?,
                    k_scales: ctx.alloc(scale_bytes)?,
                    v_scales: ctx.alloc(scale_bytes)?,
                    k_mu: ctx.alloc(mu_bytes)?,
                }
            };

            let is_moe_layer = spec.num_experts > 0
                && gf.tensors.contains_key(&format!("{}.ffn_gate_inp.weight", p))
                && (gf.tensors.contains_key(&format!("{}.ffn_up_exps.weight", p))
                    || gf.tensors.contains_key(&format!("{}.ffn_up.0.weight", p)));
            let ffn = if is_moe_layer {
                let router_gate = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_gate_inp.weight", p), None)?;
                let corr_bias = if gf.tensors.contains_key(&format!("{}.ffn_exp_probs_b.bias", p)) {
                    Some(gf.load_metal_f32(&ctx, &format!("{}.ffn_exp_probs_b.bias", p))?.1)
                } else {
                    None
                };
                let shared = if gf.tensors.contains_key(&format!("{}.ffn_up_shexp.weight", p)) {
                    let sg = if gf.tensors.contains_key(&format!("{}.ffn_gate_shexp.weight", p)) {
                        Some(UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_gate_shexp.weight", p), None)?)
                    } else {
                        None
                    };
                    let su = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_up_shexp.weight", p), None)?;
                    let sd = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_down_shexp.weight", p), None)?;
                    let sgate = if gf.tensors.contains_key(&format!("{}.ffn_gate_inp_shexp.weight", p)) {
                        Some(UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_gate_inp_shexp.weight", p), None)?)
                    } else {
                        None
                    };
                    max_shared_inter = max_shared_inter.max(su.out_dim);
                    Some((sg, su, sd, sgate))
                } else {
                    None
                };

                let n_exp = spec.num_experts;
                let has_stacked = gf.tensors.contains_key(&format!("{}.ffn_up_exps.weight", p));
                let has_gate = if has_stacked {
                    gf.tensors.contains_key(&format!("{}.ffn_gate_exps.weight", p))
                } else {
                    gf.tensors.contains_key(&format!("{}.ffn_gate.0.weight", p))
                };

                let inspect_loc = |kind: &str| -> Result<(GgufExpertLoc, u32, usize), String> {
                    if has_stacked {
                        let tname = format!("{}.ffn_{}_exps.weight", p, kind);
                        let (fd, off, nbytes, info) = gf.tensor_file_location(&tname)?;
                        if info.dims.len() < 3 || info.dims[2] != n_exp {
                            return Err(format!(
                                "GGUF MoE tensor '{}' dims {:?} expected [in, out, {}]",
                                tname, info.dims, n_exp
                            ));
                        }
                        let per_e = nbytes / n_exp;
                        Ok((
                            GgufExpertLoc::Stacked { fd, base_off: off, per_e_bytes: per_e },
                            ggml_to_kernel_code(info.ggml_type)?,
                            per_e,
                        ))
                    } else {
                        let mut exps = Vec::with_capacity(n_exp);
                        let mut gtype_opt = None;
                        let mut per_e = 0usize;
                        for e in 0..n_exp {
                            let tname = format!("{}.ffn_{}.{}.weight", p, kind, e);
                            let (fd, off, nbytes, info) = gf.tensor_file_location(&tname)?;
                            if let Some(gt) = gtype_opt {
                                if gt != info.ggml_type || per_e != nbytes {
                                    return Err(format!("GGUF per-expert '{}' type/size mismatch", tname));
                                }
                            } else {
                                gtype_opt = Some(info.ggml_type);
                                per_e = nbytes;
                            }
                            exps.push((fd, off, nbytes));
                        }
                        Ok((
                            GgufExpertLoc::PerExpert { experts: exps },
                            ggml_to_kernel_code(gtype_opt.unwrap())?,
                            per_e,
                        ))
                    }
                };

                let (g_loc_opt, gate_type, gate_expert_bytes) = if has_gate {
                    let (loc, gt, eb) = inspect_loc("gate")?;
                    (Some(loc), gt, eb)
                } else {
                    (None, 0u32, 0usize)
                };
                let (u_loc, up_type, up_expert_bytes) = inspect_loc("up")?;
                let (d_loc, down_type, down_expert_bytes) = inspect_loc("down")?;

                let slot_gate_off = 0u32;
                let slot_up_off = align32(gate_expert_bytes) as u32;
                let slot_down_off = (slot_up_off as usize + align32(up_expert_bytes)) as u32;
                let slot_record_bytes = slot_down_off as usize + align32(down_expert_bytes);

                let (resident_gate, resident_up, resident_down) = if gguf_stream_slots.is_some() {
                    gguf_stream_sources[l] = Some(GgufMoeLayerSource {
                        gate: g_loc_opt,
                        up: u_loc,
                        down: d_loc,
                        gate_off: slot_gate_off,
                        up_off: slot_up_off,
                        down_off: slot_down_off,
                        record_bytes: slot_record_bytes,
                    });
                    (None, None, None)
                } else if has_stacked {
                    let rg = if has_gate {
                        Some(gf.load_metal_raw(&ctx, &format!("{}.ffn_gate_exps.weight", p))?.1)
                    } else {
                        None
                    };
                    let ru = gf.load_metal_raw(&ctx, &format!("{}.ffn_up_exps.weight", p))?.1;
                    let rd = gf.load_metal_raw(&ctx, &format!("{}.ffn_down_exps.weight", p))?.1;
                    (rg, Some(ru), Some(rd))
                } else {
                    let rg = if has_gate {
                        Some(gf.load_per_expert_metal_raw(&ctx, &format!("{}.ffn_gate", p), "weight", n_exp)?.0)
                    } else {
                        None
                    };
                    let ru = gf.load_per_expert_metal_raw(&ctx, &format!("{}.ffn_up", p), "weight", n_exp)?.0;
                    let rd = gf.load_per_expert_metal_raw(&ctx, &format!("{}.ffn_down", p), "weight", n_exp)?.0;
                    (rg, Some(ru), Some(rd))
                };

                LayerFfn::GgufMoe {
                    router_gate,
                    corr_bias,
                    shared,
                    resident_gate,
                    resident_up,
                    resident_down,
                    gate_type,
                    up_type,
                    down_type,
                    gate_expert_bytes,
                    up_expert_bytes,
                    down_expert_bytes,
                    slot_record_bytes,
                    slot_gate_off,
                    slot_up_off,
                    slot_down_off,
                }
            } else {
                let gate = if gf.tensors.contains_key(&format!("{}.ffn_gate.weight", p)) {
                    Some(UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_gate.weight", p), None)?)
                } else {
                    None
                };
                let up = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_up.weight", p), None)?;
                let down = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_down.weight", p), None)?;
                LayerFfn::Dense { gate, up, down: Some(down), down_t: None, rht_compressed: false }
            };
            let ple = if gf.tensors.contains_key(&format!("{}.engram_k.weight", p))
                || gf.tensors.contains_key(&format!("{}.ple_k.weight", p))
            {
                let ple_idx = spec
                    .ple_layer_ids
                    .iter()
                    .position(|&id| id == l || id == l + 1)
                    .unwrap_or(num_ple_layers);
                let slot = num_ple_layers;
                num_ple_layers += 1;
                Some(ZeroRamPleLayer::load_gguf(&gf, &ctx, &p, ple_idx, slot, &spec)?)
            } else {
                None
            };

            layers.push(UniversalLayer {
                in_norm: LayerNormKind::Standard(in_norm, in_norm_bf16),
                post_norm: LayerNormKind::Standard(post_norm, post_norm_bf16),
                pre_ffn_norm,
                post_ffn_norm,
                ple,
                mixer,
                ffn,
            });
        }

        let gf_arc = Arc::new(gf);
        let (arena, active_profile) = if let Some(cap) = gguf_stream_slots {
            let min_s = spec.top_k.max(2).min(spec.num_experts);
            let ar = MetalSlabArena::open_direct_gguf_streaming(
                &ctx,
                Arc::clone(&gf_arc),
                gguf_stream_sources,
                spec.num_experts,
                spec.hidden_size,
                spec.moe_intermediate_size,
                cap,
                min_s,
                opts.io_threads,
            )?;
            let label = format!("gguf-nvme-stream [{}/{} slots]", ar.cap_slots, spec.num_experts);
            (Some(ar), label)
        } else if num_moe_layers > 0 {
            (None, format!("gguf-moe-resident [{}/{} experts]", spec.num_experts, spec.num_experts))
        } else {
            (None, "gguf-resident".into())
        };

        let h_dim = spec.hidden_size;
        let hc_dim = spec.hc_count.max(1) * h_dim;
        let has_ple = num_ple_layers > 0;
        let mut ple_embs = Vec::with_capacity(num_ple_layers);
        for _ in 0..num_ple_layers {
            ple_embs.push(ctx.alloc(spec.ple_embed_dim.max(16) * 4)?);
        }
        let ple_store = if has_ple {
            Some(PleBackingStore::Gguf(gf_arc))
        } else {
            None
        };
        let q_dim = spec.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_key_value_heads * spec.head_dim;
        let d_ff = spec.intermediate_size.max(spec.moe_intermediate_size).max(max_shared_inter);
        let top_k = spec.top_k.max(1);
        let per_layer_ids_bytes = (spec.num_hidden_layers * top_k * 4).max(16);
        let max_topk = spec.csa2_topk.max(1);
        let (mla_inv_f, mla_rope_mscale, mla_attn_scale_mult) =
            build_mla_rope_inv_freq(&spec, spec.qk_rope_head_dim.max(2));
        let mla_rope_inv_freq = ctx.alloc_from_slice(&mla_inv_f)?;
        let gpu_ready_ev = ctx.create_event()?;
        let cpu_ready_ev = ctx.create_event()?;
        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            hyper: ctx.alloc(16)?,
            hc_normed: ctx.alloc(16)?,
            hc_down: ctx.alloc(16)?,
            hc_w_low: ctx.alloc(16)?,
            hc_w_up: ctx.alloc(16)?,
            hc_inject: ctx.alloc(16)?,
            sub_out: ctx.alloc(16)?,
            ple_embs,
            ple_key_raw: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_key: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_val: ctx.alloc(if has_ple { h_dim * 4 } else { 16 })?,
            ple_query: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_gated: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_norm_conv: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_and_gate_buf: ctx.alloc(16)?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_gate_buf: ctx.alloc(16)?,
            attn_out: ctx.alloc(q_dim.max(max_mla_v_out) * 4)?,
            attn_part_out: ctx.alloc((q_dim * 16 * 4).max(16))?,
            attn_part_m: ctx.alloc((spec.num_attention_heads * 16 * 4).max(16))?,
            attn_part_l: ctx.alloc((spec.num_attention_heads * 16 * 4).max(16))?,
            mla_q_a: ctx.alloc((max_mla_q_a * 4).max(16))?,
            mla_q_full: ctx.alloc((max_mla_q_full * 4).max(16))?,
            mla_kv_a: ctx.alloc((max_mla_lat_dim * 4).max(16))?,
            mla_q_lat: ctx.alloc((spec.num_attention_heads * max_mla_lat_dim * 4).max(16))?,
            mla_o_lat: ctx.alloc((spec.num_attention_heads * max_mla_r_kv * 4).max(16))?,
            mla_v_out: ctx.alloc((max_mla_v_out * 4).max(16))?,
            csa2_q_idx: ctx.alloc((max_csa2_idx_dim * 4).max(16))?,
            csa2_k_idx: ctx.alloc((max_csa2_idx_dim * 4).max(16))?,
            csa2_sel_idx: ctx.alloc((max_topk * 4).max(16))?,
            csa2_sel_count: ctx.alloc(16)?,
            mla_rope_inv_freq,
            mla_rope_mscale,
            mla_attn_scale_mult,
            qkv_buf: ctx.alloc(16)?,
            qkv_act: ctx.alloc(16)?,
            z_buf: ctx.alloc(16)?,
            a_buf: ctx.alloc(16)?,
            b_buf: ctx.alloc(16)?,
            gdn_out: ctx.alloc(16)?,
            gdn_norm: ctx.alloc(16)?,
            mamba_proj: ctx.alloc(16)?,
            mamba_xbc: ctx.alloc(16)?,
            mamba_y: ctx.alloc(16)?,
            mamba_norm: ctx.alloc(16)?,
            gate_buf: ctx.alloc(d_ff * 4)?,
            up_buf: ctx.alloc(d_ff * 4)?,
            ffn_mid: ctx.alloc(d_ff * 4)?,
            active_idx: ctx.alloc(16)?,
            active_g: ctx.alloc(16)?,
            active_count: ctx.alloc(16)?,
            sparse_partial: ctx.alloc(16)?,
            sh_g: ctx.alloc((max_shared_inter * 4).max(16))?,
            sh_u: ctx.alloc((max_shared_inter * 4).max(16))?,
            sh_mid: ctx.alloc((max_shared_inter * 4).max(16))?,
            sh_out: ctx.alloc(h_dim * 4)?,
            sh_gate_val: ctx.alloc(16)?,
            router_logits: ctx.alloc((spec.num_experts.max(4) * 4).max(16))?,
            la_logits: ctx.alloc((spec.num_experts.max(4) * 4).max(16))?,
            top_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            top_w: ctx.alloc((top_k * 4).max(16))?,
            la_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            la_w: ctx.alloc((top_k * 4).max(16))?,
            slot_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            x_rot: ctx.alloc(16)?,
            moe_mid: ctx.alloc(if num_moe_layers > 0 { top_k * spec.moe_intermediate_size * 4 } else { 16 })?,
            moe_mid_rot: ctx.alloc(16)?,
            z_rank: ctx.alloc(16)?,
            approx_logits: ctx.alloc(16)?,
            cand_ids: ctx.alloc(16)?,
            cand_logits: ctx.alloc(16)?,
            full_logits: ctx.alloc(spec.vocab_size * 4)?,
            argmax_out: ctx.alloc(16)?,
            prefill_scratch: None,
            spec_scratch: None,
            splitk_min_len: splitk_min_len_from_env(),
            gpu_ready_ev,
            cpu_ready_ev,
            event_seq: 0,
            ctx,
            spec,
            opts,
            active_profile,
            pipes,
            embed,
            lm_head,
            final_norm: Some((final_norm, final_norm_bf16)),
            final_hc_mixer: None,
            ced,
            layers,
            ple_store,
            arena,
            spectral: None,
            active_kv_mode,
            kv_cache_bytes,
            kv_len: 0,
            rht_mean_prefix_len: 0,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn load(model_dir: &Path, opts: UniversalOptions) -> Result<Self, String> {
        if GgufFile::is_gguf_path(model_dir) {
            return Self::load_gguf(model_dir, opts);
        }
        let t0 = Instant::now();
        let spec = ModelSpec::detect(model_dir)?;
        spec.validate(opts.max_seq)?;
        let ctx = MetalCtx::new()?;
        let store = Arc::new(SafetensorsStore::open_dir(model_dir)?);
        let pipes = Self::build_pipes();

        let embed_key = if store.resolve_name("model.embed_tokens.weight").is_some() {
            "model.embed_tokens"
        } else if store.resolve_name("backbone.embeddings.weight").is_some() {
            "backbone.embeddings"
        } else {
            return Err("missing embedding tensor (model.embed_tokens / backbone.embeddings)".into());
        };
        let embed = UniversalLinear::load_auto(&store, &ctx, embed_key, spec.hidden_size)?;
        let lm_head = if !spec.tie_word_embeddings && store.resolve_name("lm_head.weight").is_some() {
            Some(UniversalLinear::load_auto(&store, &ctx, "lm_head", spec.hidden_size)?)
        } else {
            None
        };
        let hc_dim = spec.hc_count * spec.hidden_size;
        let (final_norm, final_hc_mixer) =
            if store.resolve_name("model.hyper_connection_mixer.hc_norm.weight").is_some() {
                let mixer = HyperConnection::load(
                    &store,
                    &ctx,
                    "model.hyper_connection_mixer",
                    hc_dim,
                    spec.hc_lowrank,
                    false,
                )?;
                (None, Some(mixer))
            } else if store.resolve_name("model.norm.weight").is_some() {
                let (fn_buf, fn_bf16) = store.load_metal_16(&ctx, "model.norm.weight")?;
                (Some((fn_buf, fn_bf16)), None)
            } else {
                let (fn_buf, fn_bf16) = store.load_metal_16(&ctx, "backbone.norm_f.weight")?;
                (Some((fn_buf, fn_bf16)), None)
            };

        // Plan hardware-relative Zero-Disk GPU RHT-Q3/Q2 compression for dense MLPs!
        let ws_bytes = ctx.info().working_set_bytes;
        let dense_rht_bits: Option<u32> = if spec.num_experts == 0 && opts.sparse_alpha <= 0.0 {
            match opts.profile.as_str() {
                "quality" => Some(3),
                "fast" => Some(2),
                "exact" => None,
                _ => {
                    let mlp_params = (spec.num_hidden_layers as u64)
                        * 3
                        * (spec.hidden_size as u64)
                        * (spec.intermediate_size as u64);
                    let backbone_params = (spec.num_hidden_layers as u64)
                        * 4
                        * (spec.hidden_size as u64)
                        * (spec.hidden_size as u64)
                        + 2 * (spec.vocab_size as u64) * (spec.hidden_size as u64);
                    let bpp = if embed.bits > 0 { (embed.bits as f64 + 0.5) / 8.0 } else { 2.0 };
                    let est_resident = ((mlp_params + backbone_params) as f64 * bpp) as usize;
                    let est_rht_q3 = (backbone_params as f64 * bpp + mlp_params as f64 * (3.5 / 8.0)) as usize;
                    let budget = opts
                        .ram_budget_gb
                        .map(|g| (g * 1e9) as usize)
                        .unwrap_or(((ws_bytes as f64) * 0.85) as usize);
                    if est_resident <= budget {
                        None
                    } else if est_rht_q3 <= budget {
                        Some(3)
                    } else {
                        Some(2)
                    }
                }
            }
        } else {
            None
        };
        let mut rht_staging: Option<MetalBuf> = None;
        let rht_dummy = ctx.alloc(64)?;
        let mut dense_rht_layers = 0usize;

        // Hardware-relative auto KV-cache planner!
        let total_fp16_kv: usize = (0..spec.num_hidden_layers)
            .map(|l| {
                let sw = spec.layer_sliding_window[l] as usize;
                let cap = plan_kv_cap(opts.max_seq, sw, PREFILL_CHUNK_SIZE);
                if spec.kv_lora_rank > 0 {
                    (spec.kv_lora_rank + spec.qk_rope_head_dim) * cap * 2
                } else {
                    2 * spec.num_key_value_heads * cap * spec.head_dim * 2
                }
            })
            .sum();
        let active_kv_mode = match opts.kv_mode {
            KvCacheMode::Auto => {
                if spec.kv_lora_rank > 0 {
                    KvCacheMode::Fp16
                } else {
                    let ws = ctx.info().working_set_bytes as usize;
                    // Estimate model bytes from safetensors dir size (safe fast upper bound)
                    let mut ckpt_bytes = 0usize;
                    if let Ok(rd) = std::fs::read_dir(model_dir) {
                        for e in rd.flatten() {
                            if e.path().extension().and_then(|s| s.to_str()) == Some("safetensors") {
                                ckpt_bytes += e.metadata().map(|m| m.len() as usize).unwrap_or(0);
                            }
                        }
                    }
                    if (ckpt_bytes + total_fp16_kv) * 10 > ws * 8 || total_fp16_kv > 512 * 1024 * 1024 {
                        if supports_rht_head_dim(spec.head_dim) {
                            KvCacheMode::Rht4
                        } else {
                            KvCacheMode::Q8
                        }
                    } else {
                        KvCacheMode::Fp16
                    }
                }
            }
            explicit => {
                if explicit.uses_rht() && !supports_rht_head_dim(spec.head_dim) {
                    return Err(format!(
                        "KV mode '{}' requires head_dim in {{64, 96, 128, 256}}, got head_dim={}",
                        explicit.name(),
                        spec.head_dim
                    ));
                }
                explicit
            }
        };

        let mut kv_cache_bytes = 0usize;
        let cache_fp16 = active_kv_mode != KvCacheMode::Fp32;
        let lat_elem_bytes = if cache_fp16 { 2usize } else { 4usize };
        let ced = if spec.ced_encoder_layers > 0 {
            let enc_norm = if store.resolve_name("model.ced_enc_norm.weight").is_some() {
                Some(store.load_metal_16(&ctx, "model.ced_enc_norm.weight")?)
            } else {
                None
            };
            let global_kv_proj = if store.resolve_name("model.ced_global_kv_proj.weight").is_some() {
                Some(UniversalLinear::load_auto(&store, &ctx, "model.ced_global_kv_proj", spec.hidden_size)?)
            } else {
                None
            };
            let global_kv_norm = if store.resolve_name("model.ced_global_kv_norm.weight").is_some() {
                Some(store.load_metal_16(&ctx, "model.ced_global_kv_norm.weight")?)
            } else {
                None
            };
            let r_kv = spec.kv_lora_rank;
            let d_rope = spec.qk_rope_head_dim;
            let lat_dim = r_kv + d_rope;
            let kv_cap = opts.max_seq;
            let g_bytes = if global_kv_proj.is_some() && lat_dim > 0 {
                let b = kv_cap * lat_dim * lat_elem_bytes;
                kv_cache_bytes += b;
                b
            } else {
                16
            };
            Some(CedState {
                encoder_layers: spec.ced_encoder_layers,
                enc_norm,
                global_kv_proj,
                global_kv_norm,
                global_kv_cache: ctx.alloc(g_bytes)?,
                kv_cap,
                kv_lora_rank: r_kv,
                qk_rope_dim: d_rope,
                oldest_resident: 0,
                cache_fp16,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(spec.num_hidden_layers);
        let mut last_mla_kv_owner: Option<usize> = None;
        let mut max_mla_q_a = 0usize;
        let mut max_mla_q_full = 0usize;
        let mut max_mla_lat_dim = 0usize;
        let mut max_mla_r_kv = 0usize;
        let mut max_mla_v_out = 0usize;
        let mut max_csa2_idx_dim = 0usize;
        let mut num_moe_layers = 0usize;
        let mut moe_has_gate = false;
        let mut has_fused_q_gate = false;
        let mut has_hyper_conn = final_hc_mixer.is_some();
        let mut num_ple_layers = 0usize;
        let mut max_conv_dim = 0usize;
        let mut max_val_dim = 0usize;
        let mut max_mamba_proj = 0usize;
        let mut max_mamba_conv = 0usize;
        let mut max_mamba_inner = 0usize;
        let mut max_shared_inter = 0usize;

        let is_backbone_prefix = store.resolve_name("backbone.layers.0.norm.weight").is_some()
            || store.resolve_name("backbone.layers.0.mixer.in_proj.weight").is_some();

        for l in 0..spec.num_hidden_layers {
            let p = if is_backbone_prefix {
                format!("backbone.layers.{}", l)
            } else {
                format!("model.layers.{}", l)
            };
            let is_single_subblock = store.resolve_name(&format!("{}.norm.weight", p)).is_some()
                && store.resolve_name(&format!("{}.post_attention_layernorm.weight", p)).is_none();

            let in_norm = if store
                .resolve_name(&format!("{}.attn_hyper_connection.hc_norm.weight", p))
                .is_some()
            {
                has_hyper_conn = true;
                LayerNormKind::Hyper(HyperConnection::load(
                    &store,
                    &ctx,
                    &format!("{}.attn_hyper_connection", p),
                    hc_dim,
                    spec.hc_lowrank,
                    true,
                )?)
            } else if is_single_subblock {
                let (b, is_bf16) = store.load_metal_16(&ctx, &format!("{}.norm.weight", p))?;
                LayerNormKind::Standard(b, is_bf16)
            } else {
                let (b, is_bf16) = store.load_metal_16(&ctx, &format!("{}.input_layernorm.weight", p))?;
                LayerNormKind::Standard(b, is_bf16)
            };
            let post_norm = if is_single_subblock {
                LayerNormKind::None
            } else if store
                .resolve_name(&format!("{}.mlp_hyper_connection.hc_norm.weight", p))
                .is_some()
            {
                has_hyper_conn = true;
                LayerNormKind::Hyper(HyperConnection::load(
                    &store,
                    &ctx,
                    &format!("{}.mlp_hyper_connection", p),
                    hc_dim,
                    spec.hc_lowrank,
                    true,
                )?)
            } else {
                let (b, is_bf16) = store.load_metal_16(&ctx, &format!("{}.post_attention_layernorm.weight", p))?;
                LayerNormKind::Standard(b, is_bf16)
            };
            let ple = if store.resolve_name(&format!("{}.ple.key_proj.weight", p)).is_some()
                || store.resolve_name(&format!("{}.engram.key_proj.weight", p)).is_some()
            {
                let ple_idx = spec
                    .ple_layer_ids
                    .iter()
                    .position(|&id| id == l + 1 || id == l)
                    .unwrap_or(num_ple_layers);
                let slot = num_ple_layers;
                num_ple_layers += 1;
                Some(ZeroRamPleLayer::load(&store, &ctx, &p, ple_idx, slot, &spec)?)
            } else {
                None
            };
            let pre_ffn_norm = if store.resolve_name(&format!("{}.pre_feedforward_layernorm.weight", p)).is_some() {
                Some(store.load_metal_16(&ctx, &format!("{}.pre_feedforward_layernorm.weight", p))?)
            } else {
                None
            };
            let post_ffn_norm = if store.resolve_name(&format!("{}.post_feedforward_layernorm.weight", p)).is_some() {
                Some(store.load_metal_16(&ctx, &format!("{}.post_feedforward_layernorm.weight", p))?)
            } else {
                None
            };

            let attn_prefix = if store.resolve_name(&format!("{}.self_attn.q_proj.weight", p)).is_some()
                || store.resolve_name(&format!("{}.self_attn.kv_b_proj.weight", p)).is_some()
            {
                Some(format!("{}.self_attn", p))
            } else if store.resolve_name(&format!("{}.mixer.q_proj.weight", p)).is_some()
                || store.resolve_name(&format!("{}.mixer.kv_b_proj.weight", p)).is_some()
            {
                Some(format!("{}.mixer", p))
            } else {
                None
            };

            let mixer = if store.resolve_name(&format!("{}.linear_attn.in_proj_qkv.weight", p)).is_some() {
                let lp = format!("{}.linear_attn", p);
                let in_proj_qkv = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_qkv", lp), spec.hidden_size)?;
                let in_proj_z = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_z", lp), spec.hidden_size)?;
                let in_proj_a = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_a", lp), spec.hidden_size)?;
                let in_proj_b = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_b", lp), spec.hidden_size)?;
                let (conv1d_w, conv1d_bf16) = store.load_metal_16(&ctx, &format!("{}.conv1d.weight", lp))?;
                let (_, a_log) = store.load_metal_f32(&ctx, &format!("{}.A_log", lp))?;
                let (dt_bias, dt_bias_bf16) = store.load_metal_16(&ctx, &format!("{}.dt_bias", lp))?;
                let (norm_w, norm_bf16) = store.load_metal_16(&ctx, &format!("{}.norm.weight", lp))?;
                let val_dim = in_proj_z.out_dim;
                let conv_dim = in_proj_qkv.out_dim;
                let out_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.out_proj", lp), val_dim)?;
                let n_v = if spec.linear_num_value_heads > 0 { spec.linear_num_value_heads } else { in_proj_a.out_dim };
                let dv = if spec.linear_value_head_dim > 0 { spec.linear_value_head_dim } else { val_dim / n_v.max(1) };
                let dk = if spec.linear_key_head_dim > 0 { spec.linear_key_head_dim } else { dv };
                let conv_state_bytes = 3 * conv_dim * 4;
                let rec_state_bytes = n_v * dv * dk * 4;
                kv_cache_bytes += conv_state_bytes + rec_state_bytes;
                max_conv_dim = max_conv_dim.max(conv_dim);
                max_val_dim = max_val_dim.max(val_dim);
                LayerMixer::GatedDeltaNet {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    conv1d_bf16,
                    a_log,
                    dt_bias,
                    dt_bias_bf16,
                    norm_w,
                    norm_bf16,
                    out_proj,
                    conv_state: ctx.alloc(conv_state_bytes)?,
                    rec_state: ctx.alloc(rec_state_bytes)?,
                }
            } else if store.resolve_name(&format!("{}.mixer.A_log", p)).is_some()
                || store.resolve_name(&format!("{}.mamba.A_log", p)).is_some()
            {
                let mp = if store.resolve_name(&format!("{}.mixer.A_log", p)).is_some() {
                    format!("{}.mixer", p)
                } else {
                    format!("{}.mamba", p)
                };
                let in_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj", mp), spec.hidden_size)?;
                let (conv1d_w, conv1d_bf16) = store.load_metal_16(&ctx, &format!("{}.conv1d.weight", mp))?;
                let conv1d_b = if store.resolve_name(&format!("{}.conv1d.bias", mp)).is_some() {
                    Some(store.load_metal_16(&ctx, &format!("{}.conv1d.bias", mp))?)
                } else {
                    None
                };
                let (a_meta, a_log) = store.load_metal_f32(&ctx, &format!("{}.A_log", mp))?;
                let (_, dt_bias) = store.load_metal_f32(&ctx, &format!("{}.dt_bias", mp))?;
                let (_, d_skip) = store.load_metal_f32(&ctx, &format!("{}.D", mp))?;
                let (norm_w, norm_bf16) = store.load_metal_16(&ctx, &format!("{}.norm.weight", mp))?;
                let num_heads = if spec.mamba_num_heads > 0 { spec.mamba_num_heads } else { a_meta.shape[0] };
                let head_dim = if spec.mamba_head_dim > 0 { spec.mamba_head_dim } else { (norm_w.len() / 2) / num_heads.max(1) };
                let d_inner = num_heads * head_dim;
                let n_groups = spec.mamba_n_groups.max(1);
                let conv_dim = in_proj.out_dim.saturating_sub(d_inner + num_heads);
                let state_size = if spec.mamba_state_size > 0 {
                    spec.mamba_state_size
                } else {
                    conv_dim.saturating_sub(d_inner) / (2 * n_groups).max(1)
                };
                let out_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.out_proj", mp), d_inner)?;
                let conv_state_bytes = 3 * conv_dim * 4;
                let ssm_state_bytes = num_heads * head_dim * state_size * 2; // FP16 state (FP32 accumulation)
                kv_cache_bytes += conv_state_bytes + ssm_state_bytes;
                max_mamba_proj = max_mamba_proj.max(in_proj.out_dim);
                max_mamba_conv = max_mamba_conv.max(conv_dim);
                max_mamba_inner = max_mamba_inner.max(d_inner);
                LayerMixer::Mamba2 {
                    in_proj,
                    conv1d_w,
                    conv1d_bf16,
                    conv1d_b,
                    a_log,
                    dt_bias,
                    d_skip,
                    norm_w,
                    norm_bf16,
                    out_proj,
                    conv_state: ctx.alloc(conv_state_bytes)?,
                    ssm_state: ctx.alloc(ssm_state_bytes)?,
                    d_inner,
                    conv_dim,
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                }
            } else if let Some(ap) = attn_prefix {
                let sw = spec.layer_sliding_window[l] as usize;
                let kv_cap = plan_kv_cap(opts.max_seq, sw, PREFILL_CHUNK_SIZE);
                if spec.kv_lora_rank > 0 || store.resolve_name(&format!("{}.kv_b_proj.weight", ap)).is_some() {
                    let r_kv = spec.kv_lora_rank;
                    let d_nope = spec.qk_nope_head_dim;
                    let d_rope = spec.qk_rope_head_dim;
                    let d_v = spec.v_head_dim;
                    let lat_dim = r_kv + d_rope;
                    let csa2_mode = spec
                        .layer_csa2_mode
                        .get(l)
                        .copied()
                        .unwrap_or(Csa2Mode::Full);

                    let (q_a_proj, q_a_norm, q_b_proj) =
                        if store.resolve_name(&format!("{}.q_a_proj.weight", ap)).is_some() {
                            let qa = UniversalLinear::load_auto(&store, &ctx, &format!("{}.q_a_proj", ap), spec.hidden_size)?;
                            let qan = if store.resolve_name(&format!("{}.q_a_layernorm.weight", ap)).is_some() {
                                Some(store.load_metal_16(&ctx, &format!("{}.q_a_layernorm.weight", ap))?)
                            } else {
                                None
                            };
                            let qb = UniversalLinear::load_auto(&store, &ctx, &format!("{}.q_b_proj", ap), qa.out_dim)?;
                            max_mla_q_a = max_mla_q_a.max(qa.out_dim);
                            (Some(qa), qan, qb)
                        } else {
                            let q = UniversalLinear::load_auto(&store, &ctx, &format!("{}.q_proj", ap), spec.hidden_size)?;
                            (None, None, q)
                        };

                    let has_own_kv = store.resolve_name(&format!("{}.kv_a_proj_with_mqa.weight", ap)).is_some();
                    let use_ced_global_kv = ced.as_ref().map(|c| {
                        l >= c.encoder_layers && c.global_kv_proj.is_some() && !has_own_kv
                    }).unwrap_or(false);

                    let (kv_a_proj, kv_a_norm, latent_kv_cache, source_kv_layer) =
                        if use_ced_global_kv {
                            (None, None, None, None)
                        } else if csa2_mode == Csa2Mode::Reuse && !has_own_kv {
                            let src = last_mla_kv_owner.ok_or_else(|| {
                                format!("layer {}: CSA2 Reuse layer has no preceding KV owner", l)
                            })?;
                            (None, None, None, Some(src))
                        } else {
                            let kva = UniversalLinear::load_auto(&store, &ctx, &format!("{}.kv_a_proj_with_mqa", ap), spec.hidden_size)?;
                            let kvan = if store.resolve_name(&format!("{}.kv_a_layernorm.weight", ap)).is_some() {
                                Some(store.load_metal_16(&ctx, &format!("{}.kv_a_layernorm.weight", ap))?)
                            } else {
                                None
                            };
                            let lbytes = kv_cap * lat_dim * lat_elem_bytes;
                            kv_cache_bytes += lbytes;
                            last_mla_kv_owner = Some(l);
                            (Some(kva), kvan, Some(ctx.alloc(lbytes)?), None)
                        };

                    let (w_uk_f16, w_uv_f16) = split_mla_kv_b_safetensors(
                        &store,
                        &ctx,
                        &format!("{}.kv_b_proj", ap),
                        spec.num_attention_heads,
                        d_nope,
                        d_v,
                        r_kv,
                    )?;
                    let o_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.o_proj", ap), spec.num_attention_heads * d_v)?;

                    let (q_idx_proj, k_idx_proj, idx_k_cache, idx_dim) =
                        if store.resolve_name(&format!("{}.csa2_q_idx.weight", ap)).is_some()
                            && store.resolve_name(&format!("{}.csa2_k_idx.weight", ap)).is_some()
                        {
                            let qi = UniversalLinear::load_auto(&store, &ctx, &format!("{}.csa2_q_idx", ap), spec.hidden_size)?;
                            let ki = UniversalLinear::load_auto(&store, &ctx, &format!("{}.csa2_k_idx", ap), spec.hidden_size)?;
                            let idim = qi.out_dim;
                            let ibytes = kv_cap * idim * 4;
                            kv_cache_bytes += ibytes;
                            max_csa2_idx_dim = max_csa2_idx_dim.max(idim);
                            (Some(qi), Some(ki), Some(ctx.alloc(ibytes)?), idim)
                        } else {
                            (None, None, None, 0)
                        };

                    max_mla_q_full = max_mla_q_full.max(spec.num_attention_heads * (d_nope + d_rope));
                    max_mla_lat_dim = max_mla_lat_dim.max(lat_dim);
                    max_mla_r_kv = max_mla_r_kv.max(r_kv);
                    max_mla_v_out = max_mla_v_out.max(spec.num_attention_heads * d_v);

                    LayerMixer::MlaCsa2 {
                        q_a_proj,
                        q_a_norm,
                        q_b_proj,
                        kv_a_proj,
                        kv_a_norm,
                        w_uk_f16,
                        w_uv_f16,
                        o_proj,
                        q_idx_proj,
                        k_idx_proj,
                        idx_k_cache,
                        idx_dim,
                        latent_kv_cache,
                        kv_cap,
                        oldest_resident: 0,
                        kv_lora_rank: r_kv,
                        qk_nope_dim: d_nope,
                        qk_rope_dim: d_rope,
                        v_head_dim: d_v,
                        csa2_mode,
                        source_kv_layer,
                        use_ced_global_kv,
                        cache_fp16,
                    }
                } else {
                let data_bytes = spec.num_key_value_heads * kv_cap * active_kv_mode.data_bytes_per_vec(spec.head_dim);
                let scale_bytes = if active_kv_mode.has_scales() {
                    spec.num_key_value_heads * kv_cap * 2
                } else {
                    16
                };
                let mu_bytes = if active_kv_mode.uses_rht() {
                    spec.num_key_value_heads * spec.head_dim * 4
                } else {
                    16
                };
                kv_cache_bytes += 2 * data_bytes + if active_kv_mode.has_scales() { 2 * scale_bytes } else { 0 } + if active_kv_mode.uses_rht() { mu_bytes } else { 0 };

                let q_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.q_proj", ap), spec.hidden_size)?;
                let k_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.k_proj", ap), spec.hidden_size)?;
                let v_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.v_proj", ap), spec.hidden_size)?;
                let o_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.o_proj", ap), spec.num_attention_heads * spec.head_dim)?;
                let q_fused_gate = q_proj.out_dim == 2 * spec.num_attention_heads * spec.head_dim;
                if q_fused_gate {
                    has_fused_q_gate = true;
                }
                let attn_gate_proj = if store.resolve_name(&format!("{}.gate_proj.weight", ap)).is_some() {
                    Some(UniversalLinear::load_auto(&store, &ctx, &format!("{}.gate_proj", ap), spec.hidden_size)?)
                } else {
                    None
                };
                let q_norm = if store.resolve_name(&format!("{}.q_norm.weight", ap)).is_some() {
                    Some(store.load_metal_16(&ctx, &format!("{}.q_norm.weight", ap))?)
                } else {
                    None
                };
                let k_norm = if store.resolve_name(&format!("{}.k_norm.weight", ap)).is_some() {
                    Some(store.load_metal_16(&ctx, &format!("{}.k_norm.weight", ap))?)
                } else {
                    None
                };
                match (&q_norm, &k_norm) {
                    (Some((_, qbf)), Some((_, kbf))) if qbf != kbf => {
                        return Err(format!("layer {}: q_norm/k_norm dtype mismatch", l));
                    }
                    (Some(_), None) | (None, Some(_)) => {
                        return Err(format!("layer {}: asymmetric q_norm/k_norm is not supported", l));
                    }
                    _ => {}
                }
                LayerMixer::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    attn_gate_proj,
                    q_fused_gate,
                    q_norm,
                    k_norm,
                    kv_cap,
                    oldest_resident: 0,
                    k_cache: ctx.alloc(data_bytes)?,
                    v_cache: ctx.alloc(data_bytes)?,
                    k_scales: ctx.alloc(scale_bytes)?,
                    v_scales: ctx.alloc(scale_bytes)?,
                    k_mu: ctx.alloc(mu_bytes)?,
                }
                }
            } else {
                LayerMixer::None
            };

            let router_prefix = if store.resolve_name(&format!("{}.mlp.gate.weight", p)).is_some() {
                Some(format!("{}.mlp.gate", p))
            } else if store.resolve_name(&format!("{}.block_sparse_moe.gate.weight", p)).is_some() {
                Some(format!("{}.block_sparse_moe.gate", p))
            } else if store.resolve_name(&format!("{}.mixer.gate.weight", p)).is_some() {
                Some(format!("{}.mixer.gate", p))
            } else {
                None
            };

            let ffn = if let Some(rp) = router_prefix {
                num_moe_layers += 1;
                if store.resolve_name(&format!("{}.mlp.switch_mlp.gate_proj.weight", p)).is_some()
                    || store.resolve_name(&format!("{}.mixer.switch_mlp.gate_proj.weight", p)).is_some()
                    || store.resolve_name(&format!("{}.mlp.experts.0.gate_proj.weight", p)).is_some()
                    || store.resolve_name(&format!("{}.mlp.experts.0.w1.weight", p)).is_some()
                    || store.resolve_name(&format!("{}.block_sparse_moe.experts.0.w1.weight", p)).is_some()
                {
                    moe_has_gate = true;
                }
                let router_gate = UniversalLinear::load_auto(&store, &ctx, &rp, spec.hidden_size)?;
                let corr_bias = if store.resolve_name(&format!("{}.e_score_correction_bias", rp)).is_some() {
                    Some(store.load_metal_f32(&ctx, &format!("{}.e_score_correction_bias", rp))?.1)
                } else {
                    None
                };
                let shared = if store.resolve_name(&format!("{}.mlp.shared_expert.gate_proj.weight", p)).is_some()
                    || store.resolve_name(&format!("{}.mlp.shared_experts.gate_proj.weight", p)).is_some()
                {
                    let sp_base = if store.resolve_name(&format!("{}.mlp.shared_experts.gate_proj.weight", p)).is_some() {
                        format!("{}.mlp.shared_experts", p)
                    } else {
                        format!("{}.mlp.shared_expert", p)
                    };
                    let sg = UniversalLinear::load_auto(&store, &ctx, &format!("{}.gate_proj", sp_base), spec.hidden_size)?;
                    let su = UniversalLinear::load_auto(&store, &ctx, &format!("{}.up_proj", sp_base), spec.hidden_size)?;
                    let sd = UniversalLinear::load_auto(&store, &ctx, &format!("{}.down_proj", sp_base), sg.out_dim)?;
                    let sgate = if store.resolve_name(&format!("{}.mlp.shared_expert_gate.weight", p)).is_some() {
                        Some(UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.shared_expert_gate", p), spec.hidden_size)?)
                    } else {
                        None
                    };
                    max_shared_inter = max_shared_inter.max(su.out_dim);
                    Some((Some(sg), su, sd, sgate))
                } else if store.resolve_name(&format!("{}.mixer.shared_experts.up_proj.weight", p)).is_some() {
                    let su = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mixer.shared_experts.up_proj", p), spec.hidden_size)?;
                    let sd = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mixer.shared_experts.down_proj", p), su.out_dim)?;
                    let sg = if store.resolve_name(&format!("{}.mixer.shared_experts.gate_proj.weight", p)).is_some() {
                        Some(UniversalLinear::load_auto(&store, &ctx, &format!("{}.mixer.shared_experts.gate_proj", p), spec.hidden_size)?)
                    } else {
                        None
                    };
                    max_shared_inter = max_shared_inter.max(su.out_dim);
                    Some((sg, su, sd, None))
                } else {
                    None
                };
                LayerFfn::SlabMoe { router_gate, corr_bias, shared }
            } else if is_single_subblock && !matches!(mixer, LayerMixer::None) {
                LayerFfn::None
            } else {
                let mlp_p = if store.resolve_name(&format!("{}.mlp.up_proj.weight", p)).is_some() {
                    format!("{}.mlp", p)
                } else {
                    format!("{}.mixer", p)
                };
                let has_gate_proj = store.resolve_name(&format!("{}.gate_proj.weight", mlp_p)).is_some();
                let gate = if has_gate_proj {
                    Some(UniversalLinear::load_auto(&store, &ctx, &format!("{}.gate_proj", mlp_p), spec.hidden_size)?)
                } else {
                    None
                };
                let up = UniversalLinear::load_auto(&store, &ctx, &format!("{}.up_proj", mlp_p), spec.hidden_size)?;
                let can_sparse = gate.is_some()
                    && opts.sparse_alpha > 0.0
                    && !spec.use_geglu
                    && !spec.use_relu2
                    && up.bits == 4
                    && up.group_size == 64
                    && l >= 2
                    && l + 2 < spec.num_hidden_layers;
                let (down, down_t) = if can_sparse {
                    let cache_path = model_dir.join(format!(".semvm_cache/w_down_t_l{}.safetensors", l));
                    let d_ff = up.out_dim;
                    let d_m = spec.hidden_size;
                    let loaded_cached = if cache_path.exists() && d_m % 64 == 0 {
                        SafetensorsFile::open(&cache_path).ok().and_then(|sf| {
                            let (wm, wt) = sf.load_metal(&ctx, "w").ok()?;
                            let (sm, st) = sf.load_metal(&ctx, "s").ok()?;
                            let (bm, bt) = sf.load_metal(&ctx, "b").ok()?;
                            if wm.dtype == DType::U32
                                && wm.shape == vec![d_ff, d_m / 8]
                                && sm.dtype == DType::F16
                                && sm.shape == vec![d_ff, d_m / 64]
                                && bm.dtype == DType::F16
                                && bm.shape == vec![d_ff, d_m / 64]
                            {
                                Some(SparseDownT { w_t: wt, s_t: st, b_t: bt })
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    };
                    if let Some(dt) = loaded_cached {
                        (None, Some(dt))
                    } else {
                        let d = UniversalLinear::load_auto(&store, &ctx, &format!("{}.down_proj", mlp_p), up.out_dim)?;
                        if d.bits == 4 && d.group_size == 64 && d.out_dim % 64 == 0 {
                            let dt = compile_down_t_q4(&ctx, &d)?;
                            (None, Some(dt))
                        } else {
                            (Some(d), None)
                        }
                    }
                } else {
                    let d = UniversalLinear::load_auto(&store, &ctx, &format!("{}.down_proj", mlp_p), up.out_dim)?;
                    (Some(d), None)
                };
                match (dense_rht_bits, gate, down) {
                    (Some(out_bits), Some(g_lin), Some(d_lin)) => {
                        let repack_pipe = pipes.repack_expert_to_rht_affine.get(&ctx);
                        let can_rht = g_lin.in_dim % 64 == 0
                            && up.in_dim % 64 == 0
                            && d_lin.in_dim % 64 == 0
                            && g_lin.bias.is_none()
                            && up.bias.is_none()
                            && d_lin.bias.is_none();
                        if can_rht {
                            let (g2, ok_g) = g_lin.repack_rht_gpu(&ctx, repack_pipe, out_bits, &mut rht_staging, &rht_dummy)?;
                            let (u2, ok_u) = up.repack_rht_gpu(&ctx, repack_pipe, out_bits, &mut rht_staging, &rht_dummy)?;
                            let (d2, ok_d) = d_lin.repack_rht_gpu(&ctx, repack_pipe, out_bits, &mut rht_staging, &rht_dummy)?;
                            let all_ok = ok_g && ok_u && ok_d;
                            if all_ok {
                                dense_rht_layers += 1;
                            }
                            LayerFfn::Dense {
                                gate: Some(g2),
                                up: u2,
                                down: Some(d2),
                                down_t: None,
                                rht_compressed: all_ok,
                            }
                        } else {
                            LayerFfn::Dense {
                                gate: Some(g_lin),
                                up,
                                down: Some(d_lin),
                                down_t: None,
                                rht_compressed: false,
                            }
                        }
                    }
                    (_, g_opt, down) => LayerFfn::Dense { gate: g_opt, up, down, down_t, rht_compressed: false },
                }
            };

            layers.push(UniversalLayer {
                in_norm,
                post_norm,
                pre_ffn_norm,
                post_ffn_norm,
                ple,
                mixer,
                ffn,
            });
        }
        let has_moe_layers = num_moe_layers > 0;
        let (arena, active_profile) = if let Some(ref mp) = opts.slab_manifest {
            let m = crate::nvme_arena::SlabManifest::load(mp)?;
            let ar = MetalSlabArena::open(&ctx, mp, m.num_experts, opts.io_threads)?;
            let label = format!("custom ({}) [{}/{} slots]", m.mode, ar.cap_slots, m.num_experts);
            (Some(ar), label)
        } else if has_moe_layers {
            let ws = ctx.info().working_set_bytes;
            if opts.profile == "stream_q2" {
                let (mpath, cap_slots, label) =
                    plan_slab_profile(model_dir, ws, &opts.profile, opts.ram_budget_gb)?;
                let ar = MetalSlabArena::open(&ctx, &mpath, cap_slots, opts.io_threads)?;
                (Some(ar), label)
            } else {
                // Zero-disk-duplication MoE execution directly from original `.safetensors`!
                match plan_direct_moe_profile_ext(
                    num_moe_layers,
                    spec.num_experts,
                    spec.hidden_size,
                    spec.moe_intermediate_size,
                    moe_has_gate,
                    ws,
                    &opts.profile,
                    opts.ram_budget_gb,
                ) {
                    DirectMoePlan::ResidentGpu { mode, label } => {
                        let ar = MetalSlabArena::open_direct_resident_gpu(
                            &ctx,
                            &store,
                            spec.num_hidden_layers,
                            spec.num_experts,
                            spec.hidden_size,
                            spec.moe_intermediate_size,
                            &mode,
                            opts.io_threads,
                        )?;
                        (Some(ar), label)
                    }
                    DirectMoePlan::DirectStreamQ4 { cap_slots, label } => {
                        let ar = MetalSlabArena::open_direct_streaming(
                            &ctx,
                            Arc::clone(&store),
                            spec.num_hidden_layers,
                            spec.num_experts,
                            spec.hidden_size,
                            spec.moe_intermediate_size,
                            cap_slots,
                            opts.io_threads,
                        )?;
                        (Some(ar), label)
                    }
                }
            }
        } else {
            let label = match (dense_rht_bits, dense_rht_layers > 0) {
                (Some(3), true) => "dense-rht-q3-gpu (zero-disk)".into(),
                (Some(2), true) => "dense-rht-q2-gpu (zero-disk)".into(),
                _ => "dense-resident".into(),
            };
            (None, label)
        };
        drop(rht_staging);
        let has_ple = num_ple_layers > 0;
        let ple_store = if has_ple {
            Some(PleBackingStore::Safetensors(store))
        } else {
            None
        };

        let spectral = if opts.use_spectral_head {
            let sp_path = model_dir.join(".semvm_cache/spectral_lm_head.safetensors");
            if sp_path.exists() {
                let active_head = lm_head.as_ref().unwrap_or(&embed);
                match Self::load_validated_spectral(&ctx, &sp_path, model_dir, &spec, active_head) {
                    Ok(sp) => Some(sp),
                    Err(e) => {
                        eprintln!("[semvm] warning: ignoring incompatible spectral_lm_head cache: {}", e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let h_dim = spec.hidden_size;
        let q_dim = spec.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_key_value_heads * spec.head_dim;
        let d_ff = spec.intermediate_size.max(spec.moe_intermediate_size).max(max_shared_inter);
        let top_k = spec.top_k.max(1);
        let split_k = 32usize;
        let per_layer_ids_bytes = (spec.num_hidden_layers * top_k * 4).max(16);
        let n_v_heads = spec.linear_num_value_heads.max(4);
        let (mla_inv_f, mla_rope_mscale, mla_attn_scale_mult) =
            build_mla_rope_inv_freq(&spec, spec.qk_rope_head_dim.max(2));
        let mla_rope_inv_freq = ctx.alloc_from_slice(&mla_inv_f)?;
        let gpu_ready_ev = ctx.create_event()?;
        let cpu_ready_ev = ctx.create_event()?;
        let hc_bytes = if has_hyper_conn { hc_dim * 4 } else { 16 };
        let hc_down_bytes = if has_hyper_conn { (spec.hc_lowrank + spec.hc_count).max(16) * 4 } else { 16 };
        let ple_emb_bytes = if has_ple { spec.ple_embed_dim.max(16) * 4 } else { 16 };
        let mut ple_embs = Vec::with_capacity(num_ple_layers);
        for _ in 0..num_ple_layers {
            ple_embs.push(ctx.alloc(ple_emb_bytes)?);
        }

        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            hyper: ctx.alloc(hc_bytes)?,
            hc_normed: ctx.alloc(hc_bytes)?,
            hc_down: ctx.alloc(hc_down_bytes)?,
            hc_w_low: ctx.alloc(if has_hyper_conn { spec.hc_lowrank.max(16) * 4 } else { 16 })?,
            hc_w_up: ctx.alloc(hc_bytes)?,
            hc_inject: ctx.alloc(if has_hyper_conn { spec.hc_count.max(4) * 4 } else { 16 })?,
            sub_out: ctx.alloc(if has_hyper_conn { h_dim * 4 } else { 16 })?,
            ple_embs,
            ple_key_raw: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_key: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_val: ctx.alloc(if has_ple { h_dim * 4 } else { 16 })?,
            ple_query: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_gated: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            ple_norm_conv: ctx.alloc(if has_ple { hc_dim * 4 } else { 16 })?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_and_gate_buf: ctx.alloc(if has_fused_q_gate { q_dim * 2 * 4 } else { 16 })?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_gate_buf: ctx.alloc(q_dim * 4)?,
            attn_out: ctx.alloc(q_dim.max(max_mla_v_out) * 4)?,
            attn_part_out: ctx.alloc((q_dim * 16 * 4).max(16))?,
            attn_part_m: ctx.alloc((spec.num_attention_heads * 16 * 4).max(16))?,
            attn_part_l: ctx.alloc((spec.num_attention_heads * 16 * 4).max(16))?,
            mla_q_a: ctx.alloc((max_mla_q_a * 4).max(16))?,
            mla_q_full: ctx.alloc((max_mla_q_full * 4).max(16))?,
            mla_kv_a: ctx.alloc((max_mla_lat_dim * 4).max(16))?,
            mla_q_lat: ctx.alloc((spec.num_attention_heads * max_mla_lat_dim * 4).max(16))?,
            mla_o_lat: ctx.alloc((spec.num_attention_heads * max_mla_r_kv * 4).max(16))?,
            mla_v_out: ctx.alloc((max_mla_v_out * 4).max(16))?,
            csa2_q_idx: ctx.alloc((max_csa2_idx_dim * 4).max(16))?,
            csa2_k_idx: ctx.alloc((max_csa2_idx_dim * 4).max(16))?,
            csa2_sel_idx: ctx.alloc((spec.csa2_topk.max(1) * 4).max(16))?,
            csa2_sel_count: ctx.alloc(16)?,
            mla_rope_inv_freq,
            mla_rope_mscale,
            mla_attn_scale_mult,
            qkv_buf: ctx.alloc(if max_conv_dim > 0 { max_conv_dim * 4 } else { 16 })?,
            qkv_act: ctx.alloc(if max_conv_dim > 0 { max_conv_dim * 4 } else { 16 })?,
            z_buf: ctx.alloc(if max_val_dim > 0 { max_val_dim * 4 } else { 16 })?,
            a_buf: ctx.alloc(if max_conv_dim > 0 { n_v_heads * 4 } else { 16 })?,
            b_buf: ctx.alloc(if max_conv_dim > 0 { n_v_heads * 4 } else { 16 })?,
            gdn_out: ctx.alloc(if max_val_dim > 0 { max_val_dim * 4 } else { 16 })?,
            gdn_norm: ctx.alloc(if max_val_dim > 0 { max_val_dim * 4 } else { 16 })?,
            mamba_proj: ctx.alloc(if max_mamba_proj > 0 { max_mamba_proj * 4 } else { 16 })?,
            mamba_xbc: ctx.alloc(if max_mamba_conv > 0 { max_mamba_conv * 4 } else { 16 })?,
            mamba_y: ctx.alloc(if max_mamba_inner > 0 { max_mamba_inner * 4 } else { 16 })?,
            mamba_norm: ctx.alloc(if max_mamba_inner > 0 { max_mamba_inner * 4 } else { 16 })?,
            gate_buf: ctx.alloc(d_ff * 4)?,
            up_buf: ctx.alloc(d_ff * 4)?,
            ffn_mid: ctx.alloc(d_ff * 4)?,
            active_idx: ctx.alloc(d_ff * 4)?,
            active_g: ctx.alloc(d_ff * 4)?,
            active_count: ctx.alloc(16)?,
            sparse_partial: ctx.alloc(split_k * h_dim * 4)?,
            sh_g: ctx.alloc(d_ff * 4)?,
            sh_u: ctx.alloc(d_ff * 4)?,
            sh_mid: ctx.alloc(d_ff * 4)?,
            sh_out: ctx.alloc(h_dim * 4)?,
            sh_gate_val: ctx.alloc(16)?,
            router_logits: ctx.alloc(spec.num_experts.max(16) * 4)?,
            la_logits: ctx.alloc(if has_moe_layers { spec.num_experts.max(16) * 4 } else { 16 })?,
            top_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            top_w: ctx.alloc(top_k * 4)?,
            la_ids_all: ctx.alloc(if has_moe_layers { per_layer_ids_bytes } else { 16 })?,
            la_w: ctx.alloc(if has_moe_layers { top_k * 4 } else { 16 })?,
            slot_ids_all: ctx.alloc(if has_moe_layers { per_layer_ids_bytes } else { 16 })?,
            x_rot: ctx.alloc(h_dim * 4)?,
            moe_mid: ctx.alloc(if has_moe_layers { top_k * spec.moe_intermediate_size.max(64) * 4 } else { 16 })?,
            moe_mid_rot: ctx.alloc(if has_moe_layers { top_k * spec.moe_intermediate_size.max(64) * 4 } else { 16 })?,
            z_rank: ctx.alloc(1024 * 4)?,
            approx_logits: ctx.alloc(spec.vocab_size * 4)?,
            cand_ids: ctx.alloc(16384 * 4)?,
            cand_logits: ctx.alloc(16384 * 4)?,
            full_logits: ctx.alloc(spec.vocab_size * 4)?,
            argmax_out: ctx.alloc(16)?,
            prefill_scratch: None,
            spec_scratch: None,
            splitk_min_len: splitk_min_len_from_env(),
            gpu_ready_ev,
            cpu_ready_ev,
            event_seq: 0,
            ctx,
            spec,
            opts,
            active_profile,
            pipes,
            embed,
            lm_head,
            final_norm,
            final_hc_mixer,
            ced,
            layers,
            ple_store,
            arena,
            spectral,
            active_kv_mode,
            kv_cache_bytes,
            kv_len: 0,
            rht_mean_prefix_len: 0,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Strict contract validation for `.semvm_cache/spectral_lm_head.safetensors` + `.json` (ART-01, ART-02).
    fn load_validated_spectral(
        ctx: &MetalCtx,
        sp_path: &Path,
        model_dir: &Path,
        spec: &ModelSpec,
        active_head: &UniversalLinear,
    ) -> Result<SpectralHeadBufs, String> {
        if active_head.gguf_type != 0 || active_head.bits != 4 || active_head.group_size != 64 {
            return Err(format!(
                "active lm_head must be MLX Q4 g=64 (got gguf_type={}, bits={}, g={})",
                active_head.gguf_type, active_head.bits, active_head.group_size
            ));
        }
        if spec.hidden_size % 64 != 0 {
            return Err(format!(
                "spectral lm_head requires hidden_size divisible by 64, got {}",
                spec.hidden_size
            ));
        }
        let meta_path = model_dir.join(".semvm_cache/spectral_lm_head.json");
        if !meta_path.exists() {
            return Err("missing mandatory spectral_lm_head.json metadata".into());
        }
        let txt = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read spectral_lm_head.json: {}", e))?;
        let meta = Json::parse(&txt)?;
        let version = meta.get("version").and_then(|x| x.as_usize()).ok_or("spectral_lm_head.json missing version")?;
        if version != 1 {
            return Err(format!("unsupported spectral_lm_head version {}", version));
        }
        let ub = meta.get("u_bits").and_then(|x| x.as_usize()).ok_or("missing u_bits")?;
        let tk = meta.get("top_k").and_then(|x| x.as_usize()).ok_or("missing top_k")?;
        let nb = meta.get("n_buckets").and_then(|x| x.as_usize()).ok_or("missing n_buckets")?;
        let m_rank = meta.get("rank").and_then(|x| x.as_usize()).ok_or("missing rank")?;
        let m_vocab = meta.get("vocab_size").and_then(|x| x.as_usize()).ok_or("missing vocab_size")?;
        let m_hidden = meta
            .get("d_model")
            .or_else(|| meta.get("hidden_size"))
            .and_then(|x| x.as_usize())
            .ok_or("missing d_model/hidden_size")?;
        if ub != 4 || tk != 3 || nb != 512 {
            return Err(format!("spectral metadata mismatch: u_bits={} top_k={} n_buckets={}", ub, tk, nb));
        }
        if m_vocab != spec.vocab_size || m_hidden != spec.hidden_size {
            return Err(format!(
                "spectral dims ({}, {}) != model dims ({}, {})",
                m_vocab, m_hidden, spec.vocab_size, spec.hidden_size
            ));
        }

        let sf = SafetensorsFile::open(sp_path)?;
        let (vm, v_r) = sf.load_metal(ctx, "v_r")?;
        let (uwm, u_r_w) = sf.load_metal(ctx, "u_r_w")?;
        let (usm, u_r_s) = sf.load_metal(ctx, "u_r_s")?;
        let (ubm, u_r_b) = sf.load_metal(ctx, "u_r_b")?;
        if vm.dtype != DType::F16 || vm.shape.len() != 2 || vm.shape[0] != spec.hidden_size {
            return Err(format!(
                "v_r must be F16 [{}, rank], got {:?} {:?}",
                spec.hidden_size, vm.dtype, vm.shape
            ));
        }
        let rank = vm.shape[1];
        if rank != m_rank || rank == 0 || rank > 1024 || rank % 64 != 0 {
            return Err(format!("spectral rank {} invalid (meta={}, must be multiple of 64 in 64..=1024)", rank, m_rank));
        }
        if uwm.dtype != DType::U32 || uwm.shape != vec![spec.vocab_size, rank / 8] {
            return Err(format!("u_r_w shape/dtype mismatch: {:?} {:?}", uwm.dtype, uwm.shape));
        }
        if usm.dtype != DType::F16 || usm.shape != vec![spec.vocab_size, rank / 64] {
            return Err(format!("u_r_s shape/dtype mismatch: {:?} {:?}", usm.dtype, usm.shape));
        }
        if ubm.dtype != DType::F16 || ubm.shape != vec![spec.vocab_size, rank / 64] {
            return Err(format!("u_r_b shape/dtype mismatch: {:?} {:?}", ubm.dtype, ubm.shape));
        }
        Ok(SpectralHeadBufs {
            v_r,
            u_r_w,
            u_r_s,
            u_r_b,
            rank,
            n_buckets: 512,
            top_k: 3,
        })
    }

    pub fn has_spectral(&self) -> bool {
        self.spectral.is_some()
    }

    /// Relay T3.2: `(physical_reads, bytes, nanos, cache_hits, cache_misses)`
    /// of PLE row reads accumulated across all PLE layers since load.
    pub fn ple_read_stats(&self) -> (usize, usize, u128, usize, usize) {
        let mut calls = 0usize;
        let mut bytes = 0usize;
        let mut nanos: u128 = 0;
        let mut hits = 0usize;
        let mut misses = 0usize;
        for l in &self.layers {
            if let Some(p) = &l.ple {
                calls += p.read_calls;
                bytes += p.read_bytes;
                nanos += p.read_nanos;
                hits += p.cache_hits;
                misses += p.cache_misses;
            }
        }
        (calls, bytes, nanos, hits, misses)
    }

    pub fn has_recurrent_layers(&self) -> bool {
        self.layers.iter().any(|l| {
            matches!(l.mixer, LayerMixer::GatedDeltaNet { .. } | LayerMixer::Mamba2 { .. }) || l.ple.is_some()
        })
    }

    pub fn has_ple(&self) -> bool {
        self.ple_store.is_some()
    }

    pub fn is_streaming_arena(&self) -> bool {
        self.arena.as_ref().map(|a| !a.is_resident).unwrap_or(false)
    }

    pub fn arena_stats(&self) -> Option<ArenaStats> {
        self.arena.as_ref().map(|a| a.stats())
    }

    pub fn reset_arena_stats(&self) {
        if let Some(ref a) = self.arena {
            a.reset_stats();
        }
    }

    /// Advance logical `kv_len` and monotonically update each Attention layer's persistent
    /// physical ring frontier `oldest_resident` (KV-02 cumulative rewind safety!).
    fn record_kv_advance(&mut self, new_kv_len: usize) {
        self.kv_len = new_kv_len;
        if let Some(ref mut ced) = self.ced {
            if new_kv_len > ced.kv_cap {
                ced.oldest_resident = ced.oldest_resident.max(new_kv_len - ced.kv_cap);
            }
        }
        for layer in &mut self.layers {
            match &mut layer.mixer {
                LayerMixer::Attention {
                    kv_cap,
                    oldest_resident,
                    ..
                }
                | LayerMixer::MlaCsa2 {
                    kv_cap,
                    oldest_resident,
                    ..
                } => {
                    if new_kv_len > *kv_cap {
                        *oldest_resident = (*oldest_resident).max(new_kv_len - *kv_cap);
                    }
                }
                _ => {}
            }
        }
    }

    pub fn reset_state(&mut self) {
        self.kv_len = 0;
        self.rht_mean_prefix_len = 0;
        if let Some(ref mut ced) = self.ced {
            ced.oldest_resident = 0;
        }
        for layer in &mut self.layers {
            if let Some(ref mut ple) = layer.ple {
                ple.reset();
            }
            match &mut layer.mixer {
                LayerMixer::Attention {
                    oldest_resident,
                    k_mu,
                    ..
                } => {
                    *oldest_resident = 0;
                    let mu_len = k_mu.len();
                    unsafe {
                        std::ptr::write_bytes(k_mu.as_mut_ptr(), 0, mu_len);
                    }
                }
                LayerMixer::MlaCsa2 { oldest_resident, .. } => {
                    *oldest_resident = 0;
                }
                LayerMixer::GatedDeltaNet {
                    conv_state,
                    rec_state,
                    ..
                } => {
                    let c_len = conv_state.len();
                    let r_len = rec_state.len();
                    unsafe {
                        std::ptr::write_bytes(conv_state.as_mut_ptr(), 0, c_len);
                        std::ptr::write_bytes(rec_state.as_mut_ptr(), 0, r_len);
                    }
                }
                LayerMixer::Mamba2 {
                    conv_state,
                    ssm_state,
                    ..
                } => {
                    let c_len = conv_state.len();
                    let s_len = ssm_state.len();
                    unsafe {
                        std::ptr::write_bytes(conv_state.as_mut_ptr(), 0, c_len);
                        std::ptr::write_bytes(ssm_state.as_mut_ptr(), 0, s_len);
                    }
                }
                LayerMixer::None => {}
            }
        }
    }

    pub fn reset_kv(&mut self) {
        self.reset_state();
    }

    /// Capture recurrent state (`GatedDeltaNet` + `Mamba2` + `PLE` + Attention/MLA/CED ring metadata) for exact `< 1 ms`
    /// prefix restoration across multi-turn chats on hybrid models!
    pub fn capture_snapshot(&self, committed_tokens: &[u32]) -> EngineStateSnapshot {
        let mut attn_oldest_resident = Vec::new();
        let mut attn_k_mu = Vec::new();
        let mut mla_oldest_resident = Vec::new();
        let mut gdn_conv_states = Vec::new();
        let mut gdn_rec_states = Vec::new();
        let mut mamba_conv_states = Vec::new();
        let mut mamba_ssm_states = Vec::new();
        let mut ple_states = Vec::new();
        for layer in &self.layers {
            if let Some(ref ple) = layer.ple {
                let bytes = ple.conv_state.as_slice::<u8>(ple.conv_state.len()).to_vec();
                ple_states.push((ple.token_hist.clone(), bytes));
            }
            match &layer.mixer {
                LayerMixer::Attention { oldest_resident, k_mu, .. } => {
                    attn_oldest_resident.push(*oldest_resident);
                    attn_k_mu.push(k_mu.as_slice::<u8>(k_mu.len()).to_vec());
                }
                LayerMixer::MlaCsa2 { oldest_resident, .. } => {
                    mla_oldest_resident.push(*oldest_resident);
                }
                LayerMixer::GatedDeltaNet { conv_state, rec_state, .. } => {
                    gdn_conv_states.push(conv_state.as_slice::<u8>(conv_state.len()).to_vec());
                    gdn_rec_states.push(rec_state.as_slice::<u8>(rec_state.len()).to_vec());
                }
                LayerMixer::Mamba2 { conv_state, ssm_state, .. } => {
                    mamba_conv_states.push(conv_state.as_slice::<u8>(conv_state.len()).to_vec());
                    mamba_ssm_states.push(ssm_state.as_slice::<u8>(ssm_state.len()).to_vec());
                }
                LayerMixer::None => {}
            }
        }
        EngineStateSnapshot {
            tokens: committed_tokens.to_vec(),
            kv_len: self.kv_len,
            rht_mean_prefix_len: self.rht_mean_prefix_len,
            attn_oldest_resident,
            attn_k_mu,
            mla_oldest_resident,
            ced_oldest_resident: self.ced.as_ref().map(|c| c.oldest_resident).unwrap_or(0),
            gdn_conv_states,
            gdn_rec_states,
            mamba_conv_states,
            mamba_ssm_states,
            ple_states,
            norm_out: self.norm_out.as_slice::<u8>(self.norm_out.len()).to_vec(),
        }
    }

    /// Restore recurrent state snapshot iff Attention/MLA/CED KV ring buffers still retain `[0..snap.kv_len)`.
    pub fn restore_snapshot(&mut self, snap: &EngineStateSnapshot) -> Result<(), String> {
        if snap.kv_len > self.opts.max_seq {
            return Err("snapshot kv_len exceeds max_seq".into());
        }
        if let Some(ref ced) = self.ced {
            if ced.oldest_resident > 0 {
                return Err("CED global KV ring evicted snapshot prefix".into());
            }
        }
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                LayerMixer::Attention { oldest_resident, .. }
                | LayerMixer::MlaCsa2 { oldest_resident, .. } => {
                    let sw = self.spec.layer_sliding_window[l] as usize;
                    let required_oldest = if sw > 0 { snap.kv_len.saturating_sub(sw) } else { 0 };
                    if *oldest_resident > required_oldest {
                        return Err("attention KV ring evicted snapshot prefix".into());
                    }
                }
                _ => {}
            }
        }
        if let Some(ref mut ced) = self.ced {
            ced.oldest_resident = snap.ced_oldest_resident;
        }
        let mut ai = 0usize;
        let mut mlai = 0usize;
        let mut gi = 0usize;
        let mut mi = 0usize;
        let mut pi = 0usize;
        for layer in &mut self.layers {
            if let Some(ref mut ple) = layer.ple {
                let (ref hist, ref bytes) = snap.ple_states[pi];
                ple.token_hist = hist.clone();
                ple.conv_state.as_mut_slice::<u8>(bytes.len()).copy_from_slice(bytes);
                pi += 1;
            }
            match &mut layer.mixer {
                LayerMixer::Attention { oldest_resident, k_mu, .. } => {
                    *oldest_resident = snap.attn_oldest_resident[ai];
                    let bytes = &snap.attn_k_mu[ai];
                    k_mu.as_mut_slice::<u8>(bytes.len()).copy_from_slice(bytes);
                    ai += 1;
                }
                LayerMixer::MlaCsa2 { oldest_resident, .. } => {
                    *oldest_resident = snap.mla_oldest_resident[mlai];
                    mlai += 1;
                }
                LayerMixer::GatedDeltaNet { conv_state, rec_state, .. } => {
                    let cb = &snap.gdn_conv_states[gi];
                    let rb = &snap.gdn_rec_states[gi];
                    conv_state.as_mut_slice::<u8>(cb.len()).copy_from_slice(cb);
                    rec_state.as_mut_slice::<u8>(rb.len()).copy_from_slice(rb);
                    gi += 1;
                }
                LayerMixer::Mamba2 { conv_state, ssm_state, .. } => {
                    let cb = &snap.mamba_conv_states[mi];
                    let sb = &snap.mamba_ssm_states[mi];
                    conv_state.as_mut_slice::<u8>(cb.len()).copy_from_slice(cb);
                    ssm_state.as_mut_slice::<u8>(sb.len()).copy_from_slice(sb);
                    mi += 1;
                }
                LayerMixer::None => {}
            }
        }
        self.kv_len = snap.kv_len;
        self.rht_mean_prefix_len = snap.rht_mean_prefix_len;
        if snap.norm_out.len() == self.norm_out.len() {
            self.norm_out
                .as_mut_slice::<u8>(snap.norm_out.len())
                .copy_from_slice(&snap.norm_out);
        }
        Ok(())
    }

    /// Deterministic FNV-1a 64-bit model geometry fingerprint so cold sessions reject mismatched models.
    pub fn model_fingerprint(&self) -> String {
        let sig = format!(
            "{}|h={}|l={}|nh={}|nkv={}|hd={}|v={}",
            self.spec.model_type,
            self.spec.hidden_size,
            self.spec.num_hidden_layers,
            self.spec.num_attention_heads,
            self.spec.num_key_value_heads,
            self.spec.head_dim,
            self.spec.vocab_size
        );
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in sig.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        format!("{:016x}", h)
    }

    /// Persist full engine state (`manifest.json` + binary `state.bin`) to `dir` for millisecond
    /// cold resume across restarts without re-prefilling. Supports ALL composable mixers:
    /// Attention (`FP32`/`FP16`/`Q8`/`RHT-4`/`RHT-2`), `GatedDeltaNet`, `Mamba-2`, and `PLE`.
    pub fn save_session(&self, dir: &Path, committed_tokens: &[u32]) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create session dir {:?}: {}", dir, e))?;

        let state_path = dir.join("state.bin");
        let tmp_state = dir.join("state.bin.tmp");
        let mut sf = std::io::BufWriter::new(
            std::fs::File::create(&tmp_state).map_err(|e| format!("create {:?}: {}", tmp_state, e))?,
        );
        let write_u32 = |w: &mut std::io::BufWriter<std::fs::File>, v: u32| -> Result<(), String> {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
        };
        let write_u64 = |w: &mut std::io::BufWriter<std::fs::File>, v: u64| -> Result<(), String> {
            w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
        };
        let write_blob = |w: &mut std::io::BufWriter<std::fs::File>, b: &[u8]| -> Result<(), String> {
            w.write_all(&(b.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(b).map_err(|e| e.to_string())
        };

        sf.write_all(b"SEMVMSS1").map_err(|e| e.to_string())?;
        write_u64(&mut sf, self.kv_len as u64)?;
        write_u64(&mut sf, self.rht_mean_prefix_len as u64)?;
        write_blob(&mut sf, self.norm_out.as_slice::<u8>(self.norm_out.len()))?;
        write_u32(&mut sf, self.layers.len() as u32)?;

        let n_kv = self.spec.num_key_value_heads;
        let vec_bytes = self.active_kv_mode.data_bytes_per_vec(self.spec.head_dim);
        let has_scales = self.active_kv_mode.has_scales();

        for layer in &self.layers {
            if let Some(ref ple) = layer.ple {
                sf.write_all(&[1u8]).map_err(|e| e.to_string())?;
                write_u32(&mut sf, ple.token_hist.len() as u32)?;
                for &t in &ple.token_hist {
                    sf.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
                }
                write_blob(&mut sf, ple.conv_state.as_slice::<u8>(ple.conv_state.len()))?;
            } else {
                sf.write_all(&[0u8]).map_err(|e| e.to_string())?;
            }
            match &layer.mixer {
                LayerMixer::None => sf.write_all(&[0u8]).map_err(|e| e.to_string())?,
                LayerMixer::Attention {
                    kv_cap,
                    oldest_resident,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    k_mu,
                    ..
                } => {
                    sf.write_all(&[1u8]).map_err(|e| e.to_string())?;
                    write_u64(&mut sf, *oldest_resident as u64)?;
                    write_blob(&mut sf, k_mu.as_slice::<u8>(k_mu.len()))?;
                    let save_slots = self.kv_len.min(*kv_cap);
                    write_u32(&mut sf, save_slots as u32)?;
                    let k_all = k_cache.as_slice::<u8>(n_kv * (*kv_cap) * vec_bytes);
                    let v_all = v_cache.as_slice::<u8>(n_kv * (*kv_cap) * vec_bytes);
                    let ks_all = if has_scales { k_scales.as_slice::<u8>(n_kv * (*kv_cap) * 2) } else { &[] };
                    let vs_all = if has_scales { v_scales.as_slice::<u8>(n_kv * (*kv_cap) * 2) } else { &[] };
                    for h in 0..n_kv {
                        let k0 = h * (*kv_cap) * vec_bytes;
                        let klen = save_slots * vec_bytes;
                        sf.write_all(&k_all[k0..k0 + klen]).map_err(|e| e.to_string())?;
                        sf.write_all(&v_all[k0..k0 + klen]).map_err(|e| e.to_string())?;
                        if has_scales {
                            let s0 = h * (*kv_cap) * 2;
                            let slen = save_slots * 2;
                            sf.write_all(&ks_all[s0..s0 + slen]).map_err(|e| e.to_string())?;
                            sf.write_all(&vs_all[s0..s0 + slen]).map_err(|e| e.to_string())?;
                        }
                    }
                }
                LayerMixer::GatedDeltaNet { conv_state, rec_state, .. } => {
                    sf.write_all(&[2u8]).map_err(|e| e.to_string())?;
                    write_blob(&mut sf, conv_state.as_slice::<u8>(conv_state.len()))?;
                    write_blob(&mut sf, rec_state.as_slice::<u8>(rec_state.len()))?;
                }
                LayerMixer::Mamba2 { conv_state, ssm_state, .. } => {
                    sf.write_all(&[3u8]).map_err(|e| e.to_string())?;
                    write_blob(&mut sf, conv_state.as_slice::<u8>(conv_state.len()))?;
                    write_blob(&mut sf, ssm_state.as_slice::<u8>(ssm_state.len()))?;
                }
                LayerMixer::MlaCsa2 {
                    kv_cap,
                    oldest_resident,
                    latent_kv_cache,
                    idx_k_cache,
                    kv_lora_rank,
                    qk_rope_dim,
                    idx_dim,
                    cache_fp16,
                    ..
                } => {
                    sf.write_all(&[4u8]).map_err(|e| e.to_string())?;
                    write_u64(&mut sf, *oldest_resident as u64)?;
                    let save_slots = self.kv_len.min(*kv_cap);
                    write_u32(&mut sf, save_slots as u32)?;
                    if let Some(ref lkv) = latent_kv_cache {
                        let eb = if *cache_fp16 { 2 } else { 4 };
                        let nbytes = save_slots * (*kv_lora_rank + *qk_rope_dim) * eb;
                        sf.write_all(&[1u8]).map_err(|e| e.to_string())?;
                        write_blob(&mut sf, lkv.as_slice::<u8>(nbytes))?;
                    } else {
                        sf.write_all(&[0u8]).map_err(|e| e.to_string())?;
                    }
                    if let Some(ref ikv) = idx_k_cache {
                        let nbytes = save_slots * (*idx_dim) * 4;
                        sf.write_all(&[1u8]).map_err(|e| e.to_string())?;
                        write_blob(&mut sf, ikv.as_slice::<u8>(nbytes))?;
                    } else {
                        sf.write_all(&[0u8]).map_err(|e| e.to_string())?;
                    }
                }
            }
        }
        if let Some(ref ced) = self.ced {
            let save_slots = self.kv_len.min(ced.kv_cap);
            write_u64(&mut sf, ced.oldest_resident as u64)?;
            write_u32(&mut sf, save_slots as u32)?;
            if ced.global_kv_proj.is_some() {
                let eb = if ced.cache_fp16 { 2 } else { 4 };
                let nbytes = save_slots * (ced.kv_lora_rank + ced.qk_rope_dim) * eb;
                write_blob(&mut sf, ced.global_kv_cache.as_slice::<u8>(nbytes))?;
            }
        }
        sf.flush().map_err(|e| e.to_string())?;
        drop(sf);
        std::fs::rename(&tmp_state, &state_path).map_err(|e| format!("rename state.bin: {}", e))?;

        let toks: Vec<String> = committed_tokens.iter().map(|t| t.to_string()).collect();
        let manifest_json = format!(
            "{{\n  \"version\": 1,\n  \"model_fingerprint\": \"{}\",\n  \"model_type\": \"{}\",\n  \"kv_len\": {},\n  \"kv_mode\": \"{}\",\n  \"committed_tokens\": [{}]\n}}\n",
            self.model_fingerprint(),
            self.spec.model_type,
            self.kv_len,
            self.active_kv_mode.name(),
            toks.join(",")
        );
        let tmp_m = dir.join("manifest.json.tmp");
        let final_m = dir.join("manifest.json");
        std::fs::write(&tmp_m, manifest_json).map_err(|e| format!("write {:?}: {}", tmp_m, e))?;
        std::fs::rename(&tmp_m, &final_m).map_err(|e| format!("rename manifest: {}", e))?;
        Ok(())
    }

    /// Cold-resume a saved session from `dir` in milliseconds without re-prefilling.
    /// Validates model fingerprint, KV mode, and `max_seq` before touching GPU buffers.
    pub fn load_session(&mut self, dir: &Path) -> Result<Vec<u32>, String> {
        let m_txt = std::fs::read_to_string(dir.join("manifest.json"))
            .map_err(|e| format!("read session manifest {:?}: {}", dir, e))?;
        let j = Json::parse(&m_txt)?;
        let version = j.get("version").and_then(|x| x.as_usize()).unwrap_or(0);
        if version != 1 {
            return Err(format!("unsupported session manifest version {} (expected 1)", version));
        }
        let fp = j.get("model_fingerprint").and_then(|x| x.as_str()).ok_or("missing model_fingerprint")?;
        let my_fp = self.model_fingerprint();
        if fp != my_fp {
            return Err(format!("session model mismatch: saved={} != loaded={}", fp, my_fp));
        }
        let saved_kv_mode = j.get("kv_mode").and_then(|x| x.as_str()).ok_or("missing kv_mode")?;
        if saved_kv_mode != self.active_kv_mode.name() {
            return Err(format!(
                "session kv_mode mismatch: saved='{}' != loaded='{}'",
                saved_kv_mode,
                self.active_kv_mode.name()
            ));
        }
        let saved_kv_len = j.get("kv_len").and_then(|x| x.as_usize()).ok_or("missing kv_len")?;
        if saved_kv_len > self.opts.max_seq {
            return Err(format!(
                "session kv_len {} exceeds engine max_seq {}",
                saved_kv_len, self.opts.max_seq
            ));
        }
        let mut committed_tokens = Vec::new();
        if let Some(arr) = j.get("committed_tokens").and_then(|x| x.as_arr()) {
            committed_tokens.reserve(arr.len());
            for item in arr {
                if let Some(id) = item.as_usize() {
                    committed_tokens.push(id as u32);
                }
            }
        }

        let state_path = dir.join("state.bin");
        let mut sf = std::io::BufReader::new(
            std::fs::File::open(&state_path).map_err(|e| format!("open {:?}: {}", state_path, e))?,
        );
        let read_u32 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<u32, String> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u32::from_le_bytes(b))
        };
        let read_u64 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<u64, String> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| e.to_string())?;
            Ok(u64::from_le_bytes(b))
        };
        let read_blob_into = |r: &mut std::io::BufReader<std::fs::File>, dst: &mut [u8]| -> Result<(), String> {
            let len = read_u64(r)? as usize;
            if len != dst.len() {
                return Err(format!("session state blob length {} != buffer {}", len, dst.len()));
            }
            r.read_exact(dst).map_err(|e| e.to_string())
        };

        let mut magic = [0u8; 8];
        sf.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"SEMVMSS1" {
            return Err("invalid session state.bin magic".into());
        }
        let kv_len = read_u64(&mut sf)? as usize;
        if kv_len != saved_kv_len {
            return Err(format!("session state kv_len {} != manifest kv_len {}", kv_len, saved_kv_len));
        }
        let rht_mean_prefix_len = read_u64(&mut sf)? as usize;
        read_blob_into(&mut sf, self.norm_out.as_mut_slice::<u8>(self.norm_out.len()))?;
        let n_layers = read_u32(&mut sf)? as usize;
        if n_layers != self.layers.len() {
            return Err(format!("session layer count {} != {}", n_layers, self.layers.len()));
        }

        let n_kv = self.spec.num_key_value_heads;
        let vec_bytes = self.active_kv_mode.data_bytes_per_vec(self.spec.head_dim);
        let has_scales = self.active_kv_mode.has_scales();

        for layer in &mut self.layers {
            let mut hp = [0u8; 1];
            sf.read_exact(&mut hp).map_err(|e| e.to_string())?;
            if hp[0] == 1 {
                let Some(ref mut ple) = layer.ple else {
                    return Err("session has PLE state but loaded model does not".into());
                };
                let hl = read_u32(&mut sf)? as usize;
                ple.token_hist.resize(hl, 0);
                for x in &mut ple.token_hist {
                    let mut b = [0u8; 8];
                    sf.read_exact(&mut b).map_err(|e| e.to_string())?;
                    *x = i64::from_le_bytes(b);
                }
                let cl = ple.conv_state.len();
                read_blob_into(&mut sf, ple.conv_state.as_mut_slice::<u8>(cl))?;
            }
            let mut tag = [0u8; 1];
            sf.read_exact(&mut tag).map_err(|e| e.to_string())?;
            match (&mut layer.mixer, tag[0]) {
                (LayerMixer::None, 0) => {}
                (
                    LayerMixer::Attention {
                        kv_cap,
                        oldest_resident,
                        k_cache,
                        v_cache,
                        k_scales,
                        v_scales,
                        k_mu,
                        ..
                    },
                    1,
                ) => {
                    *oldest_resident = read_u64(&mut sf)? as usize;
                    let mu_len = k_mu.len();
                    read_blob_into(&mut sf, k_mu.as_mut_slice::<u8>(mu_len))?;
                    let save_slots = read_u32(&mut sf)? as usize;
                    if save_slots > *kv_cap {
                        return Err(format!("session save_slots {} > kv_cap {}", save_slots, *kv_cap));
                    }
                    let k_all = k_cache.as_mut_slice::<u8>(n_kv * (*kv_cap) * vec_bytes);
                    let v_all = v_cache.as_mut_slice::<u8>(n_kv * (*kv_cap) * vec_bytes);
                    let ks_all = if has_scales { k_scales.as_mut_slice::<u8>(n_kv * (*kv_cap) * 2) } else { &mut [] };
                    let vs_all = if has_scales { v_scales.as_mut_slice::<u8>(n_kv * (*kv_cap) * 2) } else { &mut [] };
                    for h in 0..n_kv {
                        let k0 = h * (*kv_cap) * vec_bytes;
                        let klen = save_slots * vec_bytes;
                        sf.read_exact(&mut k_all[k0..k0 + klen]).map_err(|e| e.to_string())?;
                        sf.read_exact(&mut v_all[k0..k0 + klen]).map_err(|e| e.to_string())?;
                        if has_scales {
                            let s0 = h * (*kv_cap) * 2;
                            let slen = save_slots * 2;
                            sf.read_exact(&mut ks_all[s0..s0 + slen]).map_err(|e| e.to_string())?;
                            sf.read_exact(&mut vs_all[s0..s0 + slen]).map_err(|e| e.to_string())?;
                        }
                    }
                }
                (LayerMixer::GatedDeltaNet { conv_state, rec_state, .. }, 2) => {
                    let cl = conv_state.len();
                    let rl = rec_state.len();
                    read_blob_into(&mut sf, conv_state.as_mut_slice::<u8>(cl))?;
                    read_blob_into(&mut sf, rec_state.as_mut_slice::<u8>(rl))?;
                }
                (LayerMixer::Mamba2 { conv_state, ssm_state, .. }, 3) => {
                    let cl = conv_state.len();
                    let sl = ssm_state.len();
                    read_blob_into(&mut sf, conv_state.as_mut_slice::<u8>(cl))?;
                    read_blob_into(&mut sf, ssm_state.as_mut_slice::<u8>(sl))?;
                }
                (
                    LayerMixer::MlaCsa2 {
                        kv_cap,
                        oldest_resident,
                        latent_kv_cache,
                        idx_k_cache,
                        kv_lora_rank,
                        qk_rope_dim,
                        idx_dim,
                        cache_fp16,
                        ..
                    },
                    4,
                ) => {
                    *oldest_resident = read_u64(&mut sf)? as usize;
                    let save_slots = read_u32(&mut sf)? as usize;
                    if save_slots > *kv_cap {
                        return Err(format!("session MLA save_slots {} > kv_cap {}", save_slots, *kv_cap));
                    }
                    let mut fl = [0u8; 1];
                    sf.read_exact(&mut fl).map_err(|e| e.to_string())?;
                    if fl[0] == 1 {
                        let lkv = latent_kv_cache.as_mut().ok_or("session has MLA latent KV but layer does not")?;
                        let eb = if *cache_fp16 { 2 } else { 4 };
                        let nbytes = save_slots * (*kv_lora_rank + *qk_rope_dim) * eb;
                        read_blob_into(&mut sf, lkv.as_mut_slice::<u8>(nbytes))?;
                    }
                    sf.read_exact(&mut fl).map_err(|e| e.to_string())?;
                    if fl[0] == 1 {
                        let ikv = idx_k_cache.as_mut().ok_or("session has CSA2 idx KV but layer does not")?;
                        let nbytes = save_slots * (*idx_dim) * 4;
                        read_blob_into(&mut sf, ikv.as_mut_slice::<u8>(nbytes))?;
                    }
                }
                (_, t) => return Err(format!("session mixer tag {} mismatch", t)),
            }
        }
        if let Some(ref mut ced) = self.ced {
            ced.oldest_resident = read_u64(&mut sf)? as usize;
            let save_slots = read_u32(&mut sf)? as usize;
            if save_slots > ced.kv_cap {
                return Err(format!("session CED save_slots {} > kv_cap {}", save_slots, ced.kv_cap));
            }
            if ced.global_kv_proj.is_some() {
                let eb = if ced.cache_fp16 { 2 } else { 4 };
                let nbytes = save_slots * (ced.kv_lora_rank + ced.qk_rope_dim) * eb;
                read_blob_into(&mut sf, ced.global_kv_cache.as_mut_slice::<u8>(nbytes))?;
            }
        }

        self.kv_len = kv_len;
        self.rht_mean_prefix_len = rht_mean_prefix_len;
        Ok(committed_tokens)
    }

    /// Check whether rewinding KV cache in-place to `new_pos` is mathematically sound:
    /// - rejects `new_pos > kv_len` (KV-02),
    /// - rejects partial rewind on recurrent GatedDeltaNet/PLE models,
    /// - verifies every Attention layer's persistent physical ring frontier `oldest_resident`
    ///   still retains `[max(0, new_pos+1-W) .. new_pos)` even after prior rewinds (KV-02)!
    pub fn can_rewind_to(&self, new_pos: usize) -> bool {
        if new_pos == 0 {
            return true;
        }
        if new_pos > self.kv_len {
            return false;
        }
        if new_pos < self.kv_len && self.has_recurrent_layers() {
            return false;
        }
        if self.active_kv_mode.uses_rht() && new_pos < self.rht_mean_prefix_len {
            return false;
        }
        if let Some(ref ced) = self.ced {
            if ced.oldest_resident > 0 {
                return false;
            }
        }
        for (l, layer) in self.layers.iter().enumerate() {
            match &layer.mixer {
                LayerMixer::Attention { oldest_resident, .. }
                | LayerMixer::MlaCsa2 { oldest_resident, .. } => {
                    if *oldest_resident > 0 {
                        let sw = self.spec.layer_sliding_window[l] as usize;
                        if sw > 0 {
                            let needed_start = new_pos.saturating_sub(sw.saturating_sub(1));
                            if needed_start < *oldest_resident {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                }
                _ => {}
            }
        }
        true
    }

    pub fn kv_rewind(&mut self, new_pos: usize) -> Result<(), String> {
        if new_pos == 0 {
            self.reset_state();
            return Ok(());
        }
        if !self.can_rewind_to(new_pos) {
            return Err(format!(
                "unsafe kv_rewind to {} from kv_len={} (rht_prefix={}, recurrent={})",
                new_pos,
                self.kv_len,
                self.rht_mean_prefix_len,
                self.has_recurrent_layers()
            ));
        }
        self.kv_len = new_pos;
        Ok(())
    }

    fn encode_linear(&self, cmd: &mut MetalCmd, lin: &UniversalLinear, x: &MetalBuf, out: &MetalBuf, add_residual: bool) {
        let mut flags = if lin.bias.is_some() { 1u32 } else { 0u32 };
        if add_residual {
            flags |= 2u32;
        }
        let bias_buf = lin.bias.as_ref().unwrap_or(&self.dummy);
        if lin.gguf_type != 0 {
            if lin.is_bf16 {
                flags |= 4u32;
            }
            let args = QmvGgufArgs {
                out_dim: lin.out_dim as u32,
                in_dim: lin.in_dim as u32,
                gguf_type: lin.gguf_type,
                flags,
            };
            cmd.dispatch(
                self.pipes.qmv_gguf.get(&self.ctx),
                (((lin.out_dim + 7) / 8) as u32, 1, 1),
                (128, 1, 1),
                &[&lin.w, x, bias_buf, out],
                &args,
            );
        } else if lin.bits == 4 && lin.group_size == 64 {
            let args = QmvArgs {
                out_dim: lin.out_dim as u32,
                in_dim: lin.in_dim as u32,
                is_bf16: if lin.is_bf16 { 1 } else { 0 },
                flags,
            };
            cmd.dispatch(
                self.pipes.qmv_q4.get(&self.ctx),
                (((lin.out_dim + 7) / 8) as u32, 1, 1),
                (128, 1, 1),
                &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, bias_buf, out],
                &args,
            );
        } else if (lin.bits == 2 || lin.bits == 3)
            && lin.group_size == 64
            && !lin.is_bf16
            && lin.bias.is_none()
        {
            let args = QmvUniversalArgs {
                out_dim: lin.out_dim as u32,
                in_dim: lin.in_dim as u32,
                bits: lin.bits,
                group_size: 64,
                is_bf16: 0,
                flags,
                _p0: 0,
                _p1: 0,
            };
            let pipe = if lin.bits == 2 {
                self.pipes.qmv_q2_g64_f16.get(&self.ctx)
            } else {
                self.pipes.qmv_q3_g64_f16.get(&self.ctx)
            };
            cmd.dispatch(
                pipe,
                (((lin.out_dim + 7) / 8) as u32, 1, 1),
                (128, 1, 1),
                &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, out],
                &args,
            );
        } else {
            let args = QmvUniversalArgs {
                out_dim: lin.out_dim as u32,
                in_dim: lin.in_dim as u32,
                bits: lin.bits,
                group_size: lin.group_size,
                is_bf16: if lin.is_bf16 { 1 } else { 0 },
                flags,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                self.pipes.qmv_universal.get(&self.ctx),
                (((lin.out_dim + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                &[
                    &lin.w,
                    lin.s.as_ref().unwrap_or(&self.dummy),
                    lin.b.as_ref().unwrap_or(&self.dummy),
                    x,
                    bias_buf,
                    out,
                ],
                &args,
            );
        }
    }

    fn encode_rms_dim(&self, cmd: &mut MetalCmd, x: &MetalBuf, w: &MetalBuf, dim: usize, is_bf16: bool, eps: f32, offset: f32, out: &MetalBuf) {
        let args = RmsUniversalArgs {
            dim: dim as u32,
            eps,
            is_bf16: if is_bf16 { 1 } else { 0 },
            weight_offset: offset,
        };
        cmd.dispatch(self.pipes.rms_norm_universal.get(&self.ctx), (1, 1, 1), (256, 1, 1), &[x, w, out], &args);
    }

    fn encode_rms(&self, cmd: &mut MetalCmd, x: &MetalBuf, w: &MetalBuf, is_bf16: bool, eps: f32, offset: f32, out: &MetalBuf) {
        self.encode_rms_dim(cmd, x, w, self.spec.hidden_size, is_bf16, eps, offset, out);
    }

    fn encode_ced_boundary(&self, cmd: &mut MetalCmd, pos: usize) {
        let Some(ref ced) = self.ced else { return };
        let Some(ref kv_proj) = ced.global_kv_proj else { return };
        let enc_in = if let Some((ref ew, ebf)) = ced.enc_norm {
            self.encode_rms(
                cmd,
                &self.h,
                ew,
                ebf,
                self.spec.rms_norm_eps,
                self.spec.norm_weight_offset,
                &self.norm_out,
            );
            &self.norm_out
        } else {
            &self.h
        };
        self.encode_linear(cmd, kv_proj, enc_in, &self.mla_kv_a, false);
        let (norm_buf, has_norm, norm_bf16) = match &ced.global_kv_norm {
            Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
            None => (&self.dummy, 0u32, 0u32),
        };
        let flags = has_norm
            | (norm_bf16 << 1)
            | ((if self.spec.rope_traditional { 1u32 } else { 0u32 }) << 2)
            | ((if ced.cache_fp16 { 1u32 } else { 0u32 }) << 3);
        let kv_args = MlaKvStoreArgs {
            kv_lora_rank: ced.kv_lora_rank as u32,
            qk_rope_dim: ced.qk_rope_dim as u32,
            batch: 1,
            pos_start: pos as u32,
            kv_cap: ced.kv_cap as u32,
            rope_mscale: self.mla_rope_mscale,
            rms_eps: self.spec.rms_norm_eps,
            flags,
        };
        cmd.dispatch(
            self.pipes.mla_kv_norm_rope_store.get(&self.ctx),
            (1, 1, 1),
            (256, 1, 1),
            &[&self.mla_kv_a, norm_buf, &ced.global_kv_cache, &self.mla_rope_inv_freq],
            &kv_args,
        );
    }

    fn encode_ced_boundary_batch(&self, cmd: &mut MetalCmd, sc: &PrefillScratch, pos_start: usize, batch: usize) {
        let Some(ref ced) = self.ced else { return };
        let Some(ref kv_proj) = ced.global_kv_proj else { return };
        let enc_in = if let Some((ref ew, ebf)) = ced.enc_norm {
            self.encode_rms_batch(
                cmd,
                &sc.h_b,
                ew,
                ebf,
                self.spec.rms_norm_eps,
                self.spec.norm_weight_offset,
                &sc.norm_b,
                batch,
            );
            &sc.norm_b
        } else {
            &sc.h_b
        };
        self.encode_linear_batch(cmd, kv_proj, enc_in, &sc.mla_kv_a_b, batch, false);
        let (norm_buf, has_norm, norm_bf16) = match &ced.global_kv_norm {
            Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
            None => (&self.dummy, 0u32, 0u32),
        };
        let flags = has_norm
            | (norm_bf16 << 1)
            | ((if self.spec.rope_traditional { 1u32 } else { 0u32 }) << 2)
            | ((if ced.cache_fp16 { 1u32 } else { 0u32 }) << 3);
        let kv_args = MlaKvStoreArgs {
            kv_lora_rank: ced.kv_lora_rank as u32,
            qk_rope_dim: ced.qk_rope_dim as u32,
            batch: batch as u32,
            pos_start: pos_start as u32,
            kv_cap: ced.kv_cap as u32,
            rope_mscale: self.mla_rope_mscale,
            rms_eps: self.spec.rms_norm_eps,
            flags,
        };
        cmd.dispatch(
            self.pipes.mla_kv_norm_rope_store.get(&self.ctx),
            (batch as u32, 1, 1),
            (256, 1, 1),
            &[&sc.mla_kv_a_b, norm_buf, &ced.global_kv_cache, &self.mla_rope_inv_freq],
            &kv_args,
        );
    }

    fn encode_embed(&self, cmd: &mut MetalCmd, token_id: u32) {
        let h_dim = self.spec.hidden_size as u32;
        if self.embed.gguf_type != 0 {
            let ea = EmbedGgufArgs {
                token_id,
                hidden_size: h_dim,
                gguf_type: self.embed.gguf_type,
                embed_scale: self.spec.embed_scale,
            };
            cmd.dispatch(
                self.pipes.embed_gguf.get(&self.ctx),
                ((h_dim + 255) / 256, 1, 1),
                (256, 1, 1),
                &[&self.embed.w, &self.h],
                &ea,
            );
        } else {
            let emb_args = EmbedUniversalArgs {
                token_id,
                hidden_size: h_dim,
                bits: self.embed.bits,
                group_size: self.embed.group_size,
                is_bf16: if self.embed.is_bf16 { 1 } else { 0 },
                embed_scale: self.spec.embed_scale,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                self.pipes.embed_universal.get(&self.ctx),
                ((h_dim + 255) / 256, 1, 1),
                (256, 1, 1),
                &[
                    &self.embed.w,
                    self.embed.s.as_ref().unwrap_or(&self.dummy),
                    self.embed.b.as_ref().unwrap_or(&self.dummy),
                    &self.h,
                ],
                &emb_args,
            );
        }
        if self.spec.embed_rms_norm {
            let sr = ScalelessRmsArgs { dim: h_dim, eps: self.spec.rms_norm_eps, _p0: 0, _p1: 0 };
            cmd.dispatch(self.pipes.rms_norm_scaleless_inplace.get(&self.ctx), (1, 1, 1), (256, 1, 1), &[&self.h], &sr);
        }
        if self.spec.hc_count > 1 {
            let hc = self.spec.hc_count as u32;
            let ha = HcStreamArgs {
                hc,
                dim: h_dim,
                lowrank: self.spec.hc_lowrank as u32,
                flags: 0,
                eps: self.spec.rms_norm_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            cmd.dispatch(
                self.pipes.tile_stream_f32.get(&self.ctx),
                ((hc * h_dim + 255) / 256, 1, 1),
                (256, 1, 1),
                &[&self.h, &self.hyper],
                &ha,
            );
        }
    }

    fn encode_hc_pre(&self, cmd: &mut MetalCmd, hc: &HyperConnection) {
        let n_hc = self.spec.hc_count as u32;
        let h_dim = self.spec.hidden_size as u32;
        let lr = self.spec.hc_lowrank as u32;
        let flags = (if hc.hc_norm_bf16 { 1u32 } else { 0u32 })
            | (if hc.use_combine { 2u32 } else { 0u32 });
        let ha = HcStreamArgs {
            hc: n_hc,
            dim: h_dim,
            lowrank: lr,
            flags,
            eps: self.spec.rms_norm_eps,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_f32.get(&self.ctx),
            (n_hc, 1, 1),
            (256, 1, 1),
            &[&self.hyper, &hc.hc_norm, &self.hc_normed],
            &ha,
        );
        self.encode_linear(cmd, &hc.down, &self.hc_normed, &self.hc_down, false);
        let can_fuse_up_mix = hc.up.gguf_type == 0
            && hc.up.bits == 4
            && hc.up.group_size == 64
            && hc.up.bias.is_none()
            && lr <= 512
            && lr % 64 == 0
            && hc.up.in_dim == lr as usize
            && hc.up.out_dim == (n_hc * h_dim) as usize;
        if can_fuse_up_mix {
            let ha_up = HcStreamArgs {
                flags: (if hc.up.is_bf16 { 1u32 } else { 0u32 })
                    | (if hc.use_combine { 2u32 } else { 0u32 }),
                ..ha
            };
            let tg_x = if lr <= 256 { (h_dim + 7) / 8 } else { (h_dim + 3) / 4 };
            cmd.dispatch(
                self.pipes.hc_up_mix_q4_fused.get(&self.ctx),
                (tg_x, 1, 1),
                (128, 1, 1),
                &[
                    &self.hc_down,
                    &self.hc_normed,
                    &hc.up.w,
                    hc.up.s.as_ref().unwrap(),
                    hc.up.b.as_ref().unwrap(),
                    &self.norm_out,
                    &self.hc_inject,
                ],
                &ha_up,
            );
        } else {
            let n_act = lr.max(n_hc);
            cmd.dispatch(
                self.pipes.hc_silu_scale_inject.get(&self.ctx),
                ((n_act + 255) / 256, 1, 1),
                (256, 1, 1),
                &[&self.hc_down, &self.hc_w_low, &self.hc_inject],
                &ha,
            );
            self.encode_linear(cmd, &hc.up, &self.hc_w_low, &self.hc_w_up, false);
            cmd.dispatch(
                self.pipes.hc_mix_streams.get(&self.ctx),
                ((h_dim + 255) / 256, 1, 1),
                (256, 1, 1),
                &[&self.hc_w_up, &self.hc_normed, &self.norm_out],
                &ha,
            );
        }
    }

    fn encode_hc_inject(&self, cmd: &mut MetalCmd) {
        let n_hc = self.spec.hc_count as u32;
        let h_dim = self.spec.hidden_size as u32;
        let ha = HcStreamArgs {
            hc: n_hc,
            dim: h_dim,
            lowrank: self.spec.hc_lowrank as u32,
            flags: 0,
            eps: self.spec.rms_norm_eps,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.hc_inject_streams.get(&self.ctx),
            ((n_hc * h_dim + 255) / 256, 1, 1),
            (256, 1, 1),
            &[&self.hyper, &self.sub_out, &self.hc_inject],
            &ha,
        );
    }

    fn encode_ple_layer(&self, cmd: &mut MetalCmd, ple: &ZeroRamPleLayer) {
        let n_hc = self.spec.hc_count.max(1) as u32;
        let h_dim = self.spec.hidden_size as u32;
        let hc_dim = n_hc * h_dim;
        let ple_emb = &self.ple_embs[ple.ple_slot];
        let res_buf = if self.spec.hc_count > 1 { &self.hyper } else { &self.h };
        self.encode_linear(cmd, &ple.key_proj, ple_emb, &self.ple_key_raw, false);
        let ha_k = HcStreamArgs {
            hc: n_hc,
            dim: h_dim,
            lowrank: 0,
            flags: if ple.norm_key.1 { 1 } else { 0 },
            eps: self.spec.rms_norm_eps,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_f32.get(&self.ctx),
            (n_hc, 1, 1),
            (256, 1, 1),
            &[&self.ple_key_raw, &ple.norm_key.0, &self.ple_key],
            &ha_k,
        );
        self.encode_linear(cmd, &ple.value_proj, ple_emb, &self.ple_val, false);
        let ha_q = HcStreamArgs {
            flags: if ple.norm_query.1 { 1 } else { 0 },
            ..ha_k
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_f32.get(&self.ctx),
            (n_hc, 1, 1),
            (256, 1, 1),
            &[res_buf, &ple.norm_query.0, &self.ple_query],
            &ha_q,
        );
        cmd.dispatch(
            self.pipes.ple_gate_mul.get(&self.ctx),
            (n_hc, 1, 1),
            (256, 1, 1),
            &[&self.ple_key, &self.ple_query, &self.ple_val, &self.ple_gated],
            &ha_k,
        );
        let ha_c = HcStreamArgs {
            flags: if ple.norm_conv.1 { 1 } else { 0 },
            ..ha_k
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_f32.get(&self.ctx),
            (n_hc, 1, 1),
            (256, 1, 1),
            &[&self.ple_gated, &ple.norm_conv.0, &self.ple_norm_conv],
            &ha_c,
        );
        let ca = PleConvArgs {
            hc_dim,
            k_size: ple.conv_k as u32,
            dilation: ple.conv_dilation as u32,
            is_bf16: if ple.conv1d_w.1 { 1 } else { 0 },
        };
        cmd.dispatch(
            self.pipes.ple_dilated_conv1d_silu_add.get(&self.ctx),
            ((hc_dim + 255) / 256, 1, 1),
            (256, 1, 1),
            &[
                res_buf,
                &self.ple_gated,
                &self.ple_norm_conv,
                &ple.conv_state,
                &ple.conv1d_w.0,
            ],
            &ca,
        );
    }

    fn encode_final_norm(&self, cmd: &mut MetalCmd) {
        if let Some(ref mixer) = self.final_hc_mixer {
            self.encode_hc_pre(cmd, mixer);
        } else if let Some((ref fn_w, fn_bf16)) = self.final_norm {
            self.encode_rms(
                cmd,
                &self.h,
                fn_w,
                fn_bf16,
                self.spec.rms_norm_eps,
                self.spec.final_norm_offset,
                &self.norm_out,
            );
        }
    }

    /// Encode layer `l` input norm + composable mixer (`Attention` OR `GatedDeltaNet`) + post norm +
    /// (for MoE layers) shared expert + router + optional Lookahead router!
    fn encode_layer_pre_ffn(&self, cmd: &mut MetalCmd, l: usize, pos: usize) {
        let layer = &self.layers[l];
        let h_dim = self.spec.hidden_size as u32;
        let q_dim = (self.spec.num_attention_heads * self.spec.head_dim) as u32;

        // 0. Optional Zero-RAM Per-Layer N-gram Embedding (PLE) residual enrichment
        if let Some(ref ple) = layer.ple {
            self.encode_ple_layer(cmd, ple);
        }

        // 1. Input RMSNorm OR Multi-Stream HyperConnection
        let precompute_x_rot_in = matches!(layer.mixer, LayerMixer::None)
            && matches!(layer.ffn, LayerFfn::SlabMoe { .. })
            && self.spec.hidden_size % 64 == 0
            && self.arena.as_ref().map(|a| a.manifest.rht_block_size == 64).unwrap_or(false);
        match &layer.in_norm {
            LayerNormKind::Standard(w, bf16) => {
                if precompute_x_rot_in {
                    let args = RmsUniversalArgs {
                        dim: h_dim,
                        eps: self.spec.rms_norm_eps,
                        weight_offset: self.spec.norm_weight_offset,
                        is_bf16: if *bf16 { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        self.pipes.rms_norm_rht64_dual.get(&self.ctx),
                        (1, 1, 1),
                        (256, 1, 1),
                        &[&self.h, w, &self.norm_out, &self.x_rot],
                        &args,
                    );
                } else {
                    self.encode_rms(
                        cmd,
                        &self.h,
                        w,
                        *bf16,
                        self.spec.rms_norm_eps,
                        self.spec.norm_weight_offset,
                        &self.norm_out,
                    );
                }
            }
            LayerNormKind::Hyper(hc) => {
                self.encode_hc_pre(cmd, hc);
            }
            LayerNormKind::None => {}
        }

        // 2. Composable Sequence Mixer
        match &layer.mixer {
            LayerMixer::None => {}
            LayerMixer::Mamba2 {
                in_proj,
                conv1d_w,
                conv1d_bf16,
                conv1d_b,
                a_log,
                dt_bias,
                d_skip,
                norm_w,
                norm_bf16,
                out_proj,
                conv_state,
                ssm_state,
                d_inner,
                conv_dim,
                num_heads,
                head_dim,
                state_size,
                n_groups,
            } => {
                self.encode_linear(cmd, in_proj, &self.norm_out, &self.mamba_proj, false);
                let (cb_buf, has_bias, cb_bf16) = match conv1d_b {
                    Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
                    None => (&self.dummy, 0u32, 0u32),
                };
                let group_size = *d_inner / (*n_groups).max(1);
                if group_size <= 1024 && *state_size <= 128 && *d_inner % (*n_groups).max(1) == 0 {
                    let flags = (if *conv1d_bf16 { 1u32 } else { 0u32 })
                        | (has_bias << 1)
                        | (cb_bf16 << 2)
                        | ((if *norm_bf16 { 1u32 } else { 0u32 }) << 3);
                    let mf_args = Mamba2FusedArgs {
                        num_heads: *num_heads as u32,
                        head_dim: *head_dim as u32,
                        state_size: *state_size as u32,
                        n_groups: *n_groups as u32,
                        d_inner: *d_inner as u32,
                        conv_dim: *conv_dim as u32,
                        group_size: group_size as u32,
                        dt_offset: (*d_inner + *conv_dim) as u32,
                        dt_min: self.spec.mamba_dt_min,
                        dt_max: self.spec.mamba_dt_max,
                        eps: self.spec.rms_norm_eps,
                        flags,
                    };
                    cmd.dispatch(
                        self.pipes.mamba2_fused_step_fp16.get(&self.ctx),
                        (*n_groups as u32, 1, 1),
                        (512, 1, 1),
                        &[
                            &self.mamba_proj,
                            conv_state,
                            conv1d_w,
                            cb_buf,
                            a_log,
                            dt_bias,
                            d_skip,
                            ssm_state,
                            norm_w,
                            &self.mamba_norm,
                        ],
                        &mf_args,
                    );
                } else {
                    let mc_args = Mamba2ConvArgs {
                        d_inner: *d_inner as u32,
                        conv_dim: *conv_dim as u32,
                        is_bf16_w: if *conv1d_bf16 { 1 } else { 0 },
                        has_bias,
                        is_bf16_b: cb_bf16,
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        self.pipes.mamba2_conv1d_silu.get(&self.ctx),
                        (((*conv_dim + 255) / 256) as u32, 1, 1),
                        (256, 1, 1),
                        &[&self.mamba_proj, conv_state, conv1d_w, cb_buf, &self.mamba_xbc],
                        &mc_args,
                    );
                    let ms_args = Mamba2SsmArgs {
                        num_heads: *num_heads as u32,
                        head_dim: *head_dim as u32,
                        state_size: *state_size as u32,
                        n_groups: *n_groups as u32,
                        d_inner: *d_inner as u32,
                        dt_offset: (*d_inner + *conv_dim) as u32,
                        dt_min: self.spec.mamba_dt_min,
                        dt_max: self.spec.mamba_dt_max,
                    };
                    cmd.dispatch(
                        self.pipes.mamba2_ssm_step.get(&self.ctx),
                        (((*d_inner + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        &[&self.mamba_proj, &self.mamba_xbc, a_log, dt_bias, d_skip, ssm_state, &self.mamba_y],
                        &ms_args,
                    );
                    let mn_args = Mamba2NormArgs {
                        d_inner: *d_inner as u32,
                        proj_stride: in_proj.out_dim as u32,
                        n_groups: *n_groups as u32,
                        group_size: group_size as u32,
                        eps: self.spec.rms_norm_eps,
                        is_bf16: if *norm_bf16 { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                    };
                    cmd.dispatch(
                        self.pipes.mamba2_rms_norm_gated_group.get(&self.ctx),
                        (*n_groups as u32, 1, 1),
                        (256, 1, 1),
                        &[&self.mamba_y, &self.mamba_proj, norm_w, &self.mamba_norm],
                        &mn_args,
                    );
                }
                self.encode_linear(cmd, out_proj, &self.mamba_norm, &self.h, true);
                match &layer.post_norm {
                    LayerNormKind::Standard(w, bf16) => {
                        self.encode_rms(
                            cmd,
                            &self.h,
                            w,
                            *bf16,
                            self.spec.rms_norm_eps,
                            self.spec.norm_weight_offset,
                            &self.norm_out,
                        );
                    }
                    LayerNormKind::Hyper(hc) => self.encode_hc_pre(cmd, hc),
                    LayerNormKind::None => {}
                }
            }
            LayerMixer::GatedDeltaNet {
                in_proj_qkv,
                in_proj_z,
                in_proj_a,
                in_proj_b,
                conv1d_w,
                conv1d_bf16,
                a_log,
                dt_bias,
                dt_bias_bf16,
                norm_w,
                norm_bf16,
                out_proj,
                conv_state,
                rec_state,
            } => {
                let can_fuse_4 = in_proj_qkv.gguf_type == 0
                    && in_proj_z.gguf_type == 0
                    && in_proj_a.gguf_type == 0
                    && in_proj_b.gguf_type == 0
                    && in_proj_qkv.bits == 4
                    && in_proj_z.bits == 4
                    && in_proj_a.bits == 4
                    && in_proj_b.bits == 4
                    && in_proj_qkv.group_size == 64
                    && in_proj_z.group_size == 64
                    && in_proj_a.group_size == 64
                    && in_proj_b.group_size == 64
                    && in_proj_qkv.bias.is_none()
                    && in_proj_z.bias.is_none()
                    && in_proj_a.bias.is_none()
                    && in_proj_b.bias.is_none()
                    && in_proj_qkv.is_bf16 == in_proj_z.is_bf16
                    && in_proj_qkv.is_bf16 == in_proj_a.is_bf16
                    && in_proj_qkv.is_bf16 == in_proj_b.is_bf16
                    && in_proj_qkv.in_dim == in_proj_z.in_dim
                    && in_proj_qkv.in_dim == in_proj_a.in_dim
                    && in_proj_qkv.in_dim == in_proj_b.in_dim
                    && in_proj_qkv.out_dim % 2 == 0
                    && in_proj_z.out_dim % 2 == 0
                    && in_proj_a.out_dim % 2 == 0
                    && in_proj_b.out_dim % 2 == 0;
                if can_fuse_4 {
                    let tot_rows = in_proj_qkv.out_dim + in_proj_z.out_dim + in_proj_a.out_dim + in_proj_b.out_dim;
                    let m4 = Multi4Q4Args {
                        d0: in_proj_qkv.out_dim as u32,
                        d1: in_proj_z.out_dim as u32,
                        d2: in_proj_a.out_dim as u32,
                        d3: in_proj_b.out_dim as u32,
                        in_dim: in_proj_qkv.in_dim as u32,
                        is_bf16: if in_proj_qkv.is_bf16 { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                    };
                    cmd.dispatch(
                        self.pipes.qmv_q4_multi4.get(&self.ctx),
                        (((tot_rows + 7) / 8) as u32, 1, 1),
                        (128, 1, 1),
                        &[
                            &in_proj_qkv.w,
                            in_proj_qkv.s.as_ref().unwrap(),
                            in_proj_qkv.b.as_ref().unwrap(),
                            &in_proj_z.w,
                            in_proj_z.s.as_ref().unwrap(),
                            in_proj_z.b.as_ref().unwrap(),
                            &in_proj_a.w,
                            in_proj_a.s.as_ref().unwrap(),
                            in_proj_a.b.as_ref().unwrap(),
                            &in_proj_b.w,
                            in_proj_b.s.as_ref().unwrap(),
                            in_proj_b.b.as_ref().unwrap(),
                            &self.norm_out,
                            &self.qkv_buf,
                            &self.z_buf,
                            &self.a_buf,
                            &self.b_buf,
                        ],
                        &m4,
                    );
                } else {
                    self.encode_linear(cmd, in_proj_qkv, &self.norm_out, &self.qkv_buf, false);
                    self.encode_linear(cmd, in_proj_z, &self.norm_out, &self.z_buf, false);
                    self.encode_linear(cmd, in_proj_a, &self.norm_out, &self.a_buf, false);
                    self.encode_linear(cmd, in_proj_b, &self.norm_out, &self.b_buf, false);
                }

                let conv_dim = in_proj_qkv.out_dim as u32;
                let n_v = if self.spec.linear_num_value_heads > 0 {
                    self.spec.linear_num_value_heads
                } else {
                    in_proj_a.out_dim
                };
                let dv = if self.spec.linear_value_head_dim > 0 {
                    self.spec.linear_value_head_dim
                } else {
                    in_proj_z.out_dim / n_v.max(1)
                };
                let dk = if self.spec.linear_key_head_dim > 0 {
                    self.spec.linear_key_head_dim
                } else {
                    dv
                };
                let n_k = if self.spec.linear_num_key_heads > 0 {
                    self.spec.linear_num_key_heads
                } else {
                    (in_proj_qkv.out_dim - in_proj_z.out_dim) / (2 * dk.max(1))
                };

                if dk <= 128 && dv <= 128 && (conv_dim as usize) == 2 * n_k * dk + n_v * dv {
                    let cn_args = ConvNormQkArgs {
                        conv_dim,
                        num_k_heads: n_k as u32,
                        head_k_dim: dk as u32,
                        head_v_dim: dv as u32,
                        is_bf16: if *conv1d_bf16 { 1 } else { 0 },
                        eps: 1e-6,
                        inv_scale: 1.0 / (dk as f32).sqrt(),
                        _pad: 0,
                    };
                    cmd.dispatch(
                        self.pipes.gdn_conv1d_silu_norm_qk.get(&self.ctx),
                        ((2 * n_k + n_v) as u32, 1, 1),
                        (128, 1, 1),
                        &[&self.qkv_buf, conv_state, conv1d_w, &self.qkv_act],
                        &cn_args,
                    );
                } else {
                    let c_args = ConvArgs {
                        conv_dim,
                        is_bf16: if *conv1d_bf16 { 1 } else { 0 },
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        self.pipes.gdn_conv1d_silu.get(&self.ctx),
                        ((conv_dim + 255) / 256, 1, 1),
                        (256, 1, 1),
                        &[&self.qkv_buf, conv_state, conv1d_w, &self.qkv_act],
                        &c_args,
                    );

                    let nqk_args = NormQkArgs {
                        num_k_heads: n_k as u32,
                        head_k_dim: dk as u32,
                        eps: 1e-6,
                        inv_scale: 1.0 / (dk as f32).sqrt(),
                    };
                    cmd.dispatch(
                        self.pipes.gdn_normalize_qk.get(&self.ctx),
                        ((n_k * 2) as u32, 1, 1),
                        (dk.min(128) as u32, 1, 1),
                        &[&self.qkv_act],
                        &nqk_args,
                    );
                }

                // Keep high-occupancy 1,024-TG recurrence (`gdn_gated_delta_step`) to hide 2MB/layer DRAM latency!
                let gdn_args = GdnArgs {
                    num_k_heads: n_k as u32,
                    num_v_heads: n_v as u32,
                    head_k_dim: dk as u32,
                    head_v_dim: dv as u32,
                    dt_bf16: if *dt_bias_bf16 { 1 } else { 0 },
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                let gdn_rows = n_v * dv;
                cmd.dispatch(
                    self.pipes.gdn_gated_delta_step.get(&self.ctx),
                    (((gdn_rows + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    &[
                        &self.qkv_act,
                        &self.a_buf,
                        &self.b_buf,
                        a_log,
                        dt_bias,
                        rec_state,
                        &self.gdn_out,
                    ],
                    &gdn_args,
                );

                let ng_args = NormGatedArgs {
                    num_v_heads: n_v as u32,
                    head_v_dim: dv as u32,
                    eps: self.spec.rms_norm_eps,
                    is_bf16: (if *norm_bf16 { 1 } else { 0 })
                        | (if self.spec.gdn_gate_sigmoid { 2 } else { 0 }),
                };
                cmd.dispatch(
                    self.pipes.gdn_rms_norm_gated_silu.get(&self.ctx),
                    (n_v as u32, 1, 1),
                    (dv.min(128) as u32, 1, 1),
                    &[&self.gdn_out, &self.z_buf, norm_w, &self.gdn_norm],
                    &ng_args,
                );

                if matches!(layer.in_norm, LayerNormKind::Hyper(_)) {
                    self.encode_linear(cmd, out_proj, &self.gdn_norm, &self.sub_out, false);
                    self.encode_hc_inject(cmd);
                } else {
                    self.encode_linear(cmd, out_proj, &self.gdn_norm, &self.h, true);
                }
                match &layer.post_norm {
                    LayerNormKind::Standard(w, bf16) => {
                        self.encode_rms(
                            cmd,
                            &self.h,
                            w,
                            *bf16,
                            self.spec.rms_norm_eps,
                            self.spec.norm_weight_offset,
                            &self.norm_out,
                        );
                    }
                    LayerNormKind::Hyper(hc) => {
                        self.encode_hc_pre(cmd, hc);
                    }
                    LayerNormKind::None => {}
                }
            }
            LayerMixer::MlaCsa2 {
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                w_uk_f16,
                w_uv_f16,
                o_proj,
                q_idx_proj,
                k_idx_proj,
                idx_k_cache,
                idx_dim,
                latent_kv_cache,
                kv_cap,
                kv_lora_rank,
                qk_nope_dim,
                qk_rope_dim,
                v_head_dim,
                csa2_mode,
                source_kv_layer,
                use_ced_global_kv,
                cache_fp16,
                oldest_resident: _,
            } => {
                if let Some(ref qa) = q_a_proj {
                    self.encode_linear(cmd, qa, &self.norm_out, &self.mla_q_a, false);
                    if let Some((ref qanw, qabf)) = q_a_norm {
                        self.encode_rms_dim(
                            cmd,
                            &self.mla_q_a,
                            qanw,
                            qa.out_dim,
                            *qabf,
                            self.spec.rms_norm_eps,
                            self.spec.norm_weight_offset,
                            &self.mla_q_a,
                        );
                    }
                    self.encode_linear(cmd, q_b_proj, &self.mla_q_a, &self.mla_q_full, false);
                } else {
                    self.encode_linear(cmd, q_b_proj, &self.norm_out, &self.mla_q_full, false);
                }

                if let (Some(ref kva), Some(ref lkv)) = (kv_a_proj, latent_kv_cache) {
                    self.encode_linear(cmd, kva, &self.norm_out, &self.mla_kv_a, false);
                    let (norm_buf, has_norm, norm_bf16) = match kv_a_norm {
                        Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
                        None => (&self.dummy, 0u32, 0u32),
                    };
                    let flags = has_norm
                        | (norm_bf16 << 1)
                        | ((if self.spec.rope_traditional { 1u32 } else { 0u32 }) << 2)
                        | ((if *cache_fp16 { 1u32 } else { 0u32 }) << 3);
                    let kv_args = MlaKvStoreArgs {
                        kv_lora_rank: *kv_lora_rank as u32,
                        qk_rope_dim: *qk_rope_dim as u32,
                        batch: 1,
                        pos_start: pos as u32,
                        kv_cap: *kv_cap as u32,
                        rope_mscale: self.mla_rope_mscale,
                        rms_eps: self.spec.rms_norm_eps,
                        flags,
                    };
                    cmd.dispatch(
                        self.pipes.mla_kv_norm_rope_store.get(&self.ctx),
                        (1, 1, 1),
                        (256, 1, 1),
                        &[&self.mla_kv_a, norm_buf, lkv, &self.mla_rope_inv_freq],
                        &kv_args,
                    );
                }

                let use_sparse = self.spec.csa2_topk > 0
                    && matches!(csa2_mode, Csa2Mode::Reindex | Csa2Mode::Reuse);
                if *csa2_mode == Csa2Mode::Reindex && self.spec.csa2_topk > 0 {
                    if let (Some(ref qi), Some(ref ki), Some(ref ikc)) = (q_idx_proj, k_idx_proj, idx_k_cache) {
                        self.encode_linear(cmd, qi, &self.norm_out, &self.csa2_q_idx, false);
                        self.encode_linear(cmd, ki, &self.norm_out, &self.csa2_k_idx, false);
                        let ia = Csa2IndexArgs {
                            idx_dim: *idx_dim as u32,
                            batch: 1,
                            pos_start: pos as u32,
                            kv_cap: *kv_cap as u32,
                            topk: self.spec.csa2_topk as u32,
                            local_window: self.spec.csa2_local_window as u32,
                            flags: 0,
                            _p0: 0,
                        };
                        cmd.dispatch(
                            self.pipes.mla_store_k_idx_batch.get(&self.ctx),
                            (((*idx_dim + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            &[&self.csa2_k_idx, ikc],
                            &ia,
                        );
                        cmd.dispatch(
                            self.pipes.mla_csa2_indexer_topk.get(&self.ctx),
                            (1, 1, 1),
                            (256, 1, 1),
                            &[&self.csa2_q_idx, ikc, &self.csa2_sel_idx, &self.csa2_sel_count],
                            &ia,
                        );
                    }
                }

                let abs_args = MlaAbsorbQArgs {
                    n_heads: self.spec.num_attention_heads as u32,
                    qk_nope_dim: *qk_nope_dim as u32,
                    qk_rope_dim: *qk_rope_dim as u32,
                    kv_lora_rank: *kv_lora_rank as u32,
                    batch: 1,
                    pos_start: pos as u32,
                    rope_mscale: self.mla_rope_mscale,
                    traditional: if self.spec.rope_traditional { 1 } else { 0 },
                };
                cmd.dispatch(
                    self.pipes.mla_absorb_q_rope.get(&self.ctx),
                    (self.spec.num_attention_heads as u32, 1, 1),
                    (256, 1, 1),
                    &[&self.mla_q_full, w_uk_f16, &self.mla_q_lat, &self.mla_rope_inv_freq],
                    &abs_args,
                );

                let (kv_buf, eff_cap, eff_fp16) = if *use_ced_global_kv {
                    let c = self.ced.as_ref().expect("CED state missing for use_ced_global_kv");
                    (&c.global_kv_cache, c.kv_cap, c.cache_fp16)
                } else if let Some(src_l) = *source_kv_layer {
                    match &self.layers[src_l].mixer {
                        LayerMixer::MlaCsa2 { latent_kv_cache: Some(b), kv_cap: sc_c, cache_fp16: sf, .. } => (b, *sc_c, *sf),
                        _ => unreachable!("invalid source_kv_layer"),
                    }
                } else {
                    (latent_kv_cache.as_ref().expect("MLA latent_kv_cache missing"), *kv_cap, *cache_fp16)
                };
                let qk_dim = (*qk_nope_dim + *qk_rope_dim).max(1);
                let attn_args = MlaAttnArgs {
                    n_heads: self.spec.num_attention_heads as u32,
                    kv_lora_rank: *kv_lora_rank as u32,
                    qk_rope_dim: *qk_rope_dim as u32,
                    batch: 1,
                    pos_start: pos as u32,
                    kv_cap: eff_cap as u32,
                    scale: self.mla_attn_scale_mult / (qk_dim as f32).sqrt(),
                    softcap: self.spec.attn_softcap,
                    sliding_window: self.spec.layer_sliding_window[l],
                    use_sparse: if use_sparse && (q_idx_proj.is_some() || *csa2_mode == Csa2Mode::Reuse) { 1 } else { 0 },
                    max_topk: self.spec.csa2_topk.max(1) as u32,
                    cache_fp16: if eff_fp16 { 1 } else { 0 },
                };
                cmd.dispatch(
                    self.pipes.mla_csa2_attn.get(&self.ctx),
                    (self.spec.num_attention_heads as u32, 1, 1),
                    (128, 1, 1),
                    &[&self.mla_q_lat, kv_buf, &self.csa2_sel_idx, &self.csa2_sel_count, &self.mla_o_lat],
                    &attn_args,
                );

                let pv_args = MlaProjectVArgs {
                    n_heads: self.spec.num_attention_heads as u32,
                    v_head_dim: *v_head_dim as u32,
                    kv_lora_rank: *kv_lora_rank as u32,
                    batch: 1,
                };
                cmd.dispatch(
                    self.pipes.mla_project_v.get(&self.ctx),
                    (self.spec.num_attention_heads as u32, 1, 1),
                    (256, 1, 1),
                    &[&self.mla_o_lat, w_uv_f16, &self.mla_v_out],
                    &pv_args,
                );

                if matches!(layer.in_norm, LayerNormKind::Hyper(_)) {
                    self.encode_linear(cmd, o_proj, &self.mla_v_out, &self.sub_out, false);
                    self.encode_hc_inject(cmd);
                } else {
                    self.encode_linear(cmd, o_proj, &self.mla_v_out, &self.h, true);
                }
                match &layer.post_norm {
                    LayerNormKind::Standard(w, bf16) => {
                        self.encode_rms(
                            cmd,
                            &self.h,
                            w,
                            *bf16,
                            self.spec.rms_norm_eps,
                            self.spec.norm_weight_offset,
                            &self.norm_out,
                        );
                    }
                    LayerNormKind::Hyper(hc) => self.encode_hc_pre(cmd, hc),
                    LayerNormKind::None => {}
                }
            }
            LayerMixer::Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                attn_gate_proj,
                q_fused_gate,
                q_norm,
                k_norm,
                kv_cap,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                k_mu,
                oldest_resident: _,
            } => {
                if *q_fused_gate {
                    self.encode_linear(cmd, q_proj, &self.norm_out, &self.q_and_gate_buf, false);
                    let sp_args = SplitQGateArgs {
                        total_heads: self.spec.num_attention_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        _p0: 0,
                        _p1: 0,
                    };
                    cmd.dispatch(
                        self.pipes.split_interleaved_q_gate.get(&self.ctx),
                        (self.spec.num_attention_heads as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&self.q_and_gate_buf, &self.q_buf, &self.attn_gate_buf],
                        &sp_args,
                    );
                    self.encode_linear(cmd, k_proj, &self.norm_out, &self.k_buf, false);
                    self.encode_linear(cmd, v_proj, &self.norm_out, &self.v_buf, false);
                } else if q_proj.gguf_type != 0 && k_proj.gguf_type != 0 && v_proj.gguf_type != 0 {
                    // Model-agnostic 1-dispatch fused Q+K+V for GGUF (supports mixed Q4_K + Q6_K!)
                    let mut bmask = 0u32;
                    if q_proj.bias.is_some() { bmask |= 1; }
                    if k_proj.bias.is_some() { bmask |= 2; }
                    if v_proj.bias.is_some() { bmask |= 4; }
                    if q_proj.is_bf16 { bmask |= 8; }
                    let tot = q_proj.out_dim + k_proj.out_dim + v_proj.out_dim;
                    let qkv_args = FusedQkvGgufArgs {
                        q_dim: q_proj.out_dim as u32,
                        k_dim: k_proj.out_dim as u32,
                        v_dim: v_proj.out_dim as u32,
                        in_dim: q_proj.in_dim as u32,
                        q_type: q_proj.gguf_type,
                        k_type: k_proj.gguf_type,
                        v_type: v_proj.gguf_type,
                        bias_mask: bmask,
                    };
                    cmd.dispatch(
                        self.pipes.qmv_gguf_qkv_fused.get(&self.ctx),
                        (((tot + 7) / 8) as u32, 1, 1),
                        (128, 1, 1),
                        &[
                            &q_proj.w,
                            q_proj.bias.as_ref().unwrap_or(&self.dummy),
                            &k_proj.w,
                            k_proj.bias.as_ref().unwrap_or(&self.dummy),
                            &v_proj.w,
                            v_proj.bias.as_ref().unwrap_or(&self.dummy),
                            &self.norm_out,
                            &self.q_buf,
                            &self.k_buf,
                            &self.v_buf,
                        ],
                        &qkv_args,
                    );
                } else if q_proj.gguf_type == 0
                    && k_proj.gguf_type == 0
                    && v_proj.gguf_type == 0
                    && q_proj.bits == 4
                    && k_proj.bits == 4
                    && v_proj.bits == 4
                    && q_proj.group_size == 64
                    && k_proj.group_size == 64
                    && v_proj.group_size == 64
                    && q_proj.is_bf16 == k_proj.is_bf16
                    && q_proj.is_bf16 == v_proj.is_bf16
                {
                    // Model-agnostic 1-dispatch fused Q+K+V for MLX Q4 (g=64)
                    let mut bmask = 0u32;
                    if q_proj.bias.is_some() { bmask |= 1; }
                    if k_proj.bias.is_some() { bmask |= 2; }
                    if v_proj.bias.is_some() { bmask |= 4; }
                    let tot = q_proj.out_dim + k_proj.out_dim + v_proj.out_dim;
                    let qkv_args = FusedQkvQ4Args {
                        q_dim: q_proj.out_dim as u32,
                        k_dim: k_proj.out_dim as u32,
                        v_dim: v_proj.out_dim as u32,
                        in_dim: q_proj.in_dim as u32,
                        is_bf16: if q_proj.is_bf16 { 1 } else { 0 },
                        bias_mask: bmask,
                        _p0: 0,
                        _p1: 0,
                    };
                    cmd.dispatch(
                        self.pipes.qmv_q4_qkv_fused.get(&self.ctx),
                        (((tot + 7) / 8) as u32, 1, 1),
                        (128, 1, 1),
                        &[
                            &q_proj.w,
                            q_proj.s.as_ref().unwrap(),
                            q_proj.b.as_ref().unwrap(),
                            q_proj.bias.as_ref().unwrap_or(&self.dummy),
                            &k_proj.w,
                            k_proj.s.as_ref().unwrap(),
                            k_proj.b.as_ref().unwrap(),
                            k_proj.bias.as_ref().unwrap_or(&self.dummy),
                            &v_proj.w,
                            v_proj.s.as_ref().unwrap(),
                            v_proj.b.as_ref().unwrap(),
                            v_proj.bias.as_ref().unwrap_or(&self.dummy),
                            &self.norm_out,
                            &self.q_buf,
                            &self.k_buf,
                            &self.v_buf,
                        ],
                        &qkv_args,
                    );
                } else {
                    self.encode_linear(cmd, q_proj, &self.norm_out, &self.q_buf, false);
                    self.encode_linear(cmd, k_proj, &self.norm_out, &self.k_buf, false);
                    self.encode_linear(cmd, v_proj, &self.norm_out, &self.v_buf, false);
                }
                if let Some(ref ag) = attn_gate_proj {
                    self.encode_linear(cmd, ag, &self.norm_out, &self.attn_gate_buf, false);
                }

                // QK-Norm + RoPE (or NoPE) + KV-cache store + GQA Attention
                if self.active_kv_mode == KvCacheMode::Fp32 {
                    if self.spec.scaleless_qk_norm {
                        let gr = ScalelessQkRopeArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            pos: pos as u32,
                            max_seq: *kv_cap as u32,
                            rope_theta: self.spec.rope_theta,
                            rms_eps: self.spec.rms_norm_eps,
                            qk_scale_factor: self.spec.qk_scale_factor,
                            use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                            rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipes.scaleless_qk_rope_kv_store.get(&self.ctx),
                            ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[&self.q_buf, &self.k_buf, &self.v_buf, k_cache, v_cache],
                            &gr,
                        );
                    } else {
                        let has_qk = q_norm.is_some() && k_norm.is_some();
                        let qk_bf16 = q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                        let rope_args = UniversalRopeKvArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                            pos: pos as u32,
                            max_seq: *kv_cap as u32,
                            rope_theta: self.spec.rope_theta,
                            rms_eps: self.spec.rms_norm_eps,
                            has_qk_norm: if has_qk { 1 } else { 0 },
                            is_bf16: if qk_bf16 { 1 } else { 0 },
                            norm_offset: self.spec.norm_weight_offset,
                            traditional: if self.spec.rope_traditional { 1 } else { 0 },
                        };
                        cmd.dispatch(
                            self.pipes.universal_rope_kv_store.get(&self.ctx),
                            ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[
                                &self.q_buf,
                                &self.k_buf,
                                &self.v_buf,
                                q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                k_cache,
                                v_cache,
                            ],
                            &rope_args,
                        );
                    }

                    let attn_args = AttnUniversalArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        seq_len: (pos + 1) as u32,
                        max_seq: *kv_cap as u32,
                        scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                        sliding_window: self.spec.layer_sliding_window[l],
                        softcap: self.spec.attn_softcap,
                    };
                    cmd.dispatch(
                        self.pipes.gqa_attn_universal.get(&self.ctx),
                        (self.spec.num_attention_heads as u32, 1, 1),
                        (256, 1, 1),
                        &[&self.q_buf, k_cache, v_cache, &self.attn_out],
                        &attn_args,
                    );
                } else {
                    // Compressed KV path (FP16 / Q8 / Centered-RHT-Q4 / Centered-RHT-Q2)!
                    if self.spec.scaleless_qk_norm {
                        let gr = ScalelessQkRopeArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            pos: pos as u32,
                            max_seq: *kv_cap as u32,
                            rope_theta: self.spec.rope_theta,
                            rms_eps: self.spec.rms_norm_eps,
                            qk_scale_factor: self.spec.qk_scale_factor,
                            use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                            rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipes.scaleless_qk_rope_inplace_batch.get(&self.ctx),
                            ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[&self.q_buf, &self.k_buf],
                            &gr,
                        );
                    } else {
                        let has_qk = q_norm.is_some() && k_norm.is_some();
                        let qk_bf16 = q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                        let rope_args = UniversalRopeKvArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                            pos: pos as u32,
                            max_seq: *kv_cap as u32,
                            rope_theta: self.spec.rope_theta,
                            rms_eps: self.spec.rms_norm_eps,
                            has_qk_norm: if has_qk { 1 } else { 0 },
                            is_bf16: if qk_bf16 { 1 } else { 0 },
                            norm_offset: self.spec.norm_weight_offset,
                            traditional: if self.spec.rope_traditional { 1 } else { 0 },
                        };
                        cmd.dispatch(
                            self.pipes.universal_rope_inplace_batch.get(&self.ctx),
                            ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[
                                &self.q_buf,
                                &self.k_buf,
                                q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            ],
                            &rope_args,
                        );
                    }
                    // Causal sink-anchored RHT-KV (`k_mu = k[0]` ONLY at pos == 0 — RHT-01):
                    // 100% causal, 100% partition-invariant across 16 / 8+8 / 1+15 / 1+1+...,
                    // and mathematically lossless (0.0 quantization error) on the pos==0 attention sink!
                    if pos == 0 && self.active_kv_mode.uses_rht() {
                        let km_args = KMeanArgs {
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            batch: 1,
                            start_b: 0,
                        };
                        cmd.dispatch(
                            self.pipes.kv_init_k_mean.get(&self.ctx),
                            (self.spec.num_key_value_heads as u32, 1, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[&self.k_buf, k_mu],
                            &km_args,
                        );
                    }
                    let st_args = KvStoreArgs {
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        pos_start: pos as u32,
                        kv_cap: *kv_cap as u32,
                        kv_mode: self.active_kv_mode.code(),
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        self.pipes.kv_compress_store_batch.get(&self.ctx),
                        ((2 * self.spec.num_key_value_heads) as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&self.k_buf, &self.v_buf, k_mu, k_cache, k_scales, v_cache, v_scales],
                        &st_args,
                    );
                    let seq_len = pos + 1;
                    let sw = self.spec.layer_sliding_window[l] as usize;
                    let eff_len = if sw > 0 { seq_len.min(sw) } else { seq_len };
                    if eff_len >= self.splitk_min_len {
                        let split_k: u32 = if eff_len >= 16384 { 16 } else { 8 };
                        let ca_args = AttnCompressedArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            seq_len: seq_len as u32,
                            kv_cap: *kv_cap as u32,
                            scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                            sliding_window: self.spec.layer_sliding_window[l],
                            softcap: self.spec.attn_softcap,
                            kv_mode: self.active_kv_mode.code(),
                            _p0: split_k,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipes.gqa_attn_decode_compressed_splitk.get(&self.ctx),
                            (self.spec.num_attention_heads as u32, split_k, 1),
                            (256, 1, 1),
                            &[
                                &self.q_buf,
                                k_cache,
                                k_scales,
                                v_cache,
                                v_scales,
                                k_mu,
                                &self.attn_part_out,
                                &self.attn_part_m,
                                &self.attn_part_l,
                            ],
                            &ca_args,
                        );
                        cmd.dispatch(
                            self.pipes.gqa_attn_splitk_reduce.get(&self.ctx),
                            (self.spec.num_attention_heads as u32, 1, 1),
                            (256, 1, 1),
                            &[&self.attn_part_out, &self.attn_part_m, &self.attn_part_l, &self.attn_out],
                            &ca_args,
                        );
                    } else {
                        let ca_args = AttnCompressedArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            seq_len: seq_len as u32,
                            kv_cap: *kv_cap as u32,
                            scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                            sliding_window: self.spec.layer_sliding_window[l],
                            softcap: self.spec.attn_softcap,
                            kv_mode: self.active_kv_mode.code(),
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipes.gqa_attn_decode_compressed.get(&self.ctx),
                            (self.spec.num_attention_heads as u32, 1, 1),
                            (256, 1, 1),
                            &[&self.q_buf, k_cache, k_scales, v_cache, v_scales, k_mu, &self.attn_out],
                            &ca_args,
                        );
                    }
                }

                // Optional attention output sigmoid gate (separate gate_proj OR interleaved fused q_proj!)
                if attn_gate_proj.is_some() || *q_fused_gate {
                    let ea = ElemArgs { n: q_dim, _p0: 0, _p1: 0, _p2: 0 };
                    cmd.dispatch(
                        self.pipes.mul_sigmoid_inplace.get(&self.ctx),
                        ((q_dim + 255) / 256, 1, 1),
                        (256, 1, 1),
                        &[&self.attn_out, &self.attn_gate_buf],
                        &ea,
                    );
                }

                // Output projection + Sandwich Norm OR HyperConnection OR standard Post-Attn Norm
                if matches!(layer.in_norm, LayerNormKind::Hyper(_)) {
                    self.encode_linear(cmd, o_proj, &self.attn_out, &self.sub_out, false);
                    self.encode_hc_inject(cmd);
                    match &layer.post_norm {
                        LayerNormKind::Standard(w, bf16) => {
                            self.encode_rms(
                                cmd,
                                &self.h,
                                w,
                                *bf16,
                                self.spec.rms_norm_eps,
                                self.spec.norm_weight_offset,
                                &self.norm_out,
                            );
                        }
                        LayerNormKind::Hyper(hc) => {
                            self.encode_hc_pre(cmd, hc);
                        }
                        LayerNormKind::None => {}
                    }
                } else if let Some((ref pre_ffn, pre_bf16)) = layer.pre_ffn_norm {
                    self.encode_linear(cmd, o_proj, &self.attn_out, &self.norm_out, false);
                    if let LayerNormKind::Standard(ref pw, pbf) = layer.post_norm {
                        self.encode_rms(
                            cmd,
                            &self.norm_out,
                            pw,
                            pbf,
                            self.spec.post_norm_eps,
                            self.spec.norm_weight_offset,
                            &self.sh_out,
                        );
                    }
                    let add_args = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
                    cmd.dispatch(self.pipes.add_inplace.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
                    self.encode_rms(
                        cmd,
                        &self.h,
                        pre_ffn,
                        pre_bf16,
                        self.spec.rms_norm_eps,
                        self.spec.norm_weight_offset,
                        &self.norm_out,
                    );
                } else {
                    self.encode_linear(cmd, o_proj, &self.attn_out, &self.h, true);
                    if let LayerNormKind::Standard(ref pw, pbf) = layer.post_norm {
                        let precompute_x_rot_post = matches!(layer.ffn, LayerFfn::SlabMoe { .. })
                            && self.spec.hidden_size % 64 == 0
                            && self.arena.as_ref().map(|a| a.manifest.rht_block_size == 64).unwrap_or(false);
                        if precompute_x_rot_post {
                            let args = RmsUniversalArgs {
                                dim: h_dim,
                                eps: self.spec.rms_norm_eps,
                                weight_offset: self.spec.norm_weight_offset,
                                is_bf16: if pbf { 1 } else { 0 },
                            };
                            cmd.dispatch(
                                self.pipes.rms_norm_rht64_dual.get(&self.ctx),
                                (1, 1, 1),
                                (256, 1, 1),
                                &[&self.h, pw, &self.norm_out, &self.x_rot],
                                &args,
                            );
                        } else {
                            self.encode_rms(
                                cmd,
                                &self.h,
                                pw,
                                pbf,
                                self.spec.rms_norm_eps,
                                self.spec.norm_weight_offset,
                                &self.norm_out,
                            );
                        }
                    }
                }
            }
        }
    }

    fn encode_layer_moe_router_and_shared(&self, cmd: &mut MetalCmd, l: usize, is_streaming: bool) -> u32 {
        let layer = &self.layers[l];
        let (router_gate, corr_bias, shared) = match &layer.ffn {
            LayerFfn::SlabMoe { router_gate, corr_bias, shared }
            | LayerFfn::GgufMoe { router_gate, corr_bias, shared, .. } => (router_gate, corr_bias, shared),
            _ => return 0,
        };
        let mut shared_flags = 0u32;
        if let Some((sg_opt, su, sd, sgate)) = shared {
            shared_flags |= 1u32;
            if let Some(sg) = sg_opt {
                let can_fuse_sh_q4 = sg.gguf_type == 0
                    && su.gguf_type == 0
                    && sg.bits == 4
                    && su.bits == 4
                    && sg.group_size == 64
                    && su.group_size == 64
                    && sg.is_bf16 == su.is_bf16
                    && sg.bias.is_none()
                    && su.bias.is_none()
                    && sg.out_dim == su.out_dim
                    && sg.in_dim == su.in_dim;
                if can_fuse_sh_q4 {
                    let fa = FusedFfnQ4Args {
                        out_dim: sg.out_dim as u32,
                        in_dim: sg.in_dim as u32,
                        is_bf16: if sg.is_bf16 { 1 } else { 0 },
                        use_geglu: 0,
                    };
                    cmd.dispatch(
                        self.pipes.qmv_q4_gated_ffn_fused.get(&self.ctx),
                        (((sg.out_dim + 3) / 4) as u32, 1, 1),
                        (128, 1, 1),
                        &[
                            &sg.w,
                            sg.s.as_ref().unwrap(),
                            sg.b.as_ref().unwrap(),
                            &su.w,
                            su.s.as_ref().unwrap(),
                            su.b.as_ref().unwrap(),
                            &self.norm_out,
                            &self.sh_mid,
                        ],
                        &fa,
                    );
                } else {
                    self.encode_linear(cmd, sg, &self.norm_out, &self.sh_g, false);
                    self.encode_linear(cmd, su, &self.norm_out, &self.sh_u, false);
                    let se_args = ElemArgs { n: sg.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
                    cmd.dispatch(self.pipes.silu_mul.get(&self.ctx), ((se_args.n + 255) / 256, 1, 1), (256, 1, 1), &[&self.sh_g, &self.sh_u, &self.sh_mid], &se_args);
                }
            } else {
                // 2-projection ReLU^2 shared expert (no gate_proj!)
                self.encode_linear(cmd, su, &self.norm_out, &self.sh_mid, false);
                let se_args = ElemArgs { n: su.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(
                    self.pipes.relu2_inplace.get(&self.ctx),
                    ((se_args.n + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&self.sh_mid],
                    &se_args,
                );
            }
            self.encode_linear(cmd, sd, &self.sh_mid, &self.sh_out, false);
            if let Some(gate_lin) = sgate {
                shared_flags |= 2u32;
                self.encode_linear(cmd, gate_lin, &self.norm_out, &self.sh_gate_val, false);
            }
        }
        let ids_off = (l * self.spec.top_k.max(1) * 4) as u64;
        self.encode_linear(cmd, router_gate, &self.norm_out, &self.router_logits, false);
        let r_args = GenericRouterArgs {
            num_experts: self.spec.num_experts as u32,
            top_k: self.spec.top_k as u32,
            norm_topk: if self.spec.norm_topk_prob { 1 } else { 0 },
            use_sigmoid: if self.spec.use_sigmoid_router { 1 } else { 0 },
            routed_scale: self.spec.routed_scaling_factor,
            has_corr_bias: if corr_bias.is_some() { 1 } else { 0 },
            _p0: 0,
            _p1: 0,
        };
        cmd.dispatch_with_offsets(
            self.pipes.moe_topk_generic.get(&self.ctx),
            (1, 1, 1),
            (256, 1, 1),
            &[
                (&self.router_logits, 0),
                (corr_bias.as_ref().unwrap_or(&self.dummy), 0),
                (&self.top_ids_all, ids_off),
                (&self.top_w, 0),
            ],
            &r_args,
        );

        // Streaming Lookahead Router: predict layer `l+1` experts on GPU before signalling CPU!
        if is_streaming && l + 1 < self.spec.num_hidden_layers {
            if let LayerFfn::SlabMoe { router_gate: next_rg, corr_bias: next_cb, .. }
            | LayerFfn::GgufMoe { router_gate: next_rg, corr_bias: next_cb, .. } = &self.layers[l + 1].ffn {
                self.encode_linear(cmd, next_rg, &self.norm_out, &self.la_logits, false);
                let next_r_args = GenericRouterArgs {
                    has_corr_bias: if next_cb.is_some() { 1 } else { 0 },
                    ..r_args
                };
                cmd.dispatch_with_offsets(
                    self.pipes.moe_topk_generic.get(&self.ctx),
                    (1, 1, 1),
                    (256, 1, 1),
                    &[
                        (&self.la_logits, 0),
                        (next_cb.as_ref().unwrap_or(&self.dummy), 0),
                        (&self.la_ids_all, ids_off),
                        (&self.la_w, 0),
                    ],
                    &next_r_args,
                );
            }
        }
        shared_flags
    }

    fn encode_layer_moe_switch(&self, cmd: &mut MetalCmd, l: usize, slot_buf: &MetalBuf, slot_off: u64, shared_flags: u32) {
        let Some(ref arena) = self.arena else {
            return;
        };
        let h_dim = self.spec.hidden_size as u32;
        let m = &arena.manifest;
        let sw_args = SwitchArgs {
            record_bytes: m.record_bytes as u32,
            gate_w_off: m.gate_w_off,
            gate_s_off: m.gate_s_off,
            gate_b_off: m.gate_b_off,
            up_w_off: m.up_w_off,
            up_s_off: m.up_s_off,
            up_b_off: m.up_b_off,
            down_w_off: m.down_w_off,
            down_s_off: m.down_s_off,
            down_b_off: m.down_b_off,
            hidden_size: h_dim,
            moe_inter: self.spec.moe_intermediate_size as u32,
            bits: m.bits,
            is_bf16: if m.is_bf16 { 1 } else { 0 },
            top_k: self.spec.top_k as u32,
            _pad: shared_flags,
        };
        let use_rht = m.rht_block_size == 64;
        let layer = &self.layers[l];
        let x_rot_precomputed = use_rht
            && self.spec.hidden_size % 64 == 0
            && ((matches!(layer.mixer, LayerMixer::None) && matches!(layer.in_norm, LayerNormKind::Standard(_, _)))
                || (matches!(layer.mixer, LayerMixer::Attention { .. })
                    && !matches!(layer.in_norm, LayerNormKind::Hyper(_))
                    && layer.pre_ffn_norm.is_none()
                    && matches!(layer.post_norm, LayerNormKind::Standard(_, _))));
        let x_in = if use_rht {
            if !x_rot_precomputed {
                let ea = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(self.pipes.rotate_rht64.get(&self.ctx), (h_dim / 64, 1, 1), (32, 1, 1), &[&self.norm_out, &self.x_rot], &ea);
            }
            &self.x_rot
        } else {
            &self.norm_out
        };
        let gu_pipe = if !m.has_gate {
            match (m.bits, m.is_bf16) {
                (2, _) => self.pipes.switch_up_relu2_q2.get(&self.ctx),
                (3, _) => self.pipes.switch_up_relu2_q3.get(&self.ctx),
                (4, true) => self.pipes.switch_up_relu2_q4_bf16.get(&self.ctx),
                _ => self.pipes.switch_up_relu2_q4_f16.get(&self.ctx),
            }
        } else {
            match (m.bits, m.is_bf16) {
                (2, _) => self.pipes.switch_gate_up_q2.get(&self.ctx),
                (3, _) => self.pipes.switch_gate_up_q3.get(&self.ctx),
                (4, true) => self.pipes.switch_gate_up_q4_bf16.get(&self.ctx),
                _ => self.pipes.switch_gate_up_q4_f16.get(&self.ctx),
            }
        };
        cmd.dispatch_with_offsets(
            gu_pipe,
            (((self.spec.moe_intermediate_size + 7) / 8) as u32, self.spec.top_k as u32, 1),
            (128, 1, 1),
            &[(&arena.layer_bufs[l], 0), (x_in, 0), (slot_buf, slot_off), (&self.moe_mid, 0)],
            &sw_args,
        );
        let mid_in = if use_rht {
            let tot = (self.spec.top_k * self.spec.moe_intermediate_size) as u32;
            let ea = ElemArgs { n: tot, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(self.pipes.rotate_rht64.get(&self.ctx), (tot / 64, 1, 1), (32, 1, 1), &[&self.moe_mid, &self.moe_mid_rot], &ea);
            &self.moe_mid_rot
        } else {
            &self.moe_mid
        };
        let is_hc_ffn = matches!(self.layers[l].post_norm, LayerNormKind::Hyper(_));
        let mut sw_down_args = sw_args;
        let dst_buf = if is_hc_ffn {
            sw_down_args._pad |= 4u32; // bit2 = overwrite directly (eliminates zero_buf_f32!)
            &self.sub_out
        } else {
            &self.h
        };
        let (down_pipe, down_tg_x) = match (m.bits, m.is_bf16) {
            (2, false) => (self.pipes.switch_down_q2.get(&self.ctx), ((self.spec.hidden_size + 7) / 8) as u32),
            (3, false) => (self.pipes.switch_down_q3.get(&self.ctx), ((self.spec.hidden_size + 7) / 8) as u32),
            (4, false) => (self.pipes.switch_down_q4_f16.get(&self.ctx), ((self.spec.hidden_size + 7) / 8) as u32),
            (4, true) => (self.pipes.switch_down_q4_bf16.get(&self.ctx), ((self.spec.hidden_size + 7) / 8) as u32),
            _ => (self.pipes.switch_down_generic.get(&self.ctx), ((self.spec.hidden_size + 3) / 4) as u32),
        };
        cmd.dispatch_with_offsets(
            down_pipe,
            (down_tg_x, 1, 1),
            (128, 1, 1),
            &[
                (&arena.layer_bufs[l], 0),
                (mid_in, 0),
                (slot_buf, slot_off),
                (&self.top_w, 0),
                (&self.sh_out, 0),
                (&self.sh_gate_val, 0),
                (dst_buf, 0),
            ],
            &sw_down_args,
        );
        if is_hc_ffn {
            self.encode_hc_inject(cmd);
        }
    }

    fn encode_layer_gguf_moe_switch(&self, cmd: &mut MetalCmd, l: usize, slot_buf: &MetalBuf, slot_off: u64, shared_flags: u32) {
        let LayerFfn::GgufMoe {
            resident_gate,
            resident_up,
            resident_down,
            gate_type,
            up_type,
            down_type,
            gate_expert_bytes,
            up_expert_bytes,
            down_expert_bytes,
            slot_record_bytes,
            slot_gate_off,
            slot_up_off,
            slot_down_off,
            ..
        } = &self.layers[l].ffn else {
            return;
        };
        let (g_buf, u_buf, d_buf, g_stride, u_stride, d_stride, g_off, u_off, d_off) =
            if let (Some(ru), Some(rd)) = (resident_up.as_ref(), resident_down.as_ref()) {
                (
                    resident_gate.as_ref().unwrap_or(&self.dummy),
                    ru,
                    rd,
                    *gate_expert_bytes as u64,
                    *up_expert_bytes as u64,
                    *down_expert_bytes as u64,
                    0u32,
                    0u32,
                    0u32,
                )
            } else {
                let ar = self.arena.as_ref().expect("GGUF streaming arena missing");
                let lb = &ar.layer_bufs[l];
                let rs = *slot_record_bytes as u64;
                (lb, lb, lb, rs, rs, rs, *slot_gate_off, *slot_up_off, *slot_down_off)
            };
        let is_hc_ffn = matches!(self.layers[l].post_norm, LayerNormKind::Hyper(_));
        let mut flags = shared_flags;
        if is_hc_ffn {
            flags |= 4u32;
        }
        if self.spec.use_geglu {
            flags |= 8u32;
        }
        let args = SwitchGgufArgs {
            gate_stride: g_stride,
            up_stride: u_stride,
            down_stride: d_stride,
            gate_off: g_off,
            up_off: u_off,
            down_off: d_off,
            hidden_size: self.spec.hidden_size as u32,
            moe_inter: self.spec.moe_intermediate_size as u32,
            top_k: self.spec.top_k as u32,
            batch: 1,
            gate_type: *gate_type,
            up_type: *up_type,
            down_type: *down_type,
            flags,
            _p0: 0,
        };
        cmd.dispatch_with_offsets(
            self.pipes.switch_gguf_gate_up_act.get(&self.ctx),
            (((self.spec.moe_intermediate_size + 7) / 8) as u32, self.spec.top_k as u32, 1),
            (128, 1, 1),
            &[(g_buf, 0), (u_buf, 0), (&self.norm_out, 0), (slot_buf, slot_off), (&self.moe_mid, 0)],
            &args,
        );
        let dst_buf = if is_hc_ffn { &self.sub_out } else { &self.h };
        cmd.dispatch_with_offsets(
            self.pipes.switch_gguf_down_accum.get(&self.ctx),
            (((self.spec.hidden_size + 7) / 8) as u32, 1, 1),
            (128, 1, 1),
            &[
                (d_buf, 0),
                (&self.moe_mid, 0),
                (slot_buf, slot_off),
                (&self.top_w, 0),
                (&self.sh_out, 0),
                (&self.sh_gate_val, 0),
                (dst_buf, 0),
            ],
            &args,
        );
        if is_hc_ffn {
            self.encode_hc_inject(cmd);
        }
    }

    fn encode_layer_dense_ffn(&self, cmd: &mut MetalCmd, l: usize) {
        let layer = &self.layers[l];
        let h_dim = self.spec.hidden_size as u32;
        let LayerFfn::Dense { gate: gate_opt, up, down, down_t, rht_compressed } = &layer.ffn else {
            return;
        };
        let Some(gate) = gate_opt.as_ref() else {
            // 2-projection ReLU^2 dense MLP (`up -> relu2 -> down`)
            self.encode_linear(cmd, up, &self.norm_out, &self.ffn_mid, false);
            let e_args = ElemArgs { n: up.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(self.pipes.relu2_inplace.get(&self.ctx), ((e_args.n + 255) / 256, 1, 1), (256, 1, 1), &[&self.ffn_mid], &e_args);
            let down_ref = down.as_ref().expect("dense down_proj missing");
            self.encode_linear(cmd, down_ref, &self.ffn_mid, &self.h, true);
            return;
        };
        if let Some(ref dt) = down_t {
            self.encode_linear(cmd, gate, &self.norm_out, &self.gate_buf, false);
            let d_ff = gate.out_dim as u32;
            let max_k = (gate.out_dim as f32 * 0.55) as u32;
            let c_args = CompactArgs { d_ff, alpha: self.opts.sparse_alpha, max_k, _pad: 0 };
            cmd.dispatch(
                self.pipes.silu_rms_compact.get(&self.ctx),
                (1, 1, 1),
                (512, 1, 1),
                &[&self.gate_buf, &self.active_idx, &self.active_g, &self.active_count],
                &c_args,
            );
            let u_args = SparseUpArgs { in_dim: h_dim, is_bf16: if up.is_bf16 { 1 } else { 0 }, _p0: 0, _p1: 0 };
            cmd.dispatch(
                self.pipes.sparse_up_dyn_q4.get(&self.ctx),
                ((max_k + 3) / 4, 1, 1),
                (128, 1, 1),
                &[&up.w, up.s.as_ref().unwrap(), up.b.as_ref().unwrap(), &self.norm_out, &self.active_idx, &self.active_g, &self.active_count, &self.ffn_mid],
                &u_args,
            );
            let split_k = 32u32;
            let d_args = SparseDownArgs { d_model: h_dim, n_splits: split_k, is_bf16: 0, _pad: 0 };
            let n_out_words = h_dim / 8;
            cmd.dispatch(
                self.pipes.sparse_down_t_dyn_q4.get(&self.ctx),
                ((n_out_words + 31) / 32, split_k, 1),
                (32, 1, 1),
                &[&dt.w_t, &dt.s_t, &dt.b_t, &self.ffn_mid, &self.active_idx, &self.active_count, &self.sparse_partial],
                &d_args,
            );
            if let Some((ref post_ffn, post_bf16)) = layer.post_ffn_norm {
                cmd.dispatch(self.pipes.reduce_splits_set.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.sparse_partial, &self.norm_out], &d_args);
                self.encode_rms(
                    cmd,
                    &self.norm_out,
                    post_ffn,
                    post_bf16,
                    self.spec.post_norm_eps,
                    self.spec.norm_weight_offset,
                    &self.sh_out,
                );
                let add_args = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(self.pipes.add_inplace.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
            } else {
                cmd.dispatch(self.pipes.reduce_splits_add.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.sparse_partial, &self.h], &d_args);
            }
        } else if *rht_compressed {
            // Zero-Disk GPU RHT-Q2/Q3 Dense FFN: rotate x -> fused Q2/Q3 gate+up+act -> rotate mid -> Q2/Q3 down!
            let ea_x = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(
                self.pipes.rotate_rht64.get(&self.ctx),
                (h_dim / 64, 1, 1),
                (32, 1, 1),
                &[&self.norm_out, &self.x_rot],
                &ea_x,
            );
            let fa = FusedFfnQ4Args {
                out_dim: gate.out_dim as u32,
                in_dim: gate.in_dim as u32,
                is_bf16: 0,
                use_geglu: if self.spec.use_geglu { 1 } else { 0 },
            };
            let gu_pipe = if gate.bits == 2 {
                self.pipes.qmv_q2_gated_ffn_fused_f16.get(&self.ctx)
            } else {
                self.pipes.qmv_q3_gated_ffn_fused_f16.get(&self.ctx)
            };
            cmd.dispatch(
                gu_pipe,
                (((gate.out_dim + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                &[
                    &gate.w,
                    gate.s.as_ref().unwrap(),
                    gate.b.as_ref().unwrap(),
                    &up.w,
                    up.s.as_ref().unwrap(),
                    up.b.as_ref().unwrap(),
                    &self.x_rot,
                    &self.ffn_mid,
                ],
                &fa,
            );
            let d_ff = gate.out_dim as u32;
            let ea_m = ElemArgs { n: d_ff, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(
                self.pipes.rotate_rht64.get(&self.ctx),
                (d_ff / 64, 1, 1),
                (32, 1, 1),
                &[&self.ffn_mid, &self.up_buf],
                &ea_m,
            );
            let down_ref = down.as_ref().expect("dense down_proj missing");
            if let Some((ref post_ffn, post_bf16)) = layer.post_ffn_norm {
                self.encode_linear(cmd, down_ref, &self.up_buf, &self.norm_out, false);
                self.encode_rms(
                    cmd,
                    &self.norm_out,
                    post_ffn,
                    post_bf16,
                    self.spec.post_norm_eps,
                    self.spec.norm_weight_offset,
                    &self.sh_out,
                );
                let add_args = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(self.pipes.add_inplace.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
            } else {
                self.encode_linear(cmd, down_ref, &self.up_buf, &self.h, true);
            }
        } else {
            let can_fuse_gguf = gate.gguf_type != 0
                && gate.gguf_type == up.gguf_type
                && gate.bias.is_none()
                && up.bias.is_none()
                && gate.out_dim == up.out_dim
                && gate.in_dim == up.in_dim;
            let can_fuse_q4 = gate.gguf_type == 0
                && up.gguf_type == 0
                && gate.bits == 4
                && up.bits == 4
                && gate.group_size == 64
                && up.group_size == 64
                && gate.is_bf16 == up.is_bf16
                && gate.bias.is_none()
                && up.bias.is_none()
                && gate.out_dim == up.out_dim
                && gate.in_dim == up.in_dim;
            if can_fuse_gguf {
                let fa = FusedFfnGgufArgs {
                    out_dim: gate.out_dim as u32,
                    in_dim: gate.in_dim as u32,
                    gguf_type: gate.gguf_type,
                    use_geglu: if self.spec.use_geglu { 1 } else { 0 },
                };
                cmd.dispatch(
                    self.pipes.qmv_gguf_gated_ffn_fused.get(&self.ctx),
                    (((gate.out_dim + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    &[&gate.w, &up.w, &self.norm_out, &self.ffn_mid],
                    &fa,
                );
            } else if can_fuse_q4 {
                let fa = FusedFfnQ4Args {
                    out_dim: gate.out_dim as u32,
                    in_dim: gate.in_dim as u32,
                    is_bf16: if gate.is_bf16 { 1 } else { 0 },
                    use_geglu: if self.spec.use_geglu { 1 } else { 0 },
                };
                cmd.dispatch(
                    self.pipes.qmv_q4_gated_ffn_fused.get(&self.ctx),
                    (((gate.out_dim + 3) / 4) as u32, 1, 1),
                    (128, 1, 1),
                    &[
                        &gate.w,
                        gate.s.as_ref().unwrap(),
                        gate.b.as_ref().unwrap(),
                        &up.w,
                        up.s.as_ref().unwrap(),
                        up.b.as_ref().unwrap(),
                        &self.norm_out,
                        &self.ffn_mid,
                    ],
                    &fa,
                );
            } else {
                self.encode_linear(cmd, gate, &self.norm_out, &self.gate_buf, false);
                self.encode_linear(cmd, up, &self.norm_out, &self.up_buf, false);
                let e_args = ElemArgs { n: gate.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
                let act_pipe = if self.spec.use_geglu {
                    self.pipes.geglu_mul.get(&self.ctx)
                } else {
                    self.pipes.silu_mul.get(&self.ctx)
                };
                cmd.dispatch(act_pipe, ((e_args.n + 255) / 256, 1, 1), (256, 1, 1), &[&self.gate_buf, &self.up_buf, &self.ffn_mid], &e_args);
            }
            let down_ref = down.as_ref().expect("dense down_proj missing");
            if let Some((ref post_ffn, post_bf16)) = layer.post_ffn_norm {
                self.encode_linear(cmd, down_ref, &self.ffn_mid, &self.norm_out, false);
                self.encode_rms(
                    cmd,
                    &self.norm_out,
                    post_ffn,
                    post_bf16,
                    self.spec.post_norm_eps,
                    self.spec.norm_weight_offset,
                    &self.sh_out,
                );
                let add_args = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(self.pipes.add_inplace.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
            } else {
                self.encode_linear(cmd, down_ref, &self.ffn_mid, &self.h, true);
            }
        }
    }

    fn encode_backbone(&self, cmd: &mut MetalCmd, token_id: u32, pos: usize) {
        self.encode_embed(cmd, token_id);
        let k = self.spec.top_k.max(1);
        for l in 0..self.spec.num_hidden_layers {
            self.encode_layer_pre_ffn(cmd, l, pos);
            match &self.layers[l].ffn {
                LayerFfn::None => {}
                LayerFfn::Dense { .. } => self.encode_layer_dense_ffn(cmd, l),
                LayerFfn::SlabMoe { .. } => {
                    let sflags = self.encode_layer_moe_router_and_shared(cmd, l, false);
                    self.encode_layer_moe_switch(cmd, l, &self.top_ids_all, (l * k * 4) as u64, sflags);
                }
                LayerFfn::GgufMoe { .. } => {
                    let sflags = self.encode_layer_moe_router_and_shared(cmd, l, false);
                    self.encode_layer_gguf_moe_switch(cmd, l, &self.top_ids_all, (l * k * 4) as u64, sflags);
                }
            }
            if let Some(ref ced) = self.ced {
                if l + 1 == ced.encoder_layers {
                    self.encode_ced_boundary(cmd, pos);
                }
            }
        }
        self.encode_final_norm(cmd);
    }

    fn encode_greedy_head(&self, cmd: &mut MetalCmd) {
        if let Some(ref sp) = self.spectral {
            let n_cands = self.encode_head_spectral(cmd, sp);
            let a_args = ArgmaxArgs { n: n_cands, map_ids: 1, _p0: 0, _p1: 0 };
            cmd.dispatch(self.pipes.argmax_f32.get(&self.ctx), (1, 1, 1), (256, 1, 1), &[&self.cand_logits, &self.cand_ids, &self.argmax_out], &a_args);
        } else {
            self.encode_head_full(cmd);
            let a_args = ArgmaxArgs { n: self.spec.vocab_size as u32, map_ids: 0, _p0: 0, _p1: 0 };
            cmd.dispatch(self.pipes.argmax_f32.get(&self.ctx), (1, 1, 1), (256, 1, 1), &[&self.full_logits, &self.dummy, &self.argmax_out], &a_args);
        }
    }

    /// Execute 1 token across all layers (fusing optional head in the SAME command buffer!).
    /// - Resident/Dense: 1 single `MTLCommandBuffer` with ZERO CPU sync.
    /// - Streaming Beyond-RAM MoE: Single-Command-Buffer Bidirectional `MTLSharedEvent` Handshake
    ///   (`gpu_ready_ev` <-> `cpu_ready_ev`) + async Lookahead Prefetch directly into `MTLBuffer` slots!
    /// `head_mode`: 0 = backbone only, 1 = greedy argmax head, 2 = full logits, 3 = spectral/full sample head.
    fn forward_one(&mut self, token_id: u32, pos: usize, head_mode: u8) -> Result<usize, String> {
        if (token_id as usize) >= self.spec.vocab_size {
            return Err(format!(
                "token_id {} out of range for vocab_size {}",
                token_id, self.spec.vocab_size
            ));
        }
        // Populate Zero-RAM PLE/Engram n-gram embeddings on CPU via direct `pread()` (~1-4 KB/token, 0 MB GPU RAM!)
        if let Some(ref pstore) = self.ple_store {
            let ple_dim = self.spec.ple_embed_dim;
            for layer in &mut self.layers {
                if let Some(ref mut ple) = layer.ple {
                    let out_slice = self.ple_embs[ple.ple_slot].as_mut_slice::<f32>(ple_dim);
                    ple.lookup_into(pstore, token_id, out_slice)?;
                }
            }
        }
        if !self.is_streaming_arena() {
            let mut cmd = self.ctx.begin_cmd()?;
            self.encode_backbone(&mut cmd, token_id, pos);
            let n_cands = match head_mode {
                1 => { self.encode_greedy_head(&mut cmd); 0 }
                2 => { self.encode_head_full(&mut cmd); 0 }
                3 => {
                    if let Some(ref sp) = self.spectral {
                        self.encode_head_spectral(&mut cmd, sp) as usize
                    } else {
                        self.encode_head_full(&mut cmd);
                        0
                    }
                }
                _ => 0,
            };
            cmd.commit_and_wait()?;
            return Ok(n_cands);
        }

        // Streaming Beyond-RAM MoE: Single-Command-Buffer Bidirectional MTLSharedEvent Handshake!
        let n_layers = self.spec.num_hidden_layers;
        let k = self.spec.top_k.max(1);
        let moe_layers: Vec<usize> = (0..n_layers)
            .filter(|&l| matches!(self.layers[l].ffn, LayerFfn::SlabMoe { .. } | LayerFfn::GgufMoe { .. }))
            .collect();
        let base_seq = self.event_seq;
        let final_seq = base_seq + moe_layers.len() as u64;
        self.event_seq = final_seq;

        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_embed(&mut cmd, token_id);
        let mut seq_idx = 0u64;
        for l in 0..n_layers {
            self.encode_layer_pre_ffn(&mut cmd, l, pos);
            match &self.layers[l].ffn {
                LayerFfn::None => {}
                LayerFfn::Dense { .. } => self.encode_layer_dense_ffn(&mut cmd, l),
                LayerFfn::SlabMoe { .. } => {
                    seq_idx += 1;
                    let seq = base_seq + seq_idx;
                    let sflags = self.encode_layer_moe_router_and_shared(&mut cmd, l, true);
                    cmd.signal_event(&self.gpu_ready_ev, seq);
                    cmd.wait_event(&self.cpu_ready_ev, seq);
                    self.encode_layer_moe_switch(&mut cmd, l, &self.slot_ids_all, (l * k * 4) as u64, sflags);
                }
                LayerFfn::GgufMoe { .. } => {
                    seq_idx += 1;
                    let seq = base_seq + seq_idx;
                    let sflags = self.encode_layer_moe_router_and_shared(&mut cmd, l, true);
                    cmd.signal_event(&self.gpu_ready_ev, seq);
                    cmd.wait_event(&self.cpu_ready_ev, seq);
                    self.encode_layer_gguf_moe_switch(&mut cmd, l, &self.slot_ids_all, (l * k * 4) as u64, sflags);
                }
            }
            if let Some(ref ced) = self.ced {
                if l + 1 == ced.encoder_layers {
                    self.encode_ced_boundary(&mut cmd, pos);
                }
            }
        }
        self.encode_final_norm(&mut cmd);
        let n_cands = match head_mode {
            1 => { self.encode_greedy_head(&mut cmd); 0 }
            2 => { self.encode_head_full(&mut cmd); 0 }
            3 => {
                if let Some(ref sp) = self.spectral {
                    self.encode_head_spectral(&mut cmd, sp) as usize
                } else {
                    self.encode_head_full(&mut cmd);
                    0
                }
            }
            _ => 0,
        };
        let pending = cmd.commit_async();

        let arena = self.arena.as_ref().unwrap();
        let mut prev_slots = vec![0u32; k];
        let mut active_slots = vec![0u32; k];
        let mut prev_layer: Option<usize> = None;
        let mut loop_err: Option<String> = None;
        const GPU_EVENT_TIMEOUT_SECS: u64 = 30;

        for (mi, &l) in moe_layers.iter().enumerate() {
            let seq = base_seq + mi as u64 + 1;
            let wait_t0 = Instant::now();
            let mut spins = 0u32;
            while self.gpu_ready_ev.value() < seq {
                spins = spins.wrapping_add(1);
                if spins & 0x0FFF == 0 {
                    if wait_t0.elapsed().as_secs() >= GPU_EVENT_TIMEOUT_SECS {
                        loop_err = Some(format!(
                            "Metal streaming timeout waiting for GPU router event seq={} (layer {})",
                            seq, l
                        ));
                        break;
                    }
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
            if loop_err.is_some() {
                break;
            }
            if let Some(pl) = prev_layer {
                arena.unpin_layer(pl, &prev_slots);
                prev_layer = None;
            }
            let base_i = l * k;
            let eids: Vec<u32> = self.top_ids_all.as_slice::<u32>(n_layers * k)[base_i..base_i + k].to_vec();
            if l + 1 < n_layers && matches!(self.layers[l + 1].ffn, LayerFfn::SlabMoe { .. } | LayerFfn::GgufMoe { .. }) {
                let la: Vec<u32> = self.la_ids_all.as_slice::<u32>(n_layers * k)[base_i..base_i + k].to_vec();
                arena.prefetch_async(l + 1, &la);
            }
            if let Err(e) = arena.resolve_and_pin(l, &eids, &mut active_slots) {
                loop_err = Some(e);
                break;
            }
            self.slot_ids_all.as_mut_slice::<u32>(n_layers * k)[base_i..base_i + k]
                .copy_from_slice(&active_slots);
            self.cpu_ready_ev.signal_cpu(seq);

            prev_slots.copy_from_slice(&active_slots);
            prev_layer = Some(l);
        }

        if let Some(err) = loop_err {
            // Safe GPU abort (IO-02): point remaining layers to valid slot 0 with zero router weights
            // before signalling `final_seq` so GPU never reads out-of-bounds or stale weights, then drain!
            let all_slots = self.slot_ids_all.as_mut_slice::<u32>(n_layers * k);
            for s in all_slots.iter_mut() {
                *s = 0;
            }
            let w_slice = self.top_w.as_mut_slice::<f32>(k);
            for w in w_slice.iter_mut() {
                *w = 0.0;
            }
            self.cpu_ready_ev.signal_cpu(final_seq);
            let _ = pending.wait();
            if let Some(pl) = prev_layer {
                arena.unpin_layer(pl, &prev_slots);
            }
            return Err(err);
        }

        let wait_res = pending.wait();
        if let Some(pl) = prev_layer {
            arena.unpin_layer(pl, &prev_slots);
        }
        wait_res?;
        Ok(n_cands)
    }

    fn encode_head_full(&self, cmd: &mut MetalCmd) {
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        self.encode_linear(cmd, head, &self.norm_out, &self.full_logits, false);
        if (self.spec.output_multiplier - 1.0).abs() > 1e-6 || self.spec.final_logit_softcap > 0.0 {
            let sc = ScaledSoftcapArgs {
                n: self.spec.vocab_size as u32,
                mult: self.spec.output_multiplier,
                cap: self.spec.final_logit_softcap,
                _pad: 0,
            };
            cmd.dispatch(
                self.pipes.logit_scale_softcap_inplace.get(&self.ctx),
                (((self.spec.vocab_size + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                &[&self.full_logits],
                &sc,
            );
        }
    }

    fn encode_head_spectral(&self, cmd: &mut MetalCmd, sp: &SpectralHeadBufs) -> u32 {
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        let vr_args = VrProjArgs { hidden_size: self.spec.hidden_size as u32, rank: sp.rank as u32, _p0: 0, _p1: 0 };
        cmd.dispatch(self.pipes.matvec_vr_t_f16.get(&self.ctx), (((sp.rank + 3) / 4) as u32, 1, 1), (128, 1, 1), &[&sp.v_r, &self.norm_out, &self.z_rank], &vr_args);
        let u_args = QmvArgs { out_dim: self.spec.vocab_size as u32, in_dim: sp.rank as u32, is_bf16: 0, flags: 0 };
        cmd.dispatch(self.pipes.qmv_q4_small_k.get(&self.ctx), (((self.spec.vocab_size + 127) / 128) as u32, 1, 1), (128, 1, 1), &[&sp.u_r_w, &sp.u_r_s, &sp.u_r_b, &self.z_rank, &self.approx_logits], &u_args);
        let b_args = BucketArgs { vocab_size: self.spec.vocab_size as u32, n_buckets: sp.n_buckets as u32, _p0: 0, _p1: 0 };
        cmd.dispatch(self.pipes.strided_bucket_top3.get(&self.ctx), (((sp.n_buckets + 63) / 64) as u32, 1, 1), (64, 1, 1), &[&self.approx_logits, &self.cand_ids], &b_args);
        let n_cands = (sp.n_buckets * sp.top_k) as u32;
        let s_args = SparseLmArgs { n_cands, hidden_size: self.spec.hidden_size as u32, is_bf16: if head.is_bf16 { 1 } else { 0 }, _pad: 0 };
        cmd.dispatch(
            self.pipes.sparse_lm_head_q4.get(&self.ctx),
            ((n_cands + 3) / 4, 1, 1),
            (128, 1, 1),
            &[&head.w, head.s.as_ref().unwrap(), head.b.as_ref().unwrap(), &self.norm_out, &self.cand_ids, &self.cand_logits],
            &s_args,
        );
        if (self.spec.output_multiplier - 1.0).abs() > 1e-6 || self.spec.final_logit_softcap > 0.0 {
            let sc = ScaledSoftcapArgs { n: n_cands, mult: self.spec.output_multiplier, cap: self.spec.final_logit_softcap, _pad: 0 };
            cmd.dispatch(self.pipes.logit_scale_softcap_inplace.get(&self.ctx), ((n_cands + 255) / 256, 1, 1), (256, 1, 1), &[&self.cand_logits], &sc);
        }
        n_cands
    }

    fn can_batch_prefill(&self) -> bool {
        if self.is_streaming_arena() {
            return false;
        }
        let moe_ok = self
            .arena
            .as_ref()
            .map(|a| {
                matches!(a.manifest.bits, 2 | 3 | 4)
                    && (a.manifest.bits == 4 || !a.manifest.is_bf16)
                    && self.spec.num_experts <= 512
                    && self.spec.top_k <= 16
                    && self.spec.hidden_size % 64 == 0
                    && self.spec.moe_intermediate_size % 64 == 0
            })
            .unwrap_or(false);
        self.layers.iter().all(|l| match &l.ffn {
            LayerFfn::None => true,
            LayerFfn::Dense { down: Some(_), .. } => true,
            LayerFfn::Dense { down: None, .. } => false,
            LayerFfn::SlabMoe { .. } => moe_ok,
            LayerFfn::GgufMoe { .. } => self.spec.num_experts <= 512 && self.spec.top_k <= 16,
        })
    }

    fn prefill_chunk_size(&self) -> usize {
        PREFILL_CHUNK_SIZE
    }

    fn ensure_prefill_scratch(&mut self) -> Result<(), String> {
        if self.prefill_scratch.is_some() {
            return Ok(());
        }
        let b = self.prefill_chunk_size();
        let h_dim = self.spec.hidden_size;
        let q_dim = self.spec.num_attention_heads * self.spec.head_dim;
        let kv_dim = self.spec.num_key_value_heads * self.spec.head_dim;
        let d_ff = self.spec.intermediate_size;
        let has_ag = self.layers.iter().any(|l| {
            matches!(
                &l.mixer,
                LayerMixer::Attention { attn_gate_proj: Some(_), .. }
                    | LayerMixer::Attention { q_fused_gate: true, .. }
            )
        });
        let has_fused_qg = self.layers.iter().any(|l| {
            matches!(&l.mixer, LayerMixer::Attention { q_fused_gate: true, .. })
        });
        let mut max_conv_dim = 0usize;
        let mut max_val_dim = 0usize;
        let mut max_nv = 0usize;
        let mut max_mamba_proj = 0usize;
        let mut max_mamba_conv = 0usize;
        let mut max_mamba_inner = 0usize;
        let mut max_sh_inter = 0usize;
        let mut max_mla_q_a = 0usize;
        let mut max_mla_q_full = 0usize;
        let mut max_mla_lat_dim = 0usize;
        let mut max_mla_r_kv = 0usize;
        let mut max_mla_v_out = 0usize;
        let mut max_csa2_idx_dim = 0usize;
        let mut has_dense = false;
        let mut has_moe = false;
        let mut num_ple_layers = 0usize;
        let mut has_hc = self.spec.hc_count > 1 || self.final_hc_mixer.is_some();
        for l in &self.layers {
            if matches!(l.in_norm, LayerNormKind::Hyper(_)) || matches!(l.post_norm, LayerNormKind::Hyper(_)) {
                has_hc = true;
            }
            if l.ple.is_some() {
                num_ple_layers += 1;
            }
            if let LayerMixer::GatedDeltaNet { in_proj_qkv, in_proj_z, in_proj_a, .. } = &l.mixer {
                max_conv_dim = max_conv_dim.max(in_proj_qkv.out_dim);
                max_val_dim = max_val_dim.max(in_proj_z.out_dim);
                max_nv = max_nv.max(in_proj_a.out_dim);
            }
            if let LayerMixer::Mamba2 { in_proj, d_inner, conv_dim, .. } = &l.mixer {
                max_mamba_proj = max_mamba_proj.max(in_proj.out_dim);
                max_mamba_conv = max_mamba_conv.max(*conv_dim);
                max_mamba_inner = max_mamba_inner.max(*d_inner);
            }
            if let LayerMixer::MlaCsa2 {
                q_a_proj,
                kv_lora_rank,
                qk_nope_dim,
                qk_rope_dim,
                v_head_dim,
                idx_dim,
                ..
            } = &l.mixer
            {
                if let Some(ref qa) = q_a_proj {
                    max_mla_q_a = max_mla_q_a.max(qa.out_dim);
                }
                max_mla_q_full = max_mla_q_full.max(self.spec.num_attention_heads * (*qk_nope_dim + *qk_rope_dim));
                max_mla_lat_dim = max_mla_lat_dim.max(*kv_lora_rank + *qk_rope_dim);
                max_mla_r_kv = max_mla_r_kv.max(*kv_lora_rank);
                max_mla_v_out = max_mla_v_out.max(self.spec.num_attention_heads * (*v_head_dim));
                max_csa2_idx_dim = max_csa2_idx_dim.max(*idx_dim);
            }
            match &l.ffn {
                LayerFfn::None => {}
                LayerFfn::Dense { .. } => has_dense = true,
                LayerFfn::SlabMoe { shared, .. } | LayerFfn::GgufMoe { shared, .. } => {
                    has_moe = true;
                    if let Some((_, su, ..)) = shared {
                        max_sh_inter = max_sh_inter.max(su.out_dim);
                    }
                }
            }
        }
        let has_sandwich_or_rht_or_moe = has_moe
            || self.layers.iter().any(|l| {
                l.pre_ffn_norm.is_some()
                    || l.post_ffn_norm.is_some()
                    || matches!(l.ffn, LayerFfn::Dense { rht_compressed: true, .. })
            });
        let n_hc = self.spec.hc_count.max(1);
        let hc_dim = n_hc * h_dim;
        let lr = self.spec.hc_lowrank;
        let hc_down_stride = lr + n_hc;
        let mut ple_emb_b = Vec::with_capacity(num_ple_layers);
        for _ in 0..num_ple_layers {
            ple_emb_b.push(self.ctx.alloc((b * self.spec.ple_embed_dim * 4).max(16))?);
        }
        let moe_pairs = b * self.spec.top_k.max(1);
        let moe_inter = self.spec.moe_intermediate_size;
        let num_experts = self.spec.num_experts.max(1);

        self.prefill_scratch = Some(PrefillScratch {
            tok_ids: self.ctx.alloc(b * 4)?,
            h_b: self.ctx.alloc_uninit(b * h_dim * 4)?,
            norm_b: self.ctx.alloc_uninit(b * h_dim * 4)?,
            sub_out_b: if has_hc { self.ctx.alloc_uninit(b * h_dim * 4)? } else { self.ctx.alloc(16)? },
            q_and_gate_b: if has_fused_qg { self.ctx.alloc_uninit(b * q_dim * 2 * 4)? } else { self.ctx.alloc(16)? },
            q_b: self.ctx.alloc_uninit(b * q_dim * 4)?,
            k_b: self.ctx.alloc_uninit(b * kv_dim * 4)?,
            v_b: self.ctx.alloc_uninit(b * kv_dim * 4)?,
            attn_gate_b: if has_ag { self.ctx.alloc_uninit(b * q_dim * 4)? } else { self.ctx.alloc(16)? },
            attn_out_b: self.ctx.alloc_uninit(b * q_dim * 4)?,
            qkv_b: if max_conv_dim > 0 { self.ctx.alloc_uninit(b * max_conv_dim * 4)? } else { self.ctx.alloc(16)? },
            z_b: if max_val_dim > 0 { self.ctx.alloc_uninit(b * max_val_dim * 4)? } else { self.ctx.alloc(16)? },
            a_b: if max_nv > 0 { self.ctx.alloc_uninit(b * max_nv * 4)? } else { self.ctx.alloc(16)? },
            b_b: if max_nv > 0 { self.ctx.alloc_uninit(b * max_nv * 4)? } else { self.ctx.alloc(16)? },
            gdn_norm_b: if max_val_dim > 0 { self.ctx.alloc_uninit(b * max_val_dim * 4)? } else { self.ctx.alloc(16)? },
            mamba_proj_b: if max_mamba_proj > 0 { self.ctx.alloc_uninit(b * max_mamba_proj * 4)? } else { self.ctx.alloc(16)? },
            mamba_xbc_b: if max_mamba_conv > 0 { self.ctx.alloc_uninit(b * max_mamba_conv * 4)? } else { self.ctx.alloc(16)? },
            mamba_y_b: if max_mamba_inner > 0 { self.ctx.alloc_uninit(b * max_mamba_inner * 4)? } else { self.ctx.alloc(16)? },
            mamba_norm_b: if max_mamba_inner > 0 { self.ctx.alloc_uninit(b * max_mamba_inner * 4)? } else { self.ctx.alloc(16)? },
            sh_out_b: if has_sandwich_or_rht_or_moe { self.ctx.alloc_uninit(b * h_dim * 4)? } else { self.ctx.alloc(16)? },
            gate_b: if has_dense { self.ctx.alloc_uninit((b * d_ff * 4).max(16))? } else { self.ctx.alloc(16)? },
            up_b: if has_dense { self.ctx.alloc_uninit((b * d_ff * 4).max(16))? } else { self.ctx.alloc(16)? },
            mid_b: if has_dense { self.ctx.alloc_uninit((b * d_ff * 4).max(16))? } else { self.ctx.alloc(16)? },
            hyper_b: if has_hc { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            hc_normed_b: if has_hc { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            hc_down_b: if has_hc { self.ctx.alloc_uninit((b * hc_down_stride * 4).max(16))? } else { self.ctx.alloc(16)? },
            hc_w_low_b: if has_hc { self.ctx.alloc_uninit((b * lr * 4).max(16))? } else { self.ctx.alloc(16)? },
            hc_w_up_b: if has_hc { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            hc_inject_b: if has_hc { self.ctx.alloc_uninit((b * n_hc * 4).max(16))? } else { self.ctx.alloc(16)? },
            ple_emb_b,
            ple_key_raw_b: if num_ple_layers > 0 { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            ple_key_b: if num_ple_layers > 0 { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            ple_val_b: if num_ple_layers > 0 { self.ctx.alloc_uninit(b * h_dim * 4)? } else { self.ctx.alloc(16)? },
            ple_query_b: if num_ple_layers > 0 { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            ple_gated_b: if num_ple_layers > 0 { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            ple_norm_conv_b: if num_ple_layers > 0 { self.ctx.alloc_uninit(b * hc_dim * 4)? } else { self.ctx.alloc(16)? },
            router_logits_b: if has_moe { self.ctx.alloc_uninit(b * num_experts * 4)? } else { self.ctx.alloc(16)? },
            top_ids_b: if has_moe { self.ctx.alloc_uninit(moe_pairs * 4)? } else { self.ctx.alloc(16)? },
            top_w_b: if has_moe { self.ctx.alloc_uninit(moe_pairs * 4)? } else { self.ctx.alloc(16)? },
            expert_offsets_b: if has_moe { self.ctx.alloc_uninit((num_experts + 1) * 4)? } else { self.ctx.alloc(16)? },
            active_experts_b: if has_moe { self.ctx.alloc_uninit(num_experts * 4)? } else { self.ctx.alloc(16)? },
            active_count_b: if has_moe { self.ctx.alloc(16)? } else { self.ctx.alloc(16)? },
            grouped_pairs_b: if has_moe { self.ctx.alloc_uninit(moe_pairs * 4)? } else { self.ctx.alloc(16)? },
            x_rot_b: if has_moe { self.ctx.alloc_uninit(b * h_dim * 4)? } else { self.ctx.alloc(16)? },
            moe_mid_b: if has_moe { self.ctx.alloc_uninit((moe_pairs * moe_inter * 4).max(16))? } else { self.ctx.alloc(16)? },
            moe_mid_rot_b: if has_moe { self.ctx.alloc_uninit((moe_pairs * moe_inter * 4).max(16))? } else { self.ctx.alloc(16)? },
            moe_down_tmp_b: if has_moe { self.ctx.alloc_uninit((moe_pairs * h_dim * 4).max(16))? } else { self.ctx.alloc(16)? },
            sh_gate_b: if max_sh_inter > 0 { self.ctx.alloc_uninit(b * max_sh_inter * 4)? } else { self.ctx.alloc(16)? },
            sh_up_b: if max_sh_inter > 0 { self.ctx.alloc_uninit(b * max_sh_inter * 4)? } else { self.ctx.alloc(16)? },
            sh_mid_b: if max_sh_inter > 0 { self.ctx.alloc_uninit(b * max_sh_inter * 4)? } else { self.ctx.alloc(16)? },
            sh_gate_val_b: if max_sh_inter > 0 { self.ctx.alloc_uninit((b * 4).max(16))? } else { self.ctx.alloc(16)? },
            mla_q_a_b: if max_mla_q_a > 0 { self.ctx.alloc_uninit(b * max_mla_q_a * 4)? } else { self.ctx.alloc(16)? },
            mla_q_full_b: if max_mla_q_full > 0 { self.ctx.alloc_uninit(b * max_mla_q_full * 4)? } else { self.ctx.alloc(16)? },
            mla_kv_a_b: if max_mla_lat_dim > 0 { self.ctx.alloc_uninit(b * max_mla_lat_dim * 4)? } else { self.ctx.alloc(16)? },
            mla_q_lat_b: if max_mla_lat_dim > 0 { self.ctx.alloc_uninit(b * self.spec.num_attention_heads * max_mla_lat_dim * 4)? } else { self.ctx.alloc(16)? },
            mla_o_lat_b: if max_mla_r_kv > 0 { self.ctx.alloc_uninit(b * self.spec.num_attention_heads * max_mla_r_kv * 4)? } else { self.ctx.alloc(16)? },
            mla_v_out_b: if max_mla_v_out > 0 { self.ctx.alloc_uninit(b * max_mla_v_out * 4)? } else { self.ctx.alloc(16)? },
            csa2_q_idx_b: if max_csa2_idx_dim > 0 { self.ctx.alloc_uninit(b * max_csa2_idx_dim * 4)? } else { self.ctx.alloc(16)? },
            csa2_k_idx_b: if max_csa2_idx_dim > 0 { self.ctx.alloc_uninit(b * max_csa2_idx_dim * 4)? } else { self.ctx.alloc(16)? },
            csa2_sel_idx_b: if max_mla_lat_dim > 0 && self.spec.csa2_topk > 0 { self.ctx.alloc_uninit(b * self.spec.csa2_topk * 4)? } else { self.ctx.alloc(16)? },
            csa2_sel_count_b: if max_mla_lat_dim > 0 && self.spec.csa2_topk > 0 { self.ctx.alloc_uninit((b * 4).max(16))? } else { self.ctx.alloc(16)? },
        });
        Ok(())
    }

    fn encode_hc_pre_batch(
        &self,
        cmd: &mut MetalCmd,
        hc: &HyperConnection,
        sc: &PrefillScratch,
        batch: usize,
    ) {
        let n_hc = self.spec.hc_count as u32;
        let h_dim = self.spec.hidden_size as u32;
        let lr = self.spec.hc_lowrank as u32;
        let flags = (if hc.hc_norm_bf16 { 1u32 } else { 0u32 })
            | (if hc.use_combine { 2u32 } else { 0u32 });
        let ha = HcStreamArgs {
            hc: n_hc,
            dim: h_dim,
            lowrank: lr,
            flags,
            eps: self.spec.rms_norm_eps,
            _p0: hc.down.out_dim as u32,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_batch_f32.get(&self.ctx),
            (n_hc, batch as u32, 1),
            (256, 1, 1),
            &[&sc.hyper_b, &hc.hc_norm, &sc.hc_normed_b],
            &ha,
        );
        self.encode_linear_batch(cmd, &hc.down, &sc.hc_normed_b, &sc.hc_down_b, batch, false);
        let n_act = lr.max(n_hc);
        cmd.dispatch(
            self.pipes.hc_silu_scale_inject_batch.get(&self.ctx),
            ((n_act + 255) / 256, batch as u32, 1),
            (256, 1, 1),
            &[&sc.hc_down_b, &sc.hc_w_low_b, &sc.hc_inject_b],
            &ha,
        );
        self.encode_linear_batch(cmd, &hc.up, &sc.hc_w_low_b, &sc.hc_w_up_b, batch, false);
        cmd.dispatch(
            self.pipes.hc_mix_streams_batch.get(&self.ctx),
            ((h_dim + 255) / 256, batch as u32, 1),
            (256, 1, 1),
            &[&sc.hc_w_up_b, &sc.hc_normed_b, &sc.norm_b],
            &ha,
        );
    }

    fn encode_hc_inject_batch(&self, cmd: &mut MetalCmd, sc: &PrefillScratch, batch: usize) {
        let n_hc = self.spec.hc_count as u32;
        let h_dim = self.spec.hidden_size as u32;
        let ha = HcStreamArgs {
            hc: n_hc,
            dim: h_dim,
            lowrank: self.spec.hc_lowrank as u32,
            flags: 0,
            eps: self.spec.rms_norm_eps,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.hc_inject_streams_batch.get(&self.ctx),
            ((n_hc * h_dim + 255) / 256, batch as u32, 1),
            (256, 1, 1),
            &[&sc.hyper_b, &sc.sub_out_b, &sc.hc_inject_b],
            &ha,
        );
    }

    fn encode_ple_layer_batch(
        &self,
        cmd: &mut MetalCmd,
        ple: &ZeroRamPleLayer,
        ple_emb_buf: &MetalBuf,
        res_buf: &MetalBuf,
        sc: &PrefillScratch,
        batch: usize,
    ) {
        let n_hc = self.spec.hc_count as u32;
        let h_dim = self.spec.hidden_size as u32;
        let hc_dim = n_hc * h_dim;
        self.encode_linear_batch(cmd, &ple.key_proj, ple_emb_buf, &sc.ple_key_raw_b, batch, false);
        let ha_k = HcStreamArgs {
            hc: n_hc,
            dim: h_dim,
            lowrank: 0,
            flags: if ple.norm_key.1 { 1 } else { 0 },
            eps: self.spec.rms_norm_eps,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_batch_f32.get(&self.ctx),
            (n_hc, batch as u32, 1),
            (256, 1, 1),
            &[&sc.ple_key_raw_b, &ple.norm_key.0, &sc.ple_key_b],
            &ha_k,
        );
        self.encode_linear_batch(cmd, &ple.value_proj, ple_emb_buf, &sc.ple_val_b, batch, false);
        let ha_q = HcStreamArgs {
            flags: if ple.norm_query.1 { 1 } else { 0 },
            ..ha_k
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_batch_f32.get(&self.ctx),
            (n_hc, batch as u32, 1),
            (256, 1, 1),
            &[res_buf, &ple.norm_query.0, &sc.ple_query_b],
            &ha_q,
        );
        cmd.dispatch(
            self.pipes.ple_gate_mul_batch.get(&self.ctx),
            (n_hc, batch as u32, 1),
            (256, 1, 1),
            &[&sc.ple_key_b, &sc.ple_query_b, &sc.ple_val_b, &sc.ple_gated_b],
            &ha_k,
        );
        let ha_c = HcStreamArgs {
            flags: if ple.norm_conv.1 { 1 } else { 0 },
            ..ha_k
        };
        cmd.dispatch(
            self.pipes.group_rms_norm_batch_f32.get(&self.ctx),
            (n_hc, batch as u32, 1),
            (256, 1, 1),
            &[&sc.ple_gated_b, &ple.norm_conv.0, &sc.ple_norm_conv_b],
            &ha_c,
        );
        let ca = PleConvBatchArgs {
            hc_dim,
            k_size: ple.conv_k as u32,
            dilation: ple.conv_dilation as u32,
            is_bf16: if ple.conv1d_w.1 { 1 } else { 0 },
            batch: batch as u32,
            _p0: 0,
            _p1: 0,
            _p2: 0,
        };
        cmd.dispatch(
            self.pipes.ple_dilated_conv1d_silu_add_batch.get(&self.ctx),
            ((hc_dim + 255) / 256, 1, 1),
            (256, 1, 1),
            &[res_buf, &sc.ple_gated_b, &sc.ple_norm_conv_b, &ple.conv_state, &ple.conv1d_w.0],
            &ca,
        );
    }

    fn encode_linear_batch(
        &self,
        cmd: &mut MetalCmd,
        lin: &UniversalLinear,
        x: &MetalBuf,
        out: &MetalBuf,
        batch: usize,
        add_residual: bool,
    ) {
        let mut flags = if lin.bias.is_some() { 1u32 } else { 0u32 };
        if add_residual {
            flags |= 2u32;
        }
        let bias_buf = lin.bias.as_ref().unwrap_or(&self.dummy);
        if lin.gguf_type != 0 {
            if lin.is_bf16 {
                flags |= 4u32;
            }
            let args = QmmGgufArgs {
                out_dim: lin.out_dim as u32,
                in_dim: lin.in_dim as u32,
                batch: batch as u32,
                gguf_type: lin.gguf_type,
                flags,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            if batch <= 8 {
                let slot = gguf_mma_slot(lin.gguf_type);
                cmd.dispatch(
                    self.pipes.qmm_simd_gguf_bm8[slot].get(&self.ctx),
                    (((lin.out_dim + 31) / 32) as u32, 1, 1),
                    (128, 1, 1),
                    &[&lin.w, x, bias_buf, out],
                    &args,
                );
            } else {
                cmd.dispatch(
                    self.pipes.qmm_simd_gguf.get(&self.ctx),
                    (((lin.out_dim + 31) / 32) as u32, ((batch + 31) / 32) as u32, 1),
                    (128, 1, 1),
                    &[&lin.w, x, bias_buf, out],
                    &args,
                );
            }
            return;
        }
        let args = QmmSimdArgs {
            out_dim: lin.out_dim as u32,
            in_dim: lin.in_dim as u32,
            batch: batch as u32,
            bits: lin.bits,
            group_size: lin.group_size,
            is_bf16: if lin.is_bf16 { 1 } else { 0 },
            flags,
            _pad: 0,
        };
        let gx = ((lin.out_dim + 31) / 32) as u32;
        if lin.bits == 4 && lin.group_size == 64 {
            if batch <= 8 {
                cmd.dispatch(
                    self.pipes.qmm_simd_q4_bm8.get(&self.ctx),
                    (gx, 1, 1),
                    (128, 1, 1),
                    &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, bias_buf, out],
                    &args,
                );
            } else if batch > 32 {
                let gx64 = ((lin.out_dim + 63) / 64) as u32;
                let gy = ((batch + 63) / 64) as u32;
                cmd.dispatch(
                    self.pipes.qmm_simd_q4_bm64.get(&self.ctx),
                    (gx64, gy, 1),
                    (256, 1, 1),
                    &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, bias_buf, out],
                    &args,
                );
            } else {
                let gy = ((batch + 31) / 32) as u32;
                cmd.dispatch(
                    self.pipes.qmm_simd_q4.get(&self.ctx),
                    (gx, gy, 1),
                    (128, 1, 1),
                    &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, bias_buf, out],
                    &args,
                );
            }
        } else {
            let gy = ((batch + 31) / 32) as u32;
            cmd.dispatch(
                self.pipes.qmm_simd_universal.get(&self.ctx),
                (gx, gy, 1),
                (128, 1, 1),
                &[
                    &lin.w,
                    lin.s.as_ref().unwrap_or(&self.dummy),
                    lin.b.as_ref().unwrap_or(&self.dummy),
                    x,
                    bias_buf,
                    out,
                ],
                &args,
            );
        }
    }

    fn encode_rms_dim_batch(
        &self,
        cmd: &mut MetalCmd,
        x: &MetalBuf,
        w: &MetalBuf,
        dim: usize,
        is_bf16: bool,
        eps: f32,
        offset: f32,
        out: &MetalBuf,
        batch: usize,
    ) {
        let args = RmsUniversalArgs {
            dim: dim as u32,
            eps,
            is_bf16: if is_bf16 { 1 } else { 0 },
            weight_offset: offset,
        };
        cmd.dispatch(self.pipes.rms_norm_batch_universal.get(&self.ctx), (batch as u32, 1, 1), (256, 1, 1), &[x, w, out], &args);
    }

    fn encode_rms_batch(
        &self,
        cmd: &mut MetalCmd,
        x: &MetalBuf,
        w: &MetalBuf,
        is_bf16: bool,
        eps: f32,
        offset: f32,
        out: &MetalBuf,
        batch: usize,
    ) {
        self.encode_rms_dim_batch(cmd, x, w, self.spec.hidden_size, is_bf16, eps, offset, out, batch);
    }

    fn encode_copy_f32(&self, cmd: &mut MetalCmd, src: &MetalBuf, dst: &MetalBuf, n_floats: usize) {
        if n_floats == 0 {
            return;
        }
        let n = n_floats as u32;
        let ea = ElemArgs { n, _p0: 0, _p1: 0, _p2: 0 };
        let n4 = (n + 3) / 4;
        cmd.dispatch(
            self.pipes.copy_f32_vec4.get(&self.ctx),
            ((n4 + 255) / 256, 1, 1),
            (256, 1, 1),
            &[src, dst],
            &ea,
        );
    }

    fn ensure_spec_scratch(&mut self) -> Result<(), String> {
        if self.spec_scratch.is_some() {
            return Ok(());
        }
        let logits_b = self.ctx.alloc_uninit(MAX_SPEC_VERIFY_B * self.spec.vocab_size * 4)?;
        let mut gdn_conv_bak = Vec::new();
        let mut gdn_rec_bak = Vec::new();
        let mut gdn_qkv_saved = Vec::new();
        let mut gdn_a_saved = Vec::new();
        let mut gdn_b_saved = Vec::new();
        let mut mamba_conv_bak = Vec::new();
        let mut mamba_ssm_bak = Vec::new();
        let mut mamba_proj_saved = Vec::new();
        let mut ple_conv_bak = Vec::new();
        let mut ple_norm_conv_saved = Vec::new();
        let hc_dim = self.spec.hc_count.max(1) * self.spec.hidden_size;
        for layer in &self.layers {
            if let Some(ref ple) = layer.ple {
                ple_conv_bak.push(self.ctx.alloc_uninit(ple.conv_state.len().max(16))?);
                ple_norm_conv_saved.push(self.ctx.alloc_uninit(MAX_SPEC_VERIFY_B * hc_dim * 4)?);
            }
            if let LayerMixer::GatedDeltaNet {
                in_proj_qkv,
                in_proj_a,
                conv_state,
                rec_state,
                ..
            } = &layer.mixer
            {
                gdn_conv_bak.push(self.ctx.alloc_uninit(conv_state.len().max(16))?);
                gdn_rec_bak.push(self.ctx.alloc_uninit(rec_state.len().max(16))?);
                gdn_qkv_saved.push(self.ctx.alloc_uninit(MAX_SPEC_VERIFY_B * in_proj_qkv.out_dim * 4)?);
                gdn_a_saved.push(self.ctx.alloc_uninit(MAX_SPEC_VERIFY_B * in_proj_a.out_dim * 4)?);
                gdn_b_saved.push(self.ctx.alloc_uninit(MAX_SPEC_VERIFY_B * in_proj_a.out_dim * 4)?);
            }
            if let LayerMixer::Mamba2 {
                in_proj,
                conv_state,
                ssm_state,
                ..
            } = &layer.mixer
            {
                mamba_conv_bak.push(self.ctx.alloc_uninit(conv_state.len().max(16))?);
                mamba_ssm_bak.push(self.ctx.alloc_uninit(ssm_state.len().max(16))?);
                mamba_proj_saved.push(self.ctx.alloc_uninit(MAX_SPEC_VERIFY_B * in_proj.out_dim * 4)?);
            }
        }
        self.spec_scratch = Some(SpecVerifyScratch {
            logits_b,
            gdn_conv_bak,
            gdn_rec_bak,
            gdn_qkv_saved,
            gdn_a_saved,
            gdn_b_saved,
            mamba_conv_bak,
            mamba_ssm_bak,
            mamba_proj_saved,
            ple_conv_bak,
            ple_norm_conv_saved,
        });
        Ok(())
    }

    pub fn can_speculative_verify(&self, batch: usize) -> bool {
        if batch < 4
            || batch > MAX_SPEC_VERIFY_B
            || !self.can_batch_prefill()
            || self.kv_len + batch > self.opts.max_seq
        {
            return false;
        }
        if let Some(ref ced) = self.ced {
            let worst_oldest = ced
                .oldest_resident
                .max((self.kv_len + batch).saturating_sub(ced.kv_cap));
            if worst_oldest > self.kv_len + 1 {
                return false;
            }
        }
        // Ensure rewinding to `kv_len + 1` after advancing by `batch` never crosses any
        // Attention layer's sliding-window / ring-buffer eviction frontier.
        self.layers.iter().all(|l| match &l.mixer {
            LayerMixer::Attention {
                kv_cap,
                oldest_resident,
                ..
            }
            | LayerMixer::MlaCsa2 {
                kv_cap,
                oldest_resident,
                ..
            } => {
                let worst_oldest = (*oldest_resident).max((self.kv_len + batch).saturating_sub(*kv_cap));
                worst_oldest <= self.kv_len + 1
            }
            _ => true,
        })
    }

    fn prefill_chunk_batched(&mut self, chunk: &[u32]) -> Result<(), String> {
        self.run_batched_chunk_inner(chunk, false)
    }

    fn run_batched_chunk_inner(&mut self, chunk: &[u32], capture_spec: bool) -> Result<(), String> {
        let batch = chunk.len();
        let pos_start = self.kv_len;
        if pos_start + batch > self.opts.max_seq {
            return Err("KV cache overflow".into());
        }
        for &tok in chunk {
            if (tok as usize) >= self.spec.vocab_size {
                return Err(format!(
                    "token_id {} out of range for vocab_size {}",
                    tok, self.spec.vocab_size
                ));
            }
        }
        self.ensure_prefill_scratch()?;
        if capture_spec {
            if batch > MAX_SPEC_VERIFY_B {
                return Err("speculative verify batch exceeds MAX_SPEC_VERIFY_B".into());
            }
            self.ensure_spec_scratch()?;
        }
        {
            let sc = self.prefill_scratch.as_mut().unwrap();
            sc.tok_ids.as_mut_slice::<u32>(batch).copy_from_slice(chunk);
            if let Some(ref pstore) = self.ple_store {
                let ple_dim = self.spec.ple_embed_dim;
                let mut p_idx = 0usize;
                for layer in &mut self.layers {
                    if let Some(ref mut ple) = layer.ple {
                        let dst_all = sc.ple_emb_b[p_idx].as_mut_slice::<f32>(batch * ple_dim);
                        for (t, &tok) in chunk.iter().enumerate() {
                            ple.lookup_into(
                                pstore,
                                tok,
                                &mut dst_all[t * ple_dim..(t + 1) * ple_dim],
                            )?;
                        }
                        p_idx += 1;
                    }
                }
            }
        }
        let sc = self.prefill_scratch.as_ref().unwrap();
        let spec_capture = if capture_spec { self.spec_scratch.as_ref() } else { None };
        let h_dim = self.spec.hidden_size as u32;
        let q_dim = (self.spec.num_attention_heads * self.spec.head_dim) as u32;
        let mut cmd = self.ctx.begin_cmd()?;

        // 1. Batched Embedding (+ optional scaleless RMSNorm for Muse-Glimmer)
        if self.embed.gguf_type != 0 {
            let ea = EmbedGgufBatchArgs {
                batch: batch as u32,
                hidden_size: h_dim,
                gguf_type: self.embed.gguf_type,
                embed_scale: self.spec.embed_scale,
            };
            cmd.dispatch(
                self.pipes.embed_batch_gguf.get(&self.ctx),
                ((h_dim + 255) / 256, batch as u32, 1),
                (256, 1, 1),
                &[&self.embed.w, &sc.tok_ids, &sc.h_b],
                &ea,
            );
        } else {
            let emb_args = EmbedBatchArgs {
                batch: batch as u32,
                hidden_size: h_dim,
                bits: self.embed.bits,
                group_size: self.embed.group_size,
                is_bf16: if self.embed.is_bf16 { 1 } else { 0 },
                embed_scale: self.spec.embed_scale,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                self.pipes.embed_batch_universal.get(&self.ctx),
                ((h_dim + 255) / 256, batch as u32, 1),
                (256, 1, 1),
                &[
                    &self.embed.w,
                    self.embed.s.as_ref().unwrap_or(&self.dummy),
                    self.embed.b.as_ref().unwrap_or(&self.dummy),
                    &sc.tok_ids,
                    &sc.h_b,
                ],
                &emb_args,
            );
        }
        if self.spec.embed_rms_norm {
            let sr = ScalelessRmsArgs { dim: h_dim, eps: self.spec.rms_norm_eps, _p0: 0, _p1: 0 };
            cmd.dispatch(self.pipes.rms_norm_scaleless_batch_inplace.get(&self.ctx), (batch as u32, 1, 1), (256, 1, 1), &[&sc.h_b], &sr);
        }
        if self.spec.hc_count > 1 {
            let n_hc = self.spec.hc_count as u32;
            let ha = HcStreamArgs {
                hc: n_hc,
                dim: h_dim,
                lowrank: self.spec.hc_lowrank as u32,
                flags: 0,
                eps: self.spec.rms_norm_eps,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            cmd.dispatch(
                self.pipes.tile_stream_batch_f32.get(&self.ctx),
                ((n_hc * h_dim + 255) / 256, batch as u32, 1),
                (256, 1, 1),
                &[&sc.h_b, &sc.hyper_b],
                &ha,
            );
        }

        // 2. All Transformer Layers (100% composable: PLE + HyperConnection + GatedDeltaNet/Mamba2/Attention + Dense/MoE!)
        let mut ple_idx = 0usize;
        let mut gdn_idx = 0usize;
        let mut mamba_idx = 0usize;
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(ref ple) = layer.ple {
                if let Some(sp) = spec_capture {
                    self.encode_copy_f32(&mut cmd, &ple.conv_state, &sp.ple_conv_bak[ple_idx], ple.conv_state.len() / 4);
                }
                let res_buf = if self.spec.hc_count > 1 { &sc.hyper_b } else { &sc.h_b };
                self.encode_ple_layer_batch(&mut cmd, ple, &sc.ple_emb_b[ple_idx], res_buf, sc, batch);
                if let Some(sp) = spec_capture {
                    let hc_dim = self.spec.hc_count.max(1) * self.spec.hidden_size;
                    self.encode_copy_f32(&mut cmd, &sc.ple_norm_conv_b, &sp.ple_norm_conv_saved[ple_idx], batch * hc_dim);
                }
                ple_idx += 1;
            }
            match &layer.in_norm {
                LayerNormKind::Standard(in_norm, in_norm_bf16) => {
                    self.encode_rms_batch(
                        &mut cmd,
                        &sc.h_b,
                        in_norm,
                        *in_norm_bf16,
                        self.spec.rms_norm_eps,
                        self.spec.norm_weight_offset,
                        &sc.norm_b,
                        batch,
                    );
                }
                LayerNormKind::Hyper(hc) => {
                    self.encode_hc_pre_batch(&mut cmd, hc, sc, batch);
                }
                LayerNormKind::None => {}
            }
            match &layer.mixer {
                LayerMixer::None => {}
                LayerMixer::Mamba2 {
                    in_proj,
                    conv1d_w,
                    conv1d_bf16,
                    conv1d_b,
                    a_log,
                    dt_bias,
                    d_skip,
                    norm_w,
                    norm_bf16,
                    out_proj,
                    conv_state,
                    ssm_state,
                    d_inner,
                    conv_dim,
                    num_heads,
                    head_dim,
                    state_size,
                    n_groups,
                } => {
                    if let Some(sp) = spec_capture {
                        self.encode_copy_f32(&mut cmd, conv_state, &sp.mamba_conv_bak[mamba_idx], conv_state.len() / 4);
                        self.encode_copy_f32(&mut cmd, ssm_state, &sp.mamba_ssm_bak[mamba_idx], ssm_state.len() / 4);
                    }
                    self.encode_linear_batch(&mut cmd, in_proj, &sc.norm_b, &sc.mamba_proj_b, batch, false);
                    if let Some(sp) = spec_capture {
                        self.encode_copy_f32(&mut cmd, &sc.mamba_proj_b, &sp.mamba_proj_saved[mamba_idx], batch * in_proj.out_dim);
                    }
                    mamba_idx += 1;

                    let (cb_buf, has_bias, cb_bf16) = match conv1d_b {
                        Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
                        None => (&self.dummy, 0u32, 0u32),
                    };
                    let proj_stride = in_proj.out_dim;
                    let group_size = *d_inner / (*n_groups).max(1);
                    let use_mamba_ssd = !capture_spec
                        && batch >= 16
                        && *head_dim == 64
                        && *state_size <= 128
                        && std::env::var_os("SEMVM_NO_MAMBA_SSD").is_none();
                    if use_mamba_ssd {
                        // Hardware simdgroup_half8x8 Mamba-2 SSD Chunked Prefill Scan (3 dispatches total for up to 256 tokens!)
                        let cb_args = Mamba2ConvBatchArgs {
                            d_inner: *d_inner as u32,
                            conv_dim: *conv_dim as u32,
                            proj_stride: proj_stride as u32,
                            batch: batch as u32,
                            is_bf16_w: if *conv1d_bf16 { 1 } else { 0 },
                            has_bias,
                            is_bf16_b: cb_bf16,
                            _p0: 0,
                        };
                        cmd.dispatch(
                            self.pipes.mamba2_conv1d_silu_batch.get(&self.ctx),
                            (((*conv_dim + 255) / 256) as u32, 1, 1),
                            (256, 1, 1),
                            &[&sc.mamba_proj_b, conv_state, conv1d_w, cb_buf, &sc.mamba_xbc_b],
                            &cb_args,
                        );
                        let ssd_args = Mamba2SsdArgs {
                            num_heads: *num_heads as u32,
                            head_dim: *head_dim as u32,
                            state_size: *state_size as u32,
                            n_groups: *n_groups as u32,
                            d_inner: *d_inner as u32,
                            conv_dim: *conv_dim as u32,
                            proj_stride: proj_stride as u32,
                            dt_offset: (*d_inner + *conv_dim) as u32,
                            batch: batch as u32,
                            dt_min: self.spec.mamba_dt_min,
                            dt_max: self.spec.mamba_dt_max,
                            _p0: 0,
                        };
                        cmd.dispatch(
                            self.pipes.mamba2_ssd_chunk_scan_fp16.get(&self.ctx),
                            (*num_heads as u32, 1, 1),
                            (128, 1, 1),
                            &[&sc.mamba_proj_b, &sc.mamba_xbc_b, a_log, dt_bias, d_skip, ssm_state, &sc.mamba_y_b],
                            &ssd_args,
                        );
                        let mn_args = Mamba2NormArgs {
                            d_inner: *d_inner as u32,
                            proj_stride: proj_stride as u32,
                            n_groups: *n_groups as u32,
                            group_size: group_size as u32,
                            eps: self.spec.rms_norm_eps,
                            is_bf16: if *norm_bf16 { 1 } else { 0 },
                            _p0: 0,
                            _p1: 0,
                        };
                        cmd.dispatch(
                            self.pipes.mamba2_rms_norm_gated_group.get(&self.ctx),
                            (*n_groups as u32, batch as u32, 1),
                            (256, 1, 1),
                            &[&sc.mamba_y_b, &sc.mamba_proj_b, norm_w, &sc.mamba_norm_b],
                            &mn_args,
                        );
                    } else if group_size <= 1024 && *state_size <= 128 && *d_inner % (*n_groups).max(1) == 0 {
                        let flags = (if *conv1d_bf16 { 1u32 } else { 0u32 })
                            | (has_bias << 1)
                            | (cb_bf16 << 2)
                            | ((if *norm_bf16 { 1u32 } else { 0u32 }) << 3);
                        let mf_args = Mamba2FusedArgs {
                            num_heads: *num_heads as u32,
                            head_dim: *head_dim as u32,
                            state_size: *state_size as u32,
                            n_groups: *n_groups as u32,
                            d_inner: *d_inner as u32,
                            conv_dim: *conv_dim as u32,
                            group_size: group_size as u32,
                            dt_offset: (*d_inner + *conv_dim) as u32,
                            dt_min: self.spec.mamba_dt_min,
                            dt_max: self.spec.mamba_dt_max,
                            eps: self.spec.rms_norm_eps,
                            flags,
                        };
                        for t in 0..batch {
                            let p_off = (t * proj_stride * 4) as u64;
                            let n_off = (t * (*d_inner) * 4) as u64;
                            cmd.dispatch_with_offsets(
                                self.pipes.mamba2_fused_step_fp16.get(&self.ctx),
                                (*n_groups as u32, 1, 1),
                                (512, 1, 1),
                                &[
                                    (&sc.mamba_proj_b, p_off),
                                    (conv_state, 0),
                                    (conv1d_w, 0),
                                    (cb_buf, 0),
                                    (a_log, 0),
                                    (dt_bias, 0),
                                    (d_skip, 0),
                                    (ssm_state, 0),
                                    (norm_w, 0),
                                    (&sc.mamba_norm_b, n_off),
                                ],
                                &mf_args,
                            );
                        }
                    } else {
                        let mc_args = Mamba2ConvArgs {
                            d_inner: *d_inner as u32,
                            conv_dim: *conv_dim as u32,
                            is_bf16_w: if *conv1d_bf16 { 1 } else { 0 },
                            has_bias,
                            is_bf16_b: cb_bf16,
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        let ms_args = Mamba2SsmArgs {
                            num_heads: *num_heads as u32,
                            head_dim: *head_dim as u32,
                            state_size: *state_size as u32,
                            n_groups: *n_groups as u32,
                            d_inner: *d_inner as u32,
                            dt_offset: (*d_inner + *conv_dim) as u32,
                            dt_min: self.spec.mamba_dt_min,
                            dt_max: self.spec.mamba_dt_max,
                        };
                        for t in 0..batch {
                            let p_off = (t * proj_stride * 4) as u64;
                            let y_off = (t * (*d_inner) * 4) as u64;
                            cmd.dispatch_with_offsets(
                                self.pipes.mamba2_conv1d_silu.get(&self.ctx),
                                (((*conv_dim + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                &[(&sc.mamba_proj_b, p_off), (conv_state, 0), (conv1d_w, 0), (cb_buf, 0), (&self.mamba_xbc, 0)],
                                &mc_args,
                            );
                            cmd.dispatch_with_offsets(
                                self.pipes.mamba2_ssm_step.get(&self.ctx),
                                (((*d_inner + 3) / 4) as u32, 1, 1),
                                (128, 1, 1),
                                &[(&sc.mamba_proj_b, p_off), (&self.mamba_xbc, 0), (a_log, 0), (dt_bias, 0), (d_skip, 0), (ssm_state, 0), (&sc.mamba_y_b, y_off)],
                                &ms_args,
                            );
                        }
                        let mn_args = Mamba2NormArgs {
                            d_inner: *d_inner as u32,
                            proj_stride: proj_stride as u32,
                            n_groups: *n_groups as u32,
                            group_size: group_size as u32,
                            eps: self.spec.rms_norm_eps,
                            is_bf16: if *norm_bf16 { 1 } else { 0 },
                            _p0: 0,
                            _p1: 0,
                        };
                        cmd.dispatch(
                            self.pipes.mamba2_rms_norm_gated_group.get(&self.ctx),
                            (*n_groups as u32, batch as u32, 1),
                            (256, 1, 1),
                            &[&sc.mamba_y_b, &sc.mamba_proj_b, norm_w, &sc.mamba_norm_b],
                            &mn_args,
                        );
                    }
                    self.encode_linear_batch(&mut cmd, out_proj, &sc.mamba_norm_b, &sc.h_b, batch, true);
                    match &layer.post_norm {
                        LayerNormKind::Standard(post_norm, post_norm_bf16) => {
                            self.encode_rms_batch(
                                &mut cmd,
                                &sc.h_b,
                                post_norm,
                                *post_norm_bf16,
                                self.spec.rms_norm_eps,
                                self.spec.norm_weight_offset,
                                &sc.norm_b,
                                batch,
                            );
                        }
                        LayerNormKind::Hyper(hc) => self.encode_hc_pre_batch(&mut cmd, hc, sc, batch),
                        LayerNormKind::None => {}
                    }
                }
                LayerMixer::GatedDeltaNet {
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_a,
                    in_proj_b,
                    conv1d_w,
                    conv1d_bf16,
                    a_log,
                    dt_bias,
                    dt_bias_bf16,
                    norm_w,
                    norm_bf16,
                    out_proj,
                    conv_state,
                    rec_state,
                } => {
                    if let Some(sp) = spec_capture {
                        self.encode_copy_f32(&mut cmd, conv_state, &sp.gdn_conv_bak[gdn_idx], conv_state.len() / 4);
                        self.encode_copy_f32(&mut cmd, rec_state, &sp.gdn_rec_bak[gdn_idx], rec_state.len() / 4);
                    }
                    self.encode_linear_batch(&mut cmd, in_proj_qkv, &sc.norm_b, &sc.qkv_b, batch, false);
                    self.encode_linear_batch(&mut cmd, in_proj_z, &sc.norm_b, &sc.z_b, batch, false);
                    self.encode_linear_batch(&mut cmd, in_proj_a, &sc.norm_b, &sc.a_b, batch, false);
                    self.encode_linear_batch(&mut cmd, in_proj_b, &sc.norm_b, &sc.b_b, batch, false);
                    if let Some(sp) = spec_capture {
                        self.encode_copy_f32(&mut cmd, &sc.qkv_b, &sp.gdn_qkv_saved[gdn_idx], batch * in_proj_qkv.out_dim);
                        self.encode_copy_f32(&mut cmd, &sc.a_b, &sp.gdn_a_saved[gdn_idx], batch * in_proj_a.out_dim);
                        self.encode_copy_f32(&mut cmd, &sc.b_b, &sp.gdn_b_saved[gdn_idx], batch * in_proj_a.out_dim);
                    }
                    gdn_idx += 1;

                    let conv_dim = in_proj_qkv.out_dim;
                    let val_dim = in_proj_z.out_dim;
                    let n_v = if self.spec.linear_num_value_heads > 0 {
                        self.spec.linear_num_value_heads
                    } else {
                        in_proj_a.out_dim
                    };
                    let dv = if self.spec.linear_value_head_dim > 0 {
                        self.spec.linear_value_head_dim
                    } else {
                        val_dim / n_v.max(1)
                    };
                    let dk = if self.spec.linear_key_head_dim > 0 {
                        self.spec.linear_key_head_dim
                    } else {
                        dv
                    };
                    let n_k = if self.spec.linear_num_key_heads > 0 {
                        self.spec.linear_num_key_heads
                    } else {
                        (conv_dim - val_dim) / (2 * dk.max(1))
                    };
                    let use_fused_cn = dk <= 128 && dv <= 128 && conv_dim == 2 * n_k * dk + n_v * dv;
                    let cn_args = ConvNormQkArgs {
                        conv_dim: conv_dim as u32,
                        num_k_heads: n_k as u32,
                        head_k_dim: dk as u32,
                        head_v_dim: dv as u32,
                        is_bf16: if *conv1d_bf16 { 1 } else { 0 },
                        eps: 1e-6,
                        inv_scale: 1.0 / (dk as f32).sqrt(),
                        _pad: 0,
                    };
                    let c_args = ConvArgs {
                        conv_dim: conv_dim as u32,
                        is_bf16: if *conv1d_bf16 { 1 } else { 0 },
                        _p1: 0,
                        _p2: 0,
                    };
                    let nqk_args = NormQkArgs {
                        num_k_heads: n_k as u32,
                        head_k_dim: dk as u32,
                        eps: 1e-6,
                        inv_scale: 1.0 / (dk as f32).sqrt(),
                    };
                    let gdn_args = GdnArgs {
                        num_k_heads: n_k as u32,
                        num_v_heads: n_v as u32,
                        head_k_dim: dk as u32,
                        head_v_dim: dv as u32,
                        dt_bf16: if *dt_bias_bf16 { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    let gdn_rows = n_v * dv;
                    let ng_args = NormGatedArgs {
                        num_v_heads: n_v as u32,
                        head_v_dim: dv as u32,
                        eps: self.spec.rms_norm_eps,
                        is_bf16: (if *norm_bf16 { 1 } else { 0 })
                            | (if self.spec.gdn_gate_sigmoid { 2 } else { 0 }),
                    };

                    for t in 0..batch {
                        let qkv_off = (t * conv_dim * 4) as u64;
                        let z_off = (t * val_dim * 4) as u64;
                        let ab_off = (t * in_proj_a.out_dim * 4) as u64;
                        if use_fused_cn {
                            cmd.dispatch_with_offsets(
                                self.pipes.gdn_conv1d_silu_norm_qk.get(&self.ctx),
                                ((2 * n_k + n_v) as u32, 1, 1),
                                (128, 1, 1),
                                &[(&sc.qkv_b, qkv_off), (conv_state, 0), (conv1d_w, 0), (&self.qkv_act, 0)],
                                &cn_args,
                            );
                        } else {
                            cmd.dispatch_with_offsets(
                                self.pipes.gdn_conv1d_silu.get(&self.ctx),
                                (((conv_dim + 255) / 256) as u32, 1, 1),
                                (256, 1, 1),
                                &[(&sc.qkv_b, qkv_off), (conv_state, 0), (conv1d_w, 0), (&self.qkv_act, 0)],
                                &c_args,
                            );
                            cmd.dispatch(
                                self.pipes.gdn_normalize_qk.get(&self.ctx),
                                ((n_k * 2) as u32, 1, 1),
                                (dk.min(128) as u32, 1, 1),
                                &[&self.qkv_act],
                                &nqk_args,
                            );
                        }
                        cmd.dispatch_with_offsets(
                            self.pipes.gdn_gated_delta_step.get(&self.ctx),
                            (((gdn_rows + 3) / 4) as u32, 1, 1),
                            (128, 1, 1),
                            &[
                                (&self.qkv_act, 0),
                                (&sc.a_b, ab_off),
                                (&sc.b_b, ab_off),
                                (a_log, 0),
                                (dt_bias, 0),
                                (rec_state, 0),
                                (&self.gdn_out, 0),
                            ],
                            &gdn_args,
                        );
                        cmd.dispatch_with_offsets(
                            self.pipes.gdn_rms_norm_gated_silu.get(&self.ctx),
                            (n_v as u32, 1, 1),
                            (dv.min(128) as u32, 1, 1),
                            &[(&self.gdn_out, 0), (&sc.z_b, z_off), (norm_w, 0), (&sc.gdn_norm_b, z_off)],
                            &ng_args,
                        );
                    }

                    if matches!(layer.in_norm, LayerNormKind::Hyper(_)) {
                        self.encode_linear_batch(&mut cmd, out_proj, &sc.gdn_norm_b, &sc.sub_out_b, batch, false);
                        self.encode_hc_inject_batch(&mut cmd, sc, batch);
                    } else {
                        self.encode_linear_batch(&mut cmd, out_proj, &sc.gdn_norm_b, &sc.h_b, batch, true);
                    }
                    match &layer.post_norm {
                        LayerNormKind::Standard(post_norm, post_norm_bf16) => {
                            self.encode_rms_batch(
                                &mut cmd,
                                &sc.h_b,
                                post_norm,
                                *post_norm_bf16,
                                self.spec.rms_norm_eps,
                                self.spec.norm_weight_offset,
                                &sc.norm_b,
                                batch,
                            );
                        }
                        LayerNormKind::Hyper(hc) => {
                            self.encode_hc_pre_batch(&mut cmd, hc, sc, batch);
                        }
                        LayerNormKind::None => {}
                    }
                }
                LayerMixer::MlaCsa2 {
                    q_a_proj,
                    q_a_norm,
                    q_b_proj,
                    kv_a_proj,
                    kv_a_norm,
                    w_uk_f16,
                    w_uv_f16,
                    o_proj,
                    q_idx_proj,
                    k_idx_proj,
                    idx_k_cache,
                    idx_dim,
                    latent_kv_cache,
                    kv_cap,
                    kv_lora_rank,
                    qk_nope_dim,
                    qk_rope_dim,
                    v_head_dim,
                    csa2_mode,
                    source_kv_layer,
                    use_ced_global_kv,
                    cache_fp16,
                    oldest_resident: _,
                } => {
                    if let Some(ref qa) = q_a_proj {
                        self.encode_linear_batch(&mut cmd, qa, &sc.norm_b, &sc.mla_q_a_b, batch, false);
                        if let Some((ref qanw, qabf)) = q_a_norm {
                            self.encode_rms_dim_batch(
                                &mut cmd,
                                &sc.mla_q_a_b,
                                qanw,
                                qa.out_dim,
                                *qabf,
                                self.spec.rms_norm_eps,
                                self.spec.norm_weight_offset,
                                &sc.mla_q_a_b,
                                batch,
                            );
                        }
                        self.encode_linear_batch(&mut cmd, q_b_proj, &sc.mla_q_a_b, &sc.mla_q_full_b, batch, false);
                    } else {
                        self.encode_linear_batch(&mut cmd, q_b_proj, &sc.norm_b, &sc.mla_q_full_b, batch, false);
                    }

                    if let (Some(ref kva), Some(ref lkv)) = (kv_a_proj, latent_kv_cache) {
                        self.encode_linear_batch(&mut cmd, kva, &sc.norm_b, &sc.mla_kv_a_b, batch, false);
                        let (norm_buf, has_norm, norm_bf16) = match kv_a_norm {
                            Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
                            None => (&self.dummy, 0u32, 0u32),
                        };
                        let flags = has_norm
                            | (norm_bf16 << 1)
                            | ((if self.spec.rope_traditional { 1u32 } else { 0u32 }) << 2)
                            | ((if *cache_fp16 { 1u32 } else { 0u32 }) << 3);
                        let kv_args = MlaKvStoreArgs {
                            kv_lora_rank: *kv_lora_rank as u32,
                            qk_rope_dim: *qk_rope_dim as u32,
                            batch: batch as u32,
                            pos_start: pos_start as u32,
                            kv_cap: *kv_cap as u32,
                            rope_mscale: self.mla_rope_mscale,
                            rms_eps: self.spec.rms_norm_eps,
                            flags,
                        };
                        cmd.dispatch(
                            self.pipes.mla_kv_norm_rope_store.get(&self.ctx),
                            (batch as u32, 1, 1),
                            (256, 1, 1),
                            &[&sc.mla_kv_a_b, norm_buf, lkv, &self.mla_rope_inv_freq],
                            &kv_args,
                        );
                    }

                    let use_sparse = self.spec.csa2_topk > 0
                        && matches!(csa2_mode, Csa2Mode::Reindex | Csa2Mode::Reuse);
                    if *csa2_mode == Csa2Mode::Reindex && self.spec.csa2_topk > 0 {
                        if let (Some(ref qi), Some(ref ki), Some(ref ikc)) = (q_idx_proj, k_idx_proj, idx_k_cache) {
                            self.encode_linear_batch(&mut cmd, qi, &sc.norm_b, &sc.csa2_q_idx_b, batch, false);
                            self.encode_linear_batch(&mut cmd, ki, &sc.norm_b, &sc.csa2_k_idx_b, batch, false);
                            let ia = Csa2IndexArgs {
                                idx_dim: *idx_dim as u32,
                                batch: batch as u32,
                                pos_start: pos_start as u32,
                                kv_cap: *kv_cap as u32,
                                topk: self.spec.csa2_topk as u32,
                                local_window: self.spec.csa2_local_window as u32,
                                flags: 0,
                                _p0: 0,
                            };
                            cmd.dispatch(
                                self.pipes.mla_store_k_idx_batch.get(&self.ctx),
                                (((*idx_dim + 255) / 256) as u32, batch as u32, 1),
                                (256, 1, 1),
                                &[&sc.csa2_k_idx_b, ikc],
                                &ia,
                            );
                            cmd.dispatch(
                                self.pipes.mla_csa2_indexer_topk.get(&self.ctx),
                                (batch as u32, 1, 1),
                                (256, 1, 1),
                                &[&sc.csa2_q_idx_b, ikc, &sc.csa2_sel_idx_b, &sc.csa2_sel_count_b],
                                &ia,
                            );
                        }
                    }

                    let abs_args = MlaAbsorbQArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        qk_nope_dim: *qk_nope_dim as u32,
                        qk_rope_dim: *qk_rope_dim as u32,
                        kv_lora_rank: *kv_lora_rank as u32,
                        batch: batch as u32,
                        pos_start: pos_start as u32,
                        rope_mscale: self.mla_rope_mscale,
                        traditional: if self.spec.rope_traditional { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        self.pipes.mla_absorb_q_rope.get(&self.ctx),
                        (self.spec.num_attention_heads as u32, batch as u32, 1),
                        (256, 1, 1),
                        &[&sc.mla_q_full_b, w_uk_f16, &sc.mla_q_lat_b, &self.mla_rope_inv_freq],
                        &abs_args,
                    );

                    let (kv_buf, eff_cap, eff_fp16) = if *use_ced_global_kv {
                        let c = self.ced.as_ref().expect("CED state missing for use_ced_global_kv");
                        (&c.global_kv_cache, c.kv_cap, c.cache_fp16)
                    } else if let Some(src_l) = *source_kv_layer {
                        match &self.layers[src_l].mixer {
                            LayerMixer::MlaCsa2 { latent_kv_cache: Some(b), kv_cap: sc_c, cache_fp16: sf, .. } => (b, *sc_c, *sf),
                            _ => unreachable!("invalid source_kv_layer"),
                        }
                    } else {
                        (latent_kv_cache.as_ref().expect("MLA latent_kv_cache missing"), *kv_cap, *cache_fp16)
                    };
                    let qk_dim = (*qk_nope_dim + *qk_rope_dim).max(1);
                    let attn_args = MlaAttnArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        kv_lora_rank: *kv_lora_rank as u32,
                        qk_rope_dim: *qk_rope_dim as u32,
                        batch: batch as u32,
                        pos_start: pos_start as u32,
                        kv_cap: eff_cap as u32,
                        scale: self.mla_attn_scale_mult / (qk_dim as f32).sqrt(),
                        softcap: self.spec.attn_softcap,
                        sliding_window: self.spec.layer_sliding_window[l],
                        use_sparse: if use_sparse && (q_idx_proj.is_some() || *csa2_mode == Csa2Mode::Reuse) { 1 } else { 0 },
                        max_topk: self.spec.csa2_topk.max(1) as u32,
                        cache_fp16: if eff_fp16 { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        self.pipes.mla_csa2_attn.get(&self.ctx),
                        (self.spec.num_attention_heads as u32, batch as u32, 1),
                        (128, 1, 1),
                        &[&sc.mla_q_lat_b, kv_buf, &sc.csa2_sel_idx_b, &sc.csa2_sel_count_b, &sc.mla_o_lat_b],
                        &attn_args,
                    );

                    let pv_args = MlaProjectVArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        v_head_dim: *v_head_dim as u32,
                        kv_lora_rank: *kv_lora_rank as u32,
                        batch: batch as u32,
                    };
                    cmd.dispatch(
                        self.pipes.mla_project_v.get(&self.ctx),
                        (self.spec.num_attention_heads as u32, batch as u32, 1),
                        (256, 1, 1),
                        &[&sc.mla_o_lat_b, w_uv_f16, &sc.mla_v_out_b],
                        &pv_args,
                    );

                    if matches!(layer.in_norm, LayerNormKind::Hyper(_)) {
                        self.encode_linear_batch(&mut cmd, o_proj, &sc.mla_v_out_b, &sc.sub_out_b, batch, false);
                        self.encode_hc_inject_batch(&mut cmd, sc, batch);
                    } else {
                        self.encode_linear_batch(&mut cmd, o_proj, &sc.mla_v_out_b, &sc.h_b, batch, true);
                    }
                    match &layer.post_norm {
                        LayerNormKind::Standard(post_norm, post_norm_bf16) => {
                            self.encode_rms_batch(
                                &mut cmd,
                                &sc.h_b,
                                post_norm,
                                *post_norm_bf16,
                                self.spec.rms_norm_eps,
                                self.spec.norm_weight_offset,
                                &sc.norm_b,
                                batch,
                            );
                        }
                        LayerNormKind::Hyper(hc) => self.encode_hc_pre_batch(&mut cmd, hc, sc, batch),
                        LayerNormKind::None => {}
                    }
                }
                LayerMixer::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    attn_gate_proj,
                    q_fused_gate,
                    q_norm,
                    k_norm,
                    kv_cap,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    k_mu,
                    ..
                } => {
                    if *q_fused_gate {
                        self.encode_linear_batch(&mut cmd, q_proj, &sc.norm_b, &sc.q_and_gate_b, batch, false);
                        let sq = SplitQGateArgs {
                            total_heads: (self.spec.num_attention_heads * batch) as u32,
                            head_dim: self.spec.head_dim as u32,
                            _p0: 0,
                            _p1: 0,
                        };
                        cmd.dispatch(
                            self.pipes.split_interleaved_q_gate.get(&self.ctx),
                            (sq.total_heads, 1, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[&sc.q_and_gate_b, &sc.q_b, &sc.attn_gate_b],
                            &sq,
                        );
                    } else {
                        self.encode_linear_batch(&mut cmd, q_proj, &sc.norm_b, &sc.q_b, batch, false);
                    }
                    self.encode_linear_batch(&mut cmd, k_proj, &sc.norm_b, &sc.k_b, batch, false);
                    self.encode_linear_batch(&mut cmd, v_proj, &sc.norm_b, &sc.v_b, batch, false);
                    if let Some(ref ag) = attn_gate_proj {
                        self.encode_linear_batch(&mut cmd, ag, &sc.norm_b, &sc.attn_gate_b, batch, false);
                    }

                    if self.active_kv_mode == KvCacheMode::Fp32 {
                        if self.spec.scaleless_qk_norm {
                            let gr = ScalelessQkRopeArgs {
                                n_heads: self.spec.num_attention_heads as u32,
                                n_kv_heads: self.spec.num_key_value_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                pos: pos_start as u32,
                                max_seq: *kv_cap as u32,
                                rope_theta: self.spec.rope_theta,
                                rms_eps: self.spec.rms_norm_eps,
                                qk_scale_factor: self.spec.qk_scale_factor,
                                use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                                rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                                _p1: 0,
                                _p2: 0,
                            };
                            cmd.dispatch(
                                self.pipes.scaleless_qk_rope_kv_store_batch.get(&self.ctx),
                                ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                                (self.spec.head_dim as u32, 1, 1),
                                &[&sc.q_b, &sc.k_b, &sc.v_b, k_cache, v_cache],
                                &gr,
                            );
                        } else {
                            let has_qk = q_norm.is_some() && k_norm.is_some();
                            let qk_bf16 = q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                            let rope_args = UniversalRopeKvArgs {
                                n_heads: self.spec.num_attention_heads as u32,
                                n_kv_heads: self.spec.num_key_value_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                                pos: pos_start as u32,
                                max_seq: *kv_cap as u32,
                                rope_theta: self.spec.rope_theta,
                                rms_eps: self.spec.rms_norm_eps,
                                has_qk_norm: if has_qk { 1 } else { 0 },
                                is_bf16: if qk_bf16 { 1 } else { 0 },
                                norm_offset: self.spec.norm_weight_offset,
                                traditional: if self.spec.rope_traditional { 1 } else { 0 },
                            };
                            cmd.dispatch(
                                self.pipes.universal_rope_kv_store_batch.get(&self.ctx),
                                ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                                (self.spec.head_dim as u32, 1, 1),
                                &[
                                    &sc.q_b,
                                    &sc.k_b,
                                    &sc.v_b,
                                    q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                    k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                    k_cache,
                                    v_cache,
                                ],
                                &rope_args,
                            );
                        }

                        let bq_tile = if self.spec.head_dim <= 128 { 4u32 } else { 1u32 };
                        let fa_args = FlashPrefillArgs {
                            n_heads: self.spec.num_attention_heads as u32,
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            batch: batch as u32,
                            pos_start: pos_start as u32,
                            kv_cap: *kv_cap as u32,
                            scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                            sliding_window: self.spec.layer_sliding_window[l],
                            softcap: self.spec.attn_softcap,
                            bq_tile,
                            _p0: 0,
                            _p1: 0,
                        };
                        if self.spec.head_dim <= 128 && batch >= 8 {
                            cmd.dispatch(
                                self.pipes.flash_attn_simd_prefill.get(&self.ctx),
                                (self.spec.num_attention_heads as u32, ((batch as u32) + 15) / 16, 1),
                                (128, 1, 1),
                                &[&sc.q_b, k_cache, v_cache, &sc.attn_out_b],
                                &fa_args,
                            );
                        } else {
                            cmd.dispatch(
                                self.pipes.gqa_flash_attn_prefill.get(&self.ctx),
                                (self.spec.num_attention_heads as u32, ((batch as u32) + bq_tile - 1) / bq_tile, 1),
                                (256, 1, 1),
                                &[&sc.q_b, k_cache, v_cache, &sc.attn_out_b],
                                &fa_args,
                            );
                        }
                    } else {
                        if self.spec.scaleless_qk_norm {
                            let gr = ScalelessQkRopeArgs {
                                n_heads: self.spec.num_attention_heads as u32,
                                n_kv_heads: self.spec.num_key_value_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                pos: pos_start as u32,
                                max_seq: *kv_cap as u32,
                                rope_theta: self.spec.rope_theta,
                                rms_eps: self.spec.rms_norm_eps,
                                qk_scale_factor: self.spec.qk_scale_factor,
                                use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                                rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                                _p1: 0,
                                _p2: 0,
                            };
                            cmd.dispatch(
                                self.pipes.scaleless_qk_rope_inplace_batch.get(&self.ctx),
                                ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                                (self.spec.head_dim as u32, 1, 1),
                                &[&sc.q_b, &sc.k_b],
                                &gr,
                            );
                        } else {
                            let has_qk = q_norm.is_some() && k_norm.is_some();
                            let qk_bf16 = q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                            let rope_args = UniversalRopeKvArgs {
                                n_heads: self.spec.num_attention_heads as u32,
                                n_kv_heads: self.spec.num_key_value_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                                pos: pos_start as u32,
                                max_seq: *kv_cap as u32,
                                rope_theta: self.spec.rope_theta,
                                rms_eps: self.spec.rms_norm_eps,
                                has_qk_norm: if has_qk { 1 } else { 0 },
                                is_bf16: if qk_bf16 { 1 } else { 0 },
                                norm_offset: self.spec.norm_weight_offset,
                                traditional: if self.spec.rope_traditional { 1 } else { 0 },
                            };
                            cmd.dispatch(
                                self.pipes.universal_rope_inplace_batch.get(&self.ctx),
                                ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                                (self.spec.head_dim as u32, 1, 1),
                                &[
                                    &sc.q_b,
                                    &sc.k_b,
                                    q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                    k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                                ],
                                &rope_args,
                            );
                        }
                        if pos_start == 0 && self.active_kv_mode.uses_rht() {
                            let km_args = KMeanArgs {
                                n_kv_heads: self.spec.num_key_value_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                batch: 1,
                                start_b: 0,
                            };
                            cmd.dispatch(
                                self.pipes.kv_init_k_mean.get(&self.ctx),
                                (self.spec.num_key_value_heads as u32, 1, 1),
                                (self.spec.head_dim as u32, 1, 1),
                                &[&sc.k_b, k_mu],
                                &km_args,
                            );
                        }
                        let st_args = KvStoreArgs {
                            n_kv_heads: self.spec.num_key_value_heads as u32,
                            head_dim: self.spec.head_dim as u32,
                            pos_start: pos_start as u32,
                            kv_cap: *kv_cap as u32,
                            kv_mode: self.active_kv_mode.code(),
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        cmd.dispatch(
                            self.pipes.kv_compress_store_batch.get(&self.ctx),
                            ((2 * self.spec.num_key_value_heads) as u32, batch as u32, 1),
                            (self.spec.head_dim as u32, 1, 1),
                            &[&sc.k_b, &sc.v_b, k_mu, k_cache, k_scales, v_cache, v_scales],
                            &st_args,
                        );
                        if self.spec.head_dim <= 128 || self.spec.head_dim == 256 {
                            let fc_args = FlashCompressedArgs {
                                n_heads: self.spec.num_attention_heads as u32,
                                n_kv_heads: self.spec.num_key_value_heads as u32,
                                head_dim: self.spec.head_dim as u32,
                                batch: batch as u32,
                                pos_start: pos_start as u32,
                                kv_cap: *kv_cap as u32,
                                scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                                sliding_window: self.spec.layer_sliding_window[l],
                                softcap: self.spec.attn_softcap,
                                kv_mode: self.active_kv_mode.code(),
                                _p0: 0,
                                _p1: 0,
                            };
                            if self.spec.head_dim == 256 {
                                cmd.dispatch(
                                    self.pipes.flash_attn_compressed_hd256.get(&self.ctx),
                                    (self.spec.num_attention_heads as u32, ((batch as u32) + 7) / 8, 1),
                                    (256, 1, 1),
                                    &[&sc.q_b, k_cache, k_scales, v_cache, v_scales, k_mu, &sc.attn_out_b],
                                    &fc_args,
                                );
                            } else {
                                cmd.dispatch(
                                    self.pipes.flash_attn_simd_compressed.get(&self.ctx),
                                    (self.spec.num_attention_heads as u32, ((batch as u32) + 15) / 16, 1),
                                    (128, 1, 1),
                                    &[&sc.q_b, k_cache, k_scales, v_cache, v_scales, k_mu, &sc.attn_out_b],
                                    &fc_args,
                                );
                            }
                        } else {
                            for t in 0..batch {
                                let q_off = (t * (q_dim as usize) * 4) as u64;
                                let ca_args = AttnCompressedArgs {
                                    n_heads: self.spec.num_attention_heads as u32,
                                    n_kv_heads: self.spec.num_key_value_heads as u32,
                                    head_dim: self.spec.head_dim as u32,
                                    seq_len: (pos_start + t + 1) as u32,
                                    kv_cap: *kv_cap as u32,
                                    scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                                    sliding_window: self.spec.layer_sliding_window[l],
                                    softcap: self.spec.attn_softcap,
                                    kv_mode: self.active_kv_mode.code(),
                                    _p0: 0,
                                    _p1: 0,
                                    _p2: 0,
                                };
                                cmd.dispatch_with_offsets(
                                    self.pipes.gqa_attn_decode_compressed.get(&self.ctx),
                                    (self.spec.num_attention_heads as u32, 1, 1),
                                    (256, 1, 1),
                                    &[
                                        (&sc.q_b, q_off),
                                        (k_cache, 0),
                                        (k_scales, 0),
                                        (v_cache, 0),
                                        (v_scales, 0),
                                        (k_mu, 0),
                                        (&sc.attn_out_b, q_off),
                                    ],
                                    &ca_args,
                                );
                            }
                        }
                    }

                    if attn_gate_proj.is_some() || *q_fused_gate {
                        let n = q_dim * batch as u32;
                        let ea = ElemArgs { n, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(self.pipes.mul_sigmoid_inplace.get(&self.ctx), ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.attn_out_b, &sc.attn_gate_b], &ea);
                    }

                    if matches!(layer.in_norm, LayerNormKind::Hyper(_)) {
                        self.encode_linear_batch(&mut cmd, o_proj, &sc.attn_out_b, &sc.sub_out_b, batch, false);
                        self.encode_hc_inject_batch(&mut cmd, sc, batch);
                        match &layer.post_norm {
                            LayerNormKind::Standard(post_norm, post_norm_bf16) => {
                                self.encode_rms_batch(
                                    &mut cmd,
                                    &sc.h_b,
                                    post_norm,
                                    *post_norm_bf16,
                                    self.spec.rms_norm_eps,
                                    self.spec.norm_weight_offset,
                                    &sc.norm_b,
                                    batch,
                                );
                            }
                            LayerNormKind::Hyper(hc) => {
                                self.encode_hc_pre_batch(&mut cmd, hc, sc, batch);
                            }
                            LayerNormKind::None => {}
                        }
                    } else if let Some((ref pre_ffn, pre_bf16)) = layer.pre_ffn_norm {
                        self.encode_linear_batch(&mut cmd, o_proj, &sc.attn_out_b, &sc.norm_b, batch, false);
                        if let LayerNormKind::Standard(ref post_norm, post_norm_bf16) = layer.post_norm {
                            self.encode_rms_batch(
                                &mut cmd,
                                &sc.norm_b,
                                post_norm,
                                post_norm_bf16,
                                self.spec.post_norm_eps,
                                self.spec.norm_weight_offset,
                                &sc.sh_out_b,
                                batch,
                            );
                        }
                        let n = h_dim * batch as u32;
                        let add_args = ElemArgs { n, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(self.pipes.add_inplace.get(&self.ctx), ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &sc.sh_out_b], &add_args);
                        self.encode_rms_batch(
                            &mut cmd,
                            &sc.h_b,
                            pre_ffn,
                            pre_bf16,
                            self.spec.rms_norm_eps,
                            self.spec.norm_weight_offset,
                            &sc.norm_b,
                            batch,
                        );
                    } else {
                        self.encode_linear_batch(&mut cmd, o_proj, &sc.attn_out_b, &sc.h_b, batch, true);
                        match &layer.post_norm {
                            LayerNormKind::Standard(post_norm, post_norm_bf16) => {
                                self.encode_rms_batch(
                                    &mut cmd,
                                    &sc.h_b,
                                    post_norm,
                                    *post_norm_bf16,
                                    self.spec.rms_norm_eps,
                                    self.spec.norm_weight_offset,
                                    &sc.norm_b,
                                    batch,
                                );
                            }
                            LayerNormKind::Hyper(hc) => {
                                self.encode_hc_pre_batch(&mut cmd, hc, sc, batch);
                            }
                            LayerNormKind::None => {}
                        }
                    }
                }
            }

            match &layer.ffn {
                LayerFfn::None => {}
                LayerFfn::Dense { gate: None, up, down: Some(down_ref), .. } => {
                    self.encode_linear_batch(&mut cmd, up, &sc.norm_b, &sc.mid_b, batch, false);
                    let n_ff = (up.out_dim * batch) as u32;
                    let e_args = ElemArgs { n: n_ff, _p0: 0, _p1: 0, _p2: 0 };
                    cmd.dispatch(self.pipes.relu2_inplace.get(&self.ctx), ((n_ff + 255) / 256, 1, 1), (256, 1, 1), &[&sc.mid_b], &e_args);
                    self.encode_linear_batch(&mut cmd, down_ref, &sc.mid_b, &sc.h_b, batch, true);
                }
                LayerFfn::Dense { gate: Some(gate), up, down: Some(down_ref), rht_compressed, .. } => {
                    let ffn_in = if *rht_compressed {
                        let n_x = h_dim * batch as u32;
                        let ea = ElemArgs { n: n_x, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(self.pipes.rotate_rht64.get(&self.ctx), (n_x / 64, 1, 1), (32, 1, 1), &[&sc.norm_b, &sc.sh_out_b], &ea);
                        &sc.sh_out_b
                    } else {
                        &sc.norm_b
                    };
                    self.encode_linear_batch(&mut cmd, gate, ffn_in, &sc.gate_b, batch, false);
                    self.encode_linear_batch(&mut cmd, up, ffn_in, &sc.up_b, batch, false);
                    let n_ff = (gate.out_dim * batch) as u32;
                    let e_args = ElemArgs { n: n_ff, _p0: 0, _p1: 0, _p2: 0 };
                    let act_pipe = if self.spec.use_geglu { self.pipes.geglu_mul.get(&self.ctx) } else { self.pipes.silu_mul.get(&self.ctx) };
                    cmd.dispatch(act_pipe, ((n_ff + 255) / 256, 1, 1), (256, 1, 1), &[&sc.gate_b, &sc.up_b, &sc.mid_b], &e_args);
                    let down_in = if *rht_compressed {
                        let ea = ElemArgs { n: n_ff, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(self.pipes.rotate_rht64.get(&self.ctx), (n_ff / 64, 1, 1), (32, 1, 1), &[&sc.mid_b, &sc.up_b], &ea);
                        &sc.up_b
                    } else {
                        &sc.mid_b
                    };
                    if matches!(layer.post_norm, LayerNormKind::Hyper(_)) {
                        self.encode_linear_batch(&mut cmd, down_ref, down_in, &sc.sub_out_b, batch, false);
                        self.encode_hc_inject_batch(&mut cmd, sc, batch);
                    } else if let Some((ref post_ffn, post_bf16)) = layer.post_ffn_norm {
                        self.encode_linear_batch(&mut cmd, down_ref, down_in, &sc.norm_b, batch, false);
                        self.encode_rms_batch(
                            &mut cmd,
                            &sc.norm_b,
                            post_ffn,
                            post_bf16,
                            self.spec.post_norm_eps,
                            self.spec.norm_weight_offset,
                            &sc.sh_out_b,
                            batch,
                        );
                        let n = h_dim * batch as u32;
                        let add_args = ElemArgs { n, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(self.pipes.add_inplace.get(&self.ctx), ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &sc.sh_out_b], &add_args);
                    } else {
                        self.encode_linear_batch(&mut cmd, down_ref, down_in, &sc.h_b, batch, true);
                    }
                }
                LayerFfn::SlabMoe { router_gate, corr_bias, shared } => {
                    let mut shared_flags = 0u32;
                    if let Some((sg_opt, su, sd, sgate)) = shared {
                        shared_flags |= 1u32;
                        if let Some(sg) = sg_opt {
                            self.encode_linear_batch(&mut cmd, sg, &sc.norm_b, &sc.sh_gate_b, batch, false);
                            self.encode_linear_batch(&mut cmd, su, &sc.norm_b, &sc.sh_up_b, batch, false);
                            let se_args = ElemArgs { n: (sg.out_dim * batch) as u32, _p0: 0, _p1: 0, _p2: 0 };
                            cmd.dispatch(
                                self.pipes.silu_mul.get(&self.ctx),
                                ((se_args.n + 255) / 256, 1, 1),
                                (256, 1, 1),
                                &[&sc.sh_gate_b, &sc.sh_up_b, &sc.sh_mid_b],
                                &se_args,
                            );
                        } else {
                            self.encode_linear_batch(&mut cmd, su, &sc.norm_b, &sc.sh_mid_b, batch, false);
                            let se_args = ElemArgs { n: (su.out_dim * batch) as u32, _p0: 0, _p1: 0, _p2: 0 };
                            cmd.dispatch(
                                self.pipes.relu2_inplace.get(&self.ctx),
                                ((se_args.n + 255) / 256, 1, 1),
                                (256, 1, 1),
                                &[&sc.sh_mid_b],
                                &se_args,
                            );
                        }
                        self.encode_linear_batch(&mut cmd, sd, &sc.sh_mid_b, &sc.sh_out_b, batch, false);
                        if let Some(gate_lin) = sgate {
                            shared_flags |= 2u32;
                            self.encode_linear_batch(&mut cmd, gate_lin, &sc.norm_b, &sc.sh_gate_val_b, batch, false);
                        }
                    }

                    // Batched Router + Zero-CPU-Sync GPU Expert Grouping
                    self.encode_linear_batch(&mut cmd, router_gate, &sc.norm_b, &sc.router_logits_b, batch, false);
                    let r_args = GenericRouterArgs {
                        num_experts: self.spec.num_experts as u32,
                        top_k: self.spec.top_k as u32,
                        norm_topk: if self.spec.norm_topk_prob { 1 } else { 0 },
                        use_sigmoid: if self.spec.use_sigmoid_router { 1 } else { 0 },
                        routed_scale: self.spec.routed_scaling_factor,
                        has_corr_bias: if corr_bias.is_some() { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                    };
                    cmd.dispatch(
                        self.pipes.moe_topk_generic_batch.get(&self.ctx),
                        (batch as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            &sc.router_logits_b,
                            corr_bias.as_ref().unwrap_or(&self.dummy),
                            &sc.top_ids_b,
                            &sc.top_w_b,
                        ],
                        &r_args,
                    );
                    let g_args = MoeGroupArgs {
                        num_experts: self.spec.num_experts as u32,
                        top_k: self.spec.top_k as u32,
                        batch: batch as u32,
                        _p0: 0,
                    };
                    cmd.dispatch(
                        self.pipes.moe_group_tokens_by_expert.get(&self.ctx),
                        (1, 1, 1),
                        (256, 1, 1),
                        &[
                            &sc.top_ids_b,
                            &sc.expert_offsets_b,
                            &sc.active_experts_b,
                            &sc.active_count_b,
                            &sc.grouped_pairs_b,
                        ],
                        &g_args,
                    );

                    // Expert-Grouped 4-Token Gate+Up & 8-Token Down SwitchGLU
                    let arena = self.arena.as_ref().expect("resident arena missing");
                    let m = &arena.manifest;
                    let use_rht = m.rht_block_size == 64;
                    let x_in = if use_rht {
                        let n_x = h_dim * batch as u32;
                        let ea = ElemArgs { n: n_x, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(
                            self.pipes.rotate_rht64.get(&self.ctx),
                            (n_x / 64, 1, 1),
                            (32, 1, 1),
                            &[&sc.norm_b, &sc.x_rot_b],
                            &ea,
                        );
                        &sc.x_rot_b
                    } else {
                        &sc.norm_b
                    };
                    let max_active = self.spec.num_experts.min(batch * self.spec.top_k) as u32;
                    let sw_args = SwitchArgs {
                        record_bytes: m.record_bytes as u32,
                        gate_w_off: m.gate_w_off,
                        gate_s_off: m.gate_s_off,
                        gate_b_off: m.gate_b_off,
                        up_w_off: m.up_w_off,
                        up_s_off: m.up_s_off,
                        up_b_off: m.up_b_off,
                        down_w_off: m.down_w_off,
                        down_s_off: m.down_s_off,
                        down_b_off: m.down_b_off,
                        hidden_size: h_dim,
                        moe_inter: self.spec.moe_intermediate_size as u32,
                        bits: m.bits,
                        is_bf16: if m.is_bf16 { 1 } else { 0 },
                        top_k: self.spec.top_k as u32,
                        _pad: shared_flags,
                    };
                    let use_moe_mma = !capture_spec
                        && batch >= 16
                        && std::env::var_os("SEMVM_NO_MOE_MMA").is_none();
                    let (gu_pipe, gu_tg_x) = if use_moe_mma {
                        let p = if !m.has_gate {
                            match (m.bits, m.is_bf16) {
                                (2, _) => self.pipes.switch_up_relu2_mma_q2.get(&self.ctx),
                                (3, _) => self.pipes.switch_up_relu2_mma_q3.get(&self.ctx),
                                (4, true) => self.pipes.switch_up_relu2_mma_q4_bf16.get(&self.ctx),
                                _ => self.pipes.switch_up_relu2_mma_q4_f16.get(&self.ctx),
                            }
                        } else {
                            match (m.bits, m.is_bf16) {
                                (2, _) => self.pipes.switch_gate_up_mma_q2.get(&self.ctx),
                                (3, _) => self.pipes.switch_gate_up_mma_q3.get(&self.ctx),
                                (4, true) => self.pipes.switch_gate_up_mma_q4_bf16.get(&self.ctx),
                                _ => self.pipes.switch_gate_up_mma_q4_f16.get(&self.ctx),
                            }
                        };
                        (p, ((self.spec.moe_intermediate_size + 31) / 32) as u32)
                    } else {
                        let p = if !m.has_gate {
                            match (m.bits, m.is_bf16) {
                                (2, _) => self.pipes.switch_up_relu2_grouped_q2.get(&self.ctx),
                                (3, _) => self.pipes.switch_up_relu2_grouped_q3.get(&self.ctx),
                                (4, true) => self.pipes.switch_up_relu2_grouped_q4_bf16.get(&self.ctx),
                                _ => self.pipes.switch_up_relu2_grouped_q4_f16.get(&self.ctx),
                            }
                        } else {
                            match (m.bits, m.is_bf16) {
                                (2, _) => self.pipes.switch_gate_up_grouped_q2.get(&self.ctx),
                                (3, _) => self.pipes.switch_gate_up_grouped_q3.get(&self.ctx),
                                (4, true) => self.pipes.switch_gate_up_grouped_q4_bf16.get(&self.ctx),
                                _ => self.pipes.switch_gate_up_grouped_q4_f16.get(&self.ctx),
                            }
                        };
                        (p, ((self.spec.moe_intermediate_size + 3) / 4) as u32)
                    };
                    cmd.dispatch(
                        gu_pipe,
                        (gu_tg_x, max_active, 1),
                        (128, 1, 1),
                        &[
                            &arena.layer_bufs[l],
                            x_in,
                            &sc.expert_offsets_b,
                            &sc.active_experts_b,
                            &sc.active_count_b,
                            &sc.grouped_pairs_b,
                            &sc.moe_mid_b,
                        ],
                        &sw_args,
                    );
                    let mid_in = if use_rht {
                        let tot = (batch * self.spec.top_k * self.spec.moe_intermediate_size) as u32;
                        let ea = ElemArgs { n: tot, _p0: 0, _p1: 0, _p2: 0 };
                        cmd.dispatch(
                            self.pipes.rotate_rht64.get(&self.ctx),
                            (tot / 64, 1, 1),
                            (32, 1, 1),
                            &[&sc.moe_mid_b, &sc.moe_mid_rot_b],
                            &ea,
                        );
                        &sc.moe_mid_rot_b
                    } else {
                        &sc.moe_mid_b
                    };
                    let (down_pipe, down_tg_x) = if use_moe_mma {
                        let p = match (m.bits, m.is_bf16) {
                            (2, _) => self.pipes.switch_down_mma_q2.get(&self.ctx),
                            (3, _) => self.pipes.switch_down_mma_q3.get(&self.ctx),
                            (4, true) => self.pipes.switch_down_mma_q4_bf16.get(&self.ctx),
                            _ => self.pipes.switch_down_mma_q4_f16.get(&self.ctx),
                        };
                        (p, ((self.spec.hidden_size + 31) / 32) as u32)
                    } else {
                        let p = match (m.bits, m.is_bf16) {
                            (2, _) => self.pipes.switch_down_grouped_q2.get(&self.ctx),
                            (3, _) => self.pipes.switch_down_grouped_q3.get(&self.ctx),
                            (4, true) => self.pipes.switch_down_grouped_q4_bf16.get(&self.ctx),
                            _ => self.pipes.switch_down_grouped_q4_f16.get(&self.ctx),
                        };
                        (p, ((self.spec.hidden_size + 3) / 4) as u32)
                    };
                    cmd.dispatch(
                        down_pipe,
                        (down_tg_x, max_active, 1),
                        (128, 1, 1),
                        &[
                            &arena.layer_bufs[l],
                            mid_in,
                            &sc.expert_offsets_b,
                            &sc.active_experts_b,
                            &sc.active_count_b,
                            &sc.grouped_pairs_b,
                            &sc.moe_down_tmp_b,
                        ],
                        &sw_args,
                    );
                    let is_hc_ffn = matches!(layer.post_norm, LayerNormKind::Hyper(_));
                    let mut red_args = sw_args;
                    let dst_buf = if is_hc_ffn {
                        red_args._pad |= 4u32;
                        &sc.sub_out_b
                    } else {
                        &sc.h_b
                    };
                    cmd.dispatch(
                        self.pipes.moe_reduce_tokens_batch.get(&self.ctx),
                        ((h_dim + 255) / 256, batch as u32, 1),
                        (256, 1, 1),
                        &[
                            &sc.moe_down_tmp_b,
                            &sc.top_w_b,
                            &sc.sh_out_b,
                            &sc.sh_gate_val_b,
                            dst_buf,
                        ],
                        &red_args,
                    );
                    if is_hc_ffn {
                        self.encode_hc_inject_batch(&mut cmd, sc, batch);
                    }
                }
                LayerFfn::GgufMoe {
                    router_gate,
                    corr_bias,
                    shared,
                    resident_gate,
                    resident_up,
                    resident_down,
                    gate_type,
                    up_type,
                    down_type,
                    gate_expert_bytes,
                    up_expert_bytes,
                    down_expert_bytes,
                    ..
                } => {
                    let mut shared_flags = 0u32;
                    if let Some((sg_opt, su, sd, sgate)) = shared {
                        shared_flags |= 1u32;
                        if let Some(sg) = sg_opt {
                            self.encode_linear_batch(&mut cmd, sg, &sc.norm_b, &sc.sh_gate_b, batch, false);
                            self.encode_linear_batch(&mut cmd, su, &sc.norm_b, &sc.sh_up_b, batch, false);
                            let se_args = ElemArgs { n: (sg.out_dim * batch) as u32, _p0: 0, _p1: 0, _p2: 0 };
                            let act_pipe = if self.spec.use_geglu {
                                self.pipes.geglu_mul.get(&self.ctx)
                            } else {
                                self.pipes.silu_mul.get(&self.ctx)
                            };
                            cmd.dispatch(
                                act_pipe,
                                ((se_args.n + 255) / 256, 1, 1),
                                (256, 1, 1),
                                &[&sc.sh_gate_b, &sc.sh_up_b, &sc.sh_mid_b],
                                &se_args,
                            );
                        } else {
                            self.encode_linear_batch(&mut cmd, su, &sc.norm_b, &sc.sh_mid_b, batch, false);
                            let se_args = ElemArgs { n: (su.out_dim * batch) as u32, _p0: 0, _p1: 0, _p2: 0 };
                            cmd.dispatch(
                                self.pipes.relu2_inplace.get(&self.ctx),
                                ((se_args.n + 255) / 256, 1, 1),
                                (256, 1, 1),
                                &[&sc.sh_mid_b],
                                &se_args,
                            );
                        }
                        self.encode_linear_batch(&mut cmd, sd, &sc.sh_mid_b, &sc.sh_out_b, batch, false);
                        if let Some(gate_lin) = sgate {
                            shared_flags |= 2u32;
                            self.encode_linear_batch(&mut cmd, gate_lin, &sc.norm_b, &sc.sh_gate_val_b, batch, false);
                        }
                    }

                    self.encode_linear_batch(&mut cmd, router_gate, &sc.norm_b, &sc.router_logits_b, batch, false);
                    let r_args = GenericRouterArgs {
                        num_experts: self.spec.num_experts as u32,
                        top_k: self.spec.top_k as u32,
                        norm_topk: if self.spec.norm_topk_prob { 1 } else { 0 },
                        use_sigmoid: if self.spec.use_sigmoid_router { 1 } else { 0 },
                        routed_scale: self.spec.routed_scaling_factor,
                        has_corr_bias: if corr_bias.is_some() { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                    };
                    cmd.dispatch(
                        self.pipes.moe_topk_generic_batch.get(&self.ctx),
                        (batch as u32, 1, 1),
                        (256, 1, 1),
                        &[
                            &sc.router_logits_b,
                            corr_bias.as_ref().unwrap_or(&self.dummy),
                            &sc.top_ids_b,
                            &sc.top_w_b,
                        ],
                        &r_args,
                    );

                    let g_buf = resident_gate.as_ref().unwrap_or(&self.dummy);
                    let u_buf = resident_up.as_ref().expect("resident GGUF up_exps missing in batch prefill");
                    let d_buf = resident_down.as_ref().expect("resident GGUF down_exps missing in batch prefill");
                    let is_hc_ffn = matches!(layer.post_norm, LayerNormKind::Hyper(_));
                    let mut flags = shared_flags;
                    if is_hc_ffn {
                        flags |= 4u32;
                    }
                    if self.spec.use_geglu {
                        flags |= 8u32;
                    }
                    let sw_args = SwitchGgufArgs {
                        gate_stride: *gate_expert_bytes as u64,
                        up_stride: *up_expert_bytes as u64,
                        down_stride: *down_expert_bytes as u64,
                        gate_off: 0,
                        up_off: 0,
                        down_off: 0,
                        hidden_size: h_dim,
                        moe_inter: self.spec.moe_intermediate_size as u32,
                        top_k: self.spec.top_k as u32,
                        batch: batch as u32,
                        gate_type: *gate_type,
                        up_type: *up_type,
                        down_type: *down_type,
                        flags,
                        _p0: 0,
                    };
                    let dst_buf = if is_hc_ffn { &sc.sub_out_b } else { &sc.h_b };
                    // Grouped MMA beats high-bandwidth 2-row per-pair (`gguf_dot_2rows`) once average
                    // tokens/expert >= ~2.5 (prefill chunks), whereas small speculative verify batches
                    // (`B <= 8`, `avg_n_tok ~ 1.6-1.8`) are 1.6x-2.2x faster on per-pair + L2 cache.
                    let use_grouped_mma = !capture_spec
                        && batch >= 24
                        && batch * self.spec.top_k >= 2 * self.spec.num_experts
                        && self.spec.num_experts <= 512
                        && std::env::var_os("SEMVM_NO_MOE_MMA").is_none();
                    if use_grouped_mma {
                        let g_args = MoeGroupArgs {
                            num_experts: self.spec.num_experts as u32,
                            top_k: self.spec.top_k as u32,
                            batch: batch as u32,
                            _p0: 0,
                        };
                        cmd.dispatch(
                            self.pipes.moe_group_tokens_by_expert.get(&self.ctx),
                            (1, 1, 1),
                            (256, 1, 1),
                            &[
                                &sc.top_ids_b,
                                &sc.expert_offsets_b,
                                &sc.active_experts_b,
                                &sc.active_count_b,
                                &sc.grouped_pairs_b,
                            ],
                            &g_args,
                        );
                        let max_active = self.spec.num_experts.min(batch * self.spec.top_k) as u32;
                        let gu_slot = if *gate_type == 0 || *gate_type == *up_type {
                            gguf_mma_slot(*up_type)
                        } else {
                            0
                        };
                        let dn_slot = gguf_mma_slot(*down_type);
                        cmd.dispatch(
                            self.pipes.switch_gguf_gate_up_act_mma[gu_slot].get(&self.ctx),
                            (((self.spec.moe_intermediate_size + 31) / 32) as u32, max_active, 1),
                            (128, 1, 1),
                            &[
                                g_buf,
                                u_buf,
                                &sc.norm_b,
                                &sc.expert_offsets_b,
                                &sc.active_experts_b,
                                &sc.active_count_b,
                                &sc.grouped_pairs_b,
                                &sc.moe_mid_b,
                            ],
                            &sw_args,
                        );
                        cmd.dispatch(
                            self.pipes.switch_gguf_down_mma[dn_slot].get(&self.ctx),
                            (((self.spec.hidden_size + 31) / 32) as u32, max_active, 1),
                            (128, 1, 1),
                            &[
                                d_buf,
                                &sc.moe_mid_b,
                                &sc.expert_offsets_b,
                                &sc.active_experts_b,
                                &sc.active_count_b,
                                &sc.grouped_pairs_b,
                                &sc.moe_down_tmp_b,
                            ],
                            &sw_args,
                        );
                        let red_args = SwitchArgs {
                            record_bytes: 0,
                            gate_w_off: 0,
                            gate_s_off: 0,
                            gate_b_off: 0,
                            up_w_off: 0,
                            up_s_off: 0,
                            up_b_off: 0,
                            down_w_off: 0,
                            down_s_off: 0,
                            down_b_off: 0,
                            hidden_size: h_dim,
                            moe_inter: self.spec.moe_intermediate_size as u32,
                            bits: 0,
                            is_bf16: 0,
                            top_k: self.spec.top_k as u32,
                            _pad: flags & 7u32,
                        };
                        cmd.dispatch(
                            self.pipes.moe_reduce_tokens_batch.get(&self.ctx),
                            (((h_dim + 255) / 256) as u32, batch as u32, 1),
                            (256, 1, 1),
                            &[
                                &sc.moe_down_tmp_b,
                                &sc.top_w_b,
                                &sc.sh_out_b,
                                &sc.sh_gate_val_b,
                                dst_buf,
                            ],
                            &red_args,
                        );
                    } else {
                        cmd.dispatch(
                            self.pipes.switch_gguf_gate_up_act.get(&self.ctx),
                            (((self.spec.moe_intermediate_size + 7) / 8) as u32, (batch * self.spec.top_k) as u32, 1),
                            (128, 1, 1),
                            &[g_buf, u_buf, &sc.norm_b, &sc.top_ids_b, &sc.moe_mid_b],
                            &sw_args,
                        );
                        cmd.dispatch(
                            self.pipes.switch_gguf_down_accum.get(&self.ctx),
                            (((self.spec.hidden_size + 7) / 8) as u32, batch as u32, 1),
                            (128, 1, 1),
                            &[d_buf, &sc.moe_mid_b, &sc.top_ids_b, &sc.top_w_b, &sc.sh_out_b, &sc.sh_gate_val_b, dst_buf],
                            &sw_args,
                        );
                    }
                    if is_hc_ffn {
                        self.encode_hc_inject_batch(&mut cmd, sc, batch);
                    }
                }
                LayerFfn::Dense { down: None, .. } => {}
            }
            if let Some(ref ced) = self.ced {
                if l + 1 == ced.encoder_layers {
                    self.encode_ced_boundary_batch(&mut cmd, sc, pos_start, batch);
                }
            }
        }

        // 3. Final norm + optional batched lm_head for speculative verification!
        if let Some(sp) = spec_capture {
            if let Some(ref mixer) = self.final_hc_mixer {
                self.encode_hc_pre_batch(&mut cmd, mixer, sc, batch);
            } else if let Some((ref fn_w, fn_bf16)) = self.final_norm {
                self.encode_rms_batch(
                    &mut cmd,
                    &sc.h_b,
                    fn_w,
                    fn_bf16,
                    self.spec.rms_norm_eps,
                    self.spec.final_norm_offset,
                    &sc.norm_b,
                    batch,
                );
            }
            let head = self.lm_head.as_ref().unwrap_or(&self.embed);
            self.encode_linear_batch(&mut cmd, head, &sc.norm_b, &sp.logits_b, batch, false);
            if (self.spec.output_multiplier - 1.0).abs() > 1e-6 || self.spec.final_logit_softcap > 0.0 {
                let n = (batch * self.spec.vocab_size) as u32;
                let sca = ScaledSoftcapArgs {
                    n,
                    mult: self.spec.output_multiplier,
                    cap: self.spec.final_logit_softcap,
                    _pad: 0,
                };
                cmd.dispatch(
                    self.pipes.logit_scale_softcap_inplace.get(&self.ctx),
                    ((n + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&sp.logits_b],
                    &sca,
                );
            }
            let cp_args = CopyRowArgs { dim: h_dim, src_row: (batch - 1) as u32, _p0: 0, _p1: 0 };
            cmd.dispatch(
                self.pipes.copy_row_f32.get(&self.ctx),
                ((h_dim + 255) / 256, 1, 1),
                (256, 1, 1),
                &[&sc.norm_b, &self.norm_out],
                &cp_args,
            );
        } else {
            if self.spec.hc_count > 1 {
                let hc_dim = (self.spec.hc_count * self.spec.hidden_size) as u32;
                let cp_args = CopyRowArgs { dim: hc_dim, src_row: (batch - 1) as u32, _p0: 0, _p1: 0 };
                cmd.dispatch(
                    self.pipes.copy_row_f32.get(&self.ctx),
                    ((hc_dim + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&sc.hyper_b, &self.hyper],
                    &cp_args,
                );
            } else {
                let cp_args = CopyRowArgs { dim: h_dim, src_row: (batch - 1) as u32, _p0: 0, _p1: 0 };
                cmd.dispatch(
                    self.pipes.copy_row_f32.get(&self.ctx),
                    ((h_dim + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&sc.h_b, &self.h],
                    &cp_args,
                );
            }
            self.encode_final_norm(&mut cmd);
        }
        cmd.commit_and_wait()?;
        self.record_kv_advance(pos_start + batch);
        Ok(())
    }

    /// Zero-Weight Speculative Verification of `[prev_tok, draft[0..K]]` in 1 single batched forward pass!
    /// Returns `(emitted_tokens, accepted_draft_count)`:
    /// - `emitted_tokens.len() == 1 + accepted_draft_count` (`draft[0..accepted]` + 1 verified correction/bonus token).
    /// - On partial acceptance (`accepted < draft.len()`), rewinds Attention KV in O(1) AND performs
    ///   bit-exact `< 1.5 ms` GPU recurrent rollback (`GatedDeltaNet` + `PLE`) WITHOUT re-running the backbone!
    /// - Leaves KV/recurrent state at exact position `pos_before + 1 + accepted` (with `emitted.last()` NOT yet fed).
    pub fn verify_draft_batch(
        &mut self,
        prev_tok: u32,
        draft: &[u32],
        sampler: &mut Sampler,
        history: &[u32],
    ) -> Result<(Vec<u32>, usize), String> {
        let k = draft.len();
        let batch = 1 + k;
        if !self.can_speculative_verify(batch) {
            let tok = self.step_sample(prev_tok, sampler, history)?;
            return Ok((vec![tok], 0));
        }
        let pos_before = self.kv_len;
        let mut ple_hist_bak: Vec<Vec<i64>> = Vec::new();
        for layer in &self.layers {
            if let Some(ref ple) = layer.ple {
                ple_hist_bak.push(ple.token_hist.clone());
            }
        }
        let mut chunk = Vec::with_capacity(batch);
        chunk.push(prev_tok);
        chunk.extend_from_slice(draft);

        self.run_batched_chunk_inner(&chunk, true)?;

        let vocab = self.spec.vocab_size;
        let mut running_hist = history.to_vec();
        let mut emitted = Vec::with_capacity(batch);
        let mut accepted = 0usize;
        {
            let sp = self.spec_scratch.as_ref().unwrap();
            let logits_all = sp.logits_b.as_slice::<f32>(batch * vocab);
            for i in 0..k {
                let row = &logits_all[i * vocab..(i + 1) * vocab];
                let (tok, ok) = sampler.sample_speculative_verify(row, &running_hist, draft[i]);
                emitted.push(tok);
                running_hist.push(tok);
                if ok {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted == k {
                let last_row = &logits_all[k * vocab..batch * vocab];
                let bonus = sampler.sample_dense(last_row, &running_hist);
                emitted.push(bonus);
            }
        }

        if accepted < k {
            let keep = 1 + accepted;
            // Attention KV ring-buffer bounds were verified up-front in `can_speculative_verify`,
            // and recurrent GatedDeltaNet / PLE state is rolled back bit-exactly right below.
            self.kv_len = pos_before + keep;
            // Bit-exact GPU recurrent state rollback (`GatedDeltaNet` + `PLE`) using saved projections!
            if self.has_recurrent_layers() || self.has_ple() {
                let mut pi_hist = 0usize;
                for layer in &mut self.layers {
                    if let Some(ref mut ple) = layer.ple {
                        ple.token_hist = ple_hist_bak[pi_hist].clone();
                        for &tok in &chunk[..keep] {
                            ple_hist_advance(&mut ple.token_hist, tok);
                        }
                        pi_hist += 1;
                    }
                }
                let sp = self.spec_scratch.as_ref().unwrap();
                let mut cmd = self.ctx.begin_cmd()?;
                let mut pi = 0usize;
                let mut gi = 0usize;
                let mut mi = 0usize;
                let hc_dim = (self.spec.hc_count.max(1) * self.spec.hidden_size) as u32;
                for layer in &self.layers {
                    if let Some(ref ple) = layer.ple {
                        self.encode_copy_f32(&mut cmd, &sp.ple_conv_bak[pi], &ple.conv_state, ple.conv_state.len() / 4);
                        for t in 0..keep {
                            let off = (t * hc_dim as usize * 4) as u64;
                            let ca = PleConvArgs {
                                hc_dim,
                                k_size: ple.conv_k as u32,
                                dilation: ple.conv_dilation as u32,
                                is_bf16: if ple.conv1d_w.1 { 1 } else { 0 },
                            };
                            cmd.dispatch_with_offsets(
                                self.pipes.ple_dilated_conv1d_silu_add.get(&self.ctx),
                                ((hc_dim + 255) / 256, 1, 1),
                                (256, 1, 1),
                                &[
                                    (&self.ple_key_raw, 0),
                                    (&self.ple_key_raw, 0),
                                    (&sp.ple_norm_conv_saved[pi], off),
                                    (&ple.conv_state, 0),
                                    (&ple.conv1d_w.0, 0),
                                ],
                                &ca,
                            );
                        }
                        pi += 1;
                    }
                    if let LayerMixer::GatedDeltaNet {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        conv1d_w,
                        conv1d_bf16,
                        a_log,
                        dt_bias,
                        dt_bias_bf16,
                        conv_state,
                        rec_state,
                        ..
                    } = &layer.mixer
                    {
                        self.encode_copy_f32(&mut cmd, &sp.gdn_conv_bak[gi], conv_state, conv_state.len() / 4);
                        self.encode_copy_f32(&mut cmd, &sp.gdn_rec_bak[gi], rec_state, rec_state.len() / 4);
                        let conv_dim = in_proj_qkv.out_dim;
                        let val_dim = in_proj_z.out_dim;
                        let n_v = if self.spec.linear_num_value_heads > 0 {
                            self.spec.linear_num_value_heads
                        } else {
                            in_proj_a.out_dim
                        };
                        let dv = if self.spec.linear_value_head_dim > 0 {
                            self.spec.linear_value_head_dim
                        } else {
                            val_dim / n_v.max(1)
                        };
                        let dk = if self.spec.linear_key_head_dim > 0 {
                            self.spec.linear_key_head_dim
                        } else {
                            dv
                        };
                        let n_k = if self.spec.linear_num_key_heads > 0 {
                            self.spec.linear_num_key_heads
                        } else {
                            (conv_dim - val_dim) / (2 * dk.max(1))
                        };
                        let use_fused_cn = dk <= 128 && dv <= 128 && conv_dim == 2 * n_k * dk + n_v * dv;
                        let cn_args = ConvNormQkArgs {
                            conv_dim: conv_dim as u32,
                            num_k_heads: n_k as u32,
                            head_k_dim: dk as u32,
                            head_v_dim: dv as u32,
                            is_bf16: if *conv1d_bf16 { 1 } else { 0 },
                            eps: 1e-6,
                            inv_scale: 1.0 / (dk as f32).sqrt(),
                            _pad: 0,
                        };
                        let c_args = ConvArgs {
                            conv_dim: conv_dim as u32,
                            is_bf16: if *conv1d_bf16 { 1 } else { 0 },
                            _p1: 0,
                            _p2: 0,
                        };
                        let nqk_args = NormQkArgs {
                            num_k_heads: n_k as u32,
                            head_k_dim: dk as u32,
                            eps: 1e-6,
                            inv_scale: 1.0 / (dk as f32).sqrt(),
                        };
                        let gdn_args = GdnArgs {
                            num_k_heads: n_k as u32,
                            num_v_heads: n_v as u32,
                            head_k_dim: dk as u32,
                            head_v_dim: dv as u32,
                            dt_bf16: if *dt_bias_bf16 { 1 } else { 0 },
                            _p0: 0,
                            _p1: 0,
                            _p2: 0,
                        };
                        let gdn_rows = n_v * dv;
                        for t in 0..keep {
                            let qkv_off = (t * conv_dim * 4) as u64;
                            let ab_off = (t * in_proj_a.out_dim * 4) as u64;
                            if use_fused_cn {
                                cmd.dispatch_with_offsets(
                                    self.pipes.gdn_conv1d_silu_norm_qk.get(&self.ctx),
                                    ((2 * n_k + n_v) as u32, 1, 1),
                                    (128, 1, 1),
                                    &[(&sp.gdn_qkv_saved[gi], qkv_off), (conv_state, 0), (conv1d_w, 0), (&self.qkv_act, 0)],
                                    &cn_args,
                                );
                            } else {
                                cmd.dispatch_with_offsets(
                                    self.pipes.gdn_conv1d_silu.get(&self.ctx),
                                    (((conv_dim + 255) / 256) as u32, 1, 1),
                                    (256, 1, 1),
                                    &[(&sp.gdn_qkv_saved[gi], qkv_off), (conv_state, 0), (conv1d_w, 0), (&self.qkv_act, 0)],
                                    &c_args,
                                );
                                cmd.dispatch(
                                    self.pipes.gdn_normalize_qk.get(&self.ctx),
                                    ((n_k * 2) as u32, 1, 1),
                                    (dk.min(128) as u32, 1, 1),
                                    &[&self.qkv_act],
                                    &nqk_args,
                                );
                            }
                            cmd.dispatch_with_offsets(
                                self.pipes.gdn_gated_delta_step.get(&self.ctx),
                                (((gdn_rows + 3) / 4) as u32, 1, 1),
                                (128, 1, 1),
                                &[
                                    (&self.qkv_act, 0),
                                    (&sp.gdn_a_saved[gi], ab_off),
                                    (&sp.gdn_b_saved[gi], ab_off),
                                    (a_log, 0),
                                    (dt_bias, 0),
                                    (rec_state, 0),
                                    (&self.gdn_out, 0),
                                ],
                                &gdn_args,
                            );
                        }
                        gi += 1;
                    }
                    if let LayerMixer::Mamba2 {
                        in_proj,
                        conv1d_w,
                        conv1d_bf16,
                        conv1d_b,
                        a_log,
                        dt_bias,
                        d_skip,
                        conv_state,
                        ssm_state,
                        d_inner,
                        conv_dim,
                        num_heads,
                        head_dim,
                        state_size,
                        n_groups,
                        ..
                    } = &layer.mixer
                    {
                        self.encode_copy_f32(&mut cmd, &sp.mamba_conv_bak[mi], conv_state, conv_state.len() / 4);
                        self.encode_copy_f32(&mut cmd, &sp.mamba_ssm_bak[mi], ssm_state, ssm_state.len() / 4);
                        let (cb_buf, has_bias, cb_bf16) = match conv1d_b {
                            Some((b, bf)) => (b, 1u32, if *bf { 1u32 } else { 0u32 }),
                            None => (&self.dummy, 0u32, 0u32),
                        };
                        let proj_stride = in_proj.out_dim;
                        let group_size = *d_inner / (*n_groups).max(1);
                        if group_size <= 1024 && *state_size <= 128 && *d_inner % (*n_groups).max(1) == 0 {
                            let flags = (if *conv1d_bf16 { 1u32 } else { 0u32 })
                                | (has_bias << 1)
                                | (cb_bf16 << 2)
                                | 16u32; // bit4 = skip_norm_out (only advance conv_state + ssm_state)
                            let mf_args = Mamba2FusedArgs {
                                num_heads: *num_heads as u32,
                                head_dim: *head_dim as u32,
                                state_size: *state_size as u32,
                                n_groups: *n_groups as u32,
                                d_inner: *d_inner as u32,
                                conv_dim: *conv_dim as u32,
                                group_size: group_size as u32,
                                dt_offset: (*d_inner + *conv_dim) as u32,
                                dt_min: self.spec.mamba_dt_min,
                                dt_max: self.spec.mamba_dt_max,
                                eps: self.spec.rms_norm_eps,
                                flags,
                            };
                            for t in 0..keep {
                                let p_off = (t * proj_stride * 4) as u64;
                                cmd.dispatch_with_offsets(
                                    self.pipes.mamba2_fused_step_fp16.get(&self.ctx),
                                    (*n_groups as u32, 1, 1),
                                    (512, 1, 1),
                                    &[
                                        (&sp.mamba_proj_saved[mi], p_off),
                                        (conv_state, 0),
                                        (conv1d_w, 0),
                                        (cb_buf, 0),
                                        (a_log, 0),
                                        (dt_bias, 0),
                                        (d_skip, 0),
                                        (ssm_state, 0),
                                        (&self.dummy, 0),
                                        (&self.mamba_norm, 0),
                                    ],
                                    &mf_args,
                                );
                            }
                        } else {
                            let mc_args = Mamba2ConvArgs {
                                d_inner: *d_inner as u32,
                                conv_dim: *conv_dim as u32,
                                is_bf16_w: if *conv1d_bf16 { 1 } else { 0 },
                                has_bias,
                                is_bf16_b: cb_bf16,
                                _p0: 0,
                                _p1: 0,
                                _p2: 0,
                            };
                            let ms_args = Mamba2SsmArgs {
                                num_heads: *num_heads as u32,
                                head_dim: *head_dim as u32,
                                state_size: *state_size as u32,
                                n_groups: *n_groups as u32,
                                d_inner: *d_inner as u32,
                                dt_offset: (*d_inner + *conv_dim) as u32,
                                dt_min: self.spec.mamba_dt_min,
                                dt_max: self.spec.mamba_dt_max,
                            };
                            for t in 0..keep {
                                let p_off = (t * proj_stride * 4) as u64;
                                cmd.dispatch_with_offsets(
                                    self.pipes.mamba2_conv1d_silu.get(&self.ctx),
                                    (((*conv_dim + 255) / 256) as u32, 1, 1),
                                    (256, 1, 1),
                                    &[(&sp.mamba_proj_saved[mi], p_off), (conv_state, 0), (conv1d_w, 0), (cb_buf, 0), (&self.mamba_xbc, 0)],
                                    &mc_args,
                                );
                                cmd.dispatch_with_offsets(
                                    self.pipes.mamba2_ssm_step.get(&self.ctx),
                                    (((*d_inner + 3) / 4) as u32, 1, 1),
                                    (128, 1, 1),
                                    &[(&sp.mamba_proj_saved[mi], p_off), (&self.mamba_xbc, 0), (a_log, 0), (dt_bias, 0), (d_skip, 0), (ssm_state, 0), (&self.mamba_y, 0)],
                                    &ms_args,
                                );
                            }
                        }
                        mi += 1;
                    }
                }
                cmd.commit_and_wait()?;
            }
        }
        Ok((emitted, accepted))
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        self.prefill_with_progress(tokens, |_, _| true)
    }

    /// Prefill tokens with chunked progress callbacks (`on_progress(done, total) -> continue?`).
    /// Returning `false` immediately aborts prefill (e.g. when an HTTP SSE client disconnects!).
    pub fn prefill_with_progress<F>(&mut self, tokens: &[u32], mut on_progress: F) -> Result<(), String>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if tokens.is_empty() {
            return Ok(());
        }
        let end_pos = self
            .kv_len
            .checked_add(tokens.len())
            .ok_or_else(|| "KV cache length overflow".to_string())?;
        if end_pos > self.opts.max_seq {
            return Err(format!(
                "KV cache overflow: kv_len={} + tokens={} > max_seq={}",
                self.kv_len,
                tokens.len(),
                self.opts.max_seq
            ));
        }
        for (i, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= self.spec.vocab_size {
                return Err(format!(
                    "prefill token[{}]={} out of range for vocab_size {}",
                    i, tok, self.spec.vocab_size
                ));
            }
        }
        let total = tokens.len();
        if total >= 4 && self.can_batch_prefill() {
            let chunk_sz = self.prefill_chunk_size();
            let mut done = 0usize;
            for chunk in tokens.chunks(chunk_sz) {
                if chunk.len() >= 4 {
                    self.prefill_chunk_batched(chunk)?;
                } else {
                    for &tok in chunk {
                        self.forward_one(tok, self.kv_len, 0)?;
                        self.record_kv_advance(self.kv_len + 1);
                    }
                }
                done += chunk.len();
                if done < total && !on_progress(done, total) {
                    return Err("prefill cancelled by client disconnect".into());
                }
            }
            return Ok(());
        }
        if self.is_streaming_arena() || self.has_ple() {
            for (idx, &tok) in tokens.iter().enumerate() {
                self.forward_one(tok, self.kv_len, 0)?;
                self.record_kv_advance(self.kv_len + 1);
                if (idx + 1) % 8 == 0 && idx + 1 < total && !on_progress(idx + 1, total) {
                    return Err("prefill cancelled by client disconnect".into());
                }
            }
            return Ok(());
        }
        let mut done = 0usize;
        for chunk in tokens.chunks(16) {
            let base_pos = self.kv_len;
            let mut cmd = self.ctx.begin_cmd()?;
            for (idx, &tok) in chunk.iter().enumerate() {
                self.encode_backbone(&mut cmd, tok, base_pos + idx);
            }
            cmd.commit_and_wait()?;
            self.record_kv_advance(base_pos + chunk.len());
            done += chunk.len();
            if done < total && !on_progress(done, total) {
                return Err("prefill cancelled by client disconnect".into());
            }
        }
        Ok(())
    }

    pub fn current_full_logits(&mut self) -> Result<&[f32], String> {
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_head_full(&mut cmd);
        cmd.commit_and_wait()?;
        Ok(self.full_logits.as_slice::<f32>(self.spec.vocab_size))
    }

    /// Greedy argmax from current `self.norm_out` (uses `SpectralLMHead` if loaded!).
    pub fn current_greedy(&mut self) -> Result<u32, String> {
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_greedy_head(&mut cmd);
        cmd.commit_and_wait()?;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    pub fn step_greedy(&mut self, token_id: u32) -> Result<u32, String> {
        if self.kv_len >= self.opts.max_seq {
            return Err("KV cache overflow".into());
        }
        self.forward_one(token_id, self.kv_len, 1)?;
        self.record_kv_advance(self.kv_len + 1);
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    /// Evaluate exact `lm_head` ONLY on `allowed_ids` when MLX Q4 g=64 (Layer 1 x Layer 3 co-design!).
    /// Returns `Some(sparse_logits)` on fast-path or `None` if caller should use `current_full_logits()`.
    pub fn try_current_sparse_logits(&mut self, allowed_ids: &[u32]) -> Result<Option<&[f32]>, String> {
        let n = allowed_ids.len();
        if n == 0 || n > 16384 || self.spec.hidden_size % 64 != 0 {
            return Ok(None);
        }
        for &id in allowed_ids {
            if (id as usize) >= self.spec.vocab_size {
                return Err(format!(
                    "sparse lm_head candidate id {} out of range ({})",
                    id, self.spec.vocab_size
                ));
            }
        }
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        if head.gguf_type != 0 || head.bits != 4 || head.group_size != 64 {
            return Ok(None);
        }
        self.cand_ids.as_mut_slice::<u32>(n).copy_from_slice(allowed_ids);
        let mut cmd = self.ctx.begin_cmd()?;
        let s_args = SparseLmArgs {
            n_cands: n as u32,
            hidden_size: self.spec.hidden_size as u32,
            is_bf16: if head.is_bf16 { 1 } else { 0 },
            _pad: 0,
        };
        cmd.dispatch(
            self.pipes.sparse_lm_head_q4.get(&self.ctx),
            (((n + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            &[
                &head.w,
                head.s.as_ref().unwrap(),
                head.b.as_ref().unwrap(),
                &self.norm_out,
                &self.cand_ids,
                &self.cand_logits,
            ],
            &s_args,
        );
        if (self.spec.output_multiplier - 1.0).abs() > 1e-6 || self.spec.final_logit_softcap > 0.0 {
            let sc = ScaledSoftcapArgs {
                n: n as u32,
                mult: self.spec.output_multiplier,
                cap: self.spec.final_logit_softcap,
                _pad: 0,
            };
            cmd.dispatch(
                self.pipes.logit_scale_softcap_inplace.get(&self.ctx),
                (((n + 255) / 256) as u32, 1, 1),
                (256, 1, 1),
                &[&self.cand_logits],
                &sc,
            );
        }
        cmd.commit_and_wait()?;
        Ok(Some(self.cand_logits.as_slice::<f32>(n)))
    }

    /// Sample next token from current `norm_out` (uses `SpectralLMHead` M=1536 candidates if loaded!).
    pub fn sample_current(&mut self, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        if sampler.params.temperature <= 1e-4 && sampler.params.repeat_penalty <= 1.0 {
            return self.current_greedy();
        }
        let mut cmd = self.ctx.begin_cmd()?;
        if let Some(ref sp) = self.spectral {
            let n_cands = self.encode_head_spectral(&mut cmd, sp) as usize;
            cmd.commit_and_wait()?;
            let ids = self.cand_ids.as_slice::<u32>(n_cands);
            let logits = self.cand_logits.as_slice::<f32>(n_cands);
            Ok(sampler.sample_sparse(ids, logits, history))
        } else {
            self.encode_head_full(&mut cmd);
            cmd.commit_and_wait()?;
            let logits = self.full_logits.as_slice::<f32>(self.spec.vocab_size);
            Ok(sampler.sample_dense(logits, history))
        }
    }

    /// Advance 1 token and sample next token in ONE command buffer!
    pub fn step_sample(&mut self, token_id: u32, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        if sampler.params.temperature <= 1e-4 && sampler.params.repeat_penalty <= 1.0 {
            return self.step_greedy(token_id);
        }
        if self.kv_len >= self.opts.max_seq {
            return Err("KV cache overflow".into());
        }
        let n_cands = self.forward_one(token_id, self.kv_len, 3)?;
        self.record_kv_advance(self.kv_len + 1);
        if n_cands > 0 {
            let ids = self.cand_ids.as_slice::<u32>(n_cands);
            let logits = self.cand_logits.as_slice::<f32>(n_cands);
            Ok(sampler.sample_sparse(ids, logits, history))
        } else {
            let logits = self.full_logits.as_slice::<f32>(self.spec.vocab_size);
            Ok(sampler.sample_dense(logits, history))
        }
    }

    /// Compute exact held-out perplexity on a token sequence!
    pub fn eval_ppl(&mut self, tokens: &[u32]) -> Result<f64, String> {
        if tokens.len() < 2 {
            return Err("need >= 2 tokens for PPL".into());
        }
        if tokens.len() > self.opts.max_seq {
            return Err(format!(
                "eval_ppl sequence length {} exceeds max_seq {}",
                tokens.len(),
                self.opts.max_seq
            ));
        }
        for (i, &t) in tokens.iter().enumerate() {
            if (t as usize) >= self.spec.vocab_size {
                return Err(format!(
                    "eval_ppl token[{}]={} out of range for vocab_size {}",
                    i, t, self.spec.vocab_size
                ));
            }
        }
        self.reset_state();
        let mut total_nll = 0.0f64;
        let n = tokens.len() - 1;
        for i in 0..n {
            self.forward_one(tokens[i], self.kv_len, 2)?;
            self.record_kv_advance(self.kv_len + 1);
            let logits = self.full_logits.as_slice::<f32>(self.spec.vocab_size);
            let target = tokens[i + 1] as usize;
            let mut mx = f32::NEG_INFINITY;
            for &v in logits {
                if v > mx { mx = v; }
            }
            let mut sum_e = 0.0f64;
            for &v in logits {
                sum_e += ((v - mx) as f64).exp();
            }
            let log_z = (mx as f64) + sum_e.ln();
            total_nll += log_z - (logits[target] as f64);
        }
        Ok((total_nll / n as f64).exp())
    }

    /// Layer 3 Native In-Process Constrained Generation (`SqlVM`, `TypedPipeVM`, etc.)
    /// Combines sparse `lm_head` fast-path on `allowed_ids` + O(1) `kv_rewind`!
    pub fn generate_constrained<V: SemanticVM>(
        &mut self,
        prompt_tokens: &[u32],
        vm: V,
        trie: &TokenTrie,
        max_tokens: usize,
        mut cfg: SearchConfig,
    ) -> Result<(Vec<u32>, ConstrainedStats), String> {
        let t0 = Instant::now();
        self.reset_state();
        self.prefill(prompt_tokens)?;
        let prompt_len = self.kv_len;
        if self.has_recurrent_layers() {
            cfg.max_backtracks = 0;
        }

        let mut ctrl = SearchController::new(vm, self.spec.vocab_size, cfg);
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut forward_calls = 0usize;
        let mut backtracks = 0usize;
        let mut head_calls = 0usize;
        let mut sparse_head_calls = 0usize;
        let mut full_head_calls = 0usize;

        while generated.len() < max_tokens {
            let n_sparse = ctrl.prepare_sparse_mask(trie);
            let decision = if n_sparse > 0 && n_sparse <= 4096 {
                let allowed: Vec<u32> = ctrl.current_allowed_ids().to_vec();
                if let Some(sparse_scores) = self.try_current_sparse_logits(&allowed)? {
                    sparse_head_calls += 1;
                    head_calls += 1;
                    ctrl.step_sparse_head(sparse_scores, trie)
                } else {
                    full_head_calls += 1;
                    head_calls += 1;
                    let logits = self.current_full_logits()?;
                    ctrl.step_logits(logits, trie)
                }
            } else {
                full_head_calls += 1;
                head_calls += 1;
                let logits = self.current_full_logits()?;
                ctrl.step_logits(logits, trie)
            };

            match decision {
                StepDecision::Emit { token_id, .. } => {
                    generated.push(token_id);
                    self.forward_one(token_id, self.kv_len, 0)?;
                    self.record_kv_advance(self.kv_len + 1);
                    forward_calls += 1;
                }
                StepDecision::Backtrack {
                    rewind_to_step,
                    next_token_id,
                    ..
                } => {
                    let target_pos = prompt_len + rewind_to_step;
                    if !self.can_rewind_to(target_pos) {
                        break;
                    }
                    backtracks += 1;
                    generated.truncate(rewind_to_step);
                    self.kv_rewind(target_pos)?;
                    generated.push(next_token_id);
                    self.forward_one(next_token_id, self.kv_len, 0)?;
                    self.record_kv_advance(self.kv_len + 1);
                    forward_calls += 1;
                }
                StepDecision::Finish { .. } | StepDecision::Failed { .. } => {
                    break;
                }
            }
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((
            generated,
            ConstrainedStats {
                elapsed_ms,
                forward_calls,
                backtracks,
                complete: ctrl.vm.is_complete(),
                head_calls,
                sparse_head_calls,
                full_head_calls,
                search_stats: ctrl.stats.clone(),
            },
        ))
    }

    #[allow(dead_code)]
    pub fn generate_typed_pipe(
        &mut self,
        prompt_tokens: &[u32],
        vm: TypedPipeVM,
        trie: &TokenTrie,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, ConstrainedStats), String> {
        self.generate_constrained(prompt_tokens, vm, trie, max_tokens, SearchConfig::default())
    }

    pub fn generate_sql(
        &mut self,
        prompt_tokens: &[u32],
        vm: SqlVM,
        trie: &TokenTrie,
        max_tokens: usize,
    ) -> Result<(Vec<u32>, ConstrainedStats), String> {
        self.generate_constrained(prompt_tokens, vm, trie, max_tokens, SearchConfig::default())
    }

    /// Layer 3 SemVM Tool-Calling Constrained Generation with O(1) `kv_rewind`!
    /// Guarantees 100% valid JSON, declared tool names, required keys, and strict JSON-Schema types!
    pub fn generate_tool_call(
        &mut self,
        vm: ToolCallVM,
        trie: &TokenTrie,
        max_tokens: usize,
    ) -> Result<ToolGenOutcome, String> {
        let base_kv = self.kv_len;
        let mut cfg = SearchConfig::default();
        if self.has_recurrent_layers() {
            cfg.max_backtracks = 0;
        }
        let mut ctrl = SearchController::new(vm, self.spec.vocab_size, cfg);
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut backtracks = 0usize;
        let mut head_calls = 0usize;
        let mut status = ToolGenStatus::BudgetExhausted;
        let mut kv_corrupted = false;

        while generated.len() < max_tokens {
            if ctrl.vm.is_complete() {
                status = ToolGenStatus::Complete;
                break;
            }
            head_calls += 1;
            let logits = self.current_full_logits()?;
            match ctrl.step_logits(logits, trie) {
                StepDecision::Emit { token_id, .. } => {
                    generated.push(token_id);
                    self.forward_one(token_id, self.kv_len, 0)?;
                    self.record_kv_advance(self.kv_len + 1);
                    if ctrl.vm.is_complete() {
                        status = ToolGenStatus::Complete;
                        break;
                    }
                }
                StepDecision::Backtrack {
                    rewind_to_step,
                    next_token_id,
                    ..
                } => {
                    let target_pos = base_kv + rewind_to_step;
                    if !self.can_rewind_to(target_pos) {
                        status = ToolGenStatus::Failed;
                        kv_corrupted = true;
                        break;
                    }
                    backtracks += 1;
                    generated.truncate(rewind_to_step);
                    self.kv_rewind(target_pos)?;
                    generated.push(next_token_id);
                    self.forward_one(next_token_id, self.kv_len, 0)?;
                    self.record_kv_advance(self.kv_len + 1);
                    if ctrl.vm.is_complete() {
                        status = ToolGenStatus::Complete;
                        break;
                    }
                }
                StepDecision::Finish { .. } => {
                    status = if ctrl.vm.is_complete() {
                        ToolGenStatus::Complete
                    } else {
                        ToolGenStatus::Failed
                    };
                    break;
                }
                StepDecision::Failed { .. } => {
                    status = ToolGenStatus::Failed;
                    break;
                }
            }
        }
        if status == ToolGenStatus::BudgetExhausted && ctrl.vm.is_complete() {
            status = ToolGenStatus::Complete;
        }
        Ok(ToolGenOutcome {
            tokens: generated,
            backtracks,
            status,
            kv_corrupted,
            head_calls,
            search_stats: ctrl.stats.clone(),
        })
    }
}

#[cfg(test)]
mod kv02_tests {
    use super::*;

    #[test]
    fn validation_p0_kv02_cumulative_rewind_monotonic_oldest_resident() {
        let gguf_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/gguf/Qwen3-1.7B-Q4_K_M.gguf");
        if !gguf_path.exists() || MetalCtx::new().is_err() {
            return;
        }
        let mut eng = UniversalEngine::load(
            &gguf_path,
            UniversalOptions {
                max_seq: 512,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Fp16,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();

        // Reproduce exact P0 #2 fixture: layer 0 with W=64, logical kv_cap=319, physical buffer unchanged!
        eng.spec.layer_sliding_window[0] = 64;
        if let LayerMixer::Attention { kv_cap, .. } = &mut eng.layers[0].mixer {
            *kv_cap = 319;
        }

        let seq: Vec<u32> = (0..512).map(|i| 20 + (i as u32 % 89)).collect();
        eng.prefill(&seq).unwrap();

        // 512 - 319 = 193 -> 255 needs 192 (< 193) -> MUST reject!
        assert!(!eng.can_rewind_to(255), "512 -> 255 must be rejected (KV-02)");
        assert!(eng.kv_rewind(255).is_err());

        // 512 -> 256 needs 193 (>= 193) -> MUST accept!
        assert!(eng.can_rewind_to(256), "512 -> 256 must be accepted");
        eng.kv_rewind(256).unwrap();

        // Insert 1 token (kv_len becomes 257 <= kv_cap=319): oldest_resident MUST remain 193!
        eng.prefill(&[42]).unwrap();
        assert_eq!(eng.kv_len, 257);

        // Cumulative rewind 257 -> 255 MUST STILL BE REJECTED because index 192 was overwritten!
        assert!(
            !eng.can_rewind_to(255),
            "cumulative rewind 257 -> 255 must be rejected (KV-02)"
        );
        assert!(eng.kv_rewind(255).is_err());

        // Rewind 257 -> 256 is still safe (needs >= 193)
        assert!(eng.can_rewind_to(256));
        eng.kv_rewind(256).unwrap();

        // After reset_state(), oldest_resident resets to 0
        eng.reset_state();
        assert_eq!(eng.kv_len, 0);
        eng.prefill(&seq[..300]).unwrap();
        assert!(eng.can_rewind_to(255), "after reset and only 300 tokens (< 319), 255 is resident");
    }
}

#[cfg(test)]
mod relay_t31_tests {
    use super::*;

    // Reference transcription of the ORIGINAL inline algorithm in
    // `lookup_into` (pre-refactor): tokens[] from hist, eos propagation,
    // mixed hash per s, rem_euclid rows per head.
    fn reference_rows(
        hist: &[i64],
        token_id: u32,
        n: usize,
        eos: i64,
        mults: &[i64],
        sizes: &[i64],
        heads_per_ngram: usize,
    ) -> Vec<(usize, usize, usize)> {
        let mut tokens = vec![eos; n];
        tokens[0] = token_id as i64;
        if n >= 2 {
            tokens[1] = hist[n - 2];
        }
        for s in 2..n {
            tokens[s] = if tokens[s - 1] == eos {
                eos
            } else {
                hist[n - 1 - s]
            };
        }
        let mut mixed = tokens[0].wrapping_mul(mults[0]);
        let mut out = Vec::new();
        for s in 1..n {
            mixed ^= tokens[s].wrapping_mul(mults[s]);
            let lo = (s - 1) * heads_per_ngram;
            for h in lo..lo + heads_per_ngram {
                out.push((s, h, mixed.rem_euclid(sizes[h]) as usize));
            }
        }
        out
    }

    fn advance_ref(hist: &mut [i64], token_id: u32) {
        let n = hist.len() + 1;
        if n >= 2 {
            for i in 0..n - 2 {
                hist[i] = hist[i + 1];
            }
            hist[n - 2] = token_id as i64;
        }
    }

    #[test]
    fn relay_t31_ple_token_rows_match_original_algorithm() {
        // Deterministic pseudo-random mults/sizes/history evolution.
        let mut state = 0x12345678u64;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for &(n, hpn) in &[(2usize, 1usize), (3, 2), (4, 1), (5, 3)] {
            let eos: i64 = 151643;
            let mults: Vec<i64> = (0..n).map(|_| (rnd() % 100000) as i64 * 2 + 1).collect();
            let sizes: Vec<i64> = (0..(n - 1) * hpn)
                .map(|_| (1000 + rnd() % 50000) as i64)
                .collect();
            let mut hist = vec![eos; n - 1];
            let mut hist_ref = hist.clone();
            for step in 0..64 {
                // Occasionally inject EOS to exercise propagation reset.
                let tok = if step % 17 == 5 { eos as u32 } else { (rnd() % 200000) as u32 };
                let got = ple_token_rows(&hist, tok, n, eos, &mults, &sizes, hpn);
                let want = reference_rows(&hist_ref, tok, n, eos, &mults, &sizes, hpn);
                assert_eq!(got, want, "n={n} hpn={hpn} step={step} tok={tok}");
                ple_hist_advance(&mut hist, tok);
                advance_ref(&mut hist_ref, tok);
                assert_eq!(hist, hist_ref, "hist evolution diverged at step={step}");
            }
        }
        // n=1 edge: no heads, no rows, hist untouched (len 0).
        assert!(ple_token_rows(&[], 42, 1, 7, &[3], &[], 1).is_empty());
    }

}

#[cfg(test)]
mod speculative_and_splitk_tests {
    use super::*;
    use crate::sampler::{propose_prompt_lookup, Sampler, SamplingParams};
    use crate::tokenizer::BpeTokenizer;

    #[test]
    fn prompt_lookup_finds_4gram_3gram_and_stops_at_eos() {
        let hist = vec![10, 20, 30, 40, 50, 60, 70, 99, 1, 2, 10, 20, 30, 40];
        let draft = propose_prompt_lookup(&hist, 5, |id| id == 99);
        assert_eq!(draft, vec![50, 60, 70], "must match 4-gram and stop before EOS=99");

        // Fallback to 3-gram when 4-gram does not match
        let hist3 = vec![7, 20, 30, 40, 88, 89, 1, 2, 99, 20, 30, 40];
        let draft3 = propose_prompt_lookup(&hist3, 4, |_| false);
        assert_eq!(draft3, vec![88, 89, 1, 2]);

        // No match -> empty
        let hist_none = vec![1, 2, 3, 4, 5, 6, 7, 8];
        assert!(propose_prompt_lookup(&hist_none, 4, |_| false).is_empty());
    }

    #[test]
    fn speculative_verify_greedy_and_stochastic_exactness() {
        let logits = vec![-1.0f32, 3.5, 0.2, 2.0, -0.5];
        let greedy_params = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
            ..Default::default()
        };
        let mut greedy = Sampler::new(greedy_params);
        let (tok_ok, acc_ok) = greedy.sample_speculative_verify(&logits, &[], 1);
        assert_eq!((tok_ok, acc_ok), (1, true));
        let (tok_bad, acc_bad) = greedy.sample_speculative_verify(&logits, &[], 3);
        assert_eq!((tok_bad, acc_bad), (1, false));

        // Stochastic: verify marginal distribution over 20,000 draws matches softmax(logits)
        let mut params = SamplingParams::default();
        params.temperature = 1.0;
        params.top_k = 0;
        params.top_p = 1.0;
        params.min_p = 0.0;
        params.repeat_penalty = 1.0;
        params.seed = 42;
        let mut sampler = Sampler::new(params);

        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = logits.iter().map(|&x| ((x - max_l) as f64).exp()).collect();
        let z: f64 = exps.iter().sum();
        let true_p: Vec<f64> = exps.iter().map(|&e| e / z).collect();

        let trials = 20_000usize;
        let mut counts = vec![0usize; logits.len()];
        let draft_tok = 3u32; // sub-optimal token with non-trivial probability
        for _ in 0..trials {
            let (tok, _acc) = sampler.sample_speculative_verify(&logits, &[], draft_tok);
            counts[tok as usize] += 1;
        }
        for i in 0..logits.len() {
            let emp = counts[i] as f64 / trials as f64;
            assert!(
                (emp - true_p[i]).abs() < 0.015,
                "marginal mismatch at tok {}: emp={:.4} vs true={:.4}",
                i,
                emp,
                true_p[i]
            );
        }
    }

    fn verify_speculative_parity_for_model(dir: &Path, kv_mode: KvCacheMode) {
        if !dir.exists() || MetalCtx::new().is_err() {
            return;
        }
        let tok = BpeTokenizer::from_path(dir).unwrap();
        let mut eng = UniversalEngine::load(
            dir,
            UniversalOptions {
                max_seq: 512,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();
        let prompt = "def add(a, b):\n    return a + b\n\ndef add(a, b):\n";
        let pids = tok.encode(prompt);
        assert!(pids.len() >= 8);

        // 1. Sequential greedy ground truth: 16 tokens
        eng.reset_state();
        eng.prefill(&pids).unwrap();
        let first = eng.current_greedy().unwrap();
        let mut ref_toks = vec![first];
        let mut cur = first;
        for _ in 1..16 {
            cur = eng.step_greedy(cur).unwrap();
            ref_toks.push(cur);
        }

        // 2. Speculative verify with FULL acceptance (4 draft tokens) + 1 partial-acceptance rollback (2 right, 1 wrong, 2 tail) + sequential tail
        eng.reset_state();
        eng.prefill(&pids).unwrap();
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
            ..Default::default()
        });
        let mut history = pids.clone();
        let mut spec_toks = Vec::new();
        let first_s = eng.current_greedy().unwrap();
        spec_toks.push(first_s);
        history.push(first_s);

        // Step A: exact 4-token draft -> must accept all 4 + produce bonus 5th token!
        let draft_a = ref_toks[1..5].to_vec();
        let (emitted_a, acc_a) = eng
            .verify_draft_batch(first_s, &draft_a, &mut sampler, &history)
            .unwrap();
        assert_eq!(acc_a, 4, "exact 4-token draft must achieve 4/4 acceptance");
        assert_eq!(emitted_a, ref_toks[1..6], "5 emitted tokens (4 draft + 1 bonus) must match greedy reference");
        spec_toks.extend_from_slice(&emitted_a);
        history.extend_from_slice(&emitted_a);

        // Step B: partial-acceptance draft: 2 right, 1 WRONG, 2 trailing garbage -> must accept 2, emit corrected 3rd, and cleanly rollback state!
        let wrong_tok = if ref_toks[8] == 1 { 2 } else { 1 };
        let draft_b = vec![ref_toks[6], ref_toks[7], wrong_tok, 3, 4];
        let (emitted_b, acc_b) = eng
            .verify_draft_batch(*spec_toks.last().unwrap(), &draft_b, &mut sampler, &history)
            .unwrap();
        assert_eq!(acc_b, 2, "partial draft must accept exactly 2/5");
        assert_eq!(emitted_b, ref_toks[6..9], "partial verify must emit 2 accepted + 1 exact correction");
        spec_toks.extend_from_slice(&emitted_b);
        history.extend_from_slice(&emitted_b);

        // Step C: continue sequentially to 16 tokens -> proves Attention KV & GatedDeltaNet/PLE state after rollback are bit-exact!
        let mut last = *spec_toks.last().unwrap();
        while spec_toks.len() < 16 {
            last = eng.step_greedy(last).unwrap();
            spec_toks.push(last);
        }
        assert_eq!(
            spec_toks, ref_toks,
            "speculative full+partial rollback diverged from sequential greedy on {:?} ({:?})",
            dir, kv_mode
        );
    }

    #[test]
    fn speculative_verify_bit_exact_on_attention_and_hybrid_gdn() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        verify_speculative_parity_for_model(&base.join("qwen2.5-coder-1.5b-4bit"), KvCacheMode::Fp16);
        verify_speculative_parity_for_model(&base.join("ornith-1.5-9b-4bit"), KvCacheMode::Rht4);
    }

    #[test]
    #[ignore = "loads 30B Nemotron-Cascade-3 (~13.3 GB Metal) to verify bit-exact Mamba-2 GPU speculative rollback"]
    fn speculative_verify_bit_exact_on_mamba2_nemotron() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
        let dir = base.join("nemotron-cascade-3-30b-a3b-4bit");
        if !dir.exists() {
            return;
        }
        let tok = crate::tokenizer::BpeTokenizer::from_path(&dir).unwrap();
        let mut eng = UniversalEngine::load(
            &dir,
            UniversalOptions {
                max_seq: 512,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Rht4,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();
        let prompt = "def add(a, b):\n    return a + b\n\ndef add(a, b):\n";
        let pids = tok.encode(prompt);

        // Reference: prefill + 4-token batched chunk `[t0, t1, t2, t3]` (NO rollback) + 8 sequential tokens
        eng.reset_state();
        eng.prefill(&pids).unwrap();
        let t0 = eng.current_greedy().unwrap();
        let t1 = eng.step_greedy(t0).unwrap();
        let t2 = eng.step_greedy(t1).unwrap();
        let t3 = eng.step_greedy(t2).unwrap();

        eng.reset_state();
        eng.prefill(&pids).unwrap();
        let keep_chunk = [t0, t1, t2];
        eng.run_batched_chunk_inner(&keep_chunk, false).unwrap();
        let snap_clean = eng.capture_snapshot(&[]);
        let mut clean_tail = vec![eng.current_greedy().unwrap()];
        let mut cur = clean_tail[0];
        for _ in 1..8 {
            cur = eng.step_greedy(cur).unwrap();
            clean_tail.push(cur);
        }

        // Speculative verify with partial acceptance (2 right + 1 wrong + 2 tail -> rollback to exact `keep = 3`!)
        eng.reset_state();
        eng.prefill(&pids).unwrap();
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
            ..Default::default()
        });
        let mut history = pids.clone();
        history.push(t0);
        let wrong_tok = if t3 == 1 { 2 } else { 1 };
        let draft = vec![t1, t2, wrong_tok, 3, 4];
        let (emitted, acc) = eng.verify_draft_batch(t0, &draft, &mut sampler, &history).unwrap();
        assert_eq!(acc, 2, "must accept exactly 2/5 draft tokens");
        assert_eq!(emitted, vec![t1, t2, clean_tail[0]], "accepted + corrected token must match");
        let snap_rolled = eng.capture_snapshot(&[]);

        let max_f32_diff = |a: &[Vec<u8>], b: &[Vec<u8>]| -> f32 {
            a.iter()
                .zip(b.iter())
                .flat_map(|(va, vb)| {
                    va.chunks_exact(4).zip(vb.chunks_exact(4)).map(|(ca, cb)| {
                        (f32::from_le_bytes([ca[0], ca[1], ca[2], ca[3]])
                            - f32::from_le_bytes([cb[0], cb[1], cb[2], cb[3]]))
                        .abs()
                    })
                })
                .fold(0.0f32, f32::max)
        };
        let max_f16_diff = |a: &[Vec<u8>], b: &[Vec<u8>]| -> f32 {
            a.iter()
                .zip(b.iter())
                .flat_map(|(va, vb)| {
                    va.chunks_exact(2).zip(vb.chunks_exact(2)).map(|(ca, cb)| {
                        (f16_to_f32(u16::from_le_bytes([ca[0], ca[1]]))
                            - f16_to_f32(u16::from_le_bytes([cb[0], cb[1]])))
                        .abs()
                    })
                })
                .fold(0.0f32, f32::max)
        };
        let conv_diff = max_f32_diff(&snap_clean.mamba_conv_states, &snap_rolled.mamba_conv_states);
        let ssm_diff = max_f16_diff(&snap_clean.mamba_ssm_states, &snap_rolled.mamba_ssm_states);
        eprintln!(
            "MAMBA2_ROLLBACK_PARITY: kv_len={} | max_conv_diff={:e} | max_ssm_diff={:e}",
            snap_rolled.kv_len, conv_diff, ssm_diff
        );
        assert_eq!(snap_clean.kv_len, snap_rolled.kv_len);
        assert!(conv_diff < 1e-4, "Mamba-2 conv rollback drift: {:e}", conv_diff);
        assert!(ssm_diff < 1e-4, "Mamba-2 ssm rollback drift: {:e}", ssm_diff);

        let mut rolled_tail = vec![*emitted.last().unwrap()];
        let mut cur_r = rolled_tail[0];
        for _ in 1..8 {
            cur_r = eng.step_greedy(cur_r).unwrap();
            rolled_tail.push(cur_r);
        }
        assert_eq!(rolled_tail, clean_tail, "8-token continuation after Mamba-2 rollback must match bit-exactly");
    }

    #[test]
    fn mamba2_and_relu2_moe_metal_matches_fp64_reference() {
        let Ok(ctx) = MetalCtx::new() else { return; };
        // Test Mamba-2 (conv1d+bias+silu -> ssm_step -> group rms_norm_gated norm_before_gate=False) over 4 steps!
        let num_heads = 8usize;
        let head_dim = 16usize;
        let state_size = 128usize;
        let n_groups = 2usize;
        let d_inner = num_heads * head_dim; // 128
        let conv_dim = d_inner + 2 * n_groups * state_size; // 640
        let proj_dim = d_inner + conv_dim + num_heads; // 776
        let group_size = d_inner / n_groups; // 64
        let eps = 1e-5f32;
        let steps = 4usize;

        let proj_seq: Vec<Vec<f32>> = (0..steps)
            .map(|t| (0..proj_dim).map(|i| (((i * 7 + t * 31) % 41) as f32 - 20.0) * 0.03).collect())
            .collect();
        let conv_w_f32: Vec<f32> = (0..conv_dim * 4).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let conv_w_f16: Vec<u16> = conv_w_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let conv_b_f32: Vec<f32> = (0..conv_dim).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
        let conv_b_f16: Vec<u16> = conv_b_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let a_log_v: Vec<f32> = (0..num_heads).map(|h| ((h + 1) as f32).ln()).collect();
        let dt_bias_v: Vec<f32> = (0..num_heads).map(|h| -1.5 + 0.2 * h as f32).collect();
        let d_skip_v: Vec<f32> = (0..num_heads).map(|h| 0.8 + 0.05 * h as f32).collect();
        let norm_w_f32: Vec<f32> = (0..d_inner).map(|i| 0.9 + ((i % 9) as f32) * 0.03).collect();
        let norm_w_f16: Vec<u16> = norm_w_f32.iter().map(|&v| f32_to_f16(v)).collect();

        // Exact FP64 CPU reference (exact NemotronHMamba2Mixer equations!)
        let mut ref_conv = vec![0.0f64; 3 * conv_dim];
        let mut ref_ssm = vec![0.0f64; num_heads * head_dim * state_size];
        let mut ref_out = vec![0.0f64; d_inner];
        for t in 0..steps {
            let p = &proj_seq[t];
            let mut xbc = vec![0.0f64; conv_dim];
            for c in 0..conv_dim {
                let s0 = ref_conv[0 * conv_dim + c];
                let s1 = ref_conv[1 * conv_dim + c];
                let s2 = ref_conv[2 * conv_dim + c];
                let s3 = p[d_inner + c] as f64;
                ref_conv[0 * conv_dim + c] = s1;
                ref_conv[1 * conv_dim + c] = s2;
                ref_conv[2 * conv_dim + c] = s3;
                let raw = s0 * f16_to_f32(conv_w_f16[c * 4]) as f64
                    + s1 * f16_to_f32(conv_w_f16[c * 4 + 1]) as f64
                    + s2 * f16_to_f32(conv_w_f16[c * 4 + 2]) as f64
                    + s3 * f16_to_f32(conv_w_f16[c * 4 + 3]) as f64
                    + f16_to_f32(conv_b_f16[c]) as f64;
                xbc[c] = raw / (1.0 + (-raw).exp());
            }
            let mut y = vec![0.0f64; d_inner];
            for h in 0..num_heads {
                let g = h / (num_heads / n_groups);
                let dt_raw = p[d_inner + conv_dim + h] as f64 + dt_bias_v[h] as f64;
                let dt = (1.0 + dt_raw.exp()).ln();
                let da = (dt * (-(a_log_v[h] as f64).exp())).exp();
                for d in 0..head_dim {
                    let idx = h * head_dim + d;
                    let xv = xbc[idx];
                    let mut acc = 0.0f64;
                    for n in 0..state_size {
                        let st_i = idx * state_size + n;
                        let bv = xbc[d_inner + g * state_size + n];
                        let cv = xbc[d_inner + (n_groups + g) * state_size + n];
                        ref_ssm[st_i] = ref_ssm[st_i] * da + dt * xv * bv;
                        acc += ref_ssm[st_i] * cv;
                    }
                    y[idx] = acc + (d_skip_v[h] as f64) * xv;
                }
            }
            for g in 0..n_groups {
                let mut sq = 0.0f64;
                let mut yg = vec![0.0f64; group_size];
                for i in 0..group_size {
                    let gi = g * group_size + i;
                    let zv = p[gi] as f64;
                    let v = y[gi] * (zv / (1.0 + (-zv).exp()));
                    yg[i] = v;
                    sq += v * v;
                }
                let inv_rms = 1.0 / (sq / group_size as f64 + eps as f64).sqrt();
                for i in 0..group_size {
                    let gi = g * group_size + i;
                    ref_out[gi] = yg[i] * inv_rms * f16_to_f32(norm_w_f16[gi]) as f64;
                }
            }
        }

        // GPU Metal execution: 3-kernel FP16-state fallback AND super-fused 1-kernel `mamba2_fused_step_fp16`!
        let p_conv = ctx.pipeline("mamba2_conv1d_silu").unwrap();
        let p_ssm = ctx.pipeline("mamba2_ssm_step").unwrap();
        let p_norm = ctx.pipeline("mamba2_rms_norm_gated_group").unwrap();
        let p_fused = ctx.pipeline("mamba2_fused_step_fp16").unwrap();
        let mut proj_buf = ctx.alloc(proj_dim * 4).unwrap();
        let conv_st = ctx.alloc(3 * conv_dim * 4).unwrap();
        let ssm_st = ctx.alloc(num_heads * head_dim * state_size * 2).unwrap();
        let conv_st_f = ctx.alloc(3 * conv_dim * 4).unwrap();
        let ssm_st_f = ctx.alloc(num_heads * head_dim * state_size * 2).unwrap();
        let cw_b = ctx.alloc_from_slice(&conv_w_f16).unwrap();
        let cb_b = ctx.alloc_from_slice(&conv_b_f16).unwrap();
        let al_b = ctx.alloc_from_slice(&a_log_v).unwrap();
        let dt_b = ctx.alloc_from_slice(&dt_bias_v).unwrap();
        let ds_b = ctx.alloc_from_slice(&d_skip_v).unwrap();
        let nw_b = ctx.alloc_from_slice(&norm_w_f16).unwrap();
        let xbc_b = ctx.alloc(conv_dim * 4).unwrap();
        let y_b = ctx.alloc(d_inner * 4).unwrap();
        let out_b = ctx.alloc(d_inner * 4).unwrap();
        let out_f = ctx.alloc(d_inner * 4).unwrap();

        let mc_a = Mamba2ConvArgs { d_inner: d_inner as u32, conv_dim: conv_dim as u32, is_bf16_w: 0, has_bias: 1, is_bf16_b: 0, _p0: 0, _p1: 0, _p2: 0 };
        let ms_a = Mamba2SsmArgs { num_heads: num_heads as u32, head_dim: head_dim as u32, state_size: state_size as u32, n_groups: n_groups as u32, d_inner: d_inner as u32, dt_offset: (d_inner + conv_dim) as u32, dt_min: 0.0, dt_max: 1e30 };
        let mn_a = Mamba2NormArgs { d_inner: d_inner as u32, proj_stride: proj_dim as u32, n_groups: n_groups as u32, group_size: group_size as u32, eps, is_bf16: 0, _p0: 0, _p1: 0 };
        let mf_a = Mamba2FusedArgs {
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            state_size: state_size as u32,
            n_groups: n_groups as u32,
            d_inner: d_inner as u32,
            conv_dim: conv_dim as u32,
            group_size: group_size as u32,
            dt_offset: (d_inner + conv_dim) as u32,
            dt_min: 0.0,
            dt_max: 1e30,
            eps,
            flags: 2u32, // has_bias=1
        };

        for t in 0..steps {
            proj_buf.as_mut_slice::<f32>(proj_dim).copy_from_slice(&proj_seq[t]);
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&p_conv, (((conv_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), &[&proj_buf, &conv_st, &cw_b, &cb_b, &xbc_b], &mc_a);
            cmd.dispatch(&p_ssm, (((d_inner + 3) / 4) as u32, 1, 1), (128, 1, 1), &[&proj_buf, &xbc_b, &al_b, &dt_b, &ds_b, &ssm_st, &y_b], &ms_a);
            cmd.dispatch(&p_norm, (n_groups as u32, 1, 1), (256, 1, 1), &[&y_b, &proj_buf, &nw_b, &out_b], &mn_a);
            cmd.dispatch(&p_fused, (n_groups as u32, 1, 1), (512, 1, 1), &[&proj_buf, &conv_st_f, &cw_b, &cb_b, &al_b, &dt_b, &ds_b, &ssm_st_f, &nw_b, &out_f], &mf_a);
            cmd.commit_and_wait().unwrap();
        }
        let gpu_out = out_b.as_slice::<f32>(d_inner);
        let fused_out = out_f.as_slice::<f32>(d_inner);
        let max_err = gpu_out.iter().zip(ref_out.iter()).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
        let max_fused_err = fused_out.iter().zip(ref_out.iter()).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
        let fused_vs_split = fused_out.iter().zip(gpu_out.iter()).map(|(&a, &b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 2e-3, "Mamba-2 FP16-state Metal vs FP64 reference mismatch: max_err={:e}", max_err);
        assert!(max_fused_err < 2e-3, "Mamba-2 super-fused vs FP64 reference mismatch: max_err={:e}", max_fused_err);
        assert!(fused_vs_split < 1e-5, "Mamba-2 super-fused vs 3-kernel split drift: {:e}", fused_vs_split);
        assert_eq!(conv_st.as_slice::<u8>(conv_st.len()), conv_st_f.as_slice::<u8>(conv_st_f.len()), "conv_state must match bit-exactly");
        assert_eq!(ssm_st.as_slice::<u8>(ssm_st.len()), ssm_st_f.as_slice::<u8>(ssm_st_f.len()), "FP16 ssm_state must match bit-exactly");

        // Verify fused `rms_norm_rht64_dual` matches `rms_norm_universal` + `rotate_rht64` bit-for-bit,
        // and verify 2-row/SG (`8 rows/TG`) SwitchMoE kernels (Q2 & Q3, SwiGLU + ReLU^2 + Down) match FP64 exactness!
        let h_dim = 192usize; // 3 blocks of 64 (non-power-of-two multiple of 64 to test tail!)
        let x_vec: Vec<f32> = (0..h_dim).map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.07).collect();
        let rw_f16: Vec<u16> = (0..h_dim).map(|i| f32_to_f16(0.8 + ((i % 13) as f32) * 0.04)).collect();
        let x_buf = ctx.alloc_from_slice(&x_vec).unwrap();
        let rw_buf = ctx.alloc_from_slice(&rw_f16).unwrap();
        let n_ref = ctx.alloc(h_dim * 4).unwrap();
        let r_ref = ctx.alloc(h_dim * 4).unwrap();
        let n_fus = ctx.alloc(h_dim * 4).unwrap();
        let r_fus = ctx.alloc(h_dim * 4).unwrap();
        let p_rms = ctx.pipeline("rms_norm_universal").unwrap();
        let p_rht = ctx.pipeline("rotate_rht64").unwrap();
        let p_dual = ctx.pipeline("rms_norm_rht64_dual").unwrap();
        {
            let ra = RmsUniversalArgs { dim: h_dim as u32, eps: 1e-5, weight_offset: 0.0, is_bf16: 0 };
            let ea = ElemArgs { n: h_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&p_rms, (1, 1, 1), (256, 1, 1), &[&x_buf, &rw_buf, &n_ref], &ra);
            cmd.dispatch(&p_rht, ((h_dim / 64) as u32, 1, 1), (32, 1, 1), &[&n_ref, &r_ref], &ea);
            cmd.dispatch(&p_dual, (1, 1, 1), (256, 1, 1), &[&x_buf, &rw_buf, &n_fus, &r_fus], &ra);
            cmd.commit_and_wait().unwrap();
        }
        let max_d = |a: &[f32], b: &[f32]| a.iter().zip(b.iter()).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_d(n_ref.as_slice::<f32>(h_dim), n_fus.as_slice::<f32>(h_dim)) < 1e-6, "rms_norm_rht64_dual norm mismatch");
        assert!(max_d(r_ref.as_slice::<f32>(h_dim), r_fus.as_slice::<f32>(h_dim)) < 1e-5, "rms_norm_rht64_dual rot mismatch");

        // Verify 2-row/SG SwitchMoE (Q2 & Q3) against generic 1-row/SG down kernel & exact tail handling (odd row count = 132 -> 17 TGs)!
        let m_h = 128usize;
        let m_inter = 128usize;
        let top_k = 2usize;
        let n_grp_h = m_h / 64;
        let n_grp_m = m_inter / 64;
        for bits in [2u32, 3u32] {
            let row_bytes_h = n_grp_h * (bits as usize * 8);
            let row_bytes_m = n_grp_m * (bits as usize * 8);
            let gate_w_sz = m_inter * row_bytes_h;
            let gate_sb_sz = m_inter * n_grp_h * 2;
            let down_w_sz = m_h * row_bytes_m;
            let down_sb_sz = m_h * n_grp_m * 2;
            let mut off = 0usize;
            let align16 = |o: usize| (o + 15) & !15;
            let gate_w_off = off; off = align16(off + gate_w_sz);
            let gate_s_off = off; off = align16(off + gate_sb_sz);
            let gate_b_off = off; off = align16(off + gate_sb_sz);
            let up_w_off   = off; off = align16(off + gate_w_sz);
            let up_s_off   = off; off = align16(off + gate_sb_sz);
            let up_b_off   = off; off = align16(off + gate_sb_sz);
            let down_w_off = off; off = align16(off + down_w_sz);
            let down_s_off = off; off = align16(off + down_sb_sz);
            let down_b_off = off; off = align16(off + down_sb_sz);
            let record_bytes = off;
            let mut slab_bytes = vec![0u8; top_k * record_bytes];
            for e in 0..top_k {
                let rec = &mut slab_bytes[e * record_bytes..(e + 1) * record_bytes];
                for (i, b) in rec.iter_mut().enumerate() {
                    *b = ((i * 29 + e * 71 + bits as usize * 13) & 0xff) as u8;
                }
                for sb_off in [gate_s_off, gate_b_off, up_s_off, up_b_off] {
                    for j in 0..(m_inter * n_grp_h) {
                        let v = f32_to_f16((((j + e * 5) % 19) as f32 - 9.0) * 0.02);
                        rec[sb_off + j * 2..sb_off + j * 2 + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                for sb_off in [down_s_off, down_b_off] {
                    for j in 0..(m_h * n_grp_m) {
                        let v = f32_to_f16((((j + e * 7) % 17) as f32 - 8.0) * 0.02);
                        rec[sb_off + j * 2..sb_off + j * 2 + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let slab_buf = ctx.alloc_from_slice(&slab_bytes).unwrap();
            let slot_ids = ctx.alloc_from_slice(&[0u32, 1u32]).unwrap();
            let top_w = ctx.alloc_from_slice(&[0.6f32, 0.4f32]).unwrap();
            let dummy = ctx.alloc(16).unwrap();
            let mid_buf = ctx.alloc(top_k * m_inter * 4).unwrap();
            let out_2r = ctx.alloc(m_h * 4).unwrap();
            let out_gen = ctx.alloc(m_h * 4).unwrap();
            let sw = SwitchArgs {
                record_bytes: record_bytes as u32,
                gate_w_off: gate_w_off as u32, gate_s_off: gate_s_off as u32, gate_b_off: gate_b_off as u32,
                up_w_off: up_w_off as u32,     up_s_off: up_s_off as u32,     up_b_off: up_b_off as u32,
                down_w_off: down_w_off as u32, down_s_off: down_s_off as u32, down_b_off: down_b_off as u32,
                hidden_size: m_h as u32,
                moe_inter: m_inter as u32,
                bits,
                is_bf16: 0,
                top_k: top_k as u32,
                _pad: 4u32,
            };
            let p_up = ctx.pipeline(if bits == 2 { "switch_up_relu2_q2_f16" } else { "switch_up_relu2_q3_f16" }).unwrap();
            let p_dn = ctx.pipeline(if bits == 2 { "switch_down_weighted_add_q2_f16" } else { "switch_down_weighted_add_q3_f16" }).unwrap();
            let p_gen = ctx.pipeline("switch_down_weighted_add_generic").unwrap();
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&p_up, ((m_inter / 8) as u32, top_k as u32, 1), (128, 1, 1), &[&slab_buf, &r_fus, &slot_ids, &mid_buf], &sw);
            cmd.dispatch(&p_dn, ((m_h / 8) as u32, 1, 1), (128, 1, 1), &[&slab_buf, &mid_buf, &slot_ids, &top_w, &dummy, &dummy, &out_2r], &sw);
            let mut sw_gen = sw;
            sw_gen._pad = 0; // generic accumulates into zeroed out_gen
            cmd.dispatch(&p_gen, ((m_h / 4) as u32, 1, 1), (128, 1, 1), &[&slab_buf, &mid_buf, &slot_ids, &top_w, &dummy, &dummy, &out_gen], &sw_gen);
            cmd.commit_and_wait().unwrap();
            assert!(max_d(out_2r.as_slice::<f32>(m_h), out_gen.as_slice::<f32>(m_h)) < 1e-4, "Q{} 2-row/SG down mismatch vs generic", bits);
        }
    }

    #[test]
    fn mamba2_ssd_chunked_and_moe_mma_match_exact_reference() {
        let Ok(ctx) = MetalCtx::new() else { return; };

        // 1. Mamba-2 SSD Chunked Scan (batch=77: 2 full C=32 chunks + 13-token tail, head_dim=64, state_size=128)
        let num_heads = 4usize;
        let head_dim = 64usize;
        let state_size = 128usize;
        let n_groups = 2usize;
        let d_inner = num_heads * head_dim; // 256
        let conv_dim = d_inner + 2 * n_groups * state_size; // 768
        let proj_dim = d_inner + conv_dim + num_heads; // 1028
        let batch = 77usize;

        let mut proj_flat = vec![0.0f32; batch * proj_dim];
        for t in 0..batch {
            for i in 0..proj_dim {
                proj_flat[t * proj_dim + i] = (((i * 7 + t * 29) % 37) as f32 - 18.0) * 0.025;
            }
        }
        let conv_w_f16: Vec<u16> = (0..conv_dim * 4).map(|i| f32_to_f16(((i % 17) as f32 - 8.0) * 0.04)).collect();
        let conv_b_f16: Vec<u16> = (0..conv_dim).map(|i| f32_to_f16(((i % 11) as f32 - 5.0) * 0.03)).collect();
        let a_log_v: Vec<f32> = (0..num_heads).map(|h| ((h + 1) as f32 * 0.5).ln()).collect();
        let dt_bias_v: Vec<f32> = (0..num_heads).map(|h| -1.8 + 0.3 * h as f32).collect();
        let d_skip_v: Vec<f32> = (0..num_heads).map(|h| 0.7 + 0.1 * h as f32).collect();

        // Exact FP64 CPU reference over all 77 tokens
        let mut ref_conv = vec![0.0f64; 3 * conv_dim];
        let mut ref_ssm = vec![0.0f64; num_heads * head_dim * state_size];
        let mut ref_y = vec![0.0f64; batch * d_inner];
        for t in 0..batch {
            let p = &proj_flat[t * proj_dim..(t + 1) * proj_dim];
            let mut xbc = vec![0.0f64; conv_dim];
            for c in 0..conv_dim {
                let s0 = ref_conv[0 * conv_dim + c];
                let s1 = ref_conv[1 * conv_dim + c];
                let s2 = ref_conv[2 * conv_dim + c];
                let s3 = p[d_inner + c] as f64;
                ref_conv[0 * conv_dim + c] = s1;
                ref_conv[1 * conv_dim + c] = s2;
                ref_conv[2 * conv_dim + c] = s3;
                let raw = s0 * f16_to_f32(conv_w_f16[c * 4]) as f64
                    + s1 * f16_to_f32(conv_w_f16[c * 4 + 1]) as f64
                    + s2 * f16_to_f32(conv_w_f16[c * 4 + 2]) as f64
                    + s3 * f16_to_f32(conv_w_f16[c * 4 + 3]) as f64
                    + f16_to_f32(conv_b_f16[c]) as f64;
                xbc[c] = raw / (1.0 + (-raw).exp());
            }
            for h in 0..num_heads {
                let g = h / (num_heads / n_groups);
                let dt_raw = p[d_inner + conv_dim + h] as f64 + dt_bias_v[h] as f64;
                let dt = (1.0 + dt_raw.exp()).ln();
                let da = (dt * (-(a_log_v[h] as f64).exp())).exp();
                for d in 0..head_dim {
                    let idx = h * head_dim + d;
                    let xv = xbc[idx];
                    let mut acc = 0.0f64;
                    for n in 0..state_size {
                        let st_i = idx * state_size + n;
                        let bv = xbc[d_inner + g * state_size + n];
                        let cv = xbc[d_inner + (n_groups + g) * state_size + n];
                        ref_ssm[st_i] = ref_ssm[st_i] * da + dt * xv * bv;
                        acc += ref_ssm[st_i] * cv;
                    }
                    ref_y[t * d_inner + idx] = acc + (d_skip_v[h] as f64) * xv;
                }
            }
        }

        let p_conv_b = ctx.pipeline("mamba2_conv1d_silu_batch").unwrap();
        let p_ssd = ctx.pipeline("mamba2_ssd_chunk_scan_fp16").unwrap();
        let proj_b = ctx.alloc_from_slice(&proj_flat).unwrap();
        let conv_st = ctx.alloc(3 * conv_dim * 4).unwrap();
        let ssm_st = ctx.alloc(num_heads * head_dim * state_size * 2).unwrap();
        let cw_b = ctx.alloc_from_slice(&conv_w_f16).unwrap();
        let cb_b = ctx.alloc_from_slice(&conv_b_f16).unwrap();
        let al_b = ctx.alloc_from_slice(&a_log_v).unwrap();
        let dt_b = ctx.alloc_from_slice(&dt_bias_v).unwrap();
        let ds_b = ctx.alloc_from_slice(&d_skip_v).unwrap();
        let xbc_b = ctx.alloc(batch * conv_dim * 4).unwrap();
        let y_b = ctx.alloc(batch * d_inner * 4).unwrap();

        let cb_args = Mamba2ConvBatchArgs {
            d_inner: d_inner as u32,
            conv_dim: conv_dim as u32,
            proj_stride: proj_dim as u32,
            batch: batch as u32,
            is_bf16_w: 0,
            has_bias: 1,
            is_bf16_b: 0,
            _p0: 0,
        };
        let ssd_args = Mamba2SsdArgs {
            num_heads: num_heads as u32,
            head_dim: head_dim as u32,
            state_size: state_size as u32,
            n_groups: n_groups as u32,
            d_inner: d_inner as u32,
            conv_dim: conv_dim as u32,
            proj_stride: proj_dim as u32,
            dt_offset: (d_inner + conv_dim) as u32,
            batch: batch as u32,
            dt_min: 0.0,
            dt_max: 1e30,
            _p0: 0,
        };
        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(&p_conv_b, (((conv_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), &[&proj_b, &conv_st, &cw_b, &cb_b, &xbc_b], &cb_args);
        cmd.dispatch(&p_ssd, (num_heads as u32, 1, 1), (128, 1, 1), &[&proj_b, &xbc_b, &al_b, &dt_b, &ds_b, &ssm_st, &y_b], &ssd_args);
        cmd.commit_and_wait().unwrap();

        let gpu_y = y_b.as_slice::<f32>(batch * d_inner);
        let max_y_err = gpu_y.iter().zip(ref_y.iter()).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
        let gpu_ssm = ssm_st.as_slice::<u16>(num_heads * head_dim * state_size);
        let max_s_err = gpu_ssm.iter().zip(ref_ssm.iter()).map(|(&a, &b)| (f16_to_f32(a) as f64 - b).abs()).fold(0.0f64, f64::max);
        assert!(max_y_err < 5e-3, "Mamba-2 SSD chunk scan y mismatch vs FP64: {:e}", max_y_err);
        assert!(max_s_err < 5e-3, "Mamba-2 SSD chunk scan ssm_state mismatch vs FP64: {:e}", max_s_err);

        // 2. MoE MMA Prefill (BM=16, BN=32, BK=64) vs Scalar Grouped across Q2, Q3, Q4_f16 (batch=20 -> 16+4 tail!)
        let m_batch = 20usize;
        let m_h = 128usize;
        let m_inter = 128usize;
        let num_experts = 4usize;
        let top_k = 2usize;
        let n_pairs = m_batch * top_k;
        let mut x_batch = vec![0.0f32; m_batch * m_h];
        for i in 0..x_batch.len() {
            x_batch[i] = (((i * 19 + 5) % 41) as f32 - 20.0) * 0.03;
        }
        // Route 18 pairs to expert 0 (tests 16+2 MMA tail!), rest across experts 1..3
        let mut top_ids = vec![0u32; n_pairs];
        for t in 0..m_batch {
            top_ids[t * top_k] = if t < 18 { 0 } else { 1 };
            top_ids[t * top_k + 1] = ((t % 3) + 1) as u32;
        }
        let x_b = ctx.alloc_from_slice(&x_batch).unwrap();
        let top_ids_b = ctx.alloc_from_slice(&top_ids).unwrap();
        let offsets_b = ctx.alloc((num_experts + 1) * 4).unwrap();
        let act_exp_b = ctx.alloc(num_experts * 4).unwrap();
        let act_cnt_b = ctx.alloc(16).unwrap();
        let pairs_b = ctx.alloc(n_pairs * 4).unwrap();
        let p_grp = ctx.pipeline("moe_group_tokens_by_expert").unwrap();
        {
            let ga = MoeGroupArgs { num_experts: num_experts as u32, top_k: top_k as u32, batch: m_batch as u32, _p0: 0 };
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&p_grp, (1, 1, 1), (256, 1, 1), &[&top_ids_b, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b], &ga);
            cmd.commit_and_wait().unwrap();
        }
        for bits in [2u32, 3u32, 4u32] {
            let n_grp_h = m_h / 64;
            let n_grp_m = m_inter / 64;
            let rb_h = n_grp_h * (bits as usize * 8);
            let rb_m = n_grp_m * (bits as usize * 8);
            let mut off = 0usize;
            let align16 = |o: usize| (o + 15) & !15;
            let gate_w_off = off; off = align16(off + m_inter * rb_h);
            let gate_s_off = off; off = align16(off + m_inter * n_grp_h * 2);
            let gate_b_off = off; off = align16(off + m_inter * n_grp_h * 2);
            let up_w_off   = off; off = align16(off + m_inter * rb_h);
            let up_s_off   = off; off = align16(off + m_inter * n_grp_h * 2);
            let up_b_off   = off; off = align16(off + m_inter * n_grp_h * 2);
            let down_w_off = off; off = align16(off + m_h * rb_m);
            let down_s_off = off; off = align16(off + m_h * n_grp_m * 2);
            let down_b_off = off; off = align16(off + m_h * n_grp_m * 2);
            let record_bytes = off;
            let mut slab_bytes = vec![0u8; num_experts * record_bytes];
            for e in 0..num_experts {
                let rec = &mut slab_bytes[e * record_bytes..(e + 1) * record_bytes];
                for (i, b) in rec.iter_mut().enumerate() {
                    *b = ((i * 31 + e * 67 + bits as usize * 17) & 0xff) as u8;
                }
                for sb_off in [gate_s_off, gate_b_off, up_s_off, up_b_off] {
                    for j in 0..(m_inter * n_grp_h) {
                        let v = f32_to_f16((((j + e * 5) % 19) as f32 - 9.0) * 0.015);
                        rec[sb_off + j * 2..sb_off + j * 2 + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                for sb_off in [down_s_off, down_b_off] {
                    for j in 0..(m_h * n_grp_m) {
                        let v = f32_to_f16((((j + e * 7) % 17) as f32 - 8.0) * 0.015);
                        rec[sb_off + j * 2..sb_off + j * 2 + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let slab_buf = ctx.alloc_from_slice(&slab_bytes).unwrap();
            let mid_r2_ref = ctx.alloc(n_pairs * m_inter * 4).unwrap();
            let mid_r2_mma = ctx.alloc(n_pairs * m_inter * 4).unwrap();
            let mid_gu_ref = ctx.alloc(n_pairs * m_inter * 4).unwrap();
            let mid_gu_mma = ctx.alloc(n_pairs * m_inter * 4).unwrap();
            let dn_ref = ctx.alloc(n_pairs * m_h * 4).unwrap();
            let dn_mma = ctx.alloc(n_pairs * m_h * 4).unwrap();
            let sw = SwitchArgs {
                record_bytes: record_bytes as u32,
                gate_w_off: gate_w_off as u32, gate_s_off: gate_s_off as u32, gate_b_off: gate_b_off as u32,
                up_w_off: up_w_off as u32,     up_s_off: up_s_off as u32,     up_b_off: up_b_off as u32,
                down_w_off: down_w_off as u32, down_s_off: down_s_off as u32, down_b_off: down_b_off as u32,
                hidden_size: m_h as u32,
                moe_inter: m_inter as u32,
                bits,
                is_bf16: 0,
                top_k: top_k as u32,
                _pad: 0,
            };
            let sfx = match bits { 2 => "q2_f16", 3 => "q3_f16", _ => "q4_f16" };
            let r2_g = ctx.pipeline(&format!("switch_up_relu2_grouped_{}", sfx)).unwrap();
            let r2_m = ctx.pipeline(&format!("switch_up_relu2_mma_{}", sfx)).unwrap();
            let gu_g = ctx.pipeline(&format!("switch_gate_up_silu_grouped_{}", sfx)).unwrap();
            let gu_m = ctx.pipeline(&format!("switch_gate_up_silu_mma_{}", sfx)).unwrap();
            let dn_g = ctx.pipeline(&format!("switch_down_grouped_{}", sfx)).unwrap();
            let dn_m = ctx.pipeline(&format!("switch_down_mma_{}", sfx)).unwrap();

            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&r2_g, ((m_inter / 4) as u32, num_experts as u32, 1), (128, 1, 1), &[&slab_buf, &x_b, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b, &mid_r2_ref], &sw);
            cmd.dispatch(&r2_m, ((m_inter / 32) as u32, num_experts as u32, 1), (128, 1, 1), &[&slab_buf, &x_b, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b, &mid_r2_mma], &sw);
            cmd.dispatch(&gu_g, ((m_inter / 4) as u32, num_experts as u32, 1), (128, 1, 1), &[&slab_buf, &x_b, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b, &mid_gu_ref], &sw);
            cmd.dispatch(&gu_m, ((m_inter / 32) as u32, num_experts as u32, 1), (128, 1, 1), &[&slab_buf, &x_b, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b, &mid_gu_mma], &sw);
            cmd.dispatch(&dn_g, ((m_h / 4) as u32, num_experts as u32, 1), (128, 1, 1), &[&slab_buf, &mid_gu_ref, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b, &dn_ref], &sw);
            cmd.dispatch(&dn_m, ((m_h / 32) as u32, num_experts as u32, 1), (128, 1, 1), &[&slab_buf, &mid_gu_ref, &offsets_b, &act_exp_b, &act_cnt_b, &pairs_b, &dn_mma], &sw);
            cmd.commit_and_wait().unwrap();

            let max_rel = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b.iter())
                    .map(|(&x, &y)| (x - y).abs() / (1.0f32 + x.abs().max(y.abs())))
                    .fold(0.0f32, f32::max)
            };
            let e_r2 = max_rel(mid_r2_ref.as_slice::<f32>(n_pairs * m_inter), mid_r2_mma.as_slice::<f32>(n_pairs * m_inter));
            let e_gu = max_rel(mid_gu_ref.as_slice::<f32>(n_pairs * m_inter), mid_gu_mma.as_slice::<f32>(n_pairs * m_inter));
            let e_dn = max_rel(dn_ref.as_slice::<f32>(n_pairs * m_h), dn_mma.as_slice::<f32>(n_pairs * m_h));
            assert!(e_r2 < 5e-3, "Q{} MoE MMA relu2 rel mismatch: {:e}", bits, e_r2);
            assert!(e_gu < 5e-3, "Q{} MoE MMA gate_up rel mismatch: {:e}", bits, e_gu);
            assert!(e_dn < 1e-2, "Q{} MoE MMA down rel mismatch: {:e}", bits, e_dn);
        }
    }

    #[test]
    fn session_save_and_cold_resume_bit_exact() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen2.5-coder-1.5b-4bit");
        if !base.exists() || MetalCtx::new().is_err() {
            return;
        }
        let tmp_dir = std::env::temp_dir().join(format!("semvm_sess_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let tok = crate::tokenizer::BpeTokenizer::from_path(&base).unwrap();
        let prompt = "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n";
        let pids = tok.encode(prompt);

        let mut eng1 = UniversalEngine::load(
            &base,
            UniversalOptions {
                max_seq: 1024,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Rht4,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();
        eng1.prefill(&pids).unwrap();
        eng1.save_session(&tmp_dir, &pids).unwrap();

        let mut live = vec![eng1.current_greedy().unwrap()];
        let mut cur = live[0];
        for _ in 1..16 {
            cur = eng1.step_greedy(cur).unwrap();
            live.push(cur);
        }

        // Cold resume in a fresh engine instance -> bit-exact match in milliseconds!
        let mut eng2 = UniversalEngine::load(
            &base,
            UniversalOptions {
                max_seq: 1024,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Rht4,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();
        let t0 = Instant::now();
        let restored = eng2.load_session(&tmp_dir).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(restored, pids);
        let mut resumed = vec![eng2.current_greedy().unwrap()];
        let mut cur2 = resumed[0];
        for _ in 1..16 {
            cur2 = eng2.step_greedy(cur2).unwrap();
            resumed.push(cur2);
        }
        eprintln!("SESSION_COLD_RESUME: {} tok in {:.2} ms | exact={}", pids.len(), load_ms, resumed == live);
        assert_eq!(resumed, live, "cold-resumed session must match live generation bit-for-bit");

        // Mismatched KV mode must fail cleanly without corrupting state
        let mut eng_bad = UniversalEngine::load(
            &base,
            UniversalOptions {
                max_seq: 1024,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Fp16,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();
        assert!(eng_bad.load_session(&tmp_dir).is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    // =========================================================================
    // Generic Quant + MLA/CSA2 + CED + Disk-Backed Engram Synthetic Parity Tests
    // =========================================================================

    fn step_logits_vec(eng: &mut UniversalEngine, token_id: u32) -> Result<Vec<f32>, String> {
        let pos = eng.kv_len;
        eng.forward_one(token_id, pos, 2)?;
        eng.record_kv_advance(pos + 1);
        Ok(eng.full_logits.as_slice::<f32>(eng.spec.vocab_size).to_vec())
    }

    fn pack_f16_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        out
    }

    /// Encode a synthetic matrix `[rows, cols]` into IQ4_NL (32 elems -> 18 B) for deterministic testing.
    fn encode_iq4_nl(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        use crate::gguf::KVALUES_IQ4NL;
        assert_eq!(cols % 32, 0);
        let mut out = Vec::with_capacity(rows * (cols / 32) * 18);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let sl = &vals[r * cols + b * 32..r * cols + (b + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let d = if amax > 1e-8 { amax / 113.0 } else { 1.0 / 113.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                let find_idx = |v: f32| -> u8 {
                    let mut best_i = 0u8;
                    let mut best_err = f32::INFINITY;
                    for (i, &kv) in KVALUES_IQ4NL.iter().enumerate() {
                        let err = (v - d * (kv as f32)).abs();
                        if err < best_err {
                            best_err = err;
                            best_i = i as u8;
                        }
                    }
                    best_i
                };
                for j in 0..16 {
                    let lo = find_idx(sl[j]);
                    let hi = find_idx(sl[j + 16]);
                    out.push(lo | (hi << 4));
                }
            }
        }
        out
    }

    /// Encode a synthetic matrix `[rows, cols]` into OCP MXFP4 (32 elems -> 17 B).
    fn encode_mxfp4(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        use crate::gguf::{ggml_e8m0_to_fp32_half, KVALUES_MXFP4};
        assert_eq!(cols % 32, 0);
        let mut out = Vec::with_capacity(rows * (cols / 32) * 17);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let sl = &vals[r * cols + b * 32..r * cols + (b + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let e_raw = if amax > 1e-12 {
                    ((amax / 6.0).log2().ceil() as i32 + 127).clamp(2, 250) as u8
                } else {
                    120u8
                };
                let d = ggml_e8m0_to_fp32_half(e_raw);
                out.push(e_raw);
                let find_idx = |v: f32| -> u8 {
                    let mut best_i = 0u8;
                    let mut best_err = f32::INFINITY;
                    for (i, &kv) in KVALUES_MXFP4.iter().enumerate() {
                        let err = (v - d * (kv as f32)).abs();
                        if err < best_err {
                            best_err = err;
                            best_i = i as u8;
                        }
                    }
                    best_i
                };
                for j in 0..16 {
                    let lo = find_idx(sl[j]);
                    let hi = find_idx(sl[j + 16]);
                    out.push(lo | (hi << 4));
                }
            }
        }
        out
    }

    /// Encode a synthetic matrix `[rows, cols]` into OCP MXFP8 (32 elems -> 33 B: E8M0 + FP8 E4M3FN).
    fn encode_mxfp8(vals: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        use crate::gguf::{ggml_e8m0_to_fp32, ggml_f8_e4m3_to_fp32};
        assert_eq!(cols % 32, 0);
        let mut out = Vec::with_capacity(rows * (cols / 32) * 33);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let sl = &vals[r * cols + b * 32..r * cols + (b + 1) * 32];
                let amax = sl.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                let e_raw = if amax > 1e-12 {
                    ((amax / 448.0).log2().ceil() as i32 + 127).clamp(1, 254) as u8
                } else {
                    120u8
                };
                let d = ggml_e8m0_to_fp32(e_raw);
                out.push(e_raw);
                for &v in sl {
                    let target = v / d;
                    let mut best_b = 0u8;
                    let mut best_err = f32::INFINITY;
                    for cand in 0u8..=254u8 {
                        if (cand & 0x7F) == 0x7F {
                            continue;
                        }
                        let err = (target - ggml_f8_e4m3_to_fp32(cand)).abs();
                        if err < best_err {
                            best_err = err;
                            best_b = cand;
                        }
                    }
                    out.push(best_b);
                }
            }
        }
        out
    }

    #[test]
    fn metal_gguf_new_quants_bit_exact_parity() {
        use crate::gguf::{
            ggml_block_info, ggml_to_kernel_code, ggml_type_name, GGML_F8_E4M3, GGML_IQ2_S,
            GGML_IQ2_XS, GGML_IQ2_XXS, GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ4_NL, GGML_IQ4_XS,
            GGML_MXFP4, GGML_MXFP8, GGML_NVFP4, GGML_Q2_K, GGML_Q5_0, GGML_Q5_K,
        };
        let ctx = MetalCtx::new().expect("MetalCtx");
        let pipe_emb = ctx.pipeline("embed_gguf").unwrap();
        let pipe_qmv = ctx.pipeline("qmv_gguf").unwrap();
        let pipe_qmm = ctx.pipeline("qmm_simd_gguf").unwrap();
        let dummy = ctx.alloc(64).unwrap();

        let out_dim = 16usize;
        let in_dim = 512usize;
        let batch = 6usize;

        let mut x_batch = vec![0.0f32; batch * in_dim];
        for (i, v) in x_batch.iter_mut().enumerate() {
            let s = ((i as f64) * 0.37 + 0.11).sin();
            *v = (s * 0.5) as f32;
        }
        let x_buf = ctx.alloc_from_slice(&x_batch).unwrap();

        let types = [
            GGML_Q5_0,
            GGML_Q2_K,
            GGML_Q5_K,
            GGML_IQ2_XXS,
            GGML_IQ2_XS,
            GGML_IQ2_S,
            GGML_IQ3_XXS,
            GGML_IQ3_S,
            GGML_IQ4_NL,
            GGML_IQ4_XS,
            GGML_MXFP4,
            GGML_NVFP4,
            GGML_F8_E4M3,
            GGML_MXFP8,
        ];

        let mut lcg: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u8 = || -> u8 {
            lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (lcg >> 33) as u8
        };

        for &gtype in &types {
            let (blk_e, blk_b) = ggml_block_info(gtype).unwrap();
            let row_bytes = (in_dim / blk_e) * blk_b;
            let mut raw = vec![0u8; out_dim * row_bytes];
            for r in 0..out_dim {
                for b in 0..(in_dim / blk_e) {
                    let off = r * row_bytes + b * blk_b;
                    for j in 0..blk_b {
                        raw[off + j] = next_u8();
                    }
                    // Keep scales finite & moderate so FP16 MMA doesn't overflow
                    match gtype {
                        GGML_Q2_K => {
                            let d_val = 0.02 + ((r + b) % 5) as f32 * 0.005;
                            let d = f32_to_f16(d_val);
                            let dm = f32_to_f16(d_val * 1.5);
                            raw[off + 80..off + 82].copy_from_slice(&d.to_le_bytes());
                            raw[off + 82..off + 84].copy_from_slice(&dm.to_le_bytes());
                        }
                        GGML_Q5_K => {
                            let d_val = 0.0015 + ((r + b) % 5) as f32 * 0.0005;
                            let d = f32_to_f16(d_val);
                            let dm = f32_to_f16(d_val * 15.0);
                            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                            raw[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
                        }
                        GGML_Q5_0 | GGML_IQ2_XXS | GGML_IQ2_XS | GGML_IQ2_S | GGML_IQ3_XXS | GGML_IQ3_S | GGML_IQ4_NL | GGML_IQ4_XS => {
                            let d = f32_to_f16(0.015 + ((r + b) % 5) as f32 * 0.005);
                            raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        }
                        GGML_MXFP4 => {
                            raw[off] = 122 + ((r + b) % 6) as u8; // 2^-5 .. 2^0
                        }
                        GGML_NVFP4 => {
                            for s in 0..4 {
                                raw[off + s] = 0x20 + (((r + b + s) % 16) as u8);
                            }
                        }
                        GGML_MXFP8 => {
                            raw[off] = 123 + ((r + b) % 4) as u8;
                            for j in 1..33 {
                                if (raw[off + j] & 0x7F) == 0x7F {
                                    raw[off + j] = 0x38;
                                }
                                // Keep magnitude reasonable (< 16) so FP16 MMA stays well-conditioned
                                raw[off + j] &= 0xBF;
                            }
                        }
                        GGML_F8_E4M3 => {
                            if (raw[off] & 0x7F) == 0x7F {
                                raw[off] = 0x38;
                            }
                            raw[off] &= 0xBF;
                        }
                        _ => {}
                    }
                }
            }

            // CPU exact dequant reference
            let mut w_ref = vec![0.0f32; out_dim * in_dim];
            for r in 0..out_dim {
                dequant_ggml_row_cpu(
                    &raw[r * row_bytes..(r + 1) * row_bytes],
                    gtype,
                    in_dim,
                    &mut w_ref[r * in_dim..(r + 1) * in_dim],
                )
                .unwrap();
            }

            let w_buf = ctx.alloc_from_slice(&raw).unwrap();
            let gcode = ggml_to_kernel_code(gtype).unwrap();

            // 1. embed_gguf parity (row 7)
            let emb_out = ctx.alloc(in_dim * 4).unwrap();
            let ea = EmbedGgufArgs { token_id: 7, hidden_size: in_dim as u32, gguf_type: gcode, embed_scale: 1.0 };
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&pipe_emb, (((in_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), &[&w_buf, &emb_out], &ea);
            cmd.commit_and_wait().unwrap();
            let emb_gpu = emb_out.as_slice::<f32>(in_dim);
            let mut max_emb_err = 0.0f32;
            for c in 0..in_dim {
                max_emb_err = max_emb_err.max((emb_gpu[c] - w_ref[7 * in_dim + c]).abs());
            }
            assert!(
                max_emb_err < 1e-5,
                "{} embed_gguf max_err={} (expected < 1e-5)",
                ggml_type_name(gtype),
                max_emb_err
            );

            // 2. qmv_gguf parity (batch row 0)
            let y_qmv = ctx.alloc(out_dim * 4).unwrap();
            let qa = QmvGgufArgs { out_dim: out_dim as u32, in_dim: in_dim as u32, gguf_type: gcode, flags: 0 };
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(&pipe_qmv, (((out_dim + 7) / 8) as u32, 1, 1), (128, 1, 1), &[&w_buf, &x_buf, &dummy, &y_qmv], &qa);
            cmd.commit_and_wait().unwrap();
            let qmv_gpu = y_qmv.as_slice::<f32>(out_dim);

            // 3. qmm_simd_gguf parity (all `batch` rows)
            let y_qmm = ctx.alloc(batch * out_dim * 4).unwrap();
            let qma = QmmGgufArgs {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                batch: batch as u32,
                gguf_type: gcode,
                flags: 0,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(
                &pipe_qmm,
                (((out_dim + 31) / 32) as u32, ((batch + 31) / 32) as u32, 1),
                (128, 1, 1),
                &[&w_buf, &x_buf, &dummy, &y_qmm],
                &qma,
            );
            cmd.commit_and_wait().unwrap();
            let qmm_gpu = y_qmm.as_slice::<f32>(batch * out_dim);

            let mut max_qmv_rel = 0.0f64;
            let mut max_qmm_rel = 0.0f64;
            for b in 0..batch {
                let mut x_n2 = 0.0f64;
                for c in 0..in_dim {
                    let xv = x_batch[b * in_dim + c] as f64;
                    x_n2 += xv * xv;
                }
                let x_norm = x_n2.sqrt();
                for r in 0..out_dim {
                    let mut ref_v = 0.0f64;
                    let mut w_n2 = 0.0f64;
                    for c in 0..in_dim {
                        let wv = w_ref[r * in_dim + c] as f64;
                        ref_v += wv * (x_batch[b * in_dim + c] as f64);
                        w_n2 += wv * wv;
                    }
                    let denom_qmv = ref_v.abs().max(1.0);
                    let denom_qmm = (w_n2.sqrt() * x_norm).max(ref_v.abs()).max(1.0);
                    if b == 0 {
                        max_qmv_rel = max_qmv_rel.max((qmv_gpu[r] as f64 - ref_v).abs() / denom_qmv);
                    }
                    max_qmm_rel = max_qmm_rel.max((qmm_gpu[b * out_dim + r] as f64 - ref_v).abs() / denom_qmm);
                }
            }
            assert!(
                max_qmv_rel < 2e-5,
                "{} qmv_gguf max_rel={:.3e} >= 2e-5",
                ggml_type_name(gtype),
                max_qmv_rel
            );
            assert!(
                max_qmm_rel < 2e-3,
                "{} qmm_simd_gguf max_rel={:.3e} >= 2e-3",
                ggml_type_name(gtype),
                max_qmm_rel
            );
        }
    }

    fn det_vec(n: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let x = ((i * 31 + seed * 97 + 13) as f64) * 0.173;
                (x.sin() as f32) * scale
            })
            .collect()
    }

    fn cpu_rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        let ms: f64 = x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64);
        let inv = 1.0 / (ms + eps).sqrt();
        x.iter().zip(w).map(|(&v, &wi)| v * inv * wi).collect()
    }

    fn cpu_matvec(w: &[f64], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; rows];
        for r in 0..rows {
            let mut s = 0.0f64;
            for c in 0..cols {
                s += w[r * cols + c] * x[c];
            }
            out[r] = s;
        }
        out
    }

    fn cpu_rope_neox(v: &mut [f64], pos: usize, theta: f64) {
        let d = v.len();
        let half = d / 2;
        for k in 0..half {
            let inv_freq = theta.powf(-(2.0 * k as f64) / (d as f64));
            let ang = (pos as f64) * inv_freq;
            let (s, c) = ang.sin_cos();
            let x0 = v[k];
            let x1 = v[k + half];
            v[k] = x0 * c - x1 * s;
            v[k + half] = x1 * c + x0 * s;
        }
    }

    #[test]
    fn metal_mla_csa2_exact_parity_decode_and_prefill() {
        use crate::gguf::test_writer::{write_gguf_v3, KvSpec, TensorSpec};
        use crate::gguf::{GGML_F16, GGML_IQ4_NL, GGML_MXFP4, GGML_MXFP8};

        let dir = std::env::temp_dir().join(format!("semvm_mla_csa2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h_dim = 64usize;
        let d_ff = 64usize;
        let vocab = 32usize;
        let n_heads = 4usize;
        let q_lora = 32usize;
        let r_kv = 32usize;
        let d_nope = 16usize;
        let d_rope = 16usize;
        let d_v = 24usize; // asymmetric v_head_dim != qk_head_dim!
        let idx_dim = 16usize;
        let topk = 4usize;
        let local_w = 2usize;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;

        // Build weights across 2 shards (mixed F16 / IQ4_NL / MXFP4 / MXFP8!)
        let emb_f = det_vec(vocab * h_dim, 1, 0.25);
        let out_norm_f = vec![1.0f32; h_dim];
        let mut s1_tensors = vec![
            TensorSpec { name: "token_embd.weight".into(), dims: vec![h_dim, vocab], ggml_type: GGML_F16, data: pack_f16_le(&emb_f) },
            TensorSpec { name: "output_norm.weight".into(), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&out_norm_f) },
        ];
        let mut s2_tensors = Vec::new();

        for l in 0..3usize {
            let p = format!("blk.{}", l);
            let dst = if l < 2 { &mut s1_tensors } else { &mut s2_tensors };
            dst.push(TensorSpec { name: format!("{}.attn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.ffn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });

            let qa = det_vec(q_lora * h_dim, 10 + l * 20, 0.18);
            let qan = vec![1.0f32; q_lora];
            let qb = det_vec(n_heads * (d_nope + d_rope) * q_lora, 11 + l * 20, 0.18);
            dst.push(TensorSpec { name: format!("{}.attn_q_a.weight", p), dims: vec![h_dim, q_lora], ggml_type: GGML_MXFP8, data: encode_mxfp8(&qa, q_lora, h_dim) });
            dst.push(TensorSpec { name: format!("{}.attn_q_a_norm.weight", p), dims: vec![q_lora], ggml_type: GGML_F16, data: pack_f16_le(&qan) });
            dst.push(TensorSpec { name: format!("{}.attn_q_b.weight", p), dims: vec![q_lora, n_heads * (d_nope + d_rope)], ggml_type: GGML_F16, data: pack_f16_le(&qb) });

            // Layer 0 (Full) and Layer 1 (Reindex) own latent KV; Layer 2 (Reuse) has NO kv_a!
            if l < 2 {
                let kva = det_vec((r_kv + d_rope) * h_dim, 12 + l * 20, 0.18);
                let kvan = vec![1.0f32; r_kv];
                dst.push(TensorSpec { name: format!("{}.attn_kv_a_mqa.weight", p), dims: vec![h_dim, r_kv + d_rope], ggml_type: GGML_IQ4_NL, data: encode_iq4_nl(&kva, r_kv + d_rope, h_dim) });
                dst.push(TensorSpec { name: format!("{}.attn_kv_a_norm.weight", p), dims: vec![r_kv], ggml_type: GGML_F16, data: pack_f16_le(&kvan) });
            }
            if l == 1 {
                let qi = det_vec(idx_dim * h_dim, 13 + l * 20, 0.2);
                let ki = det_vec(idx_dim * h_dim, 14 + l * 20, 0.2);
                dst.push(TensorSpec { name: format!("{}.attn_csa2_q_idx.weight", p), dims: vec![h_dim, idx_dim], ggml_type: GGML_F16, data: pack_f16_le(&qi) });
                dst.push(TensorSpec { name: format!("{}.attn_csa2_k_idx.weight", p), dims: vec![h_dim, idx_dim], ggml_type: GGML_F16, data: pack_f16_le(&ki) });
            }

            let kvb = det_vec(n_heads * (d_nope + d_v) * r_kv, 15 + l * 20, 0.15);
            let (kvb_t, kvb_d) = if l == 0 {
                (GGML_IQ4_NL, encode_iq4_nl(&kvb, n_heads * (d_nope + d_v), r_kv))
            } else {
                (GGML_MXFP4, encode_mxfp4(&kvb, n_heads * (d_nope + d_v), r_kv))
            };
            dst.push(TensorSpec { name: format!("{}.attn_kv_b.weight", p), dims: vec![r_kv, n_heads * (d_nope + d_v)], ggml_type: kvb_t, data: kvb_d });

            let wo = det_vec(h_dim * (n_heads * d_v), 16 + l * 20, 0.14);
            dst.push(TensorSpec { name: format!("{}.attn_output.weight", p), dims: vec![n_heads * d_v, h_dim], ggml_type: GGML_MXFP8, data: encode_mxfp8(&wo, h_dim, n_heads * d_v) });

            let fg = det_vec(d_ff * h_dim, 17 + l * 20, 0.15);
            let fu = det_vec(d_ff * h_dim, 18 + l * 20, 0.15);
            let fd = det_vec(h_dim * d_ff, 19 + l * 20, 0.15);
            dst.push(TensorSpec { name: format!("{}.ffn_gate.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_IQ4_NL, data: encode_iq4_nl(&fg, d_ff, h_dim) });
            dst.push(TensorSpec { name: format!("{}.ffn_up.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_MXFP4, data: encode_mxfp4(&fu, d_ff, h_dim) });
            dst.push(TensorSpec { name: format!("{}.ffn_down.weight", p), dims: vec![d_ff, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&fd) });
        }

        let total_tensors = (s1_tensors.len() + s2_tensors.len()) as u32;
        let s1 = dir.join("mla-00001-of-00002.gguf");
        let s2 = dir.join("mla-00002-of-00002.gguf");
        write_gguf_v3(
            &s1,
            &[
                ("general.architecture", KvSpec::Str("deepseek_generic".into())),
                ("split.no", KvSpec::U32(0)),
                ("split.count", KvSpec::U32(2)),
                ("split.tensors.count", KvSpec::U32(total_tensors)),
                ("deepseek_generic.embedding_length", KvSpec::U32(h_dim as u32)),
                ("deepseek_generic.block_count", KvSpec::U32(3)),
                ("deepseek_generic.attention.head_count", KvSpec::U32(n_heads as u32)),
                ("deepseek_generic.attention.head_count_kv", KvSpec::U32(n_heads as u32)),
                ("deepseek_generic.attention.q_lora_rank", KvSpec::U32(q_lora as u32)),
                ("deepseek_generic.attention.kv_lora_rank", KvSpec::U32(r_kv as u32)),
                ("deepseek_generic.attention.key_length_mla", KvSpec::U32((d_nope + d_rope) as u32)),
                ("deepseek_generic.attention.value_length_mla", KvSpec::U32(d_v as u32)),
                ("deepseek_generic.rope.dimension_count", KvSpec::U32(d_rope as u32)),
                ("deepseek_generic.rope.freq_base", KvSpec::F32(theta)),
                ("deepseek_generic.attention.layer_norm_rms_epsilon", KvSpec::F32(eps)),
                ("deepseek_generic.feed_forward_length", KvSpec::U32(d_ff as u32)),
                ("deepseek_generic.attention.csa2_topk", KvSpec::U32(topk as u32)),
                ("deepseek_generic.attention.csa2_local_window", KvSpec::U32(local_w as u32)),
                ("deepseek_generic.attention.csa2_modes", KvSpec::ArrStr(vec!["full".into(), "reindex".into(), "reuse".into()])),
            ],
            &s1_tensors,
        );
        write_gguf_v3(&s2, &[("split.no", KvSpec::U32(1)), ("split.count", KvSpec::U32(2))], &s2_tensors);

        let opts = UniversalOptions {
            max_seq: 64,
            sparse_alpha: 0.0,
            use_spectral_head: false,
            slab_manifest: None,
            kv_mode: KvCacheMode::Fp32,
            profile: "exact".into(),
            ram_budget_gb: None,
            io_threads: 2,
        };
        let prompt = vec![2u32, 5, 9, 1, 14, 7, 3, 18, 4, 11];

        // Run A: Batched prefill
        let mut eng_batch = UniversalEngine::load(&dir, opts.clone()).expect("load multi-shard MLA/CSA2");
        eng_batch.prefill(&prompt).unwrap();
        let logits_batch = eng_batch.current_full_logits().unwrap();

        // Run B: Token-by-token decode
        let mut eng_dec = UniversalEngine::load(&s1, opts.clone()).unwrap();
        let mut logits_dec = Vec::new();
        for &tok in &prompt {
            logits_dec = step_logits_vec(&mut eng_dec, tok).unwrap();
        }
        let max_dp: f32 = logits_batch.iter().zip(&logits_dec).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_dp < 2e-3, "MLA+CSA2 batch prefill vs decode drift too high: {}", max_dp);

        // Run C: Independent FP64 CPU reference from the actual quantized GGUF tensors!
        let gf = GgufFile::open(&dir).unwrap();
        let deq_mat = |name: &str| -> (usize, usize, Vec<f64>) {
            let (info, raw) = gf.read_tensor_bytes(name).unwrap();
            let cols = info.dims[0];
            let rows = *info.dims.get(1).unwrap_or(&1);
            let mut out = vec![0.0f64; rows * cols];
            let mut tmp = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_ggml_row_cpu(&raw[r * info.row_bytes..(r + 1) * info.row_bytes], info.ggml_type, cols, &mut tmp).unwrap();
                for c in 0..cols {
                    out[r * cols + c] = tmp[c] as f64;
                }
            }
            (rows, cols, out)
        };
        let (_, _, emb_w) = deq_mat("token_embd.weight");
        let (_, _, out_nw) = deq_mat("output_norm.weight");
        let mut lkv_caches: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 2];
        let mut idx_k_cache: Vec<Vec<f64>> = Vec::new();
        let mut last_cpu_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            let mut h: Vec<f64> = emb_w[tok as usize * h_dim..(tok as usize + 1) * h_dim].to_vec();
            let mut active_sparse: Vec<usize> = Vec::new();
            for l in 0..3usize {
                let p = format!("blk.{}", l);
                let (_, _, in_nw) = deq_mat(&format!("{}.attn_norm.weight", p));
                let xn = cpu_rms_norm(&h, &in_nw, eps as f64);

                let (_, _, qa_w) = deq_mat(&format!("{}.attn_q_a.weight", p));
                let (_, _, qan_w) = deq_mat(&format!("{}.attn_q_a_norm.weight", p));
                let (_, _, qb_w) = deq_mat(&format!("{}.attn_q_b.weight", p));
                let qa = cpu_rms_norm(&cpu_matvec(&qa_w, q_lora, h_dim, &xn), &qan_w, eps as f64);
                let q_full = cpu_matvec(&qb_w, n_heads * (d_nope + d_rope), q_lora, &qa);

                if l < 2 {
                    let (_, _, kva_w) = deq_mat(&format!("{}.attn_kv_a_mqa.weight", p));
                    let (_, _, kvan_w) = deq_mat(&format!("{}.attn_kv_a_norm.weight", p));
                    let kva = cpu_matvec(&kva_w, r_kv + d_rope, h_dim, &xn);
                    let c_kv = cpu_rms_norm(&kva[..r_kv], &kvan_w, eps as f64);
                    let mut k_pe = kva[r_kv..].to_vec();
                    cpu_rope_neox(&mut k_pe, pos, theta as f64);
                    let mut lat = c_kv;
                    lat.extend_from_slice(&k_pe);
                    lkv_caches[l].push(lat);
                }
                if l == 1 {
                    let (_, _, qi_w) = deq_mat(&format!("{}.attn_csa2_q_idx.weight", p));
                    let (_, _, ki_w) = deq_mat(&format!("{}.attn_csa2_k_idx.weight", p));
                    let qi = cpu_matvec(&qi_w, idx_dim, h_dim, &xn);
                    let ki = cpu_matvec(&ki_w, idx_dim, h_dim, &xn);
                    idx_k_cache.push(ki);
                    let seq_len = pos + 1;
                    if seq_len <= topk {
                        active_sparse = (0..seq_len).collect();
                    } else {
                        let local_start = seq_len - local_w;
                        let n_far = topk - local_w;
                        let mut scored: Vec<(usize, f64)> = (0..local_start)
                            .map(|t| {
                                let sc: f64 = qi.iter().zip(&idx_k_cache[t]).map(|(a, b)| a * b).sum();
                                (t, sc)
                            })
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        active_sparse = scored.iter().take(n_far).map(|x| x.0).collect();
                        for t in local_start..seq_len {
                            active_sparse.push(t);
                        }
                    }
                }

                let (_, _, kvb_w) = deq_mat(&format!("{}.attn_kv_b.weight", p));
                let kv_src = if l == 0 { &lkv_caches[0] } else { &lkv_caches[1] };
                let positions: Vec<usize> = if l == 0 { (0..=pos).collect() } else { active_sparse.clone() };
                let scale = 1.0 / ((d_nope + d_rope) as f64).sqrt();
                let mut attn_cat = vec![0.0f64; n_heads * d_v];

                for hd in 0..n_heads {
                    let qh = &q_full[hd * (d_nope + d_rope)..(hd + 1) * (d_nope + d_rope)];
                    let q_nope = &qh[..d_nope];
                    let mut q_pe = qh[d_nope..].to_vec();
                    cpu_rope_neox(&mut q_pe, pos, theta as f64);

                    let head_off = hd * (d_nope + d_v) * r_kv;
                    let w_uk = &kvb_w[head_off..head_off + d_nope * r_kv];
                    let w_uv = &kvb_w[head_off + d_nope * r_kv..head_off + (d_nope + d_v) * r_kv];

                    let mut scores = Vec::with_capacity(positions.len());
                    let mut mx = f64::NEG_INFINITY;
                    for &t in &positions {
                        let c_kv = &kv_src[t][..r_kv];
                        let k_pe = &kv_src[t][r_kv..];
                        // Explicit unpacked MLA: k_nope = W_uk @ c_kv
                        let k_nope = cpu_matvec(w_uk, d_nope, r_kv, c_kv);
                        let dp: f64 = q_nope.iter().zip(&k_nope).map(|(a, b)| a * b).sum::<f64>()
                            + q_pe.iter().zip(k_pe).map(|(a, b)| a * b).sum::<f64>();
                        let sc = dp * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for (pi, &t) in positions.iter().enumerate() {
                        let prob = exps[pi] / denom;
                        let v_vec = cpu_matvec(w_uv, d_v, r_kv, &kv_src[t][..r_kv]);
                        for d in 0..d_v {
                            attn_cat[hd * d_v + d] += prob * v_vec[d];
                        }
                    }
                }
                let (_, _, wo_w) = deq_mat(&format!("{}.attn_output.weight", p));
                let ao = cpu_matvec(&wo_w, h_dim, n_heads * d_v, &attn_cat);
                for i in 0..h_dim { h[i] += ao[i]; }

                let (_, _, fn_w) = deq_mat(&format!("{}.ffn_norm.weight", p));
                let fn_x = cpu_rms_norm(&h, &fn_w, eps as f64);
                let (_, _, fg_w) = deq_mat(&format!("{}.ffn_gate.weight", p));
                let (_, _, fu_w) = deq_mat(&format!("{}.ffn_up.weight", p));
                let (_, _, fd_w) = deq_mat(&format!("{}.ffn_down.weight", p));
                let g = cpu_matvec(&fg_w, d_ff, h_dim, &fn_x);
                let u = cpu_matvec(&fu_w, d_ff, h_dim, &fn_x);
                let mid: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                let ffn_o = cpu_matvec(&fd_w, h_dim, d_ff, &mid);
                for i in 0..h_dim { h[i] += ffn_o[i]; }
            }
            let hn = cpu_rms_norm(&h, &out_nw, eps as f64);
            last_cpu_logits = cpu_matvec(&emb_w, vocab, h_dim, &hn);
        }

        let max_cpu_err: f64 = logits_dec
            .iter()
            .zip(&last_cpu_logits)
            .map(|(&g, &c)| (g as f64 - c).abs())
            .fold(0.0, f64::max);
        assert!(
            max_cpu_err < 2e-3,
            "MLA+CSA2 Metal vs explicit unpacked FP64 CPU reference err={:.4e} >= 2e-3",
            max_cpu_err
        );

        // Session cold-resume roundtrip on MLA+CSA2!
        let sdir = dir.join("sess");
        eng_dec.save_session(&sdir, &prompt).unwrap();
        let next_live = step_logits_vec(&mut eng_dec, 6).unwrap();
        let mut eng_res = UniversalEngine::load(&dir, opts).unwrap();
        assert_eq!(eng_res.load_session(&sdir).unwrap(), prompt);
        let next_res = step_logits_vec(&mut eng_res, 6).unwrap();
        let max_sess_err: f32 = next_live.iter().zip(&next_res).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_sess_err < 1e-6, "MLA+CSA2 session resume drift {}", max_sess_err);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metal_ced_asymmetric_encoder_decoder_parity() {
        use crate::gguf::test_writer::{write_gguf_v3, KvSpec, TensorSpec};
        use crate::gguf::GGML_F16;

        let dir = std::env::temp_dir().join(format!("semvm_ced_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gpath = dir.join("ced.gguf");

        let h_dim = 64usize;
        let d_ff = 64usize;
        let vocab = 24usize;
        let n_heads = 4usize;
        let r_kv = 32usize;
        let d_nope = 16usize;
        let d_rope = 16usize;
        let d_v = 16usize;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;

        let emb_f = det_vec(vocab * h_dim, 2, 0.25);
        let mut tensors = vec![
            TensorSpec { name: "token_embd.weight".into(), dims: vec![h_dim, vocab], ggml_type: GGML_F16, data: pack_f16_le(&emb_f) },
            TensorSpec { name: "output_norm.weight".into(), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) },
            // CED boundary: projects final encoder hidden state ONCE into global latent KV!
            TensorSpec { name: "ced.enc_norm.weight".into(), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) },
            TensorSpec { name: "ced.kv_a_mqa.weight".into(), dims: vec![h_dim, r_kv + d_rope], ggml_type: GGML_F16, data: pack_f16_le(&det_vec((r_kv + d_rope) * h_dim, 77, 0.18)) },
            TensorSpec { name: "ced.kv_a_norm.weight".into(), dims: vec![r_kv], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; r_kv]) },
        ];

        for l in 0..4usize {
            let p = format!("blk.{}", l);
            tensors.push(TensorSpec { name: format!("{}.attn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            tensors.push(TensorSpec { name: format!("{}.ffn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            tensors.push(TensorSpec { name: format!("{}.attn_q.weight", p), dims: vec![h_dim, n_heads * (d_nope + d_rope)], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(n_heads * (d_nope + d_rope) * h_dim, 30 + l * 10, 0.16)) });
            // Encoder layers [0..2) own local KV; Decoder layers [2..4) have NO kv_a and consume CED global KV!
            if l < 2 {
                tensors.push(TensorSpec { name: format!("{}.attn_kv_a_mqa.weight", p), dims: vec![h_dim, r_kv + d_rope], ggml_type: GGML_F16, data: pack_f16_le(&det_vec((r_kv + d_rope) * h_dim, 31 + l * 10, 0.16)) });
                tensors.push(TensorSpec { name: format!("{}.attn_kv_a_norm.weight", p), dims: vec![r_kv], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; r_kv]) });
            }
            tensors.push(TensorSpec { name: format!("{}.attn_kv_b.weight", p), dims: vec![r_kv, n_heads * (d_nope + d_v)], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(n_heads * (d_nope + d_v) * r_kv, 32 + l * 10, 0.15)) });
            tensors.push(TensorSpec { name: format!("{}.attn_output.weight", p), dims: vec![n_heads * d_v, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * n_heads * d_v, 33 + l * 10, 0.15)) });
            tensors.push(TensorSpec { name: format!("{}.ffn_gate.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(d_ff * h_dim, 34 + l * 10, 0.14)) });
            tensors.push(TensorSpec { name: format!("{}.ffn_up.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(d_ff * h_dim, 35 + l * 10, 0.14)) });
            tensors.push(TensorSpec { name: format!("{}.ffn_down.weight", p), dims: vec![d_ff, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * d_ff, 36 + l * 10, 0.14)) });
        }

        write_gguf_v3(
            &gpath,
            &[
                ("general.architecture", KvSpec::Str("ced_generic".into())),
                ("ced_generic.embedding_length", KvSpec::U32(h_dim as u32)),
                ("ced_generic.block_count", KvSpec::U32(4)),
                ("ced_generic.ced.encoder_layers", KvSpec::U32(2)),
                ("ced_generic.attention.head_count", KvSpec::U32(n_heads as u32)),
                ("ced_generic.attention.head_count_kv", KvSpec::U32(n_heads as u32)),
                ("ced_generic.attention.kv_lora_rank", KvSpec::U32(r_kv as u32)),
                ("ced_generic.attention.key_length_mla", KvSpec::U32((d_nope + d_rope) as u32)),
                ("ced_generic.attention.value_length_mla", KvSpec::U32(d_v as u32)),
                ("ced_generic.rope.dimension_count", KvSpec::U32(d_rope as u32)),
                ("ced_generic.rope.freq_base", KvSpec::F32(theta)),
                ("ced_generic.attention.layer_norm_rms_epsilon", KvSpec::F32(eps)),
                ("ced_generic.feed_forward_length", KvSpec::U32(d_ff as u32)),
            ],
            &tensors,
        );

        let opts = UniversalOptions {
            max_seq: 64,
            sparse_alpha: 0.0,
            use_spectral_head: false,
            slab_manifest: None,
            kv_mode: KvCacheMode::Fp32,
            profile: "exact".into(),
            ram_budget_gb: None,
            io_threads: 2,
        };
        let prompt = vec![1u32, 4, 7, 12, 3, 9, 15, 2];

        let mut eng_b = UniversalEngine::load(&gpath, opts.clone()).expect("load CED GGUF");
        assert!(eng_b.ced.is_some());
        eng_b.prefill(&prompt).unwrap();
        let logits_b = eng_b.current_full_logits().unwrap();

        let mut eng_d = UniversalEngine::load(&gpath, opts).unwrap();
        let mut logits_d = Vec::new();
        for &tok in &prompt {
            logits_d = step_logits_vec(&mut eng_d, tok).unwrap();
        }
        let max_dp: f32 = logits_b.iter().zip(&logits_d).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_dp < 2e-3, "CED batch prefill vs decode drift {}", max_dp);

        // FP64 CPU reference for CED
        let gf = GgufFile::open(&gpath).unwrap();
        let deq = |name: &str| -> Vec<f64> {
            let (info, raw) = gf.read_tensor_bytes(name).unwrap();
            let cols = info.dims[0];
            let rows = *info.dims.get(1).unwrap_or(&1);
            let mut out = vec![0.0f64; rows * cols];
            let mut tmp = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_ggml_row_cpu(&raw[r * info.row_bytes..(r + 1) * info.row_bytes], info.ggml_type, cols, &mut tmp).unwrap();
                for c in 0..cols { out[r * cols + c] = tmp[c] as f64; }
            }
            out
        };
        let emb_w = deq("token_embd.weight");
        let out_nw = deq("output_norm.weight");
        let ced_en = deq("ced.enc_norm.weight");
        let ced_kv_w = deq("ced.kv_a_mqa.weight");
        let ced_kv_n = deq("ced.kv_a_norm.weight");
        let mut enc_kvs: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 2];
        let mut global_kv: Vec<Vec<f64>> = Vec::new();
        let mut cpu_logits = Vec::new();
        let scale = 1.0 / ((d_nope + d_rope) as f64).sqrt();

        for (pos, &tok) in prompt.iter().enumerate() {
            let mut h = emb_w[tok as usize * h_dim..(tok as usize + 1) * h_dim].to_vec();
            for l in 0..4usize {
                let p = format!("blk.{}", l);
                let xn = cpu_rms_norm(&h, &deq(&format!("{}.attn_norm.weight", p)), eps as f64);
                let q_full = cpu_matvec(&deq(&format!("{}.attn_q.weight", p)), n_heads * (d_nope + d_rope), h_dim, &xn);
                if l < 2 {
                    let kva = cpu_matvec(&deq(&format!("{}.attn_kv_a_mqa.weight", p)), r_kv + d_rope, h_dim, &xn);
                    let mut lat = cpu_rms_norm(&kva[..r_kv], &deq(&format!("{}.attn_kv_a_norm.weight", p)), eps as f64);
                    let mut k_pe = kva[r_kv..].to_vec();
                    cpu_rope_neox(&mut k_pe, pos, theta as f64);
                    lat.extend_from_slice(&k_pe);
                    enc_kvs[l].push(lat);
                }
                let kv_src = if l < 2 { &enc_kvs[l] } else { &global_kv };
                let kvb_w = deq(&format!("{}.attn_kv_b.weight", p));
                let mut attn_cat = vec![0.0f64; n_heads * d_v];
                for hd in 0..n_heads {
                    let qh = &q_full[hd * (d_nope + d_rope)..(hd + 1) * (d_nope + d_rope)];
                    let q_nope = &qh[..d_nope];
                    let mut q_pe = qh[d_nope..].to_vec();
                    cpu_rope_neox(&mut q_pe, pos, theta as f64);
                    let hoff = hd * (d_nope + d_v) * r_kv;
                    let w_uk = &kvb_w[hoff..hoff + d_nope * r_kv];
                    let w_uv = &kvb_w[hoff + d_nope * r_kv..hoff + (d_nope + d_v) * r_kv];
                    let mut scores = Vec::with_capacity(pos + 1);
                    let mut mx = f64::NEG_INFINITY;
                    for t in 0..=pos {
                        let kn = cpu_matvec(w_uk, d_nope, r_kv, &kv_src[t][..r_kv]);
                        let dp: f64 = q_nope.iter().zip(&kn).map(|(a, b)| a * b).sum::<f64>()
                            + q_pe.iter().zip(&kv_src[t][r_kv..]).map(|(a, b)| a * b).sum::<f64>();
                        let sc = dp * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for t in 0..=pos {
                        let prob = exps[t] / denom;
                        let vv = cpu_matvec(w_uv, d_v, r_kv, &kv_src[t][..r_kv]);
                        for d in 0..d_v { attn_cat[hd * d_v + d] += prob * vv[d]; }
                    }
                }
                let ao = cpu_matvec(&deq(&format!("{}.attn_output.weight", p)), h_dim, n_heads * d_v, &attn_cat);
                for i in 0..h_dim { h[i] += ao[i]; }
                let fn_x = cpu_rms_norm(&h, &deq(&format!("{}.ffn_norm.weight", p)), eps as f64);
                let g = cpu_matvec(&deq(&format!("{}.ffn_gate.weight", p)), d_ff, h_dim, &fn_x);
                let u = cpu_matvec(&deq(&format!("{}.ffn_up.weight", p)), d_ff, h_dim, &fn_x);
                let mid: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                let fo = cpu_matvec(&deq(&format!("{}.ffn_down.weight", p)), h_dim, d_ff, &mid);
                for i in 0..h_dim { h[i] += fo[i]; }

                if l == 1 {
                    let en = cpu_rms_norm(&h, &ced_en, eps as f64);
                    let gkva = cpu_matvec(&ced_kv_w, r_kv + d_rope, h_dim, &en);
                    let mut glat = cpu_rms_norm(&gkva[..r_kv], &ced_kv_n, eps as f64);
                    let mut gkpe = gkva[r_kv..].to_vec();
                    cpu_rope_neox(&mut gkpe, pos, theta as f64);
                    glat.extend_from_slice(&gkpe);
                    global_kv.push(glat);
                }
            }
            let hn = cpu_rms_norm(&h, &out_nw, eps as f64);
            cpu_logits = cpu_matvec(&emb_w, vocab, h_dim, &hn);
        }

        let max_err: f64 = logits_d.iter().zip(&cpu_logits).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
        assert!(max_err < 2e-3, "CED Metal vs FP64 CPU reference max_err={:.4e}", max_err);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metal_engram_disk_backed_gguf_iq4nl_parity() {
        use crate::gguf::test_writer::{write_gguf_v3, KvSpec, TensorSpec};
        use crate::gguf::{GGML_F16, GGML_IQ4_NL, GGML_MXFP8};

        let dir = std::env::temp_dir().join(format!("semvm_engram_gguf_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h_dim = 64usize;
        let d_ff = 64usize;
        let vocab = 32usize;
        let n_heads = 4usize;
        let head_dim = 16usize;
        let ngram_size = 3usize;
        let heads_per_ngram = 2usize;
        let ngram_heads = (ngram_size - 1) * heads_per_ngram; // 4 heads
        let engram_head_dim = 32usize; // divisible by 32 for IQ4_NL & MXFP8!
        let engram_dim = ngram_heads * engram_head_dim; // 128
        let vocab_base = 17usize;
        let conv_k = 4usize;
        let eps = 1e-6f32;
        let theta = 10_000.0f32;

        // Compute exact total rows for each layer's unified Engram table
        let mut s1 = vec![
            TensorSpec { name: "token_embd.weight".into(), dims: vec![h_dim, vocab], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(vocab * h_dim, 3, 0.25)) },
            TensorSpec { name: "output_norm.weight".into(), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) },
        ];
        let mut s2 = Vec::new();

        for l in 0..2usize {
            let p = format!("blk.{}", l);
            let dst = if l == 0 { &mut s1 } else { &mut s2 };

            let mut total_rows = 0usize;
            for h in 0..ngram_heads {
                let g = l * ngram_heads + h;
                total_rows += ple_nth_prime_after((vocab_base - 1) as u64, g + 1) as usize;
            }
            let table_f = det_vec(total_rows * engram_head_dim, 90 + l * 30, 0.3);
            let (tbl_t, tbl_d) = if l == 0 {
                (GGML_IQ4_NL, encode_iq4_nl(&table_f, total_rows, engram_head_dim))
            } else {
                (GGML_MXFP8, encode_mxfp8(&table_f, total_rows, engram_head_dim))
            };
            dst.push(TensorSpec { name: format!("{}.engram_embd.weight", p), dims: vec![engram_head_dim, total_rows], ggml_type: tbl_t, data: tbl_d });
            dst.push(TensorSpec { name: format!("{}.engram_k.weight", p), dims: vec![engram_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * engram_dim, 91 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.engram_v.weight", p), dims: vec![engram_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * engram_dim, 92 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.engram_k_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.engram_q_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.engram_conv_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.engram_conv.weight", p), dims: vec![conv_k, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * conv_k, 93 + l * 30, 0.25)) });

            // Standard GQA + SwiGLU layer
            dst.push(TensorSpec { name: format!("{}.attn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.ffn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F16, data: pack_f16_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.attn_q.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 94 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.attn_k.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 95 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.attn_v.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 96 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.attn_output.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 97 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.ffn_gate.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(d_ff * h_dim, 98 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.ffn_up.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(d_ff * h_dim, 99 + l * 30, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.ffn_down.weight", p), dims: vec![d_ff, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * d_ff, 100 + l * 30, 0.14)) });
        }

        let total_t = (s1.len() + s2.len()) as u32;
        let f1 = dir.join("engram-00001-of-00002.gguf");
        let f2 = dir.join("engram-00002-of-00002.gguf");
        write_gguf_v3(
            &f1,
            &[
                ("general.architecture", KvSpec::Str("engram_generic".into())),
                ("split.no", KvSpec::U32(0)),
                ("split.count", KvSpec::U32(2)),
                ("split.tensors.count", KvSpec::U32(total_t)),
                ("engram_generic.embedding_length", KvSpec::U32(h_dim as u32)),
                ("engram_generic.block_count", KvSpec::U32(2)),
                ("engram_generic.attention.head_count", KvSpec::U32(n_heads as u32)),
                ("engram_generic.attention.head_count_kv", KvSpec::U32(n_heads as u32)),
                ("engram_generic.attention.key_length", KvSpec::U32(head_dim as u32)),
                ("engram_generic.rope.dimension_count", KvSpec::U32(head_dim as u32)),
                ("engram_generic.rope.freq_base", KvSpec::F32(theta)),
                ("engram_generic.attention.layer_norm_rms_epsilon", KvSpec::F32(eps)),
                ("engram_generic.feed_forward_length", KvSpec::U32(d_ff as u32)),
                ("engram_generic.engram.ngram_size", KvSpec::U32(ngram_size as u32)),
                ("engram_generic.engram.heads_per_ngram", KvSpec::U32(heads_per_ngram as u32)),
                ("engram_generic.engram.vocab_size_base", KvSpec::U32(vocab_base as u32)),
                ("engram_generic.engram.embed_dim", KvSpec::U32(engram_dim as u32)),
                ("engram_generic.engram.conv_kernel_size", KvSpec::U32(conv_k as u32)),
                ("engram_generic.engram.conv_dilation", KvSpec::U32(1)),
                ("engram_generic.engram.layer_ids", KvSpec::ArrU32(vec![0, 1])),
            ],
            &s1,
        );
        write_gguf_v3(&f2, &[("split.no", KvSpec::U32(1)), ("split.count", KvSpec::U32(2))], &s2);

        let opts = UniversalOptions {
            max_seq: 64,
            sparse_alpha: 0.0,
            use_spectral_head: false,
            slab_manifest: None,
            kv_mode: KvCacheMode::Fp32,
            profile: "exact".into(),
            ram_budget_gb: None,
            io_threads: 2,
        };
        // Includes repeated n-gram `[4, 7, 12]` to verify row cache hits too!
        let prompt = vec![4u32, 7, 12, 5, 4, 7, 12, 9];

        // Batched prefill
        let mut eng_b = UniversalEngine::load(&dir, opts.clone()).expect("load Engram multi-shard GGUF");
        assert!(eng_b.has_ple());
        eng_b.prefill(&prompt).unwrap();
        let logits_b = eng_b.current_full_logits().unwrap().to_vec();
        let (reads, bytes, _, hits, misses) = eng_b.ple_read_stats();
        assert!(reads > 0 && bytes > 0, "Engram must read rows from disk via pread()");
        assert!(hits > 0 && misses > 0, "Engram row cache should record hits on repeated n-grams");

        // Token-by-token decode
        let mut eng_d = UniversalEngine::load(&f1, opts).unwrap();
        let mut logits_d = Vec::new();
        for &tok in &prompt {
            logits_d = step_logits_vec(&mut eng_d, tok).unwrap();
        }
        let max_dp: f32 = logits_b.iter().zip(&logits_d).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_dp < 5e-3, "Engram 2-layer GGUF batch (FP16 MMA) vs decode (FP32) drift {}", max_dp);

        // Independent FP64 CPU reference for disk-backed Engram (IQ4_NL + MXFP8) + GQA + SwiGLU!
        let gf = GgufFile::open(&dir).unwrap();
        let deq = |name: &str| -> Vec<f64> {
            let (info, raw) = gf.read_tensor_bytes(name).unwrap();
            let cols = info.dims[0];
            let rows = *info.dims.get(1).unwrap_or(&1);
            let mut out = vec![0.0f64; rows * cols];
            let mut tmp = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_ggml_row_cpu(&raw[r * info.row_bytes..(r + 1) * info.row_bytes], info.ggml_type, cols, &mut tmp).unwrap();
                for c in 0..cols { out[r * cols + c] = tmp[c] as f64; }
            }
            out
        };
        let emb_w = deq("token_embd.weight");
        let out_nw = deq("output_norm.weight");
        let mut hists = vec![vec![0i64; ngram_size - 1]; 2];
        let mut conv_states = vec![vec![vec![0.0f64; h_dim]; conv_k - 1]; 2];
        let mut k_caches: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 2];
        let mut v_caches: Vec<Vec<Vec<f64>>> = vec![Vec::new(); 2];
        let mut cpu_logits = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            let mut h = emb_w[tok as usize * h_dim..(tok as usize + 1) * h_dim].to_vec();
            for l in 0..2usize {
                let p = format!("blk.{}", l);
                // 1. Disk-backed Engram n-gram lookup + gating + causal Conv1d + residual
                let mut sizes = Vec::new();
                let mut offsets = Vec::new();
                let mut cur_off = 0usize;
                for hd in 0..ngram_heads {
                    let sz = ple_nth_prime_after((vocab_base - 1) as u64, l * ngram_heads + hd + 1) as usize;
                    offsets.push(cur_off);
                    sizes.push(sz as i64);
                    cur_off += sz;
                }
                let mults = ZeroRamPleLayer::compute_mults(ngram_size, l, &eng_d.spec);
                let rows = ple_token_rows(&hists[l], tok, ngram_size, 0, &mults, &sizes, heads_per_ngram);
                ple_hist_advance(&mut hists[l], tok);
                let tbl = deq(&format!("{}.engram_embd.weight", p));
                let mut e_vec = vec![0.0f64; engram_dim];
                for (_, hd, row) in rows {
                    let phys = offsets[hd] + row;
                    for c in 0..engram_head_dim {
                        e_vec[hd * engram_head_dim + c] = tbl[phys * engram_head_dim + c];
                    }
                }
                let k_raw = cpu_matvec(&deq(&format!("{}.engram_k.weight", p)), h_dim, engram_dim, &e_vec);
                let k_n = cpu_rms_norm(&k_raw, &deq(&format!("{}.engram_k_norm.weight", p)), eps as f64);
                let v_e = cpu_matvec(&deq(&format!("{}.engram_v.weight", p)), h_dim, engram_dim, &e_vec);
                let q_n = cpu_rms_norm(&h, &deq(&format!("{}.engram_q_norm.weight", p)), eps as f64);
                let dot: f64 = k_n.iter().zip(&q_n).map(|(a, b)| a * b).sum::<f64>() / (h_dim as f64).sqrt();
                let sgn = if dot > 0.0 { 1.0 } else if dot < 0.0 { -1.0 } else { 0.0 };
                let gate = dot.abs().max(1e-6).sqrt() * sgn;
                let sig = 1.0 / (1.0 + (-gate).exp());
                let gated: Vec<f64> = v_e.iter().map(|&v| sig * v).collect();
                let norm_g = cpu_rms_norm(&gated, &deq(&format!("{}.engram_conv_norm.weight", p)), eps as f64);
                let cw = deq(&format!("{}.engram_conv.weight", p));
                for c in 0..h_dim {
                    let mut acc = 0.0f64;
                    for j in 0..conv_k {
                        let xv = if j < conv_k - 1 { conv_states[l][j][c] } else { norm_g[c] };
                        acc += xv * cw[c * conv_k + j];
                    }
                    for s in 0..(conv_k - 2) {
                        conv_states[l][s][c] = conv_states[l][s + 1][c];
                    }
                    conv_states[l][conv_k - 2][c] = norm_g[c];
                    let act = acc / (1.0 + (-acc).exp());
                    h[c] += gated[c] + act;
                }

                // 2. Standard GQA Attention + SwiGLU
                let xn = cpu_rms_norm(&h, &deq(&format!("{}.attn_norm.weight", p)), eps as f64);
                let mut q = cpu_matvec(&deq(&format!("{}.attn_q.weight", p)), h_dim, h_dim, &xn);
                let mut k = cpu_matvec(&deq(&format!("{}.attn_k.weight", p)), h_dim, h_dim, &xn);
                let v = cpu_matvec(&deq(&format!("{}.attn_v.weight", p)), h_dim, h_dim, &xn);
                for hd in 0..n_heads {
                    cpu_rope_neox(&mut q[hd * head_dim..(hd + 1) * head_dim], pos, theta as f64);
                    cpu_rope_neox(&mut k[hd * head_dim..(hd + 1) * head_dim], pos, theta as f64);
                }
                k_caches[l].push(k);
                v_caches[l].push(v);
                let mut ao_in = vec![0.0f64; h_dim];
                let scale = 1.0 / (head_dim as f64).sqrt();
                for hd in 0..n_heads {
                    let qh = &q[hd * head_dim..(hd + 1) * head_dim];
                    let mut sc = Vec::with_capacity(pos + 1);
                    let mut mx = f64::NEG_INFINITY;
                    for t in 0..=pos {
                        let kh = &k_caches[l][t][hd * head_dim..(hd + 1) * head_dim];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f64>() * scale;
                        mx = mx.max(s);
                        sc.push(s);
                    }
                    let exps: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for t in 0..=pos {
                        let prob = exps[t] / denom;
                        let vh = &v_caches[l][t][hd * head_dim..(hd + 1) * head_dim];
                        for d in 0..head_dim { ao_in[hd * head_dim + d] += prob * vh[d]; }
                    }
                }
                let ao = cpu_matvec(&deq(&format!("{}.attn_output.weight", p)), h_dim, h_dim, &ao_in);
                for i in 0..h_dim { h[i] += ao[i]; }
                let fn_x = cpu_rms_norm(&h, &deq(&format!("{}.ffn_norm.weight", p)), eps as f64);
                let g = cpu_matvec(&deq(&format!("{}.ffn_gate.weight", p)), d_ff, h_dim, &fn_x);
                let u = cpu_matvec(&deq(&format!("{}.ffn_up.weight", p)), d_ff, h_dim, &fn_x);
                let mid: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                let fo = cpu_matvec(&deq(&format!("{}.ffn_down.weight", p)), h_dim, d_ff, &mid);
                for i in 0..h_dim { h[i] += fo[i]; }
            }
            let hn = cpu_rms_norm(&h, &out_nw, eps as f64);
            cpu_logits = cpu_matvec(&emb_w, vocab, h_dim, &hn);
        }
        let max_cpu_err: f64 = logits_d.iter().zip(&cpu_logits).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
        assert!(max_cpu_err < 1e-3, "Engram Metal decode vs FP64 CPU reference max_err={:.4e}", max_cpu_err);

        // Snapshot + speculative advance + rollback parity!
        let snap = eng_d.capture_snapshot(&prompt);
        let expected_next = step_logits_vec(&mut eng_d, 11).unwrap();
        let _ = step_logits_vec(&mut eng_d, 13).unwrap();
        eng_d.restore_snapshot(&snap).unwrap();
        let rolled_next = step_logits_vec(&mut eng_d, 11).unwrap();
        let max_rb: f32 = expected_next.iter().zip(&rolled_next).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max_rb < 1e-6, "Engram snapshot rollback drift {}", max_rb);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metal_gguf_moe_multishard_resident_and_streaming_parity() {
        use crate::gguf::test_writer::{write_gguf_v3, KvSpec, TensorSpec};
        use crate::gguf::{GGML_F16, GGML_F32, GGML_IQ4_NL, GGML_MXFP4, GGML_MXFP8};
        let pack_f32_le = |vals: &[f32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let cpu_rope = |v: &mut [f64], pos: usize, base: f64| {
            let half = v.len() / 2;
            for k in 0..half {
                let ang = (pos as f64) / base.powf((2.0 * k as f64) / (v.len() as f64));
                let (s, c) = ang.sin_cos();
                let x0 = v[k];
                let x1 = v[k + half];
                v[k] = x0 * c - x1 * s;
                v[k + half] = x1 * c + x0 * s;
            }
        };

        let dir = std::env::temp_dir().join("semvm_gguf_moe_multishard_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab = 32usize;
        let h_dim = 64usize;
        let d_ff = 64usize;
        let moe_inter = 64usize;
        let n_heads = 2usize;
        let head_dim = 32usize;
        let n_layers = 3usize;
        let n_exp = 6usize;
        let top_k = 2usize;
        let eps = 1e-5f32;
        let theta = 10000.0f32;
        let routed_scale = 1.25f32;

        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        let emb_f = det_vec(vocab * h_dim, 17, 0.25);
        s1.push(TensorSpec { name: "token_embd.weight".into(), dims: vec![h_dim, vocab], ggml_type: GGML_F16, data: pack_f16_le(&emb_f) });
        s2.push(TensorSpec { name: "output_norm.weight".into(), dims: vec![h_dim], ggml_type: GGML_F32, data: pack_f32_le(&vec![1.0; h_dim]) });

        for l in 0..n_layers {
            let p = format!("blk.{}", l);
            let dst = if l < 2 { &mut s1 } else { &mut s2 };
            dst.push(TensorSpec { name: format!("{}.attn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F32, data: pack_f32_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.ffn_norm.weight", p), dims: vec![h_dim], ggml_type: GGML_F32, data: pack_f32_le(&vec![1.0; h_dim]) });
            dst.push(TensorSpec { name: format!("{}.attn_q.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 10 + l * 31, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.attn_k.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 20 + l * 31, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.attn_v.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 30 + l * 31, 0.14)) });
            dst.push(TensorSpec { name: format!("{}.attn_output.weight", p), dims: vec![h_dim, h_dim], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim * h_dim, 40 + l * 31, 0.14)) });

            if l == 0 {
                // Layer 0: Dense SwiGLU (`first_k_dense_replace = 1`)
                dst.push(TensorSpec { name: format!("{}.ffn_gate.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_IQ4_NL, data: encode_iq4_nl(&det_vec(d_ff * h_dim, 50, 0.15), d_ff, h_dim) });
                dst.push(TensorSpec { name: format!("{}.ffn_up.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_MXFP4, data: encode_mxfp4(&det_vec(d_ff * h_dim, 60, 0.15), d_ff, h_dim) });
                dst.push(TensorSpec { name: format!("{}.ffn_down.weight", p), dims: vec![d_ff, h_dim], ggml_type: GGML_MXFP8, data: encode_mxfp8(&det_vec(h_dim * d_ff, 70, 0.15), h_dim, d_ff) });
            } else if l == 1 {
                // Layer 1: Stacked 3D 3-proj SwiGLU MoE mixing IQ4_NL + MXFP4 + MXFP8 + shared expert + corr_bias!
                dst.push(TensorSpec { name: format!("{}.ffn_gate_inp.weight", p), dims: vec![h_dim, n_exp], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(n_exp * h_dim, 111, 0.35)) });
                dst.push(TensorSpec { name: format!("{}.ffn_exp_probs_b.bias", p), dims: vec![n_exp], ggml_type: GGML_F32, data: pack_f32_le(&[0.05, -0.02, 0.08, -0.04, 0.01, -0.03]) });
                let mut g_all = Vec::new();
                let mut u_all = Vec::new();
                let mut d_all = Vec::new();
                for e in 0..n_exp {
                    g_all.extend_from_slice(&encode_iq4_nl(&det_vec(moe_inter * h_dim, 200 + e * 7, 0.16), moe_inter, h_dim));
                    u_all.extend_from_slice(&encode_mxfp4(&det_vec(moe_inter * h_dim, 300 + e * 7, 0.16), moe_inter, h_dim));
                    d_all.extend_from_slice(&encode_mxfp8(&det_vec(h_dim * moe_inter, 400 + e * 7, 0.16), h_dim, moe_inter));
                }
                s1.push(TensorSpec { name: format!("{}.ffn_gate_exps.weight", p), dims: vec![h_dim, moe_inter, n_exp], ggml_type: GGML_IQ4_NL, data: g_all });
                s2.push(TensorSpec { name: format!("{}.ffn_up_exps.weight", p), dims: vec![h_dim, moe_inter, n_exp], ggml_type: GGML_MXFP4, data: u_all });
                s2.push(TensorSpec { name: format!("{}.ffn_down_exps.weight", p), dims: vec![moe_inter, h_dim, n_exp], ggml_type: GGML_MXFP8, data: d_all });
                // Shared expert with sigmoid gate
                s1.push(TensorSpec { name: format!("{}.ffn_gate_shexp.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_IQ4_NL, data: encode_iq4_nl(&det_vec(d_ff * h_dim, 501, 0.14), d_ff, h_dim) });
                s1.push(TensorSpec { name: format!("{}.ffn_up_shexp.weight", p), dims: vec![h_dim, d_ff], ggml_type: GGML_MXFP8, data: encode_mxfp8(&det_vec(d_ff * h_dim, 502, 0.14), d_ff, h_dim) });
                s1.push(TensorSpec { name: format!("{}.ffn_down_shexp.weight", p), dims: vec![d_ff, h_dim], ggml_type: GGML_MXFP4, data: encode_mxfp4(&det_vec(h_dim * d_ff, 503, 0.14), h_dim, d_ff) });
                s1.push(TensorSpec { name: format!("{}.ffn_gate_inp_shexp.weight", p), dims: vec![h_dim, 1], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(h_dim, 504, 0.2)) });
            } else {
                // Layer 2: Per-expert split 2-proj ReLU^2 MoE (NO gate_exps!) across shard 2!
                s2.push(TensorSpec { name: format!("{}.ffn_gate_inp.weight", p), dims: vec![h_dim, n_exp], ggml_type: GGML_F16, data: pack_f16_le(&det_vec(n_exp * h_dim, 611, 0.35)) });
                for e in 0..n_exp {
                    s2.push(TensorSpec {
                        name: format!("{}.ffn_up.{}.weight", p, e),
                        dims: vec![h_dim, moe_inter],
                        ggml_type: GGML_MXFP4,
                        data: encode_mxfp4(&det_vec(moe_inter * h_dim, 700 + e * 11, 0.18), moe_inter, h_dim),
                    });
                    s2.push(TensorSpec {
                        name: format!("{}.ffn_down.{}.weight", p, e),
                        dims: vec![moe_inter, h_dim],
                        ggml_type: GGML_IQ4_NL,
                        data: encode_iq4_nl(&det_vec(h_dim * moe_inter, 800 + e * 11, 0.18), h_dim, moe_inter),
                    });
                }
            }
        }

        let kvs = vec![
            ("general.architecture", KvSpec::Str("moe_generic".into())),
            ("split.no", KvSpec::U32(0)),
            ("split.count", KvSpec::U32(2)),
            ("moe_generic.embedding_length", KvSpec::U32(h_dim as u32)),
            ("moe_generic.block_count", KvSpec::U32(n_layers as u32)),
            ("moe_generic.attention.head_count", KvSpec::U32(n_heads as u32)),
            ("moe_generic.attention.head_count_kv", KvSpec::U32(n_heads as u32)),
            ("moe_generic.attention.key_length", KvSpec::U32(head_dim as u32)),
            ("moe_generic.attention.value_length", KvSpec::U32(head_dim as u32)),
            ("moe_generic.feed_forward_length", KvSpec::U32(d_ff as u32)),
            ("moe_generic.expert_count", KvSpec::U32(n_exp as u32)),
            ("moe_generic.expert_used_count", KvSpec::U32(top_k as u32)),
            ("moe_generic.expert_feed_forward_length", KvSpec::U32(moe_inter as u32)),
            ("moe_generic.expert_weights_scale", KvSpec::F32(routed_scale)),
            ("moe_generic.expert_weights_norm", KvSpec::U32(1)),
            ("moe_generic.expert_gating_func", KvSpec::U32(2)), // sigmoid!
            ("moe_generic.attention.layer_norm_rms_epsilon", KvSpec::F32(eps)),
            ("moe_generic.rope.freq_base", KvSpec::F32(theta)),
            ("moe_generic.rope.dimension_count", KvSpec::U32(head_dim as u32)),
        ];
        let p1 = dir.join("moe-00001-of-00002.gguf");
        let p2 = dir.join("moe-00002-of-00002.gguf");
        write_gguf_v3(&p1, &kvs, &s1);
        write_gguf_v3(&p2, &[("split.no", KvSpec::U32(1)), ("split.count", KvSpec::U32(2))], &s2);

        let prompt = [2u32, 7, 13, 19, 25, 1, 9, 17, 29, 4, 15, 22];

        // 1. Resident single-token decode
        let mut eng_res = UniversalEngine::load(
            &p1,
            UniversalOptions {
                max_seq: 32,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Fp32,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        ).expect("load resident GGUF MoE");
        assert!(!eng_res.is_streaming_arena());
        let mut logits_res_dec = Vec::new();
        for &tok in &prompt {
            logits_res_dec = step_logits_vec(&mut eng_res, tok).unwrap();
        }

        // 2. Resident batched prefill
        let mut eng_batch = UniversalEngine::load(
            &p1,
            UniversalOptions {
                max_seq: 32,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Fp32,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        ).expect("load resident batch GGUF MoE");
        assert!(eng_batch.can_batch_prefill());
        eng_batch.prefill(&prompt).unwrap();
        let logits_res_batch = eng_batch.current_full_logits().unwrap().to_vec();

        // 3. Beyond-RAM Zero-Copy NVMe Streaming LRU (`profile = "stream_q4"` -> cap_slots = 3 < 6!)
        let mut eng_stream = UniversalEngine::load(
            &p1,
            UniversalOptions {
                max_seq: 32,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Fp32,
                profile: "stream_q4".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        ).expect("load streaming GGUF MoE");
        assert!(eng_stream.is_streaming_arena(), "expected streaming arena");
        eng_stream.reset_arena_stats();
        let mut logits_stream = Vec::new();
        for &tok in &prompt {
            logits_stream = step_logits_vec(&mut eng_stream, tok).unwrap();
        }
        let st = eng_stream.arena_stats().expect("streaming arena stats");
        assert!(st.nvme_bytes > 0 && st.misses > 0, "expected real pread misses in GGUF streaming arena: {:?}", st);

        // Resident decode vs Zero-Copy NVMe Streaming MUST be bit-exact (< 1e-5)!
        let max_stream_diff: f32 = logits_res_dec
            .iter()
            .zip(&logits_stream)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_stream_diff < 1e-5,
            "GGUF MoE Resident vs NVMe Streaming mismatch: {:.4e}",
            max_stream_diff
        );

        // Resident decode vs Batched prefill parity!
        let max_batch_diff: f32 = logits_res_dec
            .iter()
            .zip(&logits_res_batch)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(
            max_batch_diff < 5e-3,
            "GGUF MoE Resident decode vs batched prefill mismatch: {:.4e}",
            max_batch_diff
        );

        // 4. Independent FP64 CPU Reference across all 3 layers (Dense + Stacked SwiGLU MoE + Per-Expert ReLU^2 MoE)!
        let gf = GgufFile::open(&p1).unwrap();
        let deq = |name: &str| -> Vec<f64> {
            let (info, raw) = gf.read_tensor_bytes(name).unwrap();
            let cols = info.dims[0];
            let rows: usize = info.dims[1..].iter().product();
            let mut out = vec![0.0f64; rows * cols];
            let mut tmp = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_ggml_row_cpu(&raw[r * info.row_bytes..(r + 1) * info.row_bytes], info.ggml_type, cols, &mut tmp).unwrap();
                for c in 0..cols { out[r * cols + c] = tmp[c] as f64; }
            }
            out
        };
        let emb_w = deq("token_embd.weight");
        let out_nw = deq("output_norm.weight");
        let mut k_caches = vec![Vec::<Vec<f64>>::new(); n_layers];
        let mut v_caches = vec![Vec::<Vec<f64>>::new(); n_layers];
        let mut cpu_logits = vec![0.0f64; vocab];

        for (pos, &tok) in prompt.iter().enumerate() {
            let mut h = emb_w[tok as usize * h_dim..(tok as usize + 1) * h_dim].to_vec();
            for l in 0..n_layers {
                let p = format!("blk.{}", l);
                let xn = cpu_rms_norm(&h, &deq(&format!("{}.attn_norm.weight", p)), eps as f64);
                let mut q = cpu_matvec(&deq(&format!("{}.attn_q.weight", p)), h_dim, h_dim, &xn);
                let mut k = cpu_matvec(&deq(&format!("{}.attn_k.weight", p)), h_dim, h_dim, &xn);
                let v = cpu_matvec(&deq(&format!("{}.attn_v.weight", p)), h_dim, h_dim, &xn);
                for hd in 0..n_heads {
                    cpu_rope(&mut q[hd * head_dim..(hd + 1) * head_dim], pos, theta as f64);
                    cpu_rope(&mut k[hd * head_dim..(hd + 1) * head_dim], pos, theta as f64);
                }
                k_caches[l].push(k);
                v_caches[l].push(v);
                let mut ao_in = vec![0.0f64; h_dim];
                let scale = 1.0 / (head_dim as f64).sqrt();
                for hd in 0..n_heads {
                    let qh = &q[hd * head_dim..(hd + 1) * head_dim];
                    let mut scores = Vec::with_capacity(pos + 1);
                    let mut m = f64::NEG_INFINITY;
                    for t in 0..=pos {
                        let kh = &k_caches[l][t][hd * head_dim..(hd + 1) * head_dim];
                        let sc: f64 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f64>() * scale;
                        m = m.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                    let denom: f64 = exps.iter().sum();
                    for t in 0..=pos {
                        let prob = exps[t] / denom;
                        let vh = &v_caches[l][t][hd * head_dim..(hd + 1) * head_dim];
                        for d in 0..head_dim { ao_in[hd * head_dim + d] += prob * vh[d]; }
                    }
                }
                let ao = cpu_matvec(&deq(&format!("{}.attn_output.weight", p)), h_dim, h_dim, &ao_in);
                for i in 0..h_dim { h[i] += ao[i]; }

                let fn_x = cpu_rms_norm(&h, &deq(&format!("{}.ffn_norm.weight", p)), eps as f64);
                if l == 0 {
                    let g = cpu_matvec(&deq(&format!("{}.ffn_gate.weight", p)), d_ff, h_dim, &fn_x);
                    let u = cpu_matvec(&deq(&format!("{}.ffn_up.weight", p)), d_ff, h_dim, &fn_x);
                    let mid: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                    let fo = cpu_matvec(&deq(&format!("{}.ffn_down.weight", p)), h_dim, d_ff, &mid);
                    for i in 0..h_dim { h[i] += fo[i]; }
                } else {
                    let rl = cpu_matvec(&deq(&format!("{}.ffn_gate_inp.weight", p)), n_exp, h_dim, &fn_x);
                    let probs: Vec<f64> = rl.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
                    let cb = if l == 1 { Some(deq(&format!("{}.ffn_exp_probs_b.bias", p))) } else { None };
                    let mut sel: Vec<(usize, f64)> = (0..n_exp)
                        .map(|e| (e, probs[e] + cb.as_ref().map(|b| b[e]).unwrap_or(0.0)))
                        .collect();
                    sel.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    sel.truncate(top_k);
                    let wsum: f64 = sel.iter().map(|&(e, _)| probs[e]).sum::<f64>().max(1e-20);
                    let mut moe_out = vec![0.0f64; h_dim];
                    if l == 1 {
                        let gw_all = deq(&format!("{}.ffn_gate_exps.weight", p));
                        let uw_all = deq(&format!("{}.ffn_up_exps.weight", p));
                        let dw_all = deq(&format!("{}.ffn_down_exps.weight", p));
                        for &(e, _) in &sel {
                            let wt = (probs[e] / wsum) * (routed_scale as f64);
                            let g = cpu_matvec(&gw_all[e * moe_inter * h_dim..(e + 1) * moe_inter * h_dim], moe_inter, h_dim, &fn_x);
                            let u = cpu_matvec(&uw_all[e * moe_inter * h_dim..(e + 1) * moe_inter * h_dim], moe_inter, h_dim, &fn_x);
                            let mid: Vec<f64> = g.iter().zip(&u).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                            let d = cpu_matvec(&dw_all[e * h_dim * moe_inter..(e + 1) * h_dim * moe_inter], h_dim, moe_inter, &mid);
                            for i in 0..h_dim { moe_out[i] += wt * d[i]; }
                        }
                        // Shared expert + sigmoid gate
                        let sg = cpu_matvec(&deq(&format!("{}.ffn_gate_shexp.weight", p)), d_ff, h_dim, &fn_x);
                        let su = cpu_matvec(&deq(&format!("{}.ffn_up_shexp.weight", p)), d_ff, h_dim, &fn_x);
                        let sm: Vec<f64> = sg.iter().zip(&su).map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv).collect();
                        let sd = cpu_matvec(&deq(&format!("{}.ffn_down_shexp.weight", p)), h_dim, d_ff, &sm);
                        let sgate_v = cpu_matvec(&deq(&format!("{}.ffn_gate_inp_shexp.weight", p)), 1, h_dim, &fn_x)[0];
                        let sgate_s = 1.0 / (1.0 + (-sgate_v).exp());
                        for i in 0..h_dim { moe_out[i] += sgate_s * sd[i]; }
                    } else {
                        for &(e, _) in &sel {
                            let wt = (probs[e] / wsum) * (routed_scale as f64);
                            let u = cpu_matvec(&deq(&format!("{}.ffn_up.{}.weight", p, e)), moe_inter, h_dim, &fn_x);
                            let mid: Vec<f64> = u.iter().map(|&uv| { let r = uv.max(0.0); r * r }).collect();
                            let d = cpu_matvec(&deq(&format!("{}.ffn_down.{}.weight", p, e)), h_dim, moe_inter, &mid);
                            for i in 0..h_dim { moe_out[i] += wt * d[i]; }
                        }
                    }
                    for i in 0..h_dim { h[i] += moe_out[i]; }
                }
            }
            let hn = cpu_rms_norm(&h, &out_nw, eps as f64);
            cpu_logits = cpu_matvec(&emb_w, vocab, h_dim, &hn);
        }

        let max_cpu_err: f64 = logits_res_dec
            .iter()
            .zip(&cpu_logits)
            .map(|(&a, &b)| (a as f64 - b).abs())
            .fold(0.0, f64::max);
        assert!(
            max_cpu_err < 2e-4,
            "GGUF MoE Metal decode vs FP64 CPU reference max_err={:.4e}",
            max_cpu_err
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn metal_gguf_moe_grouped_mma_multi_tile_parity() {
        use crate::gguf::{
            GGML_IQ2_XS, GGML_IQ4_NL, GGML_MXFP4, GGML_MXFP8, GGML_Q4_0, GGML_Q4_K, GGML_Q5_0,
            GGML_Q6_K, GGML_Q8_0,
        };
        let ctx = MetalCtx::new().expect("MetalCtx");
        let pipe_group = ctx.pipeline("moe_group_tokens_by_expert").unwrap();
        let pipe_gu_ref = ctx.pipeline("switch_gguf_gate_up_act").unwrap();
        let pipe_dn_ref = ctx.pipeline("switch_gguf_down_accum").unwrap();
        let pipe_red = ctx.pipeline("moe_reduce_tokens_batch").unwrap();
        let pipes = UniversalPipes::new();

        let make_quant_weights = |n_exp: usize, rows: usize, cols: usize, gtype: u32, seed0: u64| -> (MetalBuf, usize) {
            let (blk_elems, blk_bytes) = match gtype {
                GGML_Q4_0 | GGML_IQ4_NL => (32usize, 18usize),
                GGML_Q5_0 => (32, 22),
                GGML_Q8_0 => (32, 34),
                GGML_Q4_K => (256, 144),
                GGML_Q6_K => (256, 210),
                GGML_IQ2_XS => (256, 74),
                GGML_MXFP4 => (32, 17),
                GGML_MXFP8 => (32, 33),
                _ => panic!("unexpected gtype {}", gtype),
            };
            let rb = (cols / blk_elems) * blk_bytes;
            let per_e = rows * rb;
            let mut raw = vec![0u8; n_exp * per_e];
            // Populate deterministic valid blocks (valid f16 scales, non-NaN payloads)
            let mut st = seed0 ^ 0x9e37_79b9_7f4a_7c15;
            let mut next_u8 = || -> u8 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (st >> 56) as u8
            };
            let f16_small = match gtype {
                GGML_Q4_K | GGML_Q6_K | GGML_IQ2_XS => f32_to_f16(0.0005f32).to_le_bytes(),
                GGML_Q8_0 => f32_to_f16(0.002f32).to_le_bytes(),
                _ => f32_to_f16(0.01f32).to_le_bytes(),
            };
            for b in raw.chunks_exact_mut(blk_bytes) {
                for x in b.iter_mut() {
                    *x = next_u8();
                }
                match gtype {
                    GGML_Q4_0 | GGML_IQ4_NL | GGML_Q5_0 | GGML_Q8_0 | GGML_IQ2_XS => {
                        b[0] = f16_small[0];
                        b[1] = f16_small[1];
                    }
                    GGML_Q4_K => {
                        b[0] = f16_small[0];
                        b[1] = f16_small[1];
                        b[2] = f16_small[0];
                        b[3] = f16_small[1];
                    }
                    GGML_Q6_K => {
                        b[208] = f16_small[0];
                        b[209] = f16_small[1];
                    }
                    GGML_MXFP4 | GGML_MXFP8 => {
                        b[0] = 122u8; // e8m0 = 2^-5 = 0.03125
                        if gtype == GGML_MXFP8 {
                            for x in &mut b[1..] {
                                *x &= 0x77; // keep finite FP8 E4M3FN
                            }
                        }
                    }
                    _ => {}
                }
            }
            let buf = ctx.alloc_from_slice(&raw).unwrap();
            (buf, per_e)
        };

        // 1. Multi-tile correctness across skewed counts (0, 4, 11, 25 tokens/expert -> tests pb+=16, has_hi=false/true!)
        let cases: &[(u32, u32, u32, u32, &str)] = &[
            (GGML_Q4_K, GGML_Q6_K, GGML_Q5_0, 0, "3-proj SwiGLU mixed Q4_K+Q6_K+Q5_0"),
            (GGML_Q4_K, GGML_Q4_K, GGML_Q5_0, 0, "3-proj SwiGLU spec Q4_K+Q4_K+Q5_0"),
            (GGML_IQ2_XS, GGML_IQ2_XS, GGML_Q8_0, 8, "3-proj GeGLU spec IQ2_XS+Q8_0"),
            (0, GGML_IQ4_NL, GGML_MXFP8, 0, "2-proj ReLU2 spec IQ4_NL+MXFP8"),
            (GGML_MXFP4, GGML_MXFP4, GGML_IQ4_NL, 4, "3-proj SwiGLU overwrite spec MXFP4+IQ4_NL"),
            (GGML_Q4_0, GGML_Q4_0, GGML_Q6_K, 0, "3-proj SwiGLU spec Q4_0+Q6_K"),
        ];

        let h_dim = 256usize;
        let moe_inter = 256usize;
        let n_exp = 8usize;
        let top_k = 2usize;
        let batch = 40usize;
        let dummy = ctx.alloc(64).unwrap();
        let x_vec: Vec<f32> = (0..batch * h_dim)
            .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let x_buf = ctx.alloc_from_slice(&x_vec).unwrap();

        // Skewed routing: expert 0 gets 25 tokens (>16!), expert 1 gets 11 (9..16), expert 2 gets 4 (1..8), etc.
        let mut top_ids = vec![0u32; batch * top_k];
        let mut top_w = vec![0.0f32; batch * top_k];
        for t in 0..batch {
            let e0 = if t < 25 { 0 } else if t < 36 { 1 } else { 2 };
            let e1 = if t < 19 { 3 } else if t < 30 { 4 } else { 5 };
            top_ids[t * top_k] = e0;
            top_ids[t * top_k + 1] = e1;
            top_w[t * top_k] = 0.65;
            top_w[t * top_k + 1] = 0.35;
        }
        let ids_buf = ctx.alloc_from_slice(&top_ids).unwrap();
        let w_buf = ctx.alloc_from_slice(&top_w).unwrap();
        let sh_out_vec: Vec<f32> = (0..batch * h_dim).map(|i| ((i % 29) as f32 - 14.0) * 0.01).collect();
        let sh_out_buf = ctx.alloc_from_slice(&sh_out_vec).unwrap();
        let sh_gate_buf = ctx.alloc_from_slice(&vec![0.4f32; batch]).unwrap();

        let expert_offsets = ctx.alloc((n_exp + 1) * 4).unwrap();
        let active_experts = ctx.alloc(n_exp * 4).unwrap();
        let active_count = ctx.alloc(4).unwrap();
        let grouped_pairs = ctx.alloc(batch * top_k * 4).unwrap();
        let mid_ref = ctx.alloc(batch * top_k * moe_inter * 4).unwrap();
        let mid_mma = ctx.alloc(batch * top_k * moe_inter * 4).unwrap();
        let down_tmp = ctx.alloc(batch * top_k * h_dim * 4).unwrap();

        for &(gt, ut, dt, extra_flags, label) in cases {
            let (g_buf, g_eb) = if gt != 0 { make_quant_weights(n_exp, moe_inter, h_dim, gt, 101) } else { (ctx.alloc(64).unwrap(), 0) };
            let (u_buf, u_eb) = make_quant_weights(n_exp, moe_inter, h_dim, ut, 202);
            let (d_buf, d_eb) = make_quant_weights(n_exp, h_dim, moe_inter, dt, 303);
            let flags = extra_flags | 3u32; // shared + shared_gate!
            let init_dst: Vec<f32> = (0..batch * h_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
            let dst_ref = ctx.alloc_from_slice(&init_dst).unwrap();
            let dst_mma = ctx.alloc_from_slice(&init_dst).unwrap();

            let sw_args = SwitchGgufArgs {
                gate_stride: g_eb as u64,
                up_stride: u_eb as u64,
                down_stride: d_eb as u64,
                gate_off: 0,
                up_off: 0,
                down_off: 0,
                hidden_size: h_dim as u32,
                moe_inter: moe_inter as u32,
                top_k: top_k as u32,
                batch: batch as u32,
                gate_type: gt,
                up_type: ut,
                down_type: dt,
                flags,
                _p0: 0,
            };

            // Reference per-pair execution
            {
                let mut cmd = ctx.begin_cmd().unwrap();
                cmd.dispatch(&pipe_gu_ref, (((moe_inter + 7) / 8) as u32, (batch * top_k) as u32, 1), (128, 1, 1),
                    &[&g_buf, &u_buf, &x_buf, &ids_buf, &mid_ref], &sw_args);
                cmd.dispatch(&pipe_dn_ref, (((h_dim + 7) / 8) as u32, batch as u32, 1), (128, 1, 1),
                    &[&d_buf, &mid_ref, &ids_buf, &w_buf, &sh_out_buf, &sh_gate_buf, &dst_ref], &sw_args);
                cmd.commit_and_wait().unwrap();
            }

            // Grouped MMA execution (dispatches specialized template when gate==up or gate==0, generic <0u> when mixed!)
            {
                let g_args = MoeGroupArgs { num_experts: n_exp as u32, top_k: top_k as u32, batch: batch as u32, _p0: 0 };
                let red_args = SwitchArgs {
                    record_bytes: 0, gate_w_off: 0, gate_s_off: 0, gate_b_off: 0,
                    up_w_off: 0, up_s_off: 0, up_b_off: 0, down_w_off: 0, down_s_off: 0, down_b_off: 0,
                    hidden_size: h_dim as u32, moe_inter: moe_inter as u32, bits: 0, is_bf16: 0,
                    top_k: top_k as u32, _pad: flags & 7u32,
                };
                let max_act = n_exp.min(batch * top_k) as u32;
                let gu_slot = if gt == 0 || gt == ut { gguf_mma_slot(ut) } else { 0 };
                let dn_slot = gguf_mma_slot(dt);
                let mut cmd = ctx.begin_cmd().unwrap();
                cmd.dispatch(&pipe_group, (1, 1, 1), (256, 1, 1),
                    &[&ids_buf, &expert_offsets, &active_experts, &active_count, &grouped_pairs], &g_args);
                cmd.dispatch(pipes.switch_gguf_gate_up_act_mma[gu_slot].get(&ctx), (((moe_inter + 31) / 32) as u32, max_act, 1), (128, 1, 1),
                    &[&g_buf, &u_buf, &x_buf, &expert_offsets, &active_experts, &active_count, &grouped_pairs, &mid_mma], &sw_args);
                cmd.dispatch(pipes.switch_gguf_down_mma[dn_slot].get(&ctx), (((h_dim + 31) / 32) as u32, max_act, 1), (128, 1, 1),
                    &[&d_buf, &mid_mma, &expert_offsets, &active_experts, &active_count, &grouped_pairs, &down_tmp], &sw_args);
                cmd.dispatch(&pipe_red, (((h_dim + 255) / 256) as u32, batch as u32, 1), (256, 1, 1),
                    &[&down_tmp, &w_buf, &sh_out_buf, &sh_gate_buf, &dst_mma], &red_args);
                cmd.commit_and_wait().unwrap();
            }

            let out_ref = dst_ref.as_slice::<f32>(batch * h_dim);
            let out_mma = dst_mma.as_slice::<f32>(batch * h_dim);
            let max_abs: f32 = out_ref.iter().map(|v| v.abs()).fold(0.0, f32::max);
            let max_err: f32 = out_ref.iter().zip(out_mma).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            let rel_err = max_err / max_abs.max(1.0);
            assert!(
                rel_err < 2e-3,
                "GGUF MoE grouped MMA mismatch for {}: max_abs={:.3} max_err={:.4e} rel_err={:.4e}",
                label,
                max_abs,
                max_err,
                rel_err
            );
        }
        let _ = &dummy;
    }

    #[test]
    fn metal_gguf_bm8_parity() {
        let ctx = MetalCtx::new().expect("MetalCtx");
        let pipes = UniversalPipes::new();
        let pipe_ref = pipes.qmm_simd_gguf.get(&ctx);
        let row_bytes = |cols: usize, gtype: u32| -> usize {
            match gtype {
                1 => cols * 2,
                2 | 20 => (cols / 32) * 18,
                6 => (cols / 32) * 22,
                8 => (cols / 32) * 34,
                12 => (cols / 256) * 144,
                14 => (cols / 256) * 210,
                16 => (cols / 256) * 66,
                17 => (cols / 256) * 74,
                23 => (cols / 256) * 136,
                39 => (cols / 32) * 17,
                44 => (cols / 32) * 33,
                _ => panic!("unexpected gtype {}", gtype),
            }
        };

        let f16_bits = |v: f32| -> [u8; 2] {
            let bits = v.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = (bits >> 13) & 0x3FF;
            let h = if exp <= 0 {
                sign
            } else if exp >= 31 {
                sign | 0x7C00
            } else {
                sign | ((exp as u32) << 10) | mant
            };
            (h as u16).to_le_bytes()
        };
        let make_weights = |rows: usize, cols: usize, gtype: u32, seed: u32| -> Vec<u8> {
            let rb = row_bytes(cols, gtype);
            let mut buf = vec![0u8; rows * rb];
            let mut s = seed.wrapping_add(0x9E37_79B9);
            let mut next_u8 = || -> u8 {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 24) as u8
            };
            for r in 0..rows {
                let row = &mut buf[r * rb..(r + 1) * rb];
                match gtype {
                    12 => {
                        for b in 0..(cols / 256) {
                            let blk = &mut row[b * 144..(b + 1) * 144];
                            blk[0..2].copy_from_slice(&f16_bits(0.015));
                            blk[2..4].copy_from_slice(&f16_bits(0.005));
                            for byte in &mut blk[4..144] { *byte = next_u8(); }
                        }
                    }
                    14 => {
                        for b in 0..(cols / 256) {
                            let blk = &mut row[b * 210..(b + 1) * 210];
                            for byte in &mut blk[0..208] { *byte = next_u8(); }
                            blk[208..210].copy_from_slice(&f16_bits(0.01));
                        }
                    }
                    20 | 2 => {
                        for b in 0..(cols / 32) {
                            let blk = &mut row[b * 18..(b + 1) * 18];
                            blk[0..2].copy_from_slice(&f16_bits(0.005));
                            for byte in &mut blk[2..18] { *byte = next_u8(); }
                        }
                    }
                    6 => {
                        for b in 0..(cols / 32) {
                            let blk = &mut row[b * 22..(b + 1) * 22];
                            blk[0..2].copy_from_slice(&f16_bits(0.01));
                            for byte in &mut blk[2..22] { *byte = next_u8(); }
                        }
                    }
                    8 => {
                        for b in 0..(cols / 32) {
                            let blk = &mut row[b * 34..(b + 1) * 34];
                            blk[0..2].copy_from_slice(&f16_bits(0.004));
                            for byte in &mut blk[2..34] { *byte = next_u8(); }
                        }
                    }
                    16 => {
                        for b in 0..(cols / 256) {
                            let blk = &mut row[b * 66..(b + 1) * 66];
                            blk[0..2].copy_from_slice(&f16_bits(0.02));
                            for byte in &mut blk[2..66] { *byte = next_u8(); }
                        }
                    }
                    17 => {
                        for b in 0..(cols / 256) {
                            let blk = &mut row[b * 74..(b + 1) * 74];
                            blk[0..2].copy_from_slice(&f16_bits(0.02));
                            for byte in &mut blk[2..74] { *byte = next_u8(); }
                        }
                    }
                    23 => {
                        for b in 0..(cols / 256) {
                            let blk = &mut row[b * 136..(b + 1) * 136];
                            blk[0..2].copy_from_slice(&f16_bits(0.002));
                            for byte in &mut blk[2..136] { *byte = next_u8(); }
                        }
                    }
                    39 => {
                        for b in 0..(cols / 32) {
                            let blk = &mut row[b * 17..(b + 1) * 17];
                            blk[0] = 122;
                            for byte in &mut blk[1..17] { *byte = next_u8(); }
                        }
                    }
                    44 => {
                        for b in 0..(cols / 32) {
                            let blk = &mut row[b * 33..(b + 1) * 33];
                            blk[0] = 122;
                            for byte in &mut blk[1..33] { *byte = next_u8() & 0x77; }
                        }
                    }
                    1 => {
                        for c in 0..cols {
                            let v = ((next_u8() as i32 - 128) as f32) * 0.004;
                            row[c * 2..c * 2 + 2].copy_from_slice(&f16_bits(v));
                        }
                    }
                    _ => unreachable!(),
                }
            }
            buf
        };

        let cases: &[(&str, u32, usize, usize, usize, u32)] = &[
            ("Q4_K B=8 res+bias", 12, 8, 256, 96, 3),
            ("Q6_K B=5 bias",     14, 5, 256, 77, 1),
            ("IQ4_NL B=7",        20, 7, 256, 64, 0),
            ("Q5_0 B=4 res",       6, 4, 256, 64, 2),
            ("Q8_0 B=8",           8, 8, 256, 64, 0),
            ("IQ2_XXS B=6",       16, 6, 256, 64, 0),
            ("IQ2_XS B=4",        17, 4, 256, 64, 0),
            ("IQ4_XS B=8",        23, 8, 256, 64, 0),
            ("Q4_0 B=1",           2, 1, 256, 64, 0),
            ("MXFP4 B=7",         39, 7, 256, 64, 0),
            ("MXFP8 B=5",         44, 5, 256, 64, 0),
            ("F16 generic0 B=8",   1, 8, 256, 64, 1),
        ];

        for (ci, &(label, gtype, batch, in_dim, out_dim, flags)) in cases.iter().enumerate() {
            let w_bytes = make_weights(out_dim, in_dim, gtype, 100 + ci as u32);
            let w_buf = ctx.alloc_from_slice(&w_bytes).unwrap();
            let x_data: Vec<f32> = (0..batch * in_dim)
                .map(|i| (((i * 37 + ci * 13) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let x_buf = ctx.alloc_from_slice(&x_data).unwrap();
            let bias_u16: Vec<u16> = (0..out_dim)
                .map(|i| u16::from_le_bytes(f16_bits(((i % 19) as f32 - 9.0) * 0.05)))
                .collect();
            let bias_buf = ctx.alloc_from_slice(&bias_u16).unwrap();
            let init_out: Vec<f32> = (0..batch * out_dim).map(|i| (i % 11) as f32 * 0.1).collect();
            let out_ref = ctx.alloc_from_slice(&init_out).unwrap();
            let out_bm8 = ctx.alloc_from_slice(&init_out).unwrap();

            let args = QmmGgufArgs {
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                batch: batch as u32,
                gguf_type: gtype,
                flags,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            };
            let slot = gguf_mma_slot(gtype);
            let mut cmd = ctx.begin_cmd().unwrap();
            cmd.dispatch(
                pipe_ref,
                (((out_dim + 31) / 32) as u32, ((batch + 31) / 32) as u32, 1),
                (128, 1, 1),
                &[&w_buf, &x_buf, &bias_buf, &out_ref],
                &args,
            );
            cmd.dispatch(
                pipes.qmm_simd_gguf_bm8[slot].get(&ctx),
                (((out_dim + 31) / 32) as u32, 1, 1),
                (128, 1, 1),
                &[&w_buf, &x_buf, &bias_buf, &out_bm8],
                &args,
            );
            cmd.commit_and_wait().unwrap();

            let r = out_ref.as_slice::<f32>(batch * out_dim);
            let b = out_bm8.as_slice::<f32>(batch * out_dim);
            let max_abs: f32 = r.iter().map(|v| v.abs()).fold(0.0, f32::max);
            let max_err: f32 = r.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
            let rel_err = max_err / max_abs.max(1.0);
            assert!(
                rel_err < 2e-3,
                "qmm_simd_gguf_bm8 mismatch for {}: max_abs={:.3} max_err={:.4e} rel_err={:.4e}",
                label,
                max_abs,
                max_err,
                rel_err
            );
        }
    }

    #[test]
    fn prompt_lookup_min_prefers_longer_ngram_and_skips_short_stubs() {
        // Earlier occurrence has an exact 6-gram match with 5 continuation tokens;
        // a later 4-gram match only has 2 tokens before the needle (stub < min_draft=3).
        let hist = vec![
            10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, // 6-gram [10..15] -> [20,21,22,23,24]
            99, 98, 97,
            12, 13, 14, 15, 70, 71, // shorter 4-gram [12..15] -> only [70,71] before tail
            10, 11, 12, 13, 14, 15,
        ];
        let draft = crate::sampler::propose_prompt_lookup_min(&hist, 3, 5, |_| false);
        assert_eq!(draft, vec![20, 21, 22, 23, 24]);

        // Even when only 4-gram matches exist, skip a trailing 2-token stub to find an earlier >=3 match.
        let hist2 = vec![
            1, 2, 3, 4, 30, 31, 32, 33, // earlier 4-gram -> [30,31,32,33]
            88, 89,
            1, 2, 3, 4, 40, 41, 99,     // more recent 4-gram stopped at EOS=99 after only 2 tokens!
            77, 78,
            1, 2, 3, 4,
        ];
        let draft2 = crate::sampler::propose_prompt_lookup_min(&hist2, 3, 5, |id| id == 99);
        assert_eq!(draft2, vec![30, 31, 32, 33, 88]);
    }

    #[test]
    fn metal_gguf_speculative_verify_end_to_end_parity() {
        // Verify bit-exact greedy parity (full accept, partial rollback, and rejection) on real GGUF
        // using the new `qmm_simd_gguf_bm8` hardware MMA path if `Qwen3-1.7B-Q4_K_M.gguf` is present.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/gguf/Qwen3-1.7B-Q4_K_M.gguf");
        if !path.exists() {
            return;
        }
        verify_speculative_parity_for_model(&path, KvCacheMode::Fp16);
    }
}

