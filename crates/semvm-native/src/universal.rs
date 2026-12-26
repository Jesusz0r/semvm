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

use std::path::Path;
use std::sync::OnceLock;
use std::time::Instant;

use crate::compiler::{f16_to_f32, f32_to_f16};
use crate::gguf::{ggml_to_kernel_code, GgufFile};
use crate::json::Json;
use crate::metal::{MetalBuf, MetalCmd, MetalCtx, MetalEvent, MetalPipeline};
use crate::nvme_arena::{plan_slab_profile, ArenaStats, MetalSlabArena};
use crate::safetensors::{DType, SafetensorsFile, SafetensorsStore};
use crate::sampler::Sampler;
use semvm_core::search::{SearchConfig, SearchController, StepDecision};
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
    _p0: u32,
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

#[allow(dead_code)]
const PREFILL_CHUNK: usize = 64;

struct PrefillScratch {
    tok_ids: MetalBuf,
    h_b: MetalBuf,
    norm_b: MetalBuf,
    q_b: MetalBuf,
    k_b: MetalBuf,
    v_b: MetalBuf,
    attn_gate_b: MetalBuf,
    attn_out_b: MetalBuf,
    sh_out_b: MetalBuf,
    gate_b: MetalBuf,
    up_b: MetalBuf,
    mid_b: MetalBuf,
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
        let bias = if store.resolve_name(&format!("{}.bias", prefix)).is_some() {
            Some(store.load_metal_flex(ctx, &format!("{}.bias", prefix))?.1)
        } else {
            None
        };
        if store.resolve_name(&format!("{}.scales", prefix)).is_some()
            && store.resolve_name(&format!("{}.biases", prefix)).is_some()
        {
            let (sm, s) = store.load_metal_flex(ctx, &format!("{}.scales", prefix))?;
            let (_, b) = store.load_metal_flex(ctx, &format!("{}.biases", prefix))?;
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
                is_bf16: sm.dtype == DType::BF16,
                gguf_type: 0,
            })
        } else {
            let in_dim = if wm.shape.len() >= 2 { wm.shape[1] } else { expected_in_dim };
            Ok(Self {
                w,
                s: None,
                b: None,
                bias,
                out_dim,
                in_dim,
                bits: 0,
                group_size: 0,
                is_bf16: wm.dtype == DType::BF16,
                gguf_type: 0,
            })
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
        let head_dim = tc.get("head_dim").and_then(|x| x.as_usize()).unwrap_or(hidden_size / num_attention_heads);
        let intermediate_size = tc.get("intermediate_size").and_then(|x| x.as_usize()).unwrap_or(hidden_size * 4);
        let vocab_size = tc.get("vocab_size").and_then(|x| x.as_usize()).ok_or("missing vocab_size")?;

        let is_glimmer = model_type == "muse_glimmer";
        let is_gemma = model_type.contains("gemma");

        let rms_norm_eps = tc
            .get("rms_norm_eps")
            .and_then(|x| x.as_f64())
            .unwrap_or(if is_glimmer { 1e-5 } else { 1e-6 }) as f32;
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
        let rope_traditional = tc.get("rope_traditional").and_then(|x| x.as_bool()).unwrap_or(false);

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
            .and_then(|x| x.as_str())
            .unwrap_or("silu");
        let use_geglu = hidden_act.contains("gelu");

        let default_sw = tc
            .get("sliding_window")
            .and_then(|x| x.as_usize())
            .unwrap_or(if is_glimmer { 2048 } else { 0 }) as u32;

        let mut layer_use_rope = vec![true; num_hidden_layers];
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
        let scoring = tc.get("scoring_func").and_then(|x| x.as_str()).unwrap_or("softmax");
        let use_sigmoid_router = scoring == "sigmoid";
        let routed_scaling_factor = tc.get("routed_scaling_factor").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
        let linear_num_key_heads = tc.get("linear_num_key_heads").and_then(|x| x.as_usize()).unwrap_or(0);
        let linear_num_value_heads = tc.get("linear_num_value_heads").and_then(|x| x.as_usize()).unwrap_or(0);
        let linear_key_head_dim = tc.get("linear_key_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);
        let linear_value_head_dim = tc.get("linear_value_head_dim").and_then(|x| x.as_usize()).unwrap_or(0);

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
        })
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
    Dense {
        gate: UniversalLinear,
        up: UniversalLinear,
        down: Option<UniversalLinear>,
        down_t: Option<SparseDownT>,
    },
    SlabMoe {
        router_gate: UniversalLinear,
        corr_bias: Option<MetalBuf>,
        shared: Option<(UniversalLinear, UniversalLinear, UniversalLinear, Option<UniversalLinear>)>,
    },
}

enum LayerMixer {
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
        k_cache: MetalBuf,
        v_cache: MetalBuf,
        k_scales: MetalBuf,
        v_scales: MetalBuf,
        k_mu: MetalBuf,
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
}

struct UniversalLayer {
    in_norm: MetalBuf,
    in_norm_bf16: bool,
    post_norm: MetalBuf,
    post_norm_bf16: bool,
    pre_ffn_norm: Option<(MetalBuf, bool)>,
    post_ffn_norm: Option<(MetalBuf, bool)>,
    mixer: LayerMixer,
    ffn: LayerFfn,
}

#[derive(Debug, Clone)]
pub struct ConstrainedStats {
    pub elapsed_ms: f64,
    pub forward_calls: usize,
    pub burst_tokens: usize,
    pub backtracks: usize,
    pub complete: bool,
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
    qmv_universal: LazyPipe,
    qmv_q4_gated_ffn_fused: LazyPipe,
    qmv_gguf_gated_ffn_fused: LazyPipe,
    qmv_q4_qkv_fused: LazyPipe,
    qmv_gguf_qkv_fused: LazyPipe,
    universal_rope_kv_store: LazyPipe,
    scaleless_qk_rope_kv_store: LazyPipe,
    gqa_attn_universal: LazyPipe,
    gdn_conv1d_silu: LazyPipe,
    gdn_normalize_qk: LazyPipe,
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
    switch_down_generic: LazyPipe,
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
    embed_gguf: LazyPipe,
    embed_batch_gguf: LazyPipe,
    qmv_gguf: LazyPipe,
    qmm_simd_gguf: LazyPipe,
}

impl UniversalPipes {
    const fn new() -> Self {
        Self {
            embed_universal: LazyPipe::new("embed_universal"),
            rms_norm_scaleless_inplace: LazyPipe::new("rms_norm_scaleless_inplace"),
            rms_norm_universal: LazyPipe::new("rms_norm_universal"),
            qmv_q4: LazyPipe::new("qmv_q4"),
            qmv_q4_small_k: LazyPipe::new("qmv_q4_small_k"),
            qmv_universal: LazyPipe::new("qmv_universal"),
            qmv_q4_gated_ffn_fused: LazyPipe::new("qmv_q4_gated_ffn_fused"),
            qmv_gguf_gated_ffn_fused: LazyPipe::new("qmv_gguf_gated_ffn_fused"),
            qmv_q4_qkv_fused: LazyPipe::new("qmv_q4_qkv_fused"),
            qmv_gguf_qkv_fused: LazyPipe::new("qmv_gguf_qkv_fused"),
            universal_rope_kv_store: LazyPipe::new("universal_rope_kv_store"),
            scaleless_qk_rope_kv_store: LazyPipe::new("scaleless_qk_rope_kv_store"),
            gqa_attn_universal: LazyPipe::new("gqa_attn_universal"),
            gdn_conv1d_silu: LazyPipe::new("gdn_conv1d_silu"),
            gdn_normalize_qk: LazyPipe::new("gdn_normalize_qk"),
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
            switch_down_generic: LazyPipe::new("switch_down_weighted_add_generic"),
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
            embed_gguf: LazyPipe::new("embed_gguf"),
            embed_batch_gguf: LazyPipe::new("embed_batch_gguf"),
            qmv_gguf: LazyPipe::new("qmv_gguf"),
            qmm_simd_gguf: LazyPipe::new("qmm_simd_gguf"),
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
    final_norm: MetalBuf,
    final_norm_bf16: bool,
    layers: Vec<UniversalLayer>,
    arena: Option<MetalSlabArena>,
    spectral: Option<SpectralHeadBufs>,

    // Reusable scratch
    dummy: MetalBuf,
    h: MetalBuf,
    norm_out: MetalBuf,
    q_and_gate_buf: MetalBuf,
    q_buf: MetalBuf,
    k_buf: MetalBuf,
    v_buf: MetalBuf,
    attn_gate_buf: MetalBuf,
    attn_out: MetalBuf,
    qkv_buf: MetalBuf,
    qkv_act: MetalBuf,
    z_buf: MetalBuf,
    a_buf: MetalBuf,
    b_buf: MetalBuf,
    gdn_out: MetalBuf,
    gdn_norm: MetalBuf,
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

    // Bidirectional MTLSharedEvents for Single-Command-Buffer GPU <-> CPU <-> NVMe streaming handshake!
    gpu_ready_ev: MetalEvent,
    cpu_ready_ev: MetalEvent,
    event_seq: u64,

    pub active_kv_mode: KvCacheMode,
    pub kv_cache_bytes: usize,
    pub kv_len: usize,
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
        let ctx = MetalCtx::new()?;
        let pipes = Self::build_pipes();

        let embed = UniversalLinear::load_gguf(&gf, &ctx, "token_embd.weight", None)?;
        let lm_head = if !spec.tie_word_embeddings && gf.tensors.contains_key("output.weight") {
            Some(UniversalLinear::load_gguf(&gf, &ctx, "output.weight", None)?)
        } else {
            None
        };
        let (final_norm, final_norm_bf16) = gf.load_norm_or_bias_f16(&ctx, "output_norm.weight")?;

        let file_bytes = std::fs::metadata(gguf_path).map(|m| m.len() as usize).unwrap_or(0);
        let total_fp16_kv: usize = (0..spec.num_hidden_layers)
            .map(|l| {
                let sw = spec.layer_sliding_window[l] as usize;
                let cap = if sw > 0 { opts.max_seq.min(sw) } else { opts.max_seq };
                2 * spec.num_key_value_heads * cap * spec.head_dim * 2
            })
            .sum();
        let active_kv_mode = match opts.kv_mode {
            KvCacheMode::Auto => {
                let ws = ctx.info().working_set_bytes as usize;
                if (file_bytes + total_fp16_kv) * 10 > ws * 8 || total_fp16_kv > 512 * 1024 * 1024 {
                    KvCacheMode::Rht4
                } else {
                    KvCacheMode::Fp16
                }
            }
            explicit => explicit,
        };

        let mut kv_cache_bytes = 0usize;
        let mut layers = Vec::with_capacity(spec.num_hidden_layers);
        for l in 0..spec.num_hidden_layers {
            let sw = spec.layer_sliding_window[l] as usize;
            let kv_cap = if sw > 0 { opts.max_seq.min(sw) } else { opts.max_seq };
            let data_bytes = spec.num_key_value_heads * kv_cap * active_kv_mode.data_bytes_per_vec(spec.head_dim);
            let scale_bytes = if active_kv_mode.has_scales() { spec.num_key_value_heads * kv_cap * 2 } else { 16 };
            let mu_bytes = if active_kv_mode.uses_rht() { spec.num_key_value_heads * spec.head_dim * 4 } else { 16 };
            kv_cache_bytes += 2 * data_bytes + if active_kv_mode.has_scales() { 2 * scale_bytes } else { 0 } + if active_kv_mode.uses_rht() { mu_bytes } else { 0 };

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

            let gate = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_gate.weight", p), None)?;
            let up = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_up.weight", p), None)?;
            let down = UniversalLinear::load_gguf(&gf, &ctx, &format!("{}.ffn_down.weight", p), None)?;

            layers.push(UniversalLayer {
                in_norm,
                in_norm_bf16,
                post_norm,
                post_norm_bf16,
                pre_ffn_norm,
                post_ffn_norm,
                mixer: LayerMixer::Attention {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    attn_gate_proj: None,
                    q_fused_gate: false,
                    q_norm,
                    k_norm,
                    kv_cap,
                    k_cache: ctx.alloc(data_bytes)?,
                    v_cache: ctx.alloc(data_bytes)?,
                    k_scales: ctx.alloc(scale_bytes)?,
                    v_scales: ctx.alloc(scale_bytes)?,
                    k_mu: ctx.alloc(mu_bytes)?,
                },
                ffn: LayerFfn::Dense { gate, up, down: Some(down), down_t: None },
            });
        }

        let h_dim = spec.hidden_size;
        let q_dim = spec.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_key_value_heads * spec.head_dim;
        let d_ff = spec.intermediate_size;
        let gpu_ready_ev = ctx.create_event()?;
        let cpu_ready_ev = ctx.create_event()?;
        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_and_gate_buf: ctx.alloc(16)?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_gate_buf: ctx.alloc(16)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            qkv_buf: ctx.alloc(16)?,
            qkv_act: ctx.alloc(16)?,
            z_buf: ctx.alloc(16)?,
            a_buf: ctx.alloc(16)?,
            b_buf: ctx.alloc(16)?,
            gdn_out: ctx.alloc(16)?,
            gdn_norm: ctx.alloc(16)?,
            gate_buf: ctx.alloc(d_ff * 4)?,
            up_buf: ctx.alloc(d_ff * 4)?,
            ffn_mid: ctx.alloc(d_ff * 4)?,
            active_idx: ctx.alloc(16)?,
            active_g: ctx.alloc(16)?,
            active_count: ctx.alloc(16)?,
            sparse_partial: ctx.alloc(16)?,
            sh_g: ctx.alloc(16)?,
            sh_u: ctx.alloc(16)?,
            sh_mid: ctx.alloc(16)?,
            sh_out: ctx.alloc(h_dim * 4)?,
            sh_gate_val: ctx.alloc(16)?,
            router_logits: ctx.alloc(16)?,
            la_logits: ctx.alloc(16)?,
            top_ids_all: ctx.alloc(16)?,
            top_w: ctx.alloc(16)?,
            la_ids_all: ctx.alloc(16)?,
            la_w: ctx.alloc(16)?,
            slot_ids_all: ctx.alloc(16)?,
            x_rot: ctx.alloc(16)?,
            moe_mid: ctx.alloc(16)?,
            moe_mid_rot: ctx.alloc(16)?,
            z_rank: ctx.alloc(16)?,
            approx_logits: ctx.alloc(16)?,
            cand_ids: ctx.alloc(16)?,
            cand_logits: ctx.alloc(16)?,
            full_logits: ctx.alloc(spec.vocab_size * 4)?,
            argmax_out: ctx.alloc(16)?,
            prefill_scratch: None,
            gpu_ready_ev,
            cpu_ready_ev,
            event_seq: 0,
            ctx,
            spec,
            opts,
            active_profile: "gguf-resident".into(),
            pipes,
            embed,
            lm_head,
            final_norm,
            final_norm_bf16,
            layers,
            arena: None,
            spectral: None,
            active_kv_mode,
            kv_cache_bytes,
            kv_len: 0,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn load(model_dir: &Path, opts: UniversalOptions) -> Result<Self, String> {
        if model_dir.is_file() && model_dir.extension().and_then(|s| s.to_str()) == Some("gguf") {
            return Self::load_gguf(model_dir, opts);
        }
        let t0 = Instant::now();
        let spec = ModelSpec::detect(model_dir)?;
        let ctx = MetalCtx::new()?;
        let store = SafetensorsStore::open_dir(model_dir)?;
        let pipes = Self::build_pipes();

        let embed = UniversalLinear::load_auto(&store, &ctx, "model.embed_tokens", spec.hidden_size)?;
        let lm_head = if !spec.tie_word_embeddings && store.resolve_name("lm_head.weight").is_some() {
            Some(UniversalLinear::load_auto(&store, &ctx, "lm_head", spec.hidden_size)?)
        } else {
            None
        };
        let (fnm, final_norm) = store.load_metal_flex(&ctx, "model.norm.weight")?;
        let final_norm_bf16 = fnm.dtype == DType::BF16;

        // Hardware-relative auto KV-cache planner!
        let total_fp16_kv: usize = (0..spec.num_hidden_layers)
            .map(|l| {
                let sw = spec.layer_sliding_window[l] as usize;
                let cap = if sw > 0 { opts.max_seq.min(sw) } else { opts.max_seq };
                2 * spec.num_key_value_heads * cap * spec.head_dim * 2
            })
            .sum();
        let active_kv_mode = match opts.kv_mode {
            KvCacheMode::Auto => {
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
                    KvCacheMode::Rht4
                } else {
                    KvCacheMode::Fp16
                }
            }
            explicit => explicit,
        };

        let mut kv_cache_bytes = 0usize;
        let mut layers = Vec::with_capacity(spec.num_hidden_layers);
        let mut has_moe_layers = false;
        let mut has_fused_q_gate = false;
        let mut max_conv_dim = 0usize;
        let mut max_val_dim = 0usize;

        for l in 0..spec.num_hidden_layers {
            let p = format!("model.layers.{}", l);
            let (inm, in_norm) = store.load_metal_flex(&ctx, &format!("{}.input_layernorm.weight", p))?;
            let (pnm, post_norm) = store.load_metal_flex(&ctx, &format!("{}.post_attention_layernorm.weight", p))?;
            let pre_ffn_norm = if store.resolve_name(&format!("{}.pre_feedforward_layernorm.weight", p)).is_some() {
                let (m, b) = store.load_metal_flex(&ctx, &format!("{}.pre_feedforward_layernorm.weight", p))?;
                Some((b, m.dtype == DType::BF16))
            } else {
                None
            };
            let post_ffn_norm = if store.resolve_name(&format!("{}.post_feedforward_layernorm.weight", p)).is_some() {
                let (m, b) = store.load_metal_flex(&ctx, &format!("{}.post_feedforward_layernorm.weight", p))?;
                Some((b, m.dtype == DType::BF16))
            } else {
                None
            };

            let mixer = if store.resolve_name(&format!("{}.linear_attn.in_proj_qkv.weight", p)).is_some() {
                let lp = format!("{}.linear_attn", p);
                let in_proj_qkv = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_qkv", lp), spec.hidden_size)?;
                let in_proj_z = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_z", lp), spec.hidden_size)?;
                let in_proj_a = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_a", lp), spec.hidden_size)?;
                let in_proj_b = UniversalLinear::load_auto(&store, &ctx, &format!("{}.in_proj_b", lp), spec.hidden_size)?;
                let (cm, conv1d_w) = store.load_metal_flex(&ctx, &format!("{}.conv1d.weight", lp))?;
                let (_, a_log) = store.load_metal_flex(&ctx, &format!("{}.A_log", lp))?;
                let (dm, dt_bias) = store.load_metal_flex(&ctx, &format!("{}.dt_bias", lp))?;
                let (nm, norm_w) = store.load_metal_flex(&ctx, &format!("{}.norm.weight", lp))?;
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
                    conv1d_bf16: cm.dtype == DType::BF16,
                    a_log,
                    dt_bias,
                    dt_bias_bf16: dm.dtype == DType::BF16,
                    norm_w,
                    norm_bf16: nm.dtype == DType::BF16,
                    out_proj,
                    conv_state: ctx.alloc(conv_state_bytes)?,
                    rec_state: ctx.alloc(rec_state_bytes)?,
                }
            } else {
                let sw = spec.layer_sliding_window[l] as usize;
                let kv_cap = if sw > 0 { opts.max_seq.min(sw) } else { opts.max_seq };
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

                let q_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.q_proj", p), spec.hidden_size)?;
                let k_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.k_proj", p), spec.hidden_size)?;
                let v_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.v_proj", p), spec.hidden_size)?;
                let o_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.o_proj", p), spec.num_attention_heads * spec.head_dim)?;
                let q_fused_gate = q_proj.out_dim == 2 * spec.num_attention_heads * spec.head_dim;
                if q_fused_gate {
                    has_fused_q_gate = true;
                }
                let attn_gate_proj = if store.resolve_name(&format!("{}.self_attn.gate_proj.weight", p)).is_some() {
                    Some(UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.gate_proj", p), spec.hidden_size)?)
                } else {
                    None
                };
                let q_norm = if store.resolve_name(&format!("{}.self_attn.q_norm.weight", p)).is_some() {
                    let (m, b) = store.load_metal_flex(&ctx, &format!("{}.self_attn.q_norm.weight", p))?;
                    Some((b, m.dtype == DType::BF16))
                } else {
                    None
                };
                let k_norm = if store.resolve_name(&format!("{}.self_attn.k_norm.weight", p)).is_some() {
                    let (m, b) = store.load_metal_flex(&ctx, &format!("{}.self_attn.k_norm.weight", p))?;
                    Some((b, m.dtype == DType::BF16))
                } else {
                    None
                };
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
                    k_cache: ctx.alloc(data_bytes)?,
                    v_cache: ctx.alloc(data_bytes)?,
                    k_scales: ctx.alloc(scale_bytes)?,
                    v_scales: ctx.alloc(scale_bytes)?,
                    k_mu: ctx.alloc(mu_bytes)?,
                }
            };

            let router_prefix = if store.resolve_name(&format!("{}.mlp.gate.weight", p)).is_some() {
                Some(format!("{}.mlp.gate", p))
            } else if store.resolve_name(&format!("{}.block_sparse_moe.gate.weight", p)).is_some() {
                Some(format!("{}.block_sparse_moe.gate", p))
            } else {
                None
            };

            let ffn = if let Some(rp) = router_prefix {
                has_moe_layers = true;
                let router_gate = UniversalLinear::load_auto(&store, &ctx, &rp, spec.hidden_size)?;
                let corr_bias = if store.resolve_name(&format!("{}.e_score_correction_bias", rp)).is_some() {
                    Some(store.load_metal_flex(&ctx, &format!("{}.e_score_correction_bias", rp))?.1)
                } else {
                    None
                };
                let shared = if store.resolve_name(&format!("{}.mlp.shared_expert.gate_proj.weight", p)).is_some() {
                    let sg = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.shared_expert.gate_proj", p), spec.hidden_size)?;
                    let su = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.shared_expert.up_proj", p), spec.hidden_size)?;
                    let sd = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.shared_expert.down_proj", p), sg.out_dim)?;
                    let sgate = if store.resolve_name(&format!("{}.mlp.shared_expert_gate.weight", p)).is_some() {
                        Some(UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.shared_expert_gate", p), spec.hidden_size)?)
                    } else {
                        None
                    };
                    Some((sg, su, sd, sgate))
                } else {
                    None
                };
                LayerFfn::SlabMoe { router_gate, corr_bias, shared }
            } else {
                let gate = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.gate_proj", p), spec.hidden_size)?;
                let up = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.up_proj", p), spec.hidden_size)?;
                let can_sparse = opts.sparse_alpha > 0.0
                    && !spec.use_geglu
                    && up.bits == 4
                    && up.group_size == 64
                    && l >= 2
                    && l + 2 < spec.num_hidden_layers;
                let (down, down_t) = if can_sparse {
                    let cache_path = model_dir.join(format!(".semvm_cache/w_down_t_l{}.safetensors", l));
                    if cache_path.exists() {
                        if let Ok(sf) = SafetensorsFile::open(&cache_path) {
                            if let (Ok((_, wt)), Ok((_, st)), Ok((_, bt))) = (
                                sf.load_metal(&ctx, "w"),
                                sf.load_metal(&ctx, "s"),
                                sf.load_metal(&ctx, "b"),
                            ) {
                                (None, Some(SparseDownT { w_t: wt, s_t: st, b_t: bt }))
                            } else {
                                let d = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.down_proj", p), gate.out_dim)?;
                                let dt = compile_down_t_q4(&ctx, &d)?;
                                (None, Some(dt))
                            }
                        } else {
                            let d = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.down_proj", p), gate.out_dim)?;
                            let dt = compile_down_t_q4(&ctx, &d)?;
                            (None, Some(dt))
                        }
                    } else {
                        let d = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.down_proj", p), gate.out_dim)?;
                        if d.bits == 4 && d.group_size == 64 {
                            let dt = compile_down_t_q4(&ctx, &d)?;
                            let _ = std::fs::create_dir_all(model_dir.join(".semvm_cache"));
                            let _ = crate::safetensors::write_safetensors(
                                &cache_path,
                                &[
                                    ("w", DType::U32, &[d.in_dim, d.out_dim / 8], dt.w_t.as_slice::<u8>(dt.w_t.len())),
                                    ("s", DType::F16, &[d.in_dim, d.out_dim / 64], dt.s_t.as_slice::<u8>(dt.s_t.len())),
                                    ("b", DType::F16, &[d.in_dim, d.out_dim / 64], dt.b_t.as_slice::<u8>(dt.b_t.len())),
                                ],
                            );
                            (None, Some(dt))
                        } else {
                            (Some(d), None)
                        }
                    }
                } else {
                    let d = UniversalLinear::load_auto(&store, &ctx, &format!("{}.mlp.down_proj", p), gate.out_dim)?;
                    (Some(d), None)
                };
                LayerFfn::Dense { gate, up, down, down_t }
            };

            layers.push(UniversalLayer {
                in_norm,
                in_norm_bf16: inm.dtype == DType::BF16,
                post_norm,
                post_norm_bf16: pnm.dtype == DType::BF16,
                pre_ffn_norm,
                post_ffn_norm,
                mixer,
                ffn,
            });
        }
        drop(store);

        let (arena, active_profile) = if let Some(ref mp) = opts.slab_manifest {
            let m = crate::nvme_arena::SlabManifest::load(mp)?;
            let ar = MetalSlabArena::open(&ctx, mp, m.num_experts, opts.io_threads)?;
            let label = format!("custom ({}) [{}/{} slots]", m.mode, ar.cap_slots, m.num_experts);
            (Some(ar), label)
        } else if has_moe_layers {
            let ws = ctx.info().working_set_bytes;
            let (mpath, cap_slots, label) =
                plan_slab_profile(model_dir, ws, &opts.profile, opts.ram_budget_gb)?;
            let ar = MetalSlabArena::open(&ctx, &mpath, cap_slots, opts.io_threads)?;
            (Some(ar), label)
        } else {
            (None, "dense-resident".into())
        };

        let spectral = if opts.use_spectral_head {
            let sp_path = model_dir.join(".semvm_cache/spectral_lm_head.safetensors");
            if sp_path.exists() {
                let sf = SafetensorsFile::open(&sp_path)?;
                let (vm, v_r) = sf.load_metal(&ctx, "v_r")?;
                let (_, u_r_w) = sf.load_metal(&ctx, "u_r_w")?;
                let (_, u_r_s) = sf.load_metal(&ctx, "u_r_s")?;
                let (_, u_r_b) = sf.load_metal(&ctx, "u_r_b")?;
                Some(SpectralHeadBufs {
                    v_r,
                    u_r_w,
                    u_r_s,
                    u_r_b,
                    rank: vm.shape[1],
                    n_buckets: 512,
                    top_k: 3,
                })
            } else {
                None
            }
        } else {
            None
        };

        let h_dim = spec.hidden_size;
        let q_dim = spec.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_key_value_heads * spec.head_dim;
        let d_ff = spec.intermediate_size.max(spec.moe_intermediate_size);
        let top_k = spec.top_k.max(1);
        let split_k = 32usize;
        let per_layer_ids_bytes = (spec.num_hidden_layers * top_k * 4).max(16);
        let n_v_heads = spec.linear_num_value_heads.max(4);
        let gpu_ready_ev = ctx.create_event()?;
        let cpu_ready_ev = ctx.create_event()?;

        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_and_gate_buf: ctx.alloc(if has_fused_q_gate { q_dim * 2 * 4 } else { 16 })?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_gate_buf: ctx.alloc(q_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            qkv_buf: ctx.alloc(if max_conv_dim > 0 { max_conv_dim * 4 } else { 16 })?,
            qkv_act: ctx.alloc(if max_conv_dim > 0 { max_conv_dim * 4 } else { 16 })?,
            z_buf: ctx.alloc(if max_val_dim > 0 { max_val_dim * 4 } else { 16 })?,
            a_buf: ctx.alloc(if max_conv_dim > 0 { n_v_heads * 4 } else { 16 })?,
            b_buf: ctx.alloc(if max_conv_dim > 0 { n_v_heads * 4 } else { 16 })?,
            gdn_out: ctx.alloc(if max_val_dim > 0 { max_val_dim * 4 } else { 16 })?,
            gdn_norm: ctx.alloc(if max_val_dim > 0 { max_val_dim * 4 } else { 16 })?,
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
            final_norm_bf16,
            layers,
            arena,
            spectral,
            active_kv_mode,
            kv_cache_bytes,
            kv_len: 0,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn has_spectral(&self) -> bool {
        self.spectral.is_some()
    }

    pub fn has_recurrent_layers(&self) -> bool {
        self.layers
            .iter()
            .any(|l| matches!(l.mixer, LayerMixer::GatedDeltaNet { .. }))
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

    pub fn reset_state(&mut self) {
        self.kv_len = 0;
        for layer in &mut self.layers {
            if let LayerMixer::GatedDeltaNet {
                conv_state,
                rec_state,
                ..
            } = &mut layer.mixer
            {
                let c_len = conv_state.len();
                let r_len = rec_state.len();
                unsafe {
                    std::ptr::write_bytes(conv_state.as_mut_ptr(), 0, c_len);
                    std::ptr::write_bytes(rec_state.as_mut_ptr(), 0, r_len);
                }
            }
        }
    }

    pub fn reset_kv(&mut self) {
        self.reset_state();
    }

    pub fn kv_rewind(&mut self, new_pos: usize) {
        if new_pos == 0 {
            self.reset_state();
        } else {
            self.kv_len = new_pos.min(self.opts.max_seq);
        }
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

    fn encode_rms(&self, cmd: &mut MetalCmd, x: &MetalBuf, w: &MetalBuf, is_bf16: bool, eps: f32, offset: f32, out: &MetalBuf) {
        let args = RmsUniversalArgs {
            dim: self.spec.hidden_size as u32,
            eps,
            is_bf16: if is_bf16 { 1 } else { 0 },
            weight_offset: offset,
        };
        cmd.dispatch(self.pipes.rms_norm_universal.get(&self.ctx), (1, 1, 1), (256, 1, 1), &[x, w, out], &args);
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
    }

    fn encode_final_norm(&self, cmd: &mut MetalCmd) {
        self.encode_rms(
            cmd,
            &self.h,
            &self.final_norm,
            self.final_norm_bf16,
            self.spec.rms_norm_eps,
            self.spec.final_norm_offset,
            &self.norm_out,
        );
    }

    /// Encode layer `l` input norm + composable mixer (`Attention` OR `GatedDeltaNet`) + post norm +
    /// (for MoE layers) shared expert + router + optional Lookahead router!
    fn encode_layer_pre_ffn(&self, cmd: &mut MetalCmd, l: usize, pos: usize) {
        let layer = &self.layers[l];
        let h_dim = self.spec.hidden_size as u32;
        let q_dim = (self.spec.num_attention_heads * self.spec.head_dim) as u32;

        // 1. Input RMSNorm
        self.encode_rms(
            cmd,
            &self.h,
            &layer.in_norm,
            layer.in_norm_bf16,
            self.spec.rms_norm_eps,
            self.spec.norm_weight_offset,
            &self.norm_out,
        );

        // 2. Composable Sequence Mixer
        match &layer.mixer {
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
                self.encode_linear(cmd, in_proj_qkv, &self.norm_out, &self.qkv_buf, false);
                self.encode_linear(cmd, in_proj_z, &self.norm_out, &self.z_buf, false);
                self.encode_linear(cmd, in_proj_a, &self.norm_out, &self.a_buf, false);
                self.encode_linear(cmd, in_proj_b, &self.norm_out, &self.b_buf, false);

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
                    is_bf16: if *norm_bf16 { 1 } else { 0 },
                };
                cmd.dispatch(
                    self.pipes.gdn_rms_norm_gated_silu.get(&self.ctx),
                    (n_v as u32, 1, 1),
                    (dv.min(128) as u32, 1, 1),
                    &[&self.gdn_out, &self.z_buf, norm_w, &self.gdn_norm],
                    &ng_args,
                );

                self.encode_linear(cmd, out_proj, &self.gdn_norm, &self.h, true);
                self.encode_rms(
                    cmd,
                    &self.h,
                    &layer.post_norm,
                    layer.post_norm_bf16,
                    self.spec.rms_norm_eps,
                    self.spec.norm_weight_offset,
                    &self.norm_out,
                );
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
                            _p0: 0,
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
                            _p0: 0,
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
                    if self.active_kv_mode.uses_rht() && pos == 0 {
                        let ma = KMeanArgs {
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
                            &ma,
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
                    let ca_args = AttnCompressedArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        seq_len: (pos + 1) as u32,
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

                // Output projection + Sandwich Norm OR standard Post-Attn Norm
                if let Some((ref pre_ffn, pre_bf16)) = layer.pre_ffn_norm {
                    self.encode_linear(cmd, o_proj, &self.attn_out, &self.norm_out, false);
                    self.encode_rms(
                        cmd,
                        &self.norm_out,
                        &layer.post_norm,
                        layer.post_norm_bf16,
                        self.spec.post_norm_eps,
                        self.spec.norm_weight_offset,
                        &self.sh_out,
                    );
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
                    self.encode_rms(
                        cmd,
                        &self.h,
                        &layer.post_norm,
                        layer.post_norm_bf16,
                        self.spec.rms_norm_eps,
                        self.spec.norm_weight_offset,
                        &self.norm_out,
                    );
                }
            }
        }
    }

    fn encode_layer_moe_router_and_shared(&self, cmd: &mut MetalCmd, l: usize, is_streaming: bool) -> u32 {
        let layer = &self.layers[l];
        let LayerFfn::SlabMoe { router_gate, corr_bias, shared } = &layer.ffn else {
            return 0;
        };
        let mut shared_flags = 0u32;
        if let Some((sg, su, sd, sgate)) = shared {
            shared_flags |= 1u32;
            self.encode_linear(cmd, sg, &self.norm_out, &self.sh_g, false);
            self.encode_linear(cmd, su, &self.norm_out, &self.sh_u, false);
            let se_args = ElemArgs { n: sg.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(self.pipes.silu_mul.get(&self.ctx), ((se_args.n + 255) / 256, 1, 1), (256, 1, 1), &[&self.sh_g, &self.sh_u, &self.sh_mid], &se_args);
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
            if let LayerFfn::SlabMoe { router_gate: next_rg, corr_bias: next_cb, .. } = &self.layers[l + 1].ffn {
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
        let x_in = if use_rht {
            let ea = ElemArgs { n: h_dim, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(self.pipes.rotate_rht64.get(&self.ctx), (h_dim / 64, 1, 1), (64, 1, 1), &[&self.norm_out, &self.x_rot], &ea);
            &self.x_rot
        } else {
            &self.norm_out
        };
        let gu_pipe = match (m.bits, m.is_bf16) {
            (2, _) => self.pipes.switch_gate_up_q2.get(&self.ctx),
            (3, _) => self.pipes.switch_gate_up_q3.get(&self.ctx),
            (4, true) => self.pipes.switch_gate_up_q4_bf16.get(&self.ctx),
            _ => self.pipes.switch_gate_up_q4_f16.get(&self.ctx),
        };
        cmd.dispatch_with_offsets(
            gu_pipe,
            (((self.spec.moe_intermediate_size + 3) / 4) as u32, self.spec.top_k as u32, 1),
            (128, 1, 1),
            &[(&arena.layer_bufs[l], 0), (x_in, 0), (slot_buf, slot_off), (&self.moe_mid, 0)],
            &sw_args,
        );
        let mid_in = if use_rht {
            let tot = (self.spec.top_k * self.spec.moe_intermediate_size) as u32;
            let ea = ElemArgs { n: tot, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(self.pipes.rotate_rht64.get(&self.ctx), (tot / 64, 1, 1), (64, 1, 1), &[&self.moe_mid, &self.moe_mid_rot], &ea);
            &self.moe_mid_rot
        } else {
            &self.moe_mid
        };
        cmd.dispatch_with_offsets(
            self.pipes.switch_down_generic.get(&self.ctx),
            (((self.spec.hidden_size + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            &[
                (&arena.layer_bufs[l], 0),
                (mid_in, 0),
                (slot_buf, slot_off),
                (&self.top_w, 0),
                (&self.sh_out, 0),
                (&self.sh_gate_val, 0),
                (&self.h, 0),
            ],
            &sw_args,
        );
    }

    fn encode_layer_dense_ffn(&self, cmd: &mut MetalCmd, l: usize) {
        let layer = &self.layers[l];
        let h_dim = self.spec.hidden_size as u32;
        let LayerFfn::Dense { gate, up, down, down_t } = &layer.ffn else {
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
        } else {
            // Model-agnostic 1-dispatch Fused Gate+Up+Activation (eliminates 2 dispatches & gate/up DRAM traffic!)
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
                LayerFfn::Dense { .. } => self.encode_layer_dense_ffn(cmd, l),
                LayerFfn::SlabMoe { .. } => {
                    let sflags = self.encode_layer_moe_router_and_shared(cmd, l, false);
                    self.encode_layer_moe_switch(cmd, l, &self.top_ids_all, (l * k * 4) as u64, sflags);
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
            .filter(|&l| matches!(self.layers[l].ffn, LayerFfn::SlabMoe { .. }))
            .collect();
        let base_seq = self.event_seq;
        self.event_seq += moe_layers.len() as u64;

        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_embed(&mut cmd, token_id);
        let mut seq_idx = 0u64;
        for l in 0..n_layers {
            self.encode_layer_pre_ffn(&mut cmd, l, pos);
            match &self.layers[l].ffn {
                LayerFfn::Dense { .. } => self.encode_layer_dense_ffn(&mut cmd, l),
                LayerFfn::SlabMoe { .. } => {
                    seq_idx += 1;
                    let seq = base_seq + seq_idx;
                    let sflags = self.encode_layer_moe_router_and_shared(&mut cmd, l, true);
                    cmd.signal_event(&self.gpu_ready_ev, seq);
                    cmd.wait_event(&self.cpu_ready_ev, seq);
                    self.encode_layer_moe_switch(&mut cmd, l, &self.slot_ids_all, (l * k * 4) as u64, sflags);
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

        for (mi, &l) in moe_layers.iter().enumerate() {
            let seq = base_seq + mi as u64 + 1;
            while self.gpu_ready_ev.value() < seq {
                std::hint::spin_loop();
            }
            if let Some(pl) = prev_layer {
                arena.unpin_layer(pl, &prev_slots);
            }
            let base_i = l * k;
            let eids: Vec<u32> = self.top_ids_all.as_slice::<u32>(n_layers * k)[base_i..base_i + k].to_vec();
            if l + 1 < n_layers && matches!(self.layers[l + 1].ffn, LayerFfn::SlabMoe { .. }) {
                let la: Vec<u32> = self.la_ids_all.as_slice::<u32>(n_layers * k)[base_i..base_i + k].to_vec();
                arena.prefetch_async(l + 1, &la);
            }
            arena.resolve_and_pin(l, &eids, &mut active_slots)?;
            self.slot_ids_all.as_mut_slice::<u32>(n_layers * k)[base_i..base_i + k]
                .copy_from_slice(&active_slots);
            self.cpu_ready_ev.signal_cpu(seq);

            prev_slots.copy_from_slice(&active_slots);
            prev_layer = Some(l);
        }

        pending.wait()?;
        if let Some(pl) = prev_layer {
            arena.unpin_layer(pl, &prev_slots);
        }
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
        self.layers.iter().all(|l| {
            matches!(l.mixer, LayerMixer::Attention { q_fused_gate: false, .. })
                && matches!(l.ffn, LayerFfn::Dense { down: Some(_), .. })
        })
    }

    fn prefill_chunk_size(&self) -> usize {
        256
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
            matches!(&l.mixer, LayerMixer::Attention { attn_gate_proj: Some(_), .. })
        });
        let has_sandwich = self.layers.iter().any(|l| l.pre_ffn_norm.is_some() || l.post_ffn_norm.is_some());
        self.prefill_scratch = Some(PrefillScratch {
            tok_ids: self.ctx.alloc(b * 4)?,
            h_b: self.ctx.alloc_uninit(b * h_dim * 4)?,
            norm_b: self.ctx.alloc_uninit(b * h_dim * 4)?,
            q_b: self.ctx.alloc_uninit(b * q_dim * 4)?,
            k_b: self.ctx.alloc_uninit(b * kv_dim * 4)?,
            v_b: self.ctx.alloc_uninit(b * kv_dim * 4)?,
            attn_gate_b: if has_ag { self.ctx.alloc_uninit(b * q_dim * 4)? } else { self.ctx.alloc(16)? },
            attn_out_b: self.ctx.alloc_uninit(b * q_dim * 4)?,
            sh_out_b: if has_sandwich { self.ctx.alloc_uninit(b * h_dim * 4)? } else { self.ctx.alloc(16)? },
            gate_b: self.ctx.alloc_uninit(b * d_ff * 4)?,
            up_b: self.ctx.alloc_uninit(b * d_ff * 4)?,
            mid_b: self.ctx.alloc_uninit(b * d_ff * 4)?,
        });
        Ok(())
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
            cmd.dispatch(
                self.pipes.qmm_simd_gguf.get(&self.ctx),
                (((lin.out_dim + 31) / 32) as u32, ((batch + 31) / 32) as u32, 1),
                (128, 1, 1),
                &[&lin.w, x, bias_buf, out],
                &args,
            );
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
            if batch > 32 {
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
        let args = RmsUniversalArgs {
            dim: self.spec.hidden_size as u32,
            eps,
            is_bf16: if is_bf16 { 1 } else { 0 },
            weight_offset: offset,
        };
        cmd.dispatch(self.pipes.rms_norm_batch_universal.get(&self.ctx), (batch as u32, 1, 1), (256, 1, 1), &[x, w, out], &args);
    }

    fn prefill_chunk_batched(&mut self, chunk: &[u32]) -> Result<(), String> {
        let batch = chunk.len();
        let pos_start = self.kv_len;
        if pos_start + batch > self.opts.max_seq {
            return Err("KV cache overflow".into());
        }
        self.ensure_prefill_scratch()?;
        {
            let sc = self.prefill_scratch.as_mut().unwrap();
            sc.tok_ids.as_mut_slice::<u32>(batch).copy_from_slice(chunk);
        }
        let sc = self.prefill_scratch.as_ref().unwrap();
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

        // 2. All Transformer Layers with simdgroup_half8x8 GEMM + Online FlashAttention-Metal!
        for (l, layer) in self.layers.iter().enumerate() {
            let LayerMixer::Attention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                attn_gate_proj,
                q_norm,
                k_norm,
                kv_cap,
                k_cache,
                v_cache,
                k_scales,
                v_scales,
                k_mu,
                ..
            } = &layer.mixer
            else {
                continue;
            };
            self.encode_rms_batch(
                &mut cmd,
                &sc.h_b,
                &layer.in_norm,
                layer.in_norm_bf16,
                self.spec.rms_norm_eps,
                self.spec.norm_weight_offset,
                &sc.norm_b,
                batch,
            );
            self.encode_linear_batch(&mut cmd, q_proj, &sc.norm_b, &sc.q_b, batch, false);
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
                        _p0: 0,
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

                // True Hardware-MMA simdgroup_half8x8 Online FlashAttention-Metal!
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
                // Compressed KV Batched Prefill (FP16 / Q8 / Centered-RHT-Q4 / Centered-RHT-Q2)!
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
                        _p0: 0,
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
                if self.active_kv_mode.uses_rht() && pos_start == 0 {
                    let ma = KMeanArgs {
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        batch: batch as u32,
                        start_b: if batch >= 4 { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        self.pipes.kv_init_k_mean.get(&self.ctx),
                        (self.spec.num_key_value_heads as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&sc.k_b, k_mu],
                        &ma,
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
                cmd.dispatch(
                    self.pipes.flash_attn_simd_compressed.get(&self.ctx),
                    (self.spec.num_attention_heads as u32, ((batch as u32) + 15) / 16, 1),
                    (128, 1, 1),
                    &[&sc.q_b, k_cache, k_scales, v_cache, v_scales, k_mu, &sc.attn_out_b],
                    &fc_args,
                );
            }

            if attn_gate_proj.is_some() {
                let n = q_dim * batch as u32;
                let ea = ElemArgs { n, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(self.pipes.mul_sigmoid_inplace.get(&self.ctx), ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.attn_out_b, &sc.attn_gate_b], &ea);
            }

            if let Some((ref pre_ffn, pre_bf16)) = layer.pre_ffn_norm {
                self.encode_linear_batch(&mut cmd, o_proj, &sc.attn_out_b, &sc.norm_b, batch, false);
                self.encode_rms_batch(
                    &mut cmd,
                    &sc.norm_b,
                    &layer.post_norm,
                    layer.post_norm_bf16,
                    self.spec.post_norm_eps,
                    self.spec.norm_weight_offset,
                    &sc.sh_out_b,
                    batch,
                );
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
                self.encode_rms_batch(
                    &mut cmd,
                    &sc.h_b,
                    &layer.post_norm,
                    layer.post_norm_bf16,
                    self.spec.rms_norm_eps,
                    self.spec.norm_weight_offset,
                    &sc.norm_b,
                    batch,
                );
            }

            if let LayerFfn::Dense { gate, up, down: Some(down_ref), .. } = &layer.ffn {
                self.encode_linear_batch(&mut cmd, gate, &sc.norm_b, &sc.gate_b, batch, false);
                self.encode_linear_batch(&mut cmd, up, &sc.norm_b, &sc.up_b, batch, false);
                let n_ff = (gate.out_dim * batch) as u32;
                let e_args = ElemArgs { n: n_ff, _p0: 0, _p1: 0, _p2: 0 };
                let act_pipe = if self.spec.use_geglu { self.pipes.geglu_mul.get(&self.ctx) } else { self.pipes.silu_mul.get(&self.ctx) };
                cmd.dispatch(act_pipe, ((n_ff + 255) / 256, 1, 1), (256, 1, 1), &[&sc.gate_b, &sc.up_b, &sc.mid_b], &e_args);
                if let Some((ref post_ffn, post_bf16)) = layer.post_ffn_norm {
                    self.encode_linear_batch(&mut cmd, down_ref, &sc.mid_b, &sc.norm_b, batch, false);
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
                    self.encode_linear_batch(&mut cmd, down_ref, &sc.mid_b, &sc.h_b, batch, true);
                }
            }
        }

        // 3. Extract last token's hidden state -> `self.h` and run final RMSNorm -> `self.norm_out`!
        let cp_args = CopyRowArgs { dim: h_dim, src_row: (batch - 1) as u32, _p0: 0, _p1: 0 };
        cmd.dispatch(self.pipes.copy_row_f32.get(&self.ctx), ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &self.h], &cp_args);
        self.encode_rms(
            &mut cmd,
            &self.h,
            &self.final_norm,
            self.final_norm_bf16,
            self.spec.rms_norm_eps,
            self.spec.final_norm_offset,
            &self.norm_out,
        );
        cmd.commit_and_wait()?;
        self.kv_len += batch;
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() >= 4 && self.can_batch_prefill() {
            let chunk_sz = self.prefill_chunk_size();
            for chunk in tokens.chunks(chunk_sz) {
                if chunk.len() >= 4 {
                    self.prefill_chunk_batched(chunk)?;
                } else {
                    for &tok in chunk {
                        if self.kv_len >= self.opts.max_seq {
                            return Err("KV cache overflow".into());
                        }
                        self.forward_one(tok, self.kv_len, 0)?;
                        self.kv_len += 1;
                    }
                }
            }
            return Ok(());
        }
        if self.is_streaming_arena() {
            for &tok in tokens {
                if self.kv_len >= self.opts.max_seq {
                    return Err("KV cache overflow".into());
                }
                self.forward_one(tok, self.kv_len, 0)?;
                self.kv_len += 1;
            }
            return Ok(());
        }
        for chunk in tokens.chunks(16) {
            let mut cmd = self.ctx.begin_cmd()?;
            for &tok in chunk {
                if self.kv_len >= self.opts.max_seq {
                    return Err("KV cache overflow".into());
                }
                self.encode_backbone(&mut cmd, tok, self.kv_len);
                self.kv_len += 1;
            }
            cmd.commit_and_wait()?;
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
        self.kv_len += 1;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    /// Evaluate exact `lm_head` ONLY on `allowed_ids` when MLX Q4 g=64 (Layer 1 x Layer 3 co-design!).
    /// Returns `Some(sparse_logits)` on fast-path or `None` if caller should use `current_full_logits()`.
    pub fn try_current_sparse_logits(&mut self, allowed_ids: &[u32]) -> Result<Option<&[f32]>, String> {
        let n = allowed_ids.len();
        if n == 0 || n > 16384 {
            return Ok(None);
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
        self.kv_len += 1;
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
        self.reset_state();
        let mut total_nll = 0.0f64;
        let n = tokens.len() - 1;
        for i in 0..n {
            self.forward_one(tokens[i], self.kv_len, 2)?;
            self.kv_len += 1;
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
        cfg: SearchConfig,
    ) -> Result<(Vec<u32>, ConstrainedStats), String> {
        let t0 = Instant::now();
        self.reset_state();
        self.prefill(prompt_tokens)?;
        let prompt_len = self.kv_len;

        let mut ctrl = SearchController::new(vm, self.spec.vocab_size, cfg);
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut forward_calls = 0usize;
        let burst_tokens = 0usize;
        let mut backtracks = 0usize;

        while generated.len() < max_tokens {
            let n_sparse = ctrl.prepare_sparse_mask(trie);
            let decision = if n_sparse > 0 && n_sparse <= 4096 {
                let allowed: Vec<u32> = ctrl.current_allowed_ids().to_vec();
                if let Some(sparse_scores) = self.try_current_sparse_logits(&allowed)? {
                    let owned = sparse_scores.to_vec();
                    ctrl.step_sparse_head(&owned, trie)
                } else {
                    let logits = self.current_full_logits()?.to_vec();
                    ctrl.step_logits(&logits, trie)
                }
            } else {
                let logits = self.current_full_logits()?.to_vec();
                ctrl.step_logits(&logits, trie)
            };

            match decision {
                StepDecision::Emit { token_id, .. } => {
                    generated.push(token_id);
                    self.forward_one(token_id, self.kv_len, 0)?;
                    self.kv_len += 1;
                    forward_calls += 1;
                }
                StepDecision::Backtrack {
                    rewind_to_step,
                    next_token_id,
                    ..
                } => {
                    backtracks += 1;
                    generated.truncate(rewind_to_step);
                    self.kv_rewind(prompt_len + rewind_to_step);
                    generated.push(next_token_id);
                    self.forward_one(next_token_id, self.kv_len, 0)?;
                    self.kv_len += 1;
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
                burst_tokens,
                backtracks,
                complete: ctrl.vm.is_complete(),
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
    ) -> Result<(Vec<u32>, usize), String> {
        let base_kv = self.kv_len;
        let mut ctrl = SearchController::new(vm, self.spec.vocab_size, SearchConfig::default());
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut backtracks = 0usize;

        while generated.len() < max_tokens {
            if ctrl.vm.is_complete() {
                break;
            }
            let logits = self.current_full_logits()?.to_vec();
            match ctrl.step_logits(&logits, trie) {
                StepDecision::Emit { token_id, .. } => {
                    generated.push(token_id);
                    self.forward_one(token_id, self.kv_len, 0)?;
                    self.kv_len += 1;
                }
                StepDecision::Backtrack {
                    rewind_to_step,
                    next_token_id,
                    ..
                } => {
                    backtracks += 1;
                    generated.truncate(rewind_to_step);
                    self.kv_rewind(base_kv + rewind_to_step);
                    generated.push(next_token_id);
                    self.forward_one(next_token_id, self.kv_len, 0)?;
                    self.kv_len += 1;
                }
                StepDecision::Finish { .. } | StepDecision::Failed { .. } => break,
            }
        }
        Ok((generated, backtracks))
    }
}
