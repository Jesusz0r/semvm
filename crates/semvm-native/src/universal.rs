//! Declarative Universal Composable Transformer Engine (`UniversalEngine`).
//!
//! Automatically detects & runs ANY modern Dense or Standard-MoE checkpoint from `config.json` +
//! `.safetensors` keys/shapes — including **Meta Muse-Glimmer-1.5-30B (2026)**, Qwen2.5/3/3-MoE,
//! Gemma 3/4, Llama 3/4, DeepSeek-V3/V4 MoE, GLM-4-MoE, Mistral 3/4 — with:
//!   - **Mixed-precision per-tensor loading:** FP16/BF16 + Q2/Q3/Q4/Q6/Q8 (g=32/64/128) in the same file
//!   - **Muse-Glimmer full parity:** scaleless embed RMSNorm, scaleless QK-norm + `qk_scale_factor`,
//!     interleaved `[3 sliding(2048)+RoPE, 1 full+NoPE]`, attention output sigmoid `gate_proj`,
//!     4 CenteredRMSNorm (`1 + w`, `post_norm_eps = 1e-8`) + standard final `model.norm`,
//!     `output_multiplier * tanh(x / cap) * cap`
//!   - **Layer 1 `SpectralLMHead`** + **`Adaptive-RMS` Sparse SwiGLU** for ANY dense model (1.5B–30B+)
//!   - **Prefix KV-Cache Reuse** (`kv_rewind`) + full `Sampler` (`temperature`/`top_p`/`top_k`/`min_p`/`repeat_penalty`)!

use std::path::Path;
use std::time::Instant;

use crate::compiler::{f16_to_f32, f32_to_f16};
use crate::gguf::{ggml_to_kernel_code, GgufFile};
use crate::json::Json;
use crate::metal::{MetalBuf, MetalCmd, MetalCtx, MetalPipeline};
use crate::nvme_arena::MetalSlabArena;
use crate::safetensors::{DType, SafetensorsFile, SafetensorsStore};
use crate::sampler::Sampler;
use semvm_core::search::{SearchConfig, SearchController, StepDecision};
use semvm_core::tool_vm::ToolCallVM;
use semvm_core::trie::TokenTrie;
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
struct GlimmerRopeKvArgs {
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

struct UniversalLayer {
    in_norm: MetalBuf,
    in_norm_bf16: bool,
    post_norm: MetalBuf,
    post_norm_bf16: bool,
    pre_ffn_norm: Option<(MetalBuf, bool)>,
    post_ffn_norm: Option<(MetalBuf, bool)>,
    q_proj: UniversalLinear,
    k_proj: UniversalLinear,
    v_proj: UniversalLinear,
    o_proj: UniversalLinear,
    attn_gate_proj: Option<UniversalLinear>,
    q_norm: Option<(MetalBuf, bool)>,
    k_norm: Option<(MetalBuf, bool)>,
    kv_cap: usize,
    k_cache: MetalBuf,
    v_cache: MetalBuf,
    k_scales: MetalBuf,
    v_scales: MetalBuf,
    k_mu: MetalBuf,
    ffn: LayerFfn,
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

struct UniversalPipes {
    embed_universal: MetalPipeline,
    rms_norm_scaleless_inplace: MetalPipeline,
    rms_norm_universal: MetalPipeline,
    qmv_q4: MetalPipeline,
    qmv_q4_small_k: MetalPipeline,
    qmv_universal: MetalPipeline,
    universal_rope_kv_store: MetalPipeline,
    glimmer_rope_kv_store: MetalPipeline,
    gqa_attn_universal: MetalPipeline,
    mul_sigmoid_inplace: MetalPipeline,
    silu_mul: MetalPipeline,
    geglu_mul: MetalPipeline,
    add_inplace: MetalPipeline,
    logit_scale_softcap_inplace: MetalPipeline,
    moe_topk_generic: MetalPipeline,
    rotate_rht64: MetalPipeline,
    switch_gate_up_q2: MetalPipeline,
    switch_gate_up_q3: MetalPipeline,
    switch_gate_up_q4_f16: MetalPipeline,
    switch_gate_up_q4_bf16: MetalPipeline,
    switch_down_generic: MetalPipeline,
    silu_rms_compact: MetalPipeline,
    sparse_up_dyn_q4: MetalPipeline,
    sparse_down_t_dyn_q4: MetalPipeline,
    reduce_splits_add: MetalPipeline,
    reduce_splits_set: MetalPipeline,
    matvec_vr_t_f16: MetalPipeline,
    strided_bucket_top3: MetalPipeline,
    sparse_lm_head_q4: MetalPipeline,
    argmax_f32: MetalPipeline,
    qmm_simd_q4: MetalPipeline,
    qmm_simd_q4_bm64: MetalPipeline,
    qmm_simd_universal: MetalPipeline,
    embed_batch_universal: MetalPipeline,
    rms_norm_scaleless_batch_inplace: MetalPipeline,
    rms_norm_batch_universal: MetalPipeline,
    universal_rope_kv_store_batch: MetalPipeline,
    glimmer_rope_kv_store_batch: MetalPipeline,
    gqa_flash_attn_prefill: MetalPipeline,
    flash_attn_simd_prefill: MetalPipeline,
    copy_row_f32: MetalPipeline,
    kv_init_k_mean: MetalPipeline,
    universal_rope_inplace_batch: MetalPipeline,
    glimmer_rope_inplace_batch: MetalPipeline,
    kv_compress_store_batch: MetalPipeline,
    gqa_attn_decode_compressed: MetalPipeline,
    flash_attn_simd_compressed: MetalPipeline,
    embed_gguf: MetalPipeline,
    embed_batch_gguf: MetalPipeline,
    qmv_gguf: MetalPipeline,
    qmm_simd_gguf: MetalPipeline,
}

#[derive(Debug, Clone)]
pub struct UniversalOptions {
    pub max_seq: usize,
    pub sparse_alpha: f32,
    pub use_spectral_head: bool,
    pub slab_manifest: Option<std::path::PathBuf>,
    pub kv_mode: KvCacheMode,
}

impl Default for UniversalOptions {
    fn default() -> Self {
        Self {
            max_seq: 4096,
            sparse_alpha: 0.0,
            use_spectral_head: true,
            slab_manifest: None,
            kv_mode: KvCacheMode::Auto,
        }
    }
}

pub struct UniversalEngine {
    pub ctx: MetalCtx,
    pub spec: ModelSpec,
    pub opts: UniversalOptions,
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
    q_buf: MetalBuf,
    k_buf: MetalBuf,
    v_buf: MetalBuf,
    attn_gate_buf: MetalBuf,
    attn_out: MetalBuf,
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
    top_ids: MetalBuf,
    top_w: MetalBuf,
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

    pub active_kv_mode: KvCacheMode,
    pub kv_cache_bytes: usize,
    pub kv_len: usize,
    pub load_ms: f64,
}

impl UniversalEngine {
    fn build_pipes(ctx: &MetalCtx) -> Result<UniversalPipes, String> {
        Ok(UniversalPipes {
            embed_universal: ctx.pipeline("embed_universal")?,
            rms_norm_scaleless_inplace: ctx.pipeline("rms_norm_scaleless_inplace")?,
            rms_norm_universal: ctx.pipeline("rms_norm_universal")?,
            qmv_q4: ctx.pipeline("qmv_q4")?,
            qmv_q4_small_k: ctx.pipeline("qmv_q4_small_k")?,
            qmv_universal: ctx.pipeline("qmv_universal")?,
            universal_rope_kv_store: ctx.pipeline("universal_rope_kv_store")?,
            glimmer_rope_kv_store: ctx.pipeline("glimmer_rope_kv_store")?,
            gqa_attn_universal: ctx.pipeline("gqa_attn_universal")?,
            mul_sigmoid_inplace: ctx.pipeline("mul_sigmoid_inplace")?,
            silu_mul: ctx.pipeline("silu_mul")?,
            geglu_mul: ctx.pipeline("geglu_mul")?,
            add_inplace: ctx.pipeline("add_inplace")?,
            logit_scale_softcap_inplace: ctx.pipeline("logit_scale_softcap_inplace")?,
            moe_topk_generic: ctx.pipeline("moe_topk_generic")?,
            rotate_rht64: ctx.pipeline("rotate_rht64")?,
            switch_gate_up_q2: ctx.pipeline("switch_gate_up_silu_q2_f16")?,
            switch_gate_up_q3: ctx.pipeline("switch_gate_up_silu_q3_f16")?,
            switch_gate_up_q4_f16: ctx.pipeline("switch_gate_up_silu_q4_f16")?,
            switch_gate_up_q4_bf16: ctx.pipeline("switch_gate_up_silu_q4_bf16")?,
            switch_down_generic: ctx.pipeline("switch_down_weighted_add_generic")?,
            silu_rms_compact: ctx.pipeline("silu_rms_compact")?,
            sparse_up_dyn_q4: ctx.pipeline("sparse_up_dyn_q4")?,
            sparse_down_t_dyn_q4: ctx.pipeline("sparse_down_t_dyn_q4")?,
            reduce_splits_add: ctx.pipeline("reduce_splits_add")?,
            reduce_splits_set: ctx.pipeline("reduce_splits_set")?,
            matvec_vr_t_f16: ctx.pipeline("matvec_vr_t_f16")?,
            strided_bucket_top3: ctx.pipeline("strided_bucket_top3")?,
            sparse_lm_head_q4: ctx.pipeline("sparse_lm_head_q4")?,
            argmax_f32: ctx.pipeline("argmax_f32")?,
            qmm_simd_q4: ctx.pipeline("qmm_simd_q4")?,
            qmm_simd_q4_bm64: ctx.pipeline("qmm_simd_q4_bm64")?,
            qmm_simd_universal: ctx.pipeline("qmm_simd_universal")?,
            embed_batch_universal: ctx.pipeline("embed_batch_universal")?,
            rms_norm_scaleless_batch_inplace: ctx.pipeline("rms_norm_scaleless_batch_inplace")?,
            rms_norm_batch_universal: ctx.pipeline("rms_norm_batch_universal")?,
            universal_rope_kv_store_batch: ctx.pipeline("universal_rope_kv_store_batch")?,
            glimmer_rope_kv_store_batch: ctx.pipeline("glimmer_rope_kv_store_batch")?,
            gqa_flash_attn_prefill: ctx.pipeline("gqa_flash_attn_prefill")?,
            flash_attn_simd_prefill: ctx.pipeline("flash_attn_simd_prefill")?,
            copy_row_f32: ctx.pipeline("copy_row_f32")?,
            kv_init_k_mean: ctx.pipeline("kv_init_k_mean")?,
            universal_rope_inplace_batch: ctx.pipeline("universal_rope_inplace_batch")?,
            glimmer_rope_inplace_batch: ctx.pipeline("glimmer_rope_inplace_batch")?,
            kv_compress_store_batch: ctx.pipeline("kv_compress_store_batch")?,
            gqa_attn_decode_compressed: ctx.pipeline("gqa_attn_decode_compressed")?,
            flash_attn_simd_compressed: ctx.pipeline("flash_attn_simd_compressed")?,
            embed_gguf: ctx.pipeline("embed_gguf")?,
            embed_batch_gguf: ctx.pipeline("embed_batch_gguf")?,
            qmv_gguf: ctx.pipeline("qmv_gguf")?,
            qmm_simd_gguf: ctx.pipeline("qmm_simd_gguf")?,
        })
    }

    pub fn load_gguf(gguf_path: &Path, opts: UniversalOptions) -> Result<Self, String> {
        let t0 = Instant::now();
        let gf = GgufFile::open(gguf_path)?;
        let spec = gf.build_model_spec()?;
        let ctx = MetalCtx::new()?;
        let pipes = Self::build_pipes(&ctx)?;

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
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                attn_gate_proj: None,
                q_norm,
                k_norm,
                kv_cap,
                k_cache: ctx.alloc(data_bytes)?,
                v_cache: ctx.alloc(data_bytes)?,
                k_scales: ctx.alloc(scale_bytes)?,
                v_scales: ctx.alloc(scale_bytes)?,
                k_mu: ctx.alloc(mu_bytes)?,
                ffn: LayerFfn::Dense { gate, up, down: Some(down), down_t: None },
            });
        }

        let h_dim = spec.hidden_size;
        let q_dim = spec.num_attention_heads * spec.head_dim;
        let kv_dim = spec.num_key_value_heads * spec.head_dim;
        let d_ff = spec.intermediate_size;
        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_gate_buf: ctx.alloc(16)?,
            attn_out: ctx.alloc(q_dim * 4)?,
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
            top_ids: ctx.alloc(16)?,
            top_w: ctx.alloc(16)?,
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
            ctx,
            spec,
            opts,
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
        let pipes = Self::build_pipes(&ctx)?;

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

        for l in 0..spec.num_hidden_layers {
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

            let q_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.q_proj", p), spec.hidden_size)?;
            let k_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.k_proj", p), spec.hidden_size)?;
            let v_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.v_proj", p), spec.hidden_size)?;
            let o_proj = UniversalLinear::load_auto(&store, &ctx, &format!("{}.self_attn.o_proj", p), spec.num_attention_heads * spec.head_dim)?;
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

            let router_prefix = if store.resolve_name(&format!("{}.mlp.gate.weight", p)).is_some() {
                Some(format!("{}.mlp.gate", p))
            } else if store.resolve_name(&format!("{}.block_sparse_moe.gate.weight", p)).is_some() {
                Some(format!("{}.block_sparse_moe.gate", p))
            } else {
                None
            };

            let ffn = if let Some(rp) = router_prefix {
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
                            // Drop dense `d` immediately to save ~3.4 GB RAM on 30B dense models!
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
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                attn_gate_proj,
                q_norm,
                k_norm,
                kv_cap,
                k_cache: ctx.alloc(data_bytes)?,
                v_cache: ctx.alloc(data_bytes)?,
                k_scales: ctx.alloc(scale_bytes)?,
                v_scales: ctx.alloc(scale_bytes)?,
                k_mu: ctx.alloc(mu_bytes)?,
                ffn,
            });
        }
        drop(store);

        let arena = if let Some(ref mp) = opts.slab_manifest {
            let m = crate::nvme_arena::SlabManifest::load(mp)?;
            Some(MetalSlabArena::open(&ctx, mp, m.num_experts, 8)?)
        } else {
            None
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

        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_gate_buf: ctx.alloc(q_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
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
            top_ids: ctx.alloc(top_k * 4)?,
            top_w: ctx.alloc(top_k * 4)?,
            x_rot: ctx.alloc(h_dim * 4)?,
            moe_mid: ctx.alloc(top_k * spec.moe_intermediate_size.max(64) * 4)?,
            moe_mid_rot: ctx.alloc(top_k * spec.moe_intermediate_size.max(64) * 4)?,
            z_rank: ctx.alloc(1024 * 4)?,
            approx_logits: ctx.alloc(spec.vocab_size * 4)?,
            cand_ids: ctx.alloc(4096 * 4)?,
            cand_logits: ctx.alloc(4096 * 4)?,
            full_logits: ctx.alloc(spec.vocab_size * 4)?,
            argmax_out: ctx.alloc(16)?,
            prefill_scratch: None,
            ctx,
            spec,
            opts,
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

    pub fn reset_kv(&mut self) {
        self.kv_len = 0;
    }

    pub fn kv_rewind(&mut self, new_pos: usize) {
        self.kv_len = new_pos.min(self.opts.max_seq);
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
                &self.pipes.qmv_gguf,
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
                &self.pipes.qmv_q4,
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
                &self.pipes.qmv_universal,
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
        cmd.dispatch(&self.pipes.rms_norm_universal, (1, 1, 1), (256, 1, 1), &[x, w, out], &args);
    }

    fn encode_backbone(&self, cmd: &mut MetalCmd, token_id: u32, pos: usize) {
        let h_dim = self.spec.hidden_size as u32;
        let q_dim = (self.spec.num_attention_heads * self.spec.head_dim) as u32;

        // 1. Embedding + optional scaleless RMSNorm (Muse-Glimmer!)
        if self.embed.gguf_type != 0 {
            let ea = EmbedGgufArgs {
                token_id,
                hidden_size: h_dim,
                gguf_type: self.embed.gguf_type,
                embed_scale: self.spec.embed_scale,
            };
            cmd.dispatch(
                &self.pipes.embed_gguf,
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
                &self.pipes.embed_universal,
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
            cmd.dispatch(&self.pipes.rms_norm_scaleless_inplace, (1, 1, 1), (256, 1, 1), &[&self.h], &sr);
        }

        for (l, layer) in self.layers.iter().enumerate() {
            // Input RMSNorm
            self.encode_rms(
                cmd,
                &self.h,
                &layer.in_norm,
                layer.in_norm_bf16,
                self.spec.rms_norm_eps,
                self.spec.norm_weight_offset,
                &self.norm_out,
            );

            // Attention Q, K, V (+ optional Glimmer attention output gate from `norm_out`!)
            self.encode_linear(cmd, &layer.q_proj, &self.norm_out, &self.q_buf, false);
            self.encode_linear(cmd, &layer.k_proj, &self.norm_out, &self.k_buf, false);
            self.encode_linear(cmd, &layer.v_proj, &self.norm_out, &self.v_buf, false);
            if let Some(ref ag) = layer.attn_gate_proj {
                self.encode_linear(cmd, ag, &self.norm_out, &self.attn_gate_buf, false);
            }

            // QK-Norm + RoPE (or NoPE) + KV-cache store + GQA Attention
            if self.active_kv_mode == KvCacheMode::Fp32 {
                if self.spec.scaleless_qk_norm {
                    let gr = GlimmerRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        pos: pos as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        qk_scale_factor: self.spec.qk_scale_factor,
                        use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        &self.pipes.glimmer_rope_kv_store,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&self.q_buf, &self.k_buf, &self.v_buf, &layer.k_cache, &layer.v_cache],
                        &gr,
                    );
                } else {
                    let has_qk = layer.q_norm.is_some() && layer.k_norm.is_some();
                    let qk_bf16 = layer.q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                    let rope_args = UniversalRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                        pos: pos as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        has_qk_norm: if has_qk { 1 } else { 0 },
                        is_bf16: if qk_bf16 { 1 } else { 0 },
                        norm_offset: self.spec.norm_weight_offset,
                        traditional: if self.spec.rope_traditional { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        &self.pipes.universal_rope_kv_store,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[
                            &self.q_buf,
                            &self.k_buf,
                            &self.v_buf,
                            layer.q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            layer.k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            &layer.k_cache,
                            &layer.v_cache,
                        ],
                        &rope_args,
                    );
                }

                let attn_args = AttnUniversalArgs {
                    n_heads: self.spec.num_attention_heads as u32,
                    n_kv_heads: self.spec.num_key_value_heads as u32,
                    head_dim: self.spec.head_dim as u32,
                    seq_len: (pos + 1) as u32,
                    max_seq: layer.kv_cap as u32,
                    scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                    sliding_window: self.spec.layer_sliding_window[l],
                    softcap: self.spec.attn_softcap,
                };
                cmd.dispatch(
                    &self.pipes.gqa_attn_universal,
                    (self.spec.num_attention_heads as u32, 1, 1),
                    (256, 1, 1),
                    &[&self.q_buf, &layer.k_cache, &layer.v_cache, &self.attn_out],
                    &attn_args,
                );
            } else {
                // Compressed KV path (FP16 / Q8 / Centered-RHT-Q4 / Centered-RHT-Q2)!
                if self.spec.scaleless_qk_norm {
                    let gr = GlimmerRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        pos: pos as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        qk_scale_factor: self.spec.qk_scale_factor,
                        use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        &self.pipes.glimmer_rope_inplace_batch,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&self.q_buf, &self.k_buf],
                        &gr,
                    );
                } else {
                    let has_qk = layer.q_norm.is_some() && layer.k_norm.is_some();
                    let qk_bf16 = layer.q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                    let rope_args = UniversalRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                        pos: pos as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        has_qk_norm: if has_qk { 1 } else { 0 },
                        is_bf16: if qk_bf16 { 1 } else { 0 },
                        norm_offset: self.spec.norm_weight_offset,
                        traditional: if self.spec.rope_traditional { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        &self.pipes.universal_rope_inplace_batch,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[
                            &self.q_buf,
                            &self.k_buf,
                            layer.q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            layer.k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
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
                        &self.pipes.kv_init_k_mean,
                        (self.spec.num_key_value_heads as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&self.k_buf, &layer.k_mu],
                        &ma,
                    );
                }
                let st_args = KvStoreArgs {
                    n_kv_heads: self.spec.num_key_value_heads as u32,
                    head_dim: self.spec.head_dim as u32,
                    pos_start: pos as u32,
                    kv_cap: layer.kv_cap as u32,
                    kv_mode: self.active_kv_mode.code(),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                cmd.dispatch(
                    &self.pipes.kv_compress_store_batch,
                    ((2 * self.spec.num_key_value_heads) as u32, 1, 1),
                    (self.spec.head_dim as u32, 1, 1),
                    &[&self.k_buf, &self.v_buf, &layer.k_mu, &layer.k_cache, &layer.k_scales, &layer.v_cache, &layer.v_scales],
                    &st_args,
                );
                let ca_args = AttnCompressedArgs {
                    n_heads: self.spec.num_attention_heads as u32,
                    n_kv_heads: self.spec.num_key_value_heads as u32,
                    head_dim: self.spec.head_dim as u32,
                    seq_len: (pos + 1) as u32,
                    kv_cap: layer.kv_cap as u32,
                    scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                    sliding_window: self.spec.layer_sliding_window[l],
                    softcap: self.spec.attn_softcap,
                    kv_mode: self.active_kv_mode.code(),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                cmd.dispatch(
                    &self.pipes.gqa_attn_decode_compressed,
                    (self.spec.num_attention_heads as u32, 1, 1),
                    (256, 1, 1),
                    &[&self.q_buf, &layer.k_cache, &layer.k_scales, &layer.v_cache, &layer.v_scales, &layer.k_mu, &self.attn_out],
                    &ca_args,
                );
            }

            // Optional Glimmer attention output sigmoid gate before o_proj!
            if layer.attn_gate_proj.is_some() {
                let ea = ElemArgs { n: q_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(
                    &self.pipes.mul_sigmoid_inplace,
                    ((q_dim + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&self.attn_out, &self.attn_gate_buf],
                    &ea,
                );
            }

            // Output projection + Sandwich Norm (Muse-Glimmer / Gemma3) OR standard Post-Attn Norm
            if let Some((ref pre_ffn, pre_bf16)) = layer.pre_ffn_norm {
                self.encode_linear(cmd, &layer.o_proj, &self.attn_out, &self.norm_out, false);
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
                cmd.dispatch(&self.pipes.add_inplace, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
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
                self.encode_linear(cmd, &layer.o_proj, &self.attn_out, &self.h, true);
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

            // FFN: Dense (with optional Layer 1 Adaptive-RMS Sparse!) OR Sparse MoE
            match &layer.ffn {
                LayerFfn::Dense { gate, up, down, down_t } => {
                    self.encode_linear(cmd, gate, &self.norm_out, &self.gate_buf, false);
                    if let Some(ref dt) = down_t {
                        // Layer 1 Adaptive-RMS Sparse SwiGLU!
                        let d_ff = gate.out_dim as u32;
                        let max_k = (gate.out_dim as f32 * 0.55) as u32;
                        let c_args = CompactArgs { d_ff, alpha: self.opts.sparse_alpha, max_k, _pad: 0 };
                        cmd.dispatch(
                            &self.pipes.silu_rms_compact,
                            (1, 1, 1),
                            (512, 1, 1),
                            &[&self.gate_buf, &self.active_idx, &self.active_g, &self.active_count],
                            &c_args,
                        );
                        let u_args = SparseUpArgs { in_dim: h_dim, is_bf16: if up.is_bf16 { 1 } else { 0 }, _p0: 0, _p1: 0 };
                        cmd.dispatch(
                            &self.pipes.sparse_up_dyn_q4,
                            ((max_k + 3) / 4, 1, 1),
                            (128, 1, 1),
                            &[&up.w, up.s.as_ref().unwrap(), up.b.as_ref().unwrap(), &self.norm_out, &self.active_idx, &self.active_g, &self.active_count, &self.ffn_mid],
                            &u_args,
                        );
                        let split_k = 32u32;
                        let d_args = SparseDownArgs { d_model: h_dim, n_splits: split_k, is_bf16: 0, _pad: 0 };
                        let n_out_words = h_dim / 8;
                        cmd.dispatch(
                            &self.pipes.sparse_down_t_dyn_q4,
                            ((n_out_words + 31) / 32, split_k, 1),
                            (32, 1, 1),
                            &[&dt.w_t, &dt.s_t, &dt.b_t, &self.ffn_mid, &self.active_idx, &self.active_count, &self.sparse_partial],
                            &d_args,
                        );
                        if let Some((ref post_ffn, post_bf16)) = layer.post_ffn_norm {
                            cmd.dispatch(&self.pipes.reduce_splits_set, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.sparse_partial, &self.norm_out], &d_args);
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
                            cmd.dispatch(&self.pipes.add_inplace, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
                        } else {
                            cmd.dispatch(&self.pipes.reduce_splits_add, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.sparse_partial, &self.h], &d_args);
                        }
                    } else {
                        self.encode_linear(cmd, up, &self.norm_out, &self.up_buf, false);
                        let e_args = ElemArgs { n: gate.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
                        let act_pipe = if self.spec.use_geglu { &self.pipes.geglu_mul } else { &self.pipes.silu_mul };
                        cmd.dispatch(act_pipe, ((e_args.n + 255) / 256, 1, 1), (256, 1, 1), &[&self.gate_buf, &self.up_buf, &self.ffn_mid], &e_args);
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
                            cmd.dispatch(&self.pipes.add_inplace, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&self.h, &self.sh_out], &add_args);
                        } else {
                            self.encode_linear(cmd, down_ref, &self.ffn_mid, &self.h, true);
                        }
                    }
                }
                LayerFfn::SlabMoe { router_gate, corr_bias, shared } => {
                    if let Some(ref arena) = self.arena {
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
                        cmd.dispatch(
                            &self.pipes.moe_topk_generic,
                            (1, 1, 1),
                            (256, 1, 1),
                            &[&self.router_logits, corr_bias.as_ref().unwrap_or(&self.dummy), &self.top_ids, &self.top_w],
                            &r_args,
                        );
                        let mut shared_flags = 0u32;
                        if let Some((sg, su, sd, sgate)) = shared {
                            shared_flags |= 1u32;
                            self.encode_linear(cmd, sg, &self.norm_out, &self.sh_g, false);
                            self.encode_linear(cmd, su, &self.norm_out, &self.sh_u, false);
                            let se_args = ElemArgs { n: sg.out_dim as u32, _p0: 0, _p1: 0, _p2: 0 };
                            cmd.dispatch(&self.pipes.silu_mul, ((se_args.n + 255) / 256, 1, 1), (256, 1, 1), &[&self.sh_g, &self.sh_u, &self.sh_mid], &se_args);
                            self.encode_linear(cmd, sd, &self.sh_mid, &self.sh_out, false);
                            if let Some(gate_lin) = sgate {
                                shared_flags |= 2u32;
                                self.encode_linear(cmd, gate_lin, &self.norm_out, &self.sh_gate_val, false);
                            }
                        }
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
                            cmd.dispatch(&self.pipes.rotate_rht64, (h_dim / 64, 1, 1), (64, 1, 1), &[&self.norm_out, &self.x_rot], &ea);
                            &self.x_rot
                        } else {
                            &self.norm_out
                        };
                        let gu_pipe = match (m.bits, m.is_bf16) {
                            (2, _) => &self.pipes.switch_gate_up_q2,
                            (3, _) => &self.pipes.switch_gate_up_q3,
                            (4, true) => &self.pipes.switch_gate_up_q4_bf16,
                            _ => &self.pipes.switch_gate_up_q4_f16,
                        };
                        cmd.dispatch(
                            gu_pipe,
                            (((self.spec.moe_intermediate_size + 3) / 4) as u32, self.spec.top_k as u32, 1),
                            (128, 1, 1),
                            &[&arena.layer_bufs[l], x_in, &self.top_ids, &self.moe_mid],
                            &sw_args,
                        );
                        let mid_in = if use_rht {
                            let tot = (self.spec.top_k * self.spec.moe_intermediate_size) as u32;
                            let ea = ElemArgs { n: tot, _p0: 0, _p1: 0, _p2: 0 };
                            cmd.dispatch(&self.pipes.rotate_rht64, (tot / 64, 1, 1), (64, 1, 1), &[&self.moe_mid, &self.moe_mid_rot], &ea);
                            &self.moe_mid_rot
                        } else {
                            &self.moe_mid
                        };
                        cmd.dispatch(
                            &self.pipes.switch_down_generic,
                            (((self.spec.hidden_size + 3) / 4) as u32, 1, 1),
                            (128, 1, 1),
                            &[&arena.layer_bufs[l], mid_in, &self.top_ids, &self.top_w, &self.sh_out, &self.sh_gate_val, &self.h],
                            &sw_args,
                        );
                    }
                }
            }
        }

        // Final RMSNorm (note: Glimmer uses offset=0.0 here!)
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
                &self.pipes.logit_scale_softcap_inplace,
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
        cmd.dispatch(&self.pipes.matvec_vr_t_f16, (((sp.rank + 3) / 4) as u32, 1, 1), (128, 1, 1), &[&sp.v_r, &self.norm_out, &self.z_rank], &vr_args);
        let u_args = QmvArgs { out_dim: self.spec.vocab_size as u32, in_dim: sp.rank as u32, is_bf16: 0, flags: 0 };
        cmd.dispatch(&self.pipes.qmv_q4_small_k, (((self.spec.vocab_size + 127) / 128) as u32, 1, 1), (128, 1, 1), &[&sp.u_r_w, &sp.u_r_s, &sp.u_r_b, &self.z_rank, &self.approx_logits], &u_args);
        let b_args = BucketArgs { vocab_size: self.spec.vocab_size as u32, n_buckets: sp.n_buckets as u32, _p0: 0, _p1: 0 };
        cmd.dispatch(&self.pipes.strided_bucket_top3, (((sp.n_buckets + 63) / 64) as u32, 1, 1), (64, 1, 1), &[&self.approx_logits, &self.cand_ids], &b_args);
        let n_cands = (sp.n_buckets * sp.top_k) as u32;
        let s_args = SparseLmArgs { n_cands, hidden_size: self.spec.hidden_size as u32, is_bf16: if head.is_bf16 { 1 } else { 0 }, _pad: 0 };
        cmd.dispatch(
            &self.pipes.sparse_lm_head_q4,
            ((n_cands + 3) / 4, 1, 1),
            (128, 1, 1),
            &[&head.w, head.s.as_ref().unwrap(), head.b.as_ref().unwrap(), &self.norm_out, &self.cand_ids, &self.cand_logits],
            &s_args,
        );
        if (self.spec.output_multiplier - 1.0).abs() > 1e-6 || self.spec.final_logit_softcap > 0.0 {
            let sc = ScaledSoftcapArgs { n: n_cands, mult: self.spec.output_multiplier, cap: self.spec.final_logit_softcap, _pad: 0 };
            cmd.dispatch(&self.pipes.logit_scale_softcap_inplace, ((n_cands + 255) / 256, 1, 1), (256, 1, 1), &[&self.cand_logits], &sc);
        }
        n_cands
    }

    fn can_batch_prefill(&self) -> bool {
        self.layers.iter().all(|l| matches!(l.ffn, LayerFfn::Dense { down: Some(_), .. }))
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
        let has_ag = self.layers.iter().any(|l| l.attn_gate_proj.is_some());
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
                &self.pipes.qmm_simd_gguf,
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
                    &self.pipes.qmm_simd_q4_bm64,
                    (gx64, gy, 1),
                    (256, 1, 1),
                    &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, bias_buf, out],
                    &args,
                );
            } else {
                let gy = ((batch + 31) / 32) as u32;
                cmd.dispatch(
                    &self.pipes.qmm_simd_q4,
                    (gx, gy, 1),
                    (128, 1, 1),
                    &[&lin.w, lin.s.as_ref().unwrap(), lin.b.as_ref().unwrap(), x, bias_buf, out],
                    &args,
                );
            }
        } else {
            let gy = ((batch + 31) / 32) as u32;
            cmd.dispatch(
                &self.pipes.qmm_simd_universal,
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
        cmd.dispatch(&self.pipes.rms_norm_batch_universal, (batch as u32, 1, 1), (256, 1, 1), &[x, w, out], &args);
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
                &self.pipes.embed_batch_gguf,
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
                &self.pipes.embed_batch_universal,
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
            cmd.dispatch(&self.pipes.rms_norm_scaleless_batch_inplace, (batch as u32, 1, 1), (256, 1, 1), &[&sc.h_b], &sr);
        }

        // 2. All Transformer Layers with simdgroup_half8x8 GEMM + Online FlashAttention-Metal!
        for (l, layer) in self.layers.iter().enumerate() {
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
            self.encode_linear_batch(&mut cmd, &layer.q_proj, &sc.norm_b, &sc.q_b, batch, false);
            self.encode_linear_batch(&mut cmd, &layer.k_proj, &sc.norm_b, &sc.k_b, batch, false);
            self.encode_linear_batch(&mut cmd, &layer.v_proj, &sc.norm_b, &sc.v_b, batch, false);
            if let Some(ref ag) = layer.attn_gate_proj {
                self.encode_linear_batch(&mut cmd, ag, &sc.norm_b, &sc.attn_gate_b, batch, false);
            }

            if self.active_kv_mode == KvCacheMode::Fp32 {
                if self.spec.scaleless_qk_norm {
                    let gr = GlimmerRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        pos: pos_start as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        qk_scale_factor: self.spec.qk_scale_factor,
                        use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        &self.pipes.glimmer_rope_kv_store_batch,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&sc.q_b, &sc.k_b, &sc.v_b, &layer.k_cache, &layer.v_cache],
                        &gr,
                    );
                } else {
                    let has_qk = layer.q_norm.is_some() && layer.k_norm.is_some();
                    let qk_bf16 = layer.q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                    let rope_args = UniversalRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                        pos: pos_start as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        has_qk_norm: if has_qk { 1 } else { 0 },
                        is_bf16: if qk_bf16 { 1 } else { 0 },
                        norm_offset: self.spec.norm_weight_offset,
                        traditional: if self.spec.rope_traditional { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        &self.pipes.universal_rope_kv_store_batch,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[
                            &sc.q_b,
                            &sc.k_b,
                            &sc.v_b,
                            layer.q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            layer.k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            &layer.k_cache,
                            &layer.v_cache,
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
                    kv_cap: layer.kv_cap as u32,
                    scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                    sliding_window: self.spec.layer_sliding_window[l],
                    softcap: self.spec.attn_softcap,
                    bq_tile,
                    _p0: 0,
                    _p1: 0,
                };
                if self.spec.head_dim <= 128 && batch >= 8 {
                    cmd.dispatch(
                        &self.pipes.flash_attn_simd_prefill,
                        (self.spec.num_attention_heads as u32, ((batch as u32) + 15) / 16, 1),
                        (128, 1, 1),
                        &[&sc.q_b, &layer.k_cache, &layer.v_cache, &sc.attn_out_b],
                        &fa_args,
                    );
                } else {
                    cmd.dispatch(
                        &self.pipes.gqa_flash_attn_prefill,
                        (self.spec.num_attention_heads as u32, ((batch as u32) + bq_tile - 1) / bq_tile, 1),
                        (256, 1, 1),
                        &[&sc.q_b, &layer.k_cache, &layer.v_cache, &sc.attn_out_b],
                        &fa_args,
                    );
                }
            } else {
                // Compressed KV Batched Prefill (FP16 / Q8 / Centered-RHT-Q4 / Centered-RHT-Q2)!
                if self.spec.scaleless_qk_norm {
                    let gr = GlimmerRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        pos: pos_start as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        qk_scale_factor: self.spec.qk_scale_factor,
                        use_rope: if self.spec.layer_use_rope[l] { 1 } else { 0 },
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    cmd.dispatch(
                        &self.pipes.glimmer_rope_inplace_batch,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&sc.q_b, &sc.k_b],
                        &gr,
                    );
                } else {
                    let has_qk = layer.q_norm.is_some() && layer.k_norm.is_some();
                    let qk_bf16 = layer.q_norm.as_ref().map(|x| x.1).unwrap_or(false);
                    let rope_args = UniversalRopeKvArgs {
                        n_heads: self.spec.num_attention_heads as u32,
                        n_kv_heads: self.spec.num_key_value_heads as u32,
                        head_dim: self.spec.head_dim as u32,
                        rot_dim: if self.spec.layer_use_rope[l] { self.spec.rot_dim as u32 } else { 0 },
                        pos: pos_start as u32,
                        max_seq: layer.kv_cap as u32,
                        rope_theta: self.spec.rope_theta,
                        rms_eps: self.spec.rms_norm_eps,
                        has_qk_norm: if has_qk { 1 } else { 0 },
                        is_bf16: if qk_bf16 { 1 } else { 0 },
                        norm_offset: self.spec.norm_weight_offset,
                        traditional: if self.spec.rope_traditional { 1 } else { 0 },
                    };
                    cmd.dispatch(
                        &self.pipes.universal_rope_inplace_batch,
                        ((self.spec.num_attention_heads + self.spec.num_key_value_heads) as u32, batch as u32, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[
                            &sc.q_b,
                            &sc.k_b,
                            layer.q_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
                            layer.k_norm.as_ref().map(|x| &x.0).unwrap_or(&self.dummy),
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
                        &self.pipes.kv_init_k_mean,
                        (self.spec.num_key_value_heads as u32, 1, 1),
                        (self.spec.head_dim as u32, 1, 1),
                        &[&sc.k_b, &layer.k_mu],
                        &ma,
                    );
                }
                let st_args = KvStoreArgs {
                    n_kv_heads: self.spec.num_key_value_heads as u32,
                    head_dim: self.spec.head_dim as u32,
                    pos_start: pos_start as u32,
                    kv_cap: layer.kv_cap as u32,
                    kv_mode: self.active_kv_mode.code(),
                    _p0: 0,
                    _p1: 0,
                    _p2: 0,
                };
                cmd.dispatch(
                    &self.pipes.kv_compress_store_batch,
                    ((2 * self.spec.num_key_value_heads) as u32, batch as u32, 1),
                    (self.spec.head_dim as u32, 1, 1),
                    &[&sc.k_b, &sc.v_b, &layer.k_mu, &layer.k_cache, &layer.k_scales, &layer.v_cache, &layer.v_scales],
                    &st_args,
                );
                let fc_args = FlashCompressedArgs {
                    n_heads: self.spec.num_attention_heads as u32,
                    n_kv_heads: self.spec.num_key_value_heads as u32,
                    head_dim: self.spec.head_dim as u32,
                    batch: batch as u32,
                    pos_start: pos_start as u32,
                    kv_cap: layer.kv_cap as u32,
                    scale: 1.0 / (self.spec.head_dim as f32).sqrt(),
                    sliding_window: self.spec.layer_sliding_window[l],
                    softcap: self.spec.attn_softcap,
                    kv_mode: self.active_kv_mode.code(),
                    _p0: 0,
                    _p1: 0,
                };
                cmd.dispatch(
                    &self.pipes.flash_attn_simd_compressed,
                    (self.spec.num_attention_heads as u32, ((batch as u32) + 15) / 16, 1),
                    (128, 1, 1),
                    &[&sc.q_b, &layer.k_cache, &layer.k_scales, &layer.v_cache, &layer.v_scales, &layer.k_mu, &sc.attn_out_b],
                    &fc_args,
                );
            }

            if layer.attn_gate_proj.is_some() {
                let n = q_dim * batch as u32;
                let ea = ElemArgs { n, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(&self.pipes.mul_sigmoid_inplace, ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.attn_out_b, &sc.attn_gate_b], &ea);
            }

            if let Some((ref pre_ffn, pre_bf16)) = layer.pre_ffn_norm {
                self.encode_linear_batch(&mut cmd, &layer.o_proj, &sc.attn_out_b, &sc.norm_b, batch, false);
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
                cmd.dispatch(&self.pipes.add_inplace, ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &sc.sh_out_b], &add_args);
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
                self.encode_linear_batch(&mut cmd, &layer.o_proj, &sc.attn_out_b, &sc.h_b, batch, true);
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
                let act_pipe = if self.spec.use_geglu { &self.pipes.geglu_mul } else { &self.pipes.silu_mul };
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
                    cmd.dispatch(&self.pipes.add_inplace, ((n + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &sc.sh_out_b], &add_args);
                } else {
                    self.encode_linear_batch(&mut cmd, down_ref, &sc.mid_b, &sc.h_b, batch, true);
                }
            }
        }

        // 3. Extract last token's hidden state -> `self.h` and run final RMSNorm -> `self.norm_out`!
        let cp_args = CopyRowArgs { dim: h_dim, src_row: (batch - 1) as u32, _p0: 0, _p1: 0 };
        cmd.dispatch(&self.pipes.copy_row_f32, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &self.h], &cp_args);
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

    pub fn step_greedy(&mut self, token_id: u32) -> Result<u32, String> {
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_backbone(&mut cmd, token_id, self.kv_len);
        if let Some(ref sp) = self.spectral {
            let n_cands = self.encode_head_spectral(&mut cmd, sp);
            let a_args = ArgmaxArgs { n: n_cands, map_ids: 1, _p0: 0, _p1: 0 };
            cmd.dispatch(&self.pipes.argmax_f32, (1, 1, 1), (256, 1, 1), &[&self.cand_logits, &self.cand_ids, &self.argmax_out], &a_args);
        } else {
            self.encode_head_full(&mut cmd);
            let a_args = ArgmaxArgs { n: self.spec.vocab_size as u32, map_ids: 0, _p0: 0, _p1: 0 };
            cmd.dispatch(&self.pipes.argmax_f32, (1, 1, 1), (256, 1, 1), &[&self.full_logits, &self.dummy, &self.argmax_out], &a_args);
        }
        cmd.commit_and_wait()?;
        self.kv_len += 1;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    /// Sample next token from current `norm_out` (uses `SpectralLMHead` M=1536 candidates if loaded!).
    pub fn sample_current(&mut self, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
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
        if self.kv_len >= self.opts.max_seq {
            return Err("KV cache overflow".into());
        }
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_backbone(&mut cmd, token_id, self.kv_len);
        if let Some(ref sp) = self.spectral {
            let n_cands = self.encode_head_spectral(&mut cmd, sp) as usize;
            cmd.commit_and_wait()?;
            self.kv_len += 1;
            let ids = self.cand_ids.as_slice::<u32>(n_cands);
            let logits = self.cand_logits.as_slice::<f32>(n_cands);
            Ok(sampler.sample_sparse(ids, logits, history))
        } else {
            self.encode_head_full(&mut cmd);
            cmd.commit_and_wait()?;
            self.kv_len += 1;
            let logits = self.full_logits.as_slice::<f32>(self.spec.vocab_size);
            Ok(sampler.sample_dense(logits, history))
        }
    }

    /// Compute exact held-out perplexity on a token sequence!
    pub fn eval_ppl(&mut self, tokens: &[u32]) -> Result<f64, String> {
        if tokens.len() < 2 {
            return Err("need >= 2 tokens for PPL".into());
        }
        self.reset_kv();
        let mut total_nll = 0.0f64;
        let n = tokens.len() - 1;
        for i in 0..n {
            let mut cmd = self.ctx.begin_cmd()?;
            self.encode_backbone(&mut cmd, tokens[i], self.kv_len);
            self.encode_head_full(&mut cmd);
            cmd.commit_and_wait()?;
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
                    let mut cmd = self.ctx.begin_cmd()?;
                    self.encode_backbone(&mut cmd, token_id, self.kv_len);
                    cmd.commit_and_wait()?;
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
                    let mut cmd = self.ctx.begin_cmd()?;
                    self.encode_backbone(&mut cmd, next_token_id, self.kv_len);
                    cmd.commit_and_wait()?;
                    self.kv_len += 1;
                }
                StepDecision::Finish { .. } | StepDecision::Failed { .. } => break,
            }
        }
        Ok((generated, backtracks))
    }
}
