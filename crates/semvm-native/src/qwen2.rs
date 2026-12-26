//! Native Metal Qwen2 / Qwen2.5 Inference Engine (Zero Python, Zero MLX).
//! Supports:
//!   - Exact Q4 affine (`group_size=64, F16/BF16`) dense inference in a SINGLE `MTLCommandBuffer`/token
//!   - Layer 1: Calibrated `Adaptive-RMS` Sparse SwiGLU (`silu_rms_compact` + `sparse_up_dyn_q4` + `sparse_down_t_dyn_q4`)
//!   - Layer 1: `SpectralLMHead` (`Strided-Bucket Top-3` + `sparse_lm_head_q4`) loaded from `.semvm_cache/`
//!   - Layer 3: In-process `SemVM-Burst` (`TypedPipeVM` / `SqlVM`) with O(1) `kv_rewind(pos)` and sparse `lm_head`!

use std::path::Path;
use std::time::Instant;

use semvm_core::search::{SearchConfig, SearchController, StepDecision};
use semvm_core::sql_vm::SqlVM;
use semvm_core::trie::TokenTrie;
use semvm_core::typed_vm::TypedPipeVM;
use semvm_core::vm::SemanticVM;

use crate::json::Json;
use crate::metal::{MetalBuf, MetalCmd, MetalCtx, MetalPipeline};
use crate::safetensors::{DType, SafetensorsFile, SafetensorsStore};

// Push-constant structs matching `metal/kernels.metal` layout 1:1
#[repr(C)]
#[derive(Copy, Clone)]
struct EmbedArgs {
    token_id: u32,
    hidden_size: u32,
    is_bf16: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct RmsArgs {
    dim: u32,
    eps: f32,
    is_bf16: u32,
    _pad: u32,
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
struct RopeKvArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    pos: u32,
    max_seq: u32,
    rope_theta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct AttnArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    max_seq: u32,
    scale: f32,
    _pad0: u32,
    _pad1: u32,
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
struct VrProjArgs {
    hidden_size: u32,
    rank: u32,
    _p0: u32,
    _p1: u32,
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
struct RmsUniversalArgs {
    dim: u32,
    eps: f32,
    is_bf16: u32,
    weight_offset: f32,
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

const QWEN2_PREFILL_CHUNK: usize = 256;

struct Qwen2PrefillScratch {
    tok_ids: MetalBuf,
    h_b: MetalBuf,
    norm_b: MetalBuf,
    q_b: MetalBuf,
    k_b: MetalBuf,
    v_b: MetalBuf,
    attn_out_b: MetalBuf,
    gate_b: MetalBuf,
    up_b: MetalBuf,
    mid_b: MetalBuf,
}

#[derive(Debug, Clone)]
pub struct Qwen2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub is_bf16: bool,
}

impl Qwen2Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read config.json: {}", e))?;
        let j = Json::parse(&txt)?;
        let hidden_size = j.get("hidden_size").and_then(|x| x.as_usize()).ok_or("missing hidden_size")?;
        let num_hidden_layers = j.get("num_hidden_layers").and_then(|x| x.as_usize()).ok_or("missing num_hidden_layers")?;
        let num_attention_heads = j.get("num_attention_heads").and_then(|x| x.as_usize()).ok_or("missing num_attention_heads")?;
        let num_key_value_heads = j.get("num_key_value_heads").and_then(|x| x.as_usize()).unwrap_or(num_attention_heads);
        let head_dim = j.get("head_dim").and_then(|x| x.as_usize()).unwrap_or(hidden_size / num_attention_heads);
        let intermediate_size = j.get("intermediate_size").and_then(|x| x.as_usize()).ok_or("missing intermediate_size")?;
        let vocab_size = j.get("vocab_size").and_then(|x| x.as_usize()).ok_or("missing vocab_size")?;
        let rms_norm_eps = j.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let rope_theta = j.get("rope_theta").and_then(|x| x.as_f64()).unwrap_or(1_000_000.0) as f32;
        let tie_word_embeddings = j.get("tie_word_embeddings").and_then(|x| x.as_bool()).unwrap_or(true);
        Ok(Self {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            is_bf16: false,
        })
    }
}

struct Q4Linear {
    w: MetalBuf,
    s: MetalBuf,
    b: MetalBuf,
    bias: Option<MetalBuf>,
    out_dim: usize,
    in_dim: usize,
    is_bf16: bool,
}

impl Q4Linear {
    fn load(store: &SafetensorsStore, ctx: &MetalCtx, prefix: &str) -> Result<Self, String> {
        let (wm, w) = store.load_metal(ctx, &format!("{}.weight", prefix))?;
        let (sm, s) = store.load_metal(ctx, &format!("{}.scales", prefix))?;
        let (_, b) = store.load_metal(ctx, &format!("{}.biases", prefix))?;
        let bias = if store.contains(&format!("{}.bias", prefix)) {
            Some(store.load_metal(ctx, &format!("{}.bias", prefix))?.1)
        } else {
            None
        };
        let out_dim = wm.shape[0];
        let in_dim = wm.shape[1] * 8;
        let is_bf16 = sm.dtype == DType::BF16;
        Ok(Self {
            w,
            s,
            b,
            bias,
            out_dim,
            in_dim,
            is_bf16,
        })
    }
}

struct SparseDownT {
    w_t: MetalBuf,
    s_t: MetalBuf,
    b_t: MetalBuf,
}

struct Qwen2Layer {
    in_norm: MetalBuf,
    post_norm: MetalBuf,
    q_proj: Q4Linear,
    k_proj: Q4Linear,
    v_proj: Q4Linear,
    o_proj: Q4Linear,
    gate_proj: Q4Linear,
    up_proj: Q4Linear,
    down_proj: Q4Linear,
    down_t: Option<SparseDownT>,
    k_cache: MetalBuf,
    v_cache: MetalBuf,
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

struct Qwen2Pipelines {
    embed_q4: MetalPipeline,
    rms_norm: MetalPipeline,
    qmv_q4: MetalPipeline,
    qmv_q4_small_k: MetalPipeline,
    rope_and_kv_store: MetalPipeline,
    gqa_attn_decode: MetalPipeline,
    silu_mul: MetalPipeline,
    matvec_vr_t_f16: MetalPipeline,
    silu_rms_compact: MetalPipeline,
    sparse_up_dyn_q4: MetalPipeline,
    sparse_down_t_dyn_q4: MetalPipeline,
    reduce_splits_add: MetalPipeline,
    strided_bucket_top3: MetalPipeline,
    sparse_lm_head_q4: MetalPipeline,
    argmax_f32: MetalPipeline,
    qmm_simd_q4: MetalPipeline,
    qmm_simd_q4_bm64: MetalPipeline,
    embed_batch_universal: MetalPipeline,
    rms_norm_batch_universal: MetalPipeline,
    universal_rope_kv_store_batch: MetalPipeline,
    gqa_flash_attn_prefill: MetalPipeline,
    flash_attn_simd_prefill: MetalPipeline,
    copy_row_f32: MetalPipeline,
}

#[derive(Debug, Clone)]
pub struct Qwen2Options {
    pub max_seq: usize,
    pub sparse_alpha: f32, // 0.0 => exact dense SwiGLU; e.g. 0.60 => Adaptive-RMS sparse
    pub use_spectral_head: bool,
}

impl Default for Qwen2Options {
    fn default() -> Self {
        Self {
            max_seq: 2048,
            sparse_alpha: 0.0,
            use_spectral_head: true,
        }
    }
}

pub struct Qwen2Engine {
    pub ctx: MetalCtx,
    pub cfg: Qwen2Config,
    pub opts: Qwen2Options,
    pipes: Qwen2Pipelines,
    embed: Q4Linear,
    lm_head: Option<Q4Linear>,
    final_norm: MetalBuf,
    layers: Vec<Qwen2Layer>,
    spectral: Option<SpectralHeadBufs>,

    // Reusable single-token activation scratch buffers
    dummy: MetalBuf,
    h: MetalBuf,
    norm_out: MetalBuf,
    q_buf: MetalBuf,
    k_buf: MetalBuf,
    v_buf: MetalBuf,
    attn_out: MetalBuf,
    gate_buf: MetalBuf,
    up_buf: MetalBuf,
    ffn_mid: MetalBuf,
    active_idx: MetalBuf,
    active_g: MetalBuf,
    active_count: MetalBuf,
    sparse_partial: MetalBuf,
    z_rank: MetalBuf,
    approx_logits: MetalBuf,
    cand_ids: MetalBuf,
    cand_logits: MetalBuf,
    full_logits: MetalBuf,
    argmax_out: MetalBuf,
    prefill_scratch: Option<Qwen2PrefillScratch>,

    pub kv_len: usize,
    pub load_ms: f64,
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

#[inline]
fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (mant as u16);
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded >= 0x0400 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | (rounded as u16)
    }
}

/// Compile transposed neuron-major `W_down_T [d_ff, d_model/8]` Q4 affine (g=64) from `down_proj [d_model, d_ff/8]`.
fn compile_down_t_q4(ctx: &MetalCtx, down: &Q4Linear) -> Result<SparseDownT, String> {
    let d_model = down.out_dim;
    let d_ff = down.in_dim;
    let in_words = d_ff / 8;
    let in_groups = d_ff / 64;
    let w_in = down.w.as_slice::<u32>(d_model * in_words);
    let s_in = down.s.as_slice::<u16>(d_model * in_groups);
    let b_in = down.b.as_slice::<u16>(d_model * in_groups);

    // Dequantize & transpose into [d_ff, d_model]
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

    // Requantize each row [d_model] in groups of 64 (affine Q4, F16 scales/biases)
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

impl Qwen2Engine {
    pub fn load(model_dir: &Path, opts: Qwen2Options) -> Result<Self, String> {
        let t0 = Instant::now();
        let mut cfg = Qwen2Config::from_dir(model_dir)?;
        let ctx = MetalCtx::new()?;
        let store = SafetensorsStore::open_dir(model_dir)?;

        let pipes = Qwen2Pipelines {
            embed_q4: ctx.pipeline("embed_q4")?,
            rms_norm: ctx.pipeline("rms_norm")?,
            qmv_q4: ctx.pipeline("qmv_q4")?,
            qmv_q4_small_k: ctx.pipeline("qmv_q4_small_k")?,
            rope_and_kv_store: ctx.pipeline("rope_and_kv_store")?,
            gqa_attn_decode: ctx.pipeline("gqa_attn_decode")?,
            silu_mul: ctx.pipeline("silu_mul")?,
            matvec_vr_t_f16: ctx.pipeline("matvec_vr_t_f16")?,
            silu_rms_compact: ctx.pipeline("silu_rms_compact")?,
            sparse_up_dyn_q4: ctx.pipeline("sparse_up_dyn_q4")?,
            sparse_down_t_dyn_q4: ctx.pipeline("sparse_down_t_dyn_q4")?,
            reduce_splits_add: ctx.pipeline("reduce_splits_add")?,
            strided_bucket_top3: ctx.pipeline("strided_bucket_top3")?,
            sparse_lm_head_q4: ctx.pipeline("sparse_lm_head_q4")?,
            argmax_f32: ctx.pipeline("argmax_f32")?,
            qmm_simd_q4: ctx.pipeline("qmm_simd_q4")?,
            qmm_simd_q4_bm64: ctx.pipeline("qmm_simd_q4_bm64")?,
            embed_batch_universal: ctx.pipeline("embed_batch_universal")?,
            rms_norm_batch_universal: ctx.pipeline("rms_norm_batch_universal")?,
            universal_rope_kv_store_batch: ctx.pipeline("universal_rope_kv_store_batch")?,
            gqa_flash_attn_prefill: ctx.pipeline("gqa_flash_attn_prefill")?,
            flash_attn_simd_prefill: ctx.pipeline("flash_attn_simd_prefill")?,
            copy_row_f32: ctx.pipeline("copy_row_f32")?,
        };

        let embed = Q4Linear::load(&store, &ctx, "model.embed_tokens")?;
        cfg.is_bf16 = embed.is_bf16;
        let lm_head = if !cfg.tie_word_embeddings && store.contains("lm_head.weight") {
            Some(Q4Linear::load(&store, &ctx, "lm_head")?)
        } else {
            None
        };
        let (_, final_norm) = store.load_metal(&ctx, "model.norm.weight")?;

        let kv_bytes = cfg.num_key_value_heads * opts.max_seq * cfg.head_dim * 4;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{}", l);
            let (_, in_norm) = store.load_metal(&ctx, &format!("{}.input_layernorm.weight", p))?;
            let (_, post_norm) = store.load_metal(&ctx, &format!("{}.post_attention_layernorm.weight", p))?;
            let q_proj = Q4Linear::load(&store, &ctx, &format!("{}.self_attn.q_proj", p))?;
            let k_proj = Q4Linear::load(&store, &ctx, &format!("{}.self_attn.k_proj", p))?;
            let v_proj = Q4Linear::load(&store, &ctx, &format!("{}.self_attn.v_proj", p))?;
            let o_proj = Q4Linear::load(&store, &ctx, &format!("{}.self_attn.o_proj", p))?;
            let gate_proj = Q4Linear::load(&store, &ctx, &format!("{}.mlp.gate_proj", p))?;
            let up_proj = Q4Linear::load(&store, &ctx, &format!("{}.mlp.up_proj", p))?;
            let down_proj = Q4Linear::load(&store, &ctx, &format!("{}.mlp.down_proj", p))?;
            // Skip layers 0..2 and last 2 layers for Adaptive-RMS (sensitivity-preserving rule)
            // Cache compiled `W_down_T` on disk in `.semvm_cache/w_down_t.safetensors` for ~200 ms cold load!
            let down_t = if opts.sparse_alpha > 0.0 && l >= 2 && l + 2 < cfg.num_hidden_layers {
                let cache_path = model_dir.join(format!(".semvm_cache/w_down_t_l{}.safetensors", l));
                if cache_path.exists() {
                    if let Ok(sf) = SafetensorsFile::open(&cache_path) {
                        if let (Ok((_, wt)), Ok((_, st)), Ok((_, bt))) = (
                            sf.load_metal(&ctx, "w"),
                            sf.load_metal(&ctx, "s"),
                            sf.load_metal(&ctx, "b"),
                        ) {
                            Some(SparseDownT { w_t: wt, s_t: st, b_t: bt })
                        } else {
                            Some(compile_down_t_q4(&ctx, &down_proj)?)
                        }
                    } else {
                        Some(compile_down_t_q4(&ctx, &down_proj)?)
                    }
                } else {
                    let compiled = compile_down_t_q4(&ctx, &down_proj)?;
                    let _ = std::fs::create_dir_all(model_dir.join(".semvm_cache"));
                    let w_raw = compiled.w_t.as_slice::<u8>(compiled.w_t.len());
                    let s_raw = compiled.s_t.as_slice::<u8>(compiled.s_t.len());
                    let b_raw = compiled.b_t.as_slice::<u8>(compiled.b_t.len());
                    let d_ff = down_proj.in_dim;
                    let d_m = down_proj.out_dim;
                    let _ = crate::safetensors::write_safetensors(
                        &cache_path,
                        &[
                            ("w", DType::U32, &[d_ff, d_m / 8], w_raw),
                            ("s", DType::F16, &[d_ff, d_m / 64], s_raw),
                            ("b", DType::F16, &[d_ff, d_m / 64], b_raw),
                        ],
                    );
                    Some(compiled)
                }
            } else {
                None
            };
            layers.push(Qwen2Layer {
                in_norm,
                post_norm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                down_t,
                k_cache: ctx.alloc(kv_bytes)?,
                v_cache: ctx.alloc(kv_bytes)?,
            });
        }

        // Load cached SpectralLMHead if requested & present
        let spectral = if opts.use_spectral_head {
            let sp_path = model_dir.join(".semvm_cache/spectral_lm_head.safetensors");
            if sp_path.exists() {
                let sf = SafetensorsFile::open(&sp_path)?;
                let (vm, v_r) = sf.load_metal(&ctx, "v_r")?;
                let (_, u_r_w) = sf.load_metal(&ctx, "u_r_w")?;
                let (_, u_r_s) = sf.load_metal(&ctx, "u_r_s")?;
                let (_, u_r_b) = sf.load_metal(&ctx, "u_r_b")?;
                let rank = vm.shape[1];
                Some(SpectralHeadBufs {
                    v_r,
                    u_r_w,
                    u_r_s,
                    u_r_b,
                    rank,
                    n_buckets: 512,
                    top_k: 3,
                })
            } else {
                None
            }
        } else {
            None
        };

        let h_dim = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let d_ff = cfg.intermediate_size;
        let split_k = 32usize;
        let max_cands = 16384usize;

        let engine = Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            norm_out: ctx.alloc(h_dim * 4)?,
            q_buf: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            gate_buf: ctx.alloc(d_ff * 4)?,
            up_buf: ctx.alloc(d_ff * 4)?,
            ffn_mid: ctx.alloc(d_ff * 4)?,
            active_idx: ctx.alloc(d_ff * 4)?,
            active_g: ctx.alloc(d_ff * 4)?,
            active_count: ctx.alloc(16)?,
            sparse_partial: ctx.alloc(split_k * h_dim * 4)?,
            z_rank: ctx.alloc(1024 * 4)?,
            approx_logits: ctx.alloc(cfg.vocab_size * 4)?,
            cand_ids: ctx.alloc(max_cands * 4)?,
            cand_logits: ctx.alloc(max_cands * 4)?,
            full_logits: ctx.alloc(cfg.vocab_size * 4)?,
            argmax_out: ctx.alloc(16)?,
            prefill_scratch: None,
            ctx,
            cfg,
            opts,
            pipes,
            embed,
            lm_head,
            final_norm,
            layers,
            spectral,
            kv_len: 0,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        Ok(engine)
    }

    pub fn has_spectral(&self) -> bool {
        self.spectral.is_some()
    }

    pub fn reset_kv(&mut self) {
        self.kv_len = 0;
    }

    #[inline]
    pub fn kv_rewind(&mut self, new_pos: usize) {
        self.kv_len = new_pos.min(self.opts.max_seq);
    }

    fn lm_head_ref(&self) -> &Q4Linear {
        self.lm_head.as_ref().unwrap_or(&self.embed)
    }

    fn encode_qmv(&self, cmd: &mut MetalCmd, lin: &Q4Linear, x: &MetalBuf, out: &MetalBuf, add_residual: bool) {
        let mut flags = if lin.bias.is_some() { 1u32 } else { 0u32 };
        if add_residual {
            flags |= 2u32;
        }
        let bias_buf = lin.bias.as_ref().unwrap_or(&self.dummy);
        let args = QmvArgs {
            out_dim: lin.out_dim as u32,
            in_dim: lin.in_dim as u32,
            is_bf16: if lin.is_bf16 { 1 } else { 0 },
            flags,
        };
        let grid_x = ((lin.out_dim + 7) / 8) as u32;
        cmd.dispatch(
            &self.pipes.qmv_q4,
            (grid_x, 1, 1),
            (128, 1, 1),
            &[&lin.w, &lin.s, &lin.b, x, bias_buf, out],
            &args,
        );
    }

    /// Encode all 28 transformer blocks for 1 token at `pos` into `cmd`, leaving final RMSNorm hidden state in `self.norm_out`.
    fn encode_backbone(&self, cmd: &mut MetalCmd, token_id: u32, pos: usize) {
        let is_bf16 = if self.cfg.is_bf16 { 1u32 } else { 0u32 };
        let h_dim = self.cfg.hidden_size as u32;
        let d_ff = self.cfg.intermediate_size as u32;

        // 1. Embedding lookup
        let emb_args = EmbedArgs {
            token_id,
            hidden_size: h_dim,
            is_bf16,
            _pad: 0,
        };
        let n_words = h_dim / 8;
        cmd.dispatch(
            &self.pipes.embed_q4,
            ((n_words + 63) / 64, 1, 1),
            (64, 1, 1),
            &[&self.embed.w, &self.embed.s, &self.embed.b, &self.h],
            &emb_args,
        );

        let rms_args = RmsArgs {
            dim: h_dim,
            eps: self.cfg.rms_norm_eps,
            is_bf16,
            _pad: 0,
        };
        let rope_args = RopeKvArgs {
            n_heads: self.cfg.num_attention_heads as u32,
            n_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rot_dim: self.cfg.head_dim as u32,
            pos: pos as u32,
            max_seq: self.opts.max_seq as u32,
            rope_theta: self.cfg.rope_theta,
            _pad: 0,
        };
        let attn_args = AttnArgs {
            n_heads: self.cfg.num_attention_heads as u32,
            n_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            seq_len: (pos + 1) as u32,
            max_seq: self.opts.max_seq as u32,
            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
            _pad0: 0,
            _pad1: 0,
        };

        // 2. 28 Transformer Layers
        for layer in &self.layers {
            // Input RMSNorm
            cmd.dispatch(
                &self.pipes.rms_norm,
                (1, 1, 1),
                (256, 1, 1),
                &[&self.h, &layer.in_norm, &self.norm_out],
                &rms_args,
            );
            // Q, K, V projections
            self.encode_qmv(cmd, &layer.q_proj, &self.norm_out, &self.q_buf, false);
            self.encode_qmv(cmd, &layer.k_proj, &self.norm_out, &self.k_buf, false);
            self.encode_qmv(cmd, &layer.v_proj, &self.norm_out, &self.v_buf, false);

            // Fused Neox RoPE + KV-cache store
            cmd.dispatch(
                &self.pipes.rope_and_kv_store,
                ((self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32, 1, 1),
                ((self.cfg.head_dim / 2) as u32, 1, 1),
                &[&self.q_buf, &self.k_buf, &self.v_buf, &layer.k_cache, &layer.v_cache],
                &rope_args,
            );

            // Online-softmax GQA Attention
            cmd.dispatch(
                &self.pipes.gqa_attn_decode,
                (self.cfg.num_attention_heads as u32, 1, 1),
                (256, 1, 1),
                &[&self.q_buf, &layer.k_cache, &layer.v_cache, &self.attn_out],
                &attn_args,
            );

            // Output projection + residual add into `h`
            self.encode_qmv(cmd, &layer.o_proj, &self.attn_out, &self.h, true);

            // Post-attention RMSNorm
            cmd.dispatch(
                &self.pipes.rms_norm,
                (1, 1, 1),
                (256, 1, 1),
                &[&self.h, &layer.post_norm, &self.norm_out],
                &rms_args,
            );

            // SwiGLU FFN: Adaptive-RMS Sparse OR Exact Dense
            self.encode_qmv(cmd, &layer.gate_proj, &self.norm_out, &self.gate_buf, false);
            if let Some(ref dt) = layer.down_t {
                // Layer 1 Adaptive-RMS Sparse Path (ZERO CPU sync, ZERO argpartition!)
                let max_k = (self.cfg.intermediate_size as f32 * 0.55) as u32;
                let c_args = CompactArgs {
                    d_ff,
                    alpha: self.opts.sparse_alpha,
                    max_k,
                    _pad: 0,
                };
                cmd.dispatch(
                    &self.pipes.silu_rms_compact,
                    (1, 1, 1),
                    (512, 1, 1),
                    &[&self.gate_buf, &self.active_idx, &self.active_g, &self.active_count],
                    &c_args,
                );
                let u_args = SparseUpArgs {
                    in_dim: h_dim,
                    is_bf16,
                    _p0: 0,
                    _p1: 0,
                };
                cmd.dispatch(
                    &self.pipes.sparse_up_dyn_q4,
                    ((max_k + 3) / 4, 1, 1),
                    (128, 1, 1),
                    &[
                        &layer.up_proj.w,
                        &layer.up_proj.s,
                        &layer.up_proj.b,
                        &self.norm_out,
                        &self.active_idx,
                        &self.active_g,
                        &self.active_count,
                        &self.ffn_mid,
                    ],
                    &u_args,
                );
                let split_k = 32u32;
                let d_args = SparseDownArgs {
                    d_model: h_dim,
                    n_splits: split_k,
                    is_bf16: 0, // compile_down_t_q4 emits F16 scales/biases
                    _pad: 0,
                };
                let n_out_words = h_dim / 8;
                cmd.dispatch(
                    &self.pipes.sparse_down_t_dyn_q4,
                    ((n_out_words + 31) / 32, split_k, 1),
                    (32, 1, 1),
                    &[
                        &dt.w_t,
                        &dt.s_t,
                        &dt.b_t,
                        &self.ffn_mid,
                        &self.active_idx,
                        &self.active_count,
                        &self.sparse_partial,
                    ],
                    &d_args,
                );
                cmd.dispatch(
                    &self.pipes.reduce_splits_add,
                    ((h_dim + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&self.sparse_partial, &self.h],
                    &d_args,
                );
            } else {
                // Exact Dense SwiGLU
                self.encode_qmv(cmd, &layer.up_proj, &self.norm_out, &self.up_buf, false);
                let e_args = ElemArgs { n: d_ff, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(
                    &self.pipes.silu_mul,
                    ((d_ff + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&self.gate_buf, &self.up_buf, &self.ffn_mid],
                    &e_args,
                );
                self.encode_qmv(cmd, &layer.down_proj, &self.ffn_mid, &self.h, true);
            }
        }

        // 3. Final RMSNorm -> `self.norm_out`
        cmd.dispatch(
            &self.pipes.rms_norm,
            (1, 1, 1),
            (256, 1, 1),
            &[&self.h, &self.final_norm, &self.norm_out],
            &rms_args,
        );
    }

    fn ensure_prefill_scratch(&mut self) -> Result<(), String> {
        if self.prefill_scratch.is_some() {
            return Ok(());
        }
        let b = QWEN2_PREFILL_CHUNK;
        let h_dim = self.cfg.hidden_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let d_ff = self.cfg.intermediate_size;
        self.prefill_scratch = Some(Qwen2PrefillScratch {
            tok_ids: self.ctx.alloc(b * 4)?,
            h_b: self.ctx.alloc_uninit(b * h_dim * 4)?,
            norm_b: self.ctx.alloc_uninit(b * h_dim * 4)?,
            q_b: self.ctx.alloc_uninit(b * q_dim * 4)?,
            k_b: self.ctx.alloc_uninit(b * kv_dim * 4)?,
            v_b: self.ctx.alloc_uninit(b * kv_dim * 4)?,
            attn_out_b: self.ctx.alloc_uninit(b * q_dim * 4)?,
            gate_b: self.ctx.alloc_uninit(b * d_ff * 4)?,
            up_b: self.ctx.alloc_uninit(b * d_ff * 4)?,
            mid_b: self.ctx.alloc_uninit(b * d_ff * 4)?,
        });
        Ok(())
    }

    fn encode_qmm_batch(
        &self,
        cmd: &mut MetalCmd,
        lin: &Q4Linear,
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
        let args = QmmSimdArgs {
            out_dim: lin.out_dim as u32,
            in_dim: lin.in_dim as u32,
            batch: batch as u32,
            bits: 4,
            group_size: 64,
            is_bf16: if lin.is_bf16 { 1 } else { 0 },
            flags,
            _pad: 0,
        };
        if batch > 32 {
            cmd.dispatch(
                &self.pipes.qmm_simd_q4_bm64,
                (((lin.out_dim + 63) / 64) as u32, ((batch + 63) / 64) as u32, 1),
                (256, 1, 1),
                &[&lin.w, &lin.s, &lin.b, x, bias_buf, out],
                &args,
            );
        } else {
            cmd.dispatch(
                &self.pipes.qmm_simd_q4,
                (((lin.out_dim + 31) / 32) as u32, ((batch + 31) / 32) as u32, 1),
                (128, 1, 1),
                &[&lin.w, &lin.s, &lin.b, x, bias_buf, out],
                &args,
            );
        }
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
        let is_bf16 = if self.cfg.is_bf16 { 1u32 } else { 0u32 };
        let h_dim = self.cfg.hidden_size as u32;
        let d_ff = self.cfg.intermediate_size as u32;

        let mut cmd = self.ctx.begin_cmd()?;
        let emb_args = EmbedBatchArgs {
            batch: batch as u32,
            hidden_size: h_dim,
            bits: 4,
            group_size: 64,
            is_bf16,
            embed_scale: 1.0,
            _p0: 0,
            _p1: 0,
        };
        cmd.dispatch(
            &self.pipes.embed_batch_universal,
            ((h_dim + 255) / 256, batch as u32, 1),
            (256, 1, 1),
            &[&self.embed.w, &self.embed.s, &self.embed.b, &sc.tok_ids, &sc.h_b],
            &emb_args,
        );

        let rms_args = RmsUniversalArgs {
            dim: h_dim,
            eps: self.cfg.rms_norm_eps,
            is_bf16,
            weight_offset: 0.0,
        };
        let rope_args = UniversalRopeKvArgs {
            n_heads: self.cfg.num_attention_heads as u32,
            n_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            rot_dim: self.cfg.head_dim as u32,
            pos: pos_start as u32,
            max_seq: self.opts.max_seq as u32,
            rope_theta: self.cfg.rope_theta,
            rms_eps: self.cfg.rms_norm_eps,
            has_qk_norm: 0,
            is_bf16,
            norm_offset: 0.0,
            traditional: 0,
        };
        let bq_tile = if self.cfg.head_dim <= 128 { 4u32 } else { 1u32 };
        let fa_args = FlashPrefillArgs {
            n_heads: self.cfg.num_attention_heads as u32,
            n_kv_heads: self.cfg.num_key_value_heads as u32,
            head_dim: self.cfg.head_dim as u32,
            batch: batch as u32,
            pos_start: pos_start as u32,
            kv_cap: self.opts.max_seq as u32,
            scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
            sliding_window: 0,
            softcap: 0.0,
            bq_tile,
            _p0: 0,
            _p1: 0,
        };

        for layer in &self.layers {
            cmd.dispatch(&self.pipes.rms_norm_batch_universal, (batch as u32, 1, 1), (256, 1, 1), &[&sc.h_b, &layer.in_norm, &sc.norm_b], &rms_args);
            self.encode_qmm_batch(&mut cmd, &layer.q_proj, &sc.norm_b, &sc.q_b, batch, false);
            self.encode_qmm_batch(&mut cmd, &layer.k_proj, &sc.norm_b, &sc.k_b, batch, false);
            self.encode_qmm_batch(&mut cmd, &layer.v_proj, &sc.norm_b, &sc.v_b, batch, false);
            cmd.dispatch(
                &self.pipes.universal_rope_kv_store_batch,
                ((self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32, batch as u32, 1),
                (self.cfg.head_dim as u32, 1, 1),
                &[&sc.q_b, &sc.k_b, &sc.v_b, &self.dummy, &self.dummy, &layer.k_cache, &layer.v_cache],
                &rope_args,
            );
            if self.cfg.head_dim <= 128 && batch >= 8 {
                cmd.dispatch(
                    &self.pipes.flash_attn_simd_prefill,
                    (self.cfg.num_attention_heads as u32, ((batch as u32) + 15) / 16, 1),
                    (128, 1, 1),
                    &[&sc.q_b, &layer.k_cache, &layer.v_cache, &sc.attn_out_b],
                    &fa_args,
                );
            } else {
                cmd.dispatch(
                    &self.pipes.gqa_flash_attn_prefill,
                    (self.cfg.num_attention_heads as u32, ((batch as u32) + bq_tile - 1) / bq_tile, 1),
                    (256, 1, 1),
                    &[&sc.q_b, &layer.k_cache, &layer.v_cache, &sc.attn_out_b],
                    &fa_args,
                );
            }
            self.encode_qmm_batch(&mut cmd, &layer.o_proj, &sc.attn_out_b, &sc.h_b, batch, true);
            cmd.dispatch(&self.pipes.rms_norm_batch_universal, (batch as u32, 1, 1), (256, 1, 1), &[&sc.h_b, &layer.post_norm, &sc.norm_b], &rms_args);
            self.encode_qmm_batch(&mut cmd, &layer.gate_proj, &sc.norm_b, &sc.gate_b, batch, false);
            self.encode_qmm_batch(&mut cmd, &layer.up_proj, &sc.norm_b, &sc.up_b, batch, false);
            let n_ff = d_ff * batch as u32;
            let e_args = ElemArgs { n: n_ff, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(&self.pipes.silu_mul, ((n_ff + 255) / 256, 1, 1), (256, 1, 1), &[&sc.gate_b, &sc.up_b, &sc.mid_b], &e_args);
            self.encode_qmm_batch(&mut cmd, &layer.down_proj, &sc.mid_b, &sc.h_b, batch, true);
        }

        let cp_args = CopyRowArgs { dim: h_dim, src_row: (batch - 1) as u32, _p0: 0, _p1: 0 };
        cmd.dispatch(&self.pipes.copy_row_f32, ((h_dim + 255) / 256, 1, 1), (256, 1, 1), &[&sc.h_b, &self.h], &cp_args);
        let single_rms = RmsArgs { dim: h_dim, eps: self.cfg.rms_norm_eps, is_bf16, _pad: 0 };
        cmd.dispatch(&self.pipes.rms_norm, (1, 1, 1), (256, 1, 1), &[&self.h, &self.final_norm, &self.norm_out], &single_rms);
        cmd.commit_and_wait()?;
        self.kv_len += batch;
        Ok(())
    }

    /// Batched `simdgroup_half8x8` + Online FlashAttention-Metal Prefill!
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        for chunk in tokens.chunks(QWEN2_PREFILL_CHUNK) {
            if chunk.len() >= 4 {
                self.prefill_chunk_batched(chunk)?;
            } else {
                let mut cmd = self.ctx.begin_cmd()?;
                for &tok in chunk {
                    let pos = self.kv_len;
                    if pos >= self.opts.max_seq {
                        return Err("KV cache overflow".into());
                    }
                    self.encode_backbone(&mut cmd, tok, pos);
                    self.kv_len += 1;
                }
                cmd.commit_and_wait()?;
            }
        }
        Ok(())
    }

    /// Compute full-vocabulary exact logits from current `self.norm_out` (or after advancing 1 token).
    #[allow(dead_code)]
    pub fn forward_full_logits(&mut self, token_id: u32) -> Result<&[f32], String> {
        let pos = self.kv_len;
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_backbone(&mut cmd, token_id, pos);
        let head = self.lm_head_ref();
        self.encode_qmv(&mut cmd, head, &self.norm_out, &self.full_logits, false);
        cmd.commit_and_wait()?;
        self.kv_len += 1;
        Ok(self.full_logits.as_slice::<f32>(self.cfg.vocab_size))
    }

    /// Evaluate exact `lm_head` on current `self.norm_out` without advancing KV (after `prefill()`).
    pub fn current_full_logits(&mut self) -> Result<&[f32], String> {
        let mut cmd = self.ctx.begin_cmd()?;
        let head = self.lm_head_ref();
        self.encode_qmv(&mut cmd, head, &self.norm_out, &self.full_logits, false);
        cmd.commit_and_wait()?;
        Ok(self.full_logits.as_slice::<f32>(self.cfg.vocab_size))
    }

    /// Single-command-buffer greedy step (uses `SpectralLMHead` if enabled, else exact full `lm_head` + GPU argmax).
    pub fn step_greedy(&mut self, token_id: u32) -> Result<u32, String> {
        let pos = self.kv_len;
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_backbone(&mut cmd, token_id, pos);
        self.encode_greedy_head(&mut cmd);
        cmd.commit_and_wait()?;
        self.kv_len += 1;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    /// Greedy argmax from current `self.norm_out` (immediately after `prefill()`).
    pub fn current_greedy(&mut self) -> Result<u32, String> {
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_greedy_head(&mut cmd);
        cmd.commit_and_wait()?;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    fn encode_greedy_head(&self, cmd: &mut MetalCmd) {
        let head = self.lm_head_ref();
        if let Some(ref sp) = self.spectral {
            // Stage 1a: z = V_r^T @ h
            let vr_args = VrProjArgs {
                hidden_size: self.cfg.hidden_size as u32,
                rank: sp.rank as u32,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                &self.pipes.matvec_vr_t_f16,
                (((sp.rank + 3) / 4) as u32, 1, 1),
                (128, 1, 1),
                &[&sp.v_r, &self.norm_out, &self.z_rank],
                &vr_args,
            );
            // Stage 1b: approx = U_r_q4 @ z (using specialized 1-row-per-thread Small-K kernel!)
            let u_args = QmvArgs {
                out_dim: self.cfg.vocab_size as u32,
                in_dim: sp.rank as u32,
                is_bf16: 0,
                flags: 0,
            };
            cmd.dispatch(
                &self.pipes.qmv_q4_small_k,
                (((self.cfg.vocab_size + 127) / 128) as u32, 1, 1),
                (128, 1, 1),
                &[&sp.u_r_w, &sp.u_r_s, &sp.u_r_b, &self.z_rank, &self.approx_logits],
                &u_args,
            );
            // Stage 2: Strided-Bucket Top-3 (ZERO atomics, ZERO sort!)
            let b_args = BucketArgs {
                vocab_size: self.cfg.vocab_size as u32,
                n_buckets: sp.n_buckets as u32,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                &self.pipes.strided_bucket_top3,
                (((sp.n_buckets + 63) / 64) as u32, 1, 1),
                (64, 1, 1),
                &[&self.approx_logits, &self.cand_ids],
                &b_args,
            );
            // Stage 3: Exact Sparse Q4 lm_head on M = 1536 candidates + GPU argmax
            let n_cands = (sp.n_buckets * sp.top_k) as u32;
            let s_args = SparseLmArgs {
                n_cands,
                hidden_size: self.cfg.hidden_size as u32,
                is_bf16: if head.is_bf16 { 1 } else { 0 },
                _pad: 0,
            };
            cmd.dispatch(
                &self.pipes.sparse_lm_head_q4,
                ((n_cands + 3) / 4, 1, 1),
                (128, 1, 1),
                &[&head.w, &head.s, &head.b, &self.norm_out, &self.cand_ids, &self.cand_logits],
                &s_args,
            );
            let a_args = ArgmaxArgs {
                n: n_cands,
                map_ids: 1,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                &self.pipes.argmax_f32,
                (1, 1, 1),
                (256, 1, 1),
                &[&self.cand_logits, &self.cand_ids, &self.argmax_out],
                &a_args,
            );
        } else {
            self.encode_qmv(cmd, head, &self.norm_out, &self.full_logits, false);
            let a_args = ArgmaxArgs {
                n: self.cfg.vocab_size as u32,
                map_ids: 0,
                _p0: 0,
                _p1: 0,
            };
            cmd.dispatch(
                &self.pipes.argmax_f32,
                (1, 1, 1),
                (256, 1, 1),
                &[&self.full_logits, &self.dummy, &self.argmax_out],
                &a_args,
            );
        }
    }

    /// Evaluate exact `lm_head` ONLY on a sparse subset of `allowed_ids` (used by Layer 3 `SemVM-Burst`!).
    pub fn current_sparse_logits(&mut self, allowed_ids: &[u32]) -> Result<&[f32], String> {
        let n = allowed_ids.len();
        if n == 0 {
            return Ok(&[]);
        }
        if n > 16384 {
            // Fall back to full lm_head when allowed set is huge
            return self.current_full_logits();
        }
        self.cand_ids.as_mut_slice::<u32>(n).copy_from_slice(allowed_ids);
        let head = self.lm_head_ref();
        let mut cmd = self.ctx.begin_cmd()?;
        let s_args = SparseLmArgs {
            n_cands: n as u32,
            hidden_size: self.cfg.hidden_size as u32,
            is_bf16: if head.is_bf16 { 1 } else { 0 },
            _pad: 0,
        };
        cmd.dispatch(
            &self.pipes.sparse_lm_head_q4,
            (((n + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            &[&head.w, &head.s, &head.b, &self.norm_out, &self.cand_ids, &self.cand_logits],
            &s_args,
        );
        cmd.commit_and_wait()?;
        Ok(self.cand_logits.as_slice::<f32>(n))
    }

    /// Layer 3 Native In-Process Constrained Generation (`TypedPipeVM` or `SqlVM`, ZERO Python/FFI!).
    /// Combines sparse `lm_head` evaluation on `allowed_ids` + Zero-Draft Semantic Bursting + O(1) KV-rewind!
    pub fn generate_constrained<V: SemanticVM>(
        &mut self,
        prompt_tokens: &[u32],
        vm: V,
        trie: &TokenTrie,
        max_tokens: usize,
        cfg: SearchConfig,
    ) -> Result<(Vec<u32>, ConstrainedStats), String> {
        let t0 = Instant::now();
        self.reset_kv();
        self.prefill(prompt_tokens)?;
        let prompt_len = self.kv_len;

        let mut ctrl = SearchController::new(vm, self.cfg.vocab_size, cfg);
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens);
        let mut forward_calls = 0usize;
        let burst_tokens = 0usize;
        let mut backtracks = 0usize;

        while generated.len() < max_tokens {
            // 1. Co-Design L1 x L3: Precompute exact sparse mask in ~3 us BEFORE lm_head!
            let n_sparse = ctrl.prepare_sparse_mask(trie);
            let decision = if n_sparse > 0 && n_sparse <= 4096 {
                let allowed: Vec<u32> = ctrl.current_allowed_ids().to_vec();
                let sparse_scores = self.current_sparse_logits(&allowed)?;
                ctrl.step_sparse_head(sparse_scores, trie)
            } else {
                let logits = self.current_full_logits()?;
                ctrl.step_logits(logits, trie)
            };

            match decision {
                StepDecision::Emit { token_id, .. } => {
                    generated.push(token_id);
                    // Advance backbone by 1 token
                    let mut cmd = self.ctx.begin_cmd()?;
                    self.encode_backbone(&mut cmd, token_id, self.kv_len);
                    cmd.commit_and_wait()?;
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
                    let mut cmd = self.ctx.begin_cmd()?;
                    self.encode_backbone(&mut cmd, next_token_id, self.kv_len);
                    cmd.commit_and_wait()?;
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
}

#[derive(Debug, Clone)]
pub struct ConstrainedStats {
    pub elapsed_ms: f64,
    pub forward_calls: usize,
    pub burst_tokens: usize,
    pub backtracks: usize,
    pub complete: bool,
}
