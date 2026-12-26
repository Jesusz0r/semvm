//! Native Metal Qwen3.5-35B-A3B Beyond-RAM MoE Inference Engine (Zero Python, Zero MLX).
//!
//! Supports:
//!   - Hybrid `GatedDeltaNet` (30 layers, O(1) recurrent state) + `Qwen3NextAttention` (10 layers, partial RoPE + output gate)
//!   - All 3 Beyond-RAM profiles via the SAME hardware-relative planner (`24 GB`, `64 GB`, `128 GB`+):
//!       * `fast`    : Resident `RHT-64 Q2` + `SpectralLMHead` (~11.6 GB Metal, 0 NVMe I/O, ONE cmdbuf/tok!)
//!       * `quality` : Resident `RHT-64 Q3` (~15.6 GB Metal, 0 NVMe I/O, ONE cmdbuf/tok!)
//!       * `exact` / `--ram-budget GB` : True Zero-Copy Async NVMe -> `MTLBuffer` Streaming with
//!         `MTLSharedEvent` + Lookahead Prefetch (runs 35B in `~5.8 GB` RAM at exact Q4 or RHT-Q2!)

use std::path::Path;
use std::time::Instant;

use crate::json::Json;
use crate::metal::{MetalBuf, MetalCmd, MetalCtx, MetalEvent, MetalPipeline};
use crate::nvme_arena::{ArenaStats, MetalSlabArena};
use crate::safetensors::{DType, SafetensorsFile, SafetensorsStore};
use crate::sampler::Sampler;

// Push-constant structs matching `metal/kernels.metal`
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
struct ConvArgs {
    conv_dim: u32,
    _p0: u32,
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
struct Q35AttnPrepArgs {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    pos: u32,
    max_seq: u32,
    rope_theta: f32,
    rms_eps: f32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct RouterArgs {
    num_experts: u32,
    top_k: u32,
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

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub moe_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub layer_is_linear: Vec<bool>,
}

impl Qwen35Config {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read config.json: {}", e))?;
        let root = Json::parse(&txt)?;
        let tc = root.get("text_config").unwrap_or(&root);

        let hidden_size = tc.get("hidden_size").and_then(|x| x.as_usize()).unwrap_or(2048);
        let num_hidden_layers = tc.get("num_hidden_layers").and_then(|x| x.as_usize()).unwrap_or(40);
        let num_attention_heads = tc.get("num_attention_heads").and_then(|x| x.as_usize()).unwrap_or(16);
        let num_key_value_heads = tc.get("num_key_value_heads").and_then(|x| x.as_usize()).unwrap_or(2);
        let head_dim = tc.get("head_dim").and_then(|x| x.as_usize()).unwrap_or(256);
        let rms_norm_eps = tc.get("rms_norm_eps").and_then(|x| x.as_f64()).unwrap_or(1e-6) as f32;
        let vocab_size = tc.get("vocab_size").and_then(|x| x.as_usize()).unwrap_or(248320);

        let rp = tc.get("rope_parameters");
        let rope_theta = rp
            .and_then(|r| r.get("rope_theta"))
            .and_then(|x| x.as_f64())
            .or_else(|| tc.get("rope_theta").and_then(|x| x.as_f64()))
            .unwrap_or(10_000_000.0) as f32;
        let partial_rot = rp
            .and_then(|r| r.get("partial_rotary_factor"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.25);
        let rot_dim = ((head_dim as f64) * partial_rot).round() as usize;

        let linear_num_key_heads = tc.get("linear_num_key_heads").and_then(|x| x.as_usize()).unwrap_or(16);
        let linear_num_value_heads = tc.get("linear_num_value_heads").and_then(|x| x.as_usize()).unwrap_or(32);
        let linear_key_head_dim = tc.get("linear_key_head_dim").and_then(|x| x.as_usize()).unwrap_or(128);
        let linear_value_head_dim = tc.get("linear_value_head_dim").and_then(|x| x.as_usize()).unwrap_or(128);
        let num_experts = tc.get("num_experts").and_then(|x| x.as_usize()).unwrap_or(256);
        let top_k = tc.get("num_experts_per_tok").and_then(|x| x.as_usize()).unwrap_or(8);
        let moe_intermediate_size = tc.get("moe_intermediate_size").and_then(|x| x.as_usize()).unwrap_or(512);
        let shared_intermediate_size = tc.get("shared_expert_intermediate_size").and_then(|x| x.as_usize()).unwrap_or(512);
        let fa_interval = tc.get("full_attention_interval").and_then(|x| x.as_usize()).unwrap_or(4);

        let mut layer_is_linear = Vec::with_capacity(num_hidden_layers);
        if let Some(arr) = tc.get("layer_types").and_then(|x| x.as_arr()) {
            for item in arr {
                layer_is_linear.push(item.as_str() == Some("linear_attention"));
            }
        }
        if layer_is_linear.len() != num_hidden_layers {
            layer_is_linear.clear();
            for l in 0..num_hidden_layers {
                layer_is_linear.push((l + 1) % fa_interval != 0);
            }
        }

        Ok(Self {
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rot_dim,
            rope_theta,
            rms_norm_eps,
            vocab_size,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            num_experts,
            top_k,
            moe_intermediate_size,
            shared_intermediate_size,
            layer_is_linear,
        })
    }
}

struct Q4Lin {
    w: MetalBuf,
    s: MetalBuf,
    b: MetalBuf,
    out_dim: usize,
    in_dim: usize,
    is_bf16: bool,
}

impl Q4Lin {
    fn load(store: &SafetensorsStore, ctx: &MetalCtx, prefix: &str) -> Result<Self, String> {
        let (wm, w) = store.load_metal_flex(ctx, &format!("{}.weight", prefix))?;
        let (sm, s) = store.load_metal_flex(ctx, &format!("{}.scales", prefix))?;
        let (_, b) = store.load_metal_flex(ctx, &format!("{}.biases", prefix))?;
        Ok(Self {
            w,
            s,
            b,
            out_dim: wm.shape[0],
            in_dim: wm.shape[1] * 8,
            is_bf16: sm.dtype == DType::BF16,
        })
    }
}

enum AttnBlock {
    Linear {
        in_proj_qkv: Q4Lin,
        in_proj_z: Q4Lin,
        in_proj_a: Q4Lin,
        in_proj_b: Q4Lin,
        conv1d_w: MetalBuf,
        a_log: MetalBuf,
        dt_bias: MetalBuf,
        norm_w: MetalBuf,
        out_proj: Q4Lin,
        conv_state: MetalBuf, // [3, 8192] FP32
        rec_state: MetalBuf,  // [32, 128, 128] FP32
    },
    Full {
        q_proj: Q4Lin,
        k_proj: Q4Lin,
        v_proj: Q4Lin,
        o_proj: Q4Lin,
        q_norm_w: MetalBuf,
        k_norm_w: MetalBuf,
        k_cache: MetalBuf,
        v_cache: MetalBuf,
    },
}

struct Qwen35Layer {
    in_norm: MetalBuf,
    post_norm: MetalBuf,
    attn: AttnBlock,
    router_gate: Q4Lin,
    shared_gate: Q4Lin,
    shared_up: Q4Lin,
    shared_down: Q4Lin,
    shared_expert_gate: Q4Lin,
}

struct SpectralBufs {
    v_r: MetalBuf,
    u_r_w: MetalBuf,
    u_r_s: MetalBuf,
    u_r_b: MetalBuf,
    rank: usize,
    n_buckets: usize,
    top_k: usize,
}

struct Q35Pipelines {
    embed_q4: MetalPipeline,
    rms_norm: MetalPipeline,
    qmv_q4: MetalPipeline,
    qmv_q4_small_k: MetalPipeline,
    gqa_attn_decode: MetalPipeline,
    silu_mul: MetalPipeline,
    matvec_vr_t_f16: MetalPipeline,
    strided_bucket_top3: MetalPipeline,
    sparse_lm_head_q4: MetalPipeline,
    argmax_f32: MetalPipeline,
    rotate_rht64: MetalPipeline,
    conv1d_silu: MetalPipeline,
    normalize_qk: MetalPipeline,
    gated_delta_step: MetalPipeline,
    rms_norm_gated_silu: MetalPipeline,
    attn_prep: MetalPipeline,
    mul_sigmoid_inplace: MetalPipeline,
    moe_topk8_softmax: MetalPipeline,
    switch_gate_up_silu: MetalPipeline,
    switch_down_weighted_add: MetalPipeline,
}

#[derive(Debug, Clone)]
pub struct Qwen35Options {
    pub profile: String,       // "auto" | "fast" (rht_q2) | "quality" (rht_q3) | "exact" (q4) | "stream_q2" | "stream_q4"
    pub ram_budget_gb: Option<f64>,
    pub max_seq: usize,
    pub use_spectral_head: bool,
    pub io_threads: usize,
}

impl Default for Qwen35Options {
    fn default() -> Self {
        Self {
            profile: "auto".into(),
            ram_budget_gb: None,
            max_seq: 1024,
            use_spectral_head: true,
            io_threads: 8,
        }
    }
}

pub struct Qwen35Engine {
    pub ctx: MetalCtx,
    pub cfg: Qwen35Config,
    pub arena: MetalSlabArena,
    pub active_profile: String,
    pipes: Q35Pipelines,
    embed: Q4Lin,
    lm_head: Q4Lin,
    final_norm: MetalBuf,
    layers: Vec<Qwen35Layer>,
    spectral: Option<SpectralBufs>,
    max_seq: usize,

    // Scratch buffers
    dummy: MetalBuf,
    h: MetalBuf,
    norm_out: MetalBuf,
    qkv_buf: MetalBuf,
    qkv_act: MetalBuf,
    z_buf: MetalBuf,
    a_buf: MetalBuf,
    b_buf: MetalBuf,
    gdn_out: MetalBuf,
    gdn_norm: MetalBuf,
    q_and_gate: MetalBuf,
    q_buf: MetalBuf,
    gate_attn: MetalBuf,
    k_buf: MetalBuf,
    v_buf: MetalBuf,
    attn_out: MetalBuf,
    sh_g: MetalBuf,
    sh_u: MetalBuf,
    sh_mid: MetalBuf,
    sh_out: MetalBuf,
    sh_gate_val: MetalBuf,
    router_logits: MetalBuf,
    la_logits: MetalBuf,
    top_ids_all: MetalBuf,  // [num_layers, top_k] u32
    top_w: MetalBuf,
    la_ids_all: MetalBuf,   // [num_layers, top_k] u32
    la_w: MetalBuf,
    slot_ids_all: MetalBuf, // [num_layers, top_k] u32
    x_rot: MetalBuf,
    moe_mid: MetalBuf,
    moe_mid_rot: MetalBuf,
    z_rank: MetalBuf,
    approx_logits: MetalBuf,
    cand_ids: MetalBuf,
    cand_logits: MetalBuf,
    full_logits: MetalBuf,
    argmax_out: MetalBuf,

    // Bidirectional MTLSharedEvents for Single-Command-Buffer GPU <-> CPU <-> NVMe handshake!
    gpu_ready_ev: MetalEvent,
    cpu_ready_ev: MetalEvent,
    event_seq: u64,

    pub kv_len: usize,
    pub load_ms: f64,
}

/// Hardware-relative automatic planner scaling seamlessly across 24 GB / 64 GB / 128 GB+ Macs!
pub fn plan_qwen35_profile(
    model_dir: &Path,
    working_set_bytes: u64,
    profile: &str,
    ram_budget_gb: Option<f64>,
) -> Result<(std::path::PathBuf, usize, String), String> {
    let cache_dir = model_dir.join(".semvm_cache");
    let ws_gb = working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let budget_gb = ram_budget_gb.unwrap_or(ws_gb * 0.85);
    let base_overhead_gb = 2.0; // Non-expert weights (1.6 GB) + KV/SSM + scratch
    let expert_budget_bytes = ((budget_gb - base_overhead_gb).max(1.5) * 1024.0 * 1024.0 * 1024.0) as usize;

    let (manifest_name, label, force_slots): (&str, &str, Option<usize>) = match profile {
        "fast" | "rht_q2" => ("manifest_rht_q2.json", "fast (RHT-Q2 Resident)", None),
        "quality" | "rht_q3" => ("manifest_rht_q3.json", "quality (RHT-Q3 Resident)", None),
        "exact" | "q4" => ("manifest_hyperslab_q4.json", "exact (HyperSlab Q4)", None),
        "stream_q2" => ("manifest_rht_q2.json", "stream_q2 (RHT-Q2 Zero-Copy NVMe)", Some(112)),
        "stream_q4" => ("manifest_hyperslab_q4.json", "stream_q4 (Q4 Zero-Copy NVMe)", Some(64)),
        "auto" | _ => {
            if budget_gb >= 20.5 && cache_dir.join("manifest_hyperslab_q4.json").exists() {
                ("manifest_hyperslab_q4.json", "auto -> Q4 Resident", None)
            } else if budget_gb >= 16.5 && cache_dir.join("manifest_rht_q3.json").exists() {
                ("manifest_rht_q3.json", "auto -> RHT-Q3 Resident", None)
            } else if budget_gb >= 12.2 && cache_dir.join("manifest_rht_q2.json").exists() {
                ("manifest_rht_q2.json", "auto -> RHT-Q2 Resident", None)
            } else if cache_dir.join("manifest_rht_q2.json").exists() {
                ("manifest_rht_q2.json", "auto -> RHT-Q2 Streaming", None)
            } else {
                ("manifest_hyperslab_q4.json", "auto -> Q4 Streaming", None)
            }
        }
    };

    let mpath = cache_dir.join(manifest_name);
    if !mpath.exists() {
        return Err(format!("Missing compiled slab manifest: {:?}", mpath));
    }
    let m = crate::nvme_arena::SlabManifest::load(&mpath)?;
    let cap_slots = if let Some(forced) = force_slots {
        forced
    } else if ram_budget_gb.is_some() || profile == "exact" || profile == "q4" || profile == "auto" {
        let per_layer_bytes = expert_budget_bytes / m.num_layers;
        (per_layer_bytes / m.record_bytes).clamp(16, m.num_experts)
    } else {
        // Explicit `fast` (RHT-Q2, 10.07 GB) or `quality` (RHT-Q3, 14.09 GB) resident profiles
        m.num_experts
    };
    Ok((mpath, cap_slots, format!("{} [{}/{} slots]", label, cap_slots, m.num_experts)))
}

impl Qwen35Engine {
    pub fn load(model_dir: &Path, opts: Qwen35Options) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg = Qwen35Config::from_dir(model_dir)?;
        let ctx = MetalCtx::new()?;
        let info = ctx.info();

        let (mpath, cap_slots, active_profile) = plan_qwen35_profile(
            model_dir,
            info.working_set_bytes,
            &opts.profile,
            opts.ram_budget_gb,
        )?;

        let manifest_meta = crate::nvme_arena::SlabManifest::load(&mpath)?;
        let (gu_name, dn_name) = match (manifest_meta.bits, manifest_meta.is_bf16) {
            (2, _) => ("switch_gate_up_silu_q2_f16", "switch_down_weighted_add_q2_f16"),
            (3, _) => ("switch_gate_up_silu_q3_f16", "switch_down_weighted_add_q3_f16"),
            (4, true) => ("switch_gate_up_silu_q4_bf16", "switch_down_weighted_add_q4_bf16"),
            _ => ("switch_gate_up_silu_q4_f16", "switch_down_weighted_add_q4_f16"),
        };

        let pipes = Q35Pipelines {
            embed_q4: ctx.pipeline("embed_q4")?,
            rms_norm: ctx.pipeline("rms_norm")?,
            qmv_q4: ctx.pipeline("qmv_q4")?,
            qmv_q4_small_k: ctx.pipeline("qmv_q4_small_k")?,
            gqa_attn_decode: ctx.pipeline("gqa_attn_decode")?,
            silu_mul: ctx.pipeline("silu_mul")?,
            matvec_vr_t_f16: ctx.pipeline("matvec_vr_t_f16")?,
            strided_bucket_top3: ctx.pipeline("strided_bucket_top3")?,
            sparse_lm_head_q4: ctx.pipeline("sparse_lm_head_q4")?,
            argmax_f32: ctx.pipeline("argmax_f32")?,
            rotate_rht64: ctx.pipeline("rotate_rht64")?,
            conv1d_silu: ctx.pipeline("qwen35_conv1d_silu")?,
            normalize_qk: ctx.pipeline("qwen35_normalize_qk")?,
            gated_delta_step: ctx.pipeline("qwen35_gated_delta_step")?,
            rms_norm_gated_silu: ctx.pipeline("qwen35_rms_norm_gated_silu")?,
            attn_prep: ctx.pipeline("qwen35_attn_prep")?,
            mul_sigmoid_inplace: ctx.pipeline("mul_sigmoid_inplace")?,
            moe_topk8_softmax: ctx.pipeline("moe_topk8_softmax")?,
            switch_gate_up_silu: ctx.pipeline(gu_name)?,
            switch_down_weighted_add: ctx.pipeline(dn_name)?,
        };

        // 1. Open safetensors & load ONLY non-expert backbone weights (~1.6 GB, skipping 18.8 GB switch_mlp!)
        let store = SafetensorsStore::open_dir(model_dir)?;
        let embed = Q4Lin::load(&store, &ctx, "model.embed_tokens")?;
        let lm_head = Q4Lin::load(&store, &ctx, "lm_head")?;
        let (_, final_norm) = store.load_metal_flex(&ctx, "model.norm.weight")?;

        let conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let conv_state_bytes = 3 * conv_dim * 4;
        let rec_state_bytes =
            cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * 4;
        let kv_bytes = cfg.num_key_value_heads * opts.max_seq * cfg.head_dim * 4;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{}", l);
            let (_, in_norm) = store.load_metal_flex(&ctx, &format!("{}.input_layernorm.weight", p))?;
            let (_, post_norm) = store.load_metal_flex(&ctx, &format!("{}.post_attention_layernorm.weight", p))?;

            let attn = if cfg.layer_is_linear[l] {
                let lp = format!("{}.linear_attn", p);
                AttnBlock::Linear {
                    in_proj_qkv: Q4Lin::load(&store, &ctx, &format!("{}.in_proj_qkv", lp))?,
                    in_proj_z: Q4Lin::load(&store, &ctx, &format!("{}.in_proj_z", lp))?,
                    in_proj_a: Q4Lin::load(&store, &ctx, &format!("{}.in_proj_a", lp))?,
                    in_proj_b: Q4Lin::load(&store, &ctx, &format!("{}.in_proj_b", lp))?,
                    conv1d_w: store.load_metal_flex(&ctx, &format!("{}.conv1d.weight", lp))?.1,
                    a_log: store.load_metal_flex(&ctx, &format!("{}.A_log", lp))?.1,
                    dt_bias: store.load_metal_flex(&ctx, &format!("{}.dt_bias", lp))?.1,
                    norm_w: store.load_metal_flex(&ctx, &format!("{}.norm.weight", lp))?.1,
                    out_proj: Q4Lin::load(&store, &ctx, &format!("{}.out_proj", lp))?,
                    conv_state: ctx.alloc(conv_state_bytes)?,
                    rec_state: ctx.alloc(rec_state_bytes)?,
                }
            } else {
                let ap = format!("{}.self_attn", p);
                AttnBlock::Full {
                    q_proj: Q4Lin::load(&store, &ctx, &format!("{}.q_proj", ap))?,
                    k_proj: Q4Lin::load(&store, &ctx, &format!("{}.k_proj", ap))?,
                    v_proj: Q4Lin::load(&store, &ctx, &format!("{}.v_proj", ap))?,
                    o_proj: Q4Lin::load(&store, &ctx, &format!("{}.o_proj", ap))?,
                    q_norm_w: store.load_metal_flex(&ctx, &format!("{}.q_norm.weight", ap))?.1,
                    k_norm_w: store.load_metal_flex(&ctx, &format!("{}.k_norm.weight", ap))?.1,
                    k_cache: ctx.alloc(kv_bytes)?,
                    v_cache: ctx.alloc(kv_bytes)?,
                }
            };

            let mp = format!("{}.mlp", p);
            layers.push(Qwen35Layer {
                in_norm,
                post_norm,
                attn,
                router_gate: Q4Lin::load(&store, &ctx, &format!("{}.gate", mp))?,
                shared_gate: Q4Lin::load(&store, &ctx, &format!("{}.shared_expert.gate_proj", mp))?,
                shared_up: Q4Lin::load(&store, &ctx, &format!("{}.shared_expert.up_proj", mp))?,
                shared_down: Q4Lin::load(&store, &ctx, &format!("{}.shared_expert.down_proj", mp))?,
                shared_expert_gate: Q4Lin::load(&store, &ctx, &format!("{}.shared_expert_gate", mp))?,
            });
        }
        // Release mmap shards immediately before allocating expert slab buffers!
        drop(store);

        // 2. Open Zero-Copy Metal Slab Arena (Resident OR Streaming!)
        let arena = MetalSlabArena::open(&ctx, &mpath, cap_slots, opts.io_threads)?;

        // 3. Load optional SpectralLMHead
        let spectral = if opts.use_spectral_head {
            let sp_path = model_dir.join(".semvm_cache/spectral_lm_head.safetensors");
            if sp_path.exists() {
                let sf = SafetensorsFile::open(&sp_path)?;
                let (vm, v_r) = sf.load_metal(&ctx, "v_r")?;
                let (_, u_r_w) = sf.load_metal(&ctx, "u_r_w")?;
                let (_, u_r_s) = sf.load_metal(&ctx, "u_r_s")?;
                let (_, u_r_b) = sf.load_metal(&ctx, "u_r_b")?;
                Some(SpectralBufs {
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

        let h_dim = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
        let gpu_ready_ev = ctx.create_event()?;
        let cpu_ready_ev = ctx.create_event()?;
        let per_layer_ids_bytes = cfg.num_hidden_layers * cfg.top_k * 4;

        Ok(Self {
            dummy: ctx.alloc(64)?,
            h: ctx.alloc(h_dim * 4)?,
            norm_out: ctx.alloc(h_dim * 4)?,
            qkv_buf: ctx.alloc(conv_dim * 4)?,
            qkv_act: ctx.alloc(conv_dim * 4)?,
            z_buf: ctx.alloc(val_dim * 4)?,
            a_buf: ctx.alloc(cfg.linear_num_value_heads * 4)?,
            b_buf: ctx.alloc(cfg.linear_num_value_heads * 4)?,
            gdn_out: ctx.alloc(val_dim * 4)?,
            gdn_norm: ctx.alloc(val_dim * 4)?,
            q_and_gate: ctx.alloc(q_dim * 2 * 4)?,
            q_buf: ctx.alloc(q_dim * 4)?,
            gate_attn: ctx.alloc(q_dim * 4)?,
            k_buf: ctx.alloc(kv_dim * 4)?,
            v_buf: ctx.alloc(kv_dim * 4)?,
            attn_out: ctx.alloc(q_dim * 4)?,
            sh_g: ctx.alloc(cfg.shared_intermediate_size * 4)?,
            sh_u: ctx.alloc(cfg.shared_intermediate_size * 4)?,
            sh_mid: ctx.alloc(cfg.shared_intermediate_size * 4)?,
            sh_out: ctx.alloc(h_dim * 4)?,
            sh_gate_val: ctx.alloc(16)?,
            router_logits: ctx.alloc(cfg.num_experts * 4)?,
            la_logits: ctx.alloc(cfg.num_experts * 4)?,
            top_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            top_w: ctx.alloc(cfg.top_k * 4)?,
            la_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            la_w: ctx.alloc(cfg.top_k * 4)?,
            slot_ids_all: ctx.alloc(per_layer_ids_bytes)?,
            x_rot: ctx.alloc(h_dim * 4)?,
            moe_mid: ctx.alloc(cfg.top_k * cfg.moe_intermediate_size * 4)?,
            moe_mid_rot: ctx.alloc(cfg.top_k * cfg.moe_intermediate_size * 4)?,
            z_rank: ctx.alloc(1024 * 4)?,
            approx_logits: ctx.alloc(cfg.vocab_size * 4)?,
            cand_ids: ctx.alloc(4096 * 4)?,
            cand_logits: ctx.alloc(4096 * 4)?,
            full_logits: ctx.alloc(cfg.vocab_size * 4)?,
            argmax_out: ctx.alloc(16)?,
            gpu_ready_ev,
            cpu_ready_ev,
            event_seq: 0,
            ctx,
            cfg,
            arena,
            active_profile,
            pipes,
            embed,
            lm_head,
            final_norm,
            layers,
            spectral,
            max_seq: opts.max_seq,
            kv_len: 0,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn has_spectral(&self) -> bool {
        self.spectral.is_some()
    }

    pub fn reset_state(&mut self) {
        self.kv_len = 0;
        for layer in &mut self.layers {
            if let AttnBlock::Linear { conv_state, rec_state, .. } = &mut layer.attn {
                let c_len = conv_state.len();
                let r_len = rec_state.len();
                unsafe {
                    std::ptr::write_bytes(conv_state.as_mut_ptr(), 0, c_len);
                    std::ptr::write_bytes(rec_state.as_mut_ptr(), 0, r_len);
                }
            }
        }
    }

    fn switch_args(&self) -> SwitchArgs {
        let m = &self.arena.manifest;
        SwitchArgs {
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
            hidden_size: self.cfg.hidden_size as u32,
            moe_inter: self.cfg.moe_intermediate_size as u32,
            bits: m.bits,
            is_bf16: if m.is_bf16 { 1 } else { 0 },
            top_k: self.cfg.top_k as u32,
            _pad: 0,
        }
    }

    fn encode_qmv(&self, cmd: &mut MetalCmd, lin: &Q4Lin, x: &MetalBuf, out: &MetalBuf, add_residual: bool) {
        let args = QmvArgs {
            out_dim: lin.out_dim as u32,
            in_dim: lin.in_dim as u32,
            is_bf16: if lin.is_bf16 { 1 } else { 0 },
            flags: if add_residual { 2 } else { 0 },
        };
        cmd.dispatch(
            &self.pipes.qmv_q4,
            (((lin.out_dim + 7) / 8) as u32, 1, 1),
            (128, 1, 1),
            &[&lin.w, &lin.s, &lin.b, x, &self.dummy, out],
            &args,
        );
    }

    /// Encode Attention + Shared Expert + Router for layer `l` into `cmd` (leaving `top_ids`, `top_w`, `sh_out`, `sh_gate_val`, `norm_out` ready).
    fn encode_layer_pre_moe(&self, cmd: &mut MetalCmd, l: usize, pos: usize) {
        let layer = &self.layers[l];
        let h_dim = self.cfg.hidden_size as u32;
        let rms_args = RmsArgs {
            dim: h_dim,
            eps: self.cfg.rms_norm_eps,
            is_bf16: 1,
            _pad: 0,
        };

        // 1. Input RMSNorm
        cmd.dispatch(
            &self.pipes.rms_norm,
            (1, 1, 1),
            (256, 1, 1),
            &[&self.h, &layer.in_norm, &self.norm_out],
            &rms_args,
        );

        // 2. Attention (GatedDeltaNet OR Partial-RoPE Gated Full Attention)
        match &layer.attn {
            AttnBlock::Linear {
                in_proj_qkv,
                in_proj_z,
                in_proj_a,
                in_proj_b,
                conv1d_w,
                a_log,
                dt_bias,
                norm_w,
                out_proj,
                conv_state,
                rec_state,
            } => {
                self.encode_qmv(cmd, in_proj_qkv, &self.norm_out, &self.qkv_buf, false);
                self.encode_qmv(cmd, in_proj_z, &self.norm_out, &self.z_buf, false);
                self.encode_qmv(cmd, in_proj_a, &self.norm_out, &self.a_buf, false);
                self.encode_qmv(cmd, in_proj_b, &self.norm_out, &self.b_buf, false);

                let conv_dim = (self.cfg.linear_num_key_heads * self.cfg.linear_key_head_dim * 2
                    + self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim) as u32;
                let c_args = ConvArgs { conv_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(
                    &self.pipes.conv1d_silu,
                    ((conv_dim + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&self.qkv_buf, conv_state, conv1d_w, &self.qkv_act],
                    &c_args,
                );

                let nqk_args = NormQkArgs {
                    num_k_heads: self.cfg.linear_num_key_heads as u32,
                    head_k_dim: self.cfg.linear_key_head_dim as u32,
                    eps: 1e-6,
                    inv_scale: 1.0 / (self.cfg.linear_key_head_dim as f32).sqrt(),
                };
                cmd.dispatch(
                    &self.pipes.normalize_qk,
                    ((self.cfg.linear_num_key_heads * 2) as u32, 1, 1),
                    (128, 1, 1),
                    &[&self.qkv_act],
                    &nqk_args,
                );

                let gdn_args = GdnArgs {
                    num_k_heads: self.cfg.linear_num_key_heads as u32,
                    num_v_heads: self.cfg.linear_num_value_heads as u32,
                    head_k_dim: self.cfg.linear_key_head_dim as u32,
                    head_v_dim: self.cfg.linear_value_head_dim as u32,
                };
                let gdn_rows = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim;
                cmd.dispatch(
                    &self.pipes.gated_delta_step,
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
                    num_v_heads: self.cfg.linear_num_value_heads as u32,
                    head_v_dim: self.cfg.linear_value_head_dim as u32,
                    eps: self.cfg.rms_norm_eps,
                    is_bf16: 1,
                };
                cmd.dispatch(
                    &self.pipes.rms_norm_gated_silu,
                    (self.cfg.linear_num_value_heads as u32, 1, 1),
                    (128, 1, 1),
                    &[&self.gdn_out, &self.z_buf, norm_w, &self.gdn_norm],
                    &ng_args,
                );

                self.encode_qmv(cmd, out_proj, &self.gdn_norm, &self.h, true);
            }
            AttnBlock::Full {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                q_norm_w,
                k_norm_w,
                k_cache,
                v_cache,
            } => {
                self.encode_qmv(cmd, q_proj, &self.norm_out, &self.q_and_gate, false);
                self.encode_qmv(cmd, k_proj, &self.norm_out, &self.k_buf, false);
                self.encode_qmv(cmd, v_proj, &self.norm_out, &self.v_buf, false);

                let prep_args = Q35AttnPrepArgs {
                    n_heads: self.cfg.num_attention_heads as u32,
                    n_kv_heads: self.cfg.num_key_value_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    rot_dim: self.cfg.rot_dim as u32,
                    pos: pos as u32,
                    max_seq: self.max_seq as u32,
                    rope_theta: self.cfg.rope_theta,
                    rms_eps: self.cfg.rms_norm_eps,
                };
                cmd.dispatch(
                    &self.pipes.attn_prep,
                    ((self.cfg.num_attention_heads + self.cfg.num_key_value_heads) as u32, 1, 1),
                    (self.cfg.head_dim as u32, 1, 1),
                    &[
                        &self.q_and_gate,
                        &self.k_buf,
                        &self.v_buf,
                        q_norm_w,
                        k_norm_w,
                        &self.q_buf,
                        &self.gate_attn,
                        k_cache,
                        v_cache,
                    ],
                    &prep_args,
                );

                let attn_args = AttnArgs {
                    n_heads: self.cfg.num_attention_heads as u32,
                    n_kv_heads: self.cfg.num_key_value_heads as u32,
                    head_dim: self.cfg.head_dim as u32,
                    seq_len: (pos + 1) as u32,
                    max_seq: self.max_seq as u32,
                    scale: 1.0 / (self.cfg.head_dim as f32).sqrt(),
                    _pad0: 0,
                    _pad1: 0,
                };
                cmd.dispatch(
                    &self.pipes.gqa_attn_decode,
                    (self.cfg.num_attention_heads as u32, 1, 1),
                    (256, 1, 1),
                    &[&self.q_buf, k_cache, v_cache, &self.attn_out],
                    &attn_args,
                );

                let q_dim = (self.cfg.num_attention_heads * self.cfg.head_dim) as u32;
                let e_args = ElemArgs { n: q_dim, _p0: 0, _p1: 0, _p2: 0 };
                cmd.dispatch(
                    &self.pipes.mul_sigmoid_inplace,
                    ((q_dim + 255) / 256, 1, 1),
                    (256, 1, 1),
                    &[&self.attn_out, &self.gate_attn],
                    &e_args,
                );

                self.encode_qmv(cmd, o_proj, &self.attn_out, &self.h, true);
            }
        }

        // 3. Post-Attention RMSNorm
        cmd.dispatch(
            &self.pipes.rms_norm,
            (1, 1, 1),
            (256, 1, 1),
            &[&self.h, &layer.post_norm, &self.norm_out],
            &rms_args,
        );

        // 4. Shared Expert (runs completely resident on GPU!)
        self.encode_qmv(cmd, &layer.shared_gate, &self.norm_out, &self.sh_g, false);
        self.encode_qmv(cmd, &layer.shared_up, &self.norm_out, &self.sh_u, false);
        let se_args = ElemArgs { n: self.cfg.shared_intermediate_size as u32, _p0: 0, _p1: 0, _p2: 0 };
        cmd.dispatch(
            &self.pipes.silu_mul,
            ((se_args.n + 255) / 256, 1, 1),
            (256, 1, 1),
            &[&self.sh_g, &self.sh_u, &self.sh_mid],
            &se_args,
        );
        self.encode_qmv(cmd, &layer.shared_down, &self.sh_mid, &self.sh_out, false);
        self.encode_qmv(cmd, &layer.shared_expert_gate, &self.norm_out, &self.sh_gate_val, false);

        // 5. Router Top-8 Softmax (writes into per-layer slice at `l * top_k * 4`!)
        let ids_off = (l * self.cfg.top_k * 4) as u64;
        self.encode_qmv(cmd, &layer.router_gate, &self.norm_out, &self.router_logits, false);
        let r_args = RouterArgs {
            num_experts: self.cfg.num_experts as u32,
            top_k: self.cfg.top_k as u32,
            _p0: 0,
            _p1: 0,
        };
        cmd.dispatch_with_offsets(
            &self.pipes.moe_topk8_softmax,
            (1, 1, 1),
            (256, 1, 1),
            &[(&self.router_logits, 0), (&self.top_ids_all, ids_off), (&self.top_w, 0)],
            &r_args,
        );

        // 5b. Streaming Lookahead Router: predict layer `l+1` experts from `norm_out` right here on GPU!
        if !self.arena.is_resident && l + 1 < self.cfg.num_hidden_layers {
            self.encode_qmv(cmd, &self.layers[l + 1].router_gate, &self.norm_out, &self.la_logits, false);
            cmd.dispatch_with_offsets(
                &self.pipes.moe_topk8_softmax,
                (1, 1, 1),
                (256, 1, 1),
                &[(&self.la_logits, 0), (&self.la_ids_all, ids_off), (&self.la_w, 0)],
                &r_args,
            );
        }
    }

    /// Encode SwitchGLU (with optional RHT-64 fast Walsh-Hadamard rotations) for layer `l`.
    fn encode_layer_moe(&self, cmd: &mut MetalCmd, l: usize, slot_buf: &MetalBuf, slot_off: u64) {
        let use_rht = self.arena.manifest.rht_block_size == 64;
        let sw_args = self.switch_args();
        let slab_buf = &self.arena.layer_bufs[l];

        let x_for_moe = if use_rht {
            let ea = ElemArgs { n: self.cfg.hidden_size as u32, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(
                &self.pipes.rotate_rht64,
                ((self.cfg.hidden_size / 64) as u32, 1, 1),
                (64, 1, 1),
                &[&self.norm_out, &self.x_rot],
                &ea,
            );
            &self.x_rot
        } else {
            &self.norm_out
        };

        cmd.dispatch_with_offsets(
            &self.pipes.switch_gate_up_silu,
            (((self.cfg.moe_intermediate_size + 3) / 4) as u32, self.cfg.top_k as u32, 1),
            (128, 1, 1),
            &[(slab_buf, 0), (x_for_moe, 0), (slot_buf, slot_off), (&self.moe_mid, 0)],
            &sw_args,
        );

        let mid_for_down = if use_rht {
            let total_mid = (self.cfg.top_k * self.cfg.moe_intermediate_size) as u32;
            let ea = ElemArgs { n: total_mid, _p0: 0, _p1: 0, _p2: 0 };
            cmd.dispatch(
                &self.pipes.rotate_rht64,
                (total_mid / 64, 1, 1),
                (64, 1, 1),
                &[&self.moe_mid, &self.moe_mid_rot],
                &ea,
            );
            &self.moe_mid_rot
        } else {
            &self.moe_mid
        };

        cmd.dispatch_with_offsets(
            &self.pipes.switch_down_weighted_add,
            (((self.cfg.hidden_size + 3) / 4) as u32, 1, 1),
            (128, 1, 1),
            &[
                (slab_buf, 0),
                (mid_for_down, 0),
                (slot_buf, slot_off),
                (&self.top_w, 0),
                (&self.sh_out, 0),
                (&self.sh_gate_val, 0),
                (&self.h, 0),
            ],
            &sw_args,
        );
    }

    fn encode_embed(&self, cmd: &mut MetalCmd, token_id: u32) {
        let emb_args = EmbedArgs {
            token_id,
            hidden_size: self.cfg.hidden_size as u32,
            is_bf16: if self.embed.is_bf16 { 1 } else { 0 },
            _pad: 0,
        };
        let n_words = (self.cfg.hidden_size / 8) as u32;
        cmd.dispatch(
            &self.pipes.embed_q4,
            ((n_words + 63) / 64, 1, 1),
            (64, 1, 1),
            &[&self.embed.w, &self.embed.s, &self.embed.b, &self.h],
            &emb_args,
        );
    }

    fn encode_final_norm(&self, cmd: &mut MetalCmd) {
        let rms_args = RmsArgs {
            dim: self.cfg.hidden_size as u32,
            eps: self.cfg.rms_norm_eps,
            is_bf16: 1,
            _pad: 0,
        };
        cmd.dispatch(
            &self.pipes.rms_norm,
            (1, 1, 1),
            (256, 1, 1),
            &[&self.h, &self.final_norm, &self.norm_out],
            &rms_args,
        );
    }

    fn encode_greedy_head(&self, cmd: &mut MetalCmd) {
        if let Some(ref sp) = self.spectral {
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
            let n_cands = (sp.n_buckets * sp.top_k) as u32;
            let s_args = SparseLmArgs {
                n_cands,
                hidden_size: self.cfg.hidden_size as u32,
                is_bf16: if self.lm_head.is_bf16 { 1 } else { 0 },
                _pad: 0,
            };
            cmd.dispatch(
                &self.pipes.sparse_lm_head_q4,
                ((n_cands + 3) / 4, 1, 1),
                (128, 1, 1),
                &[&self.lm_head.w, &self.lm_head.s, &self.lm_head.b, &self.norm_out, &self.cand_ids, &self.cand_logits],
                &s_args,
            );
            let a_args = ArgmaxArgs { n: n_cands, map_ids: 1, _p0: 0, _p1: 0 };
            cmd.dispatch(
                &self.pipes.argmax_f32,
                (1, 1, 1),
                (256, 1, 1),
                &[&self.cand_logits, &self.cand_ids, &self.argmax_out],
                &a_args,
            );
        } else {
            self.encode_qmv(cmd, &self.lm_head, &self.norm_out, &self.full_logits, false);
            let a_args = ArgmaxArgs { n: self.cfg.vocab_size as u32, map_ids: 0, _p0: 0, _p1: 0 };
            cmd.dispatch(
                &self.pipes.argmax_f32,
                (1, 1, 1),
                (256, 1, 1),
                &[&self.full_logits, &self.dummy, &self.argmax_out],
                &a_args,
            );
        }
    }

    /// Run 1 full forward step through all 40 layers (optionally fusing `greedy_head` in the SAME cmdbuf!).
    /// - Resident mode: ALL 40 layers + head execute in **1 SINGLE `MTLCommandBuffer` (ZERO CPU SYNC!)**.
    /// - Streaming mode: **Single-Command-Buffer Bidirectional `MTLSharedEvent` Handshake**
    ///   (`gpu_ready_ev` <-> `cpu_ready_ev`) — ZERO per-layer command-buffer flush, ~200 ns wakeup on
    ///   cache hits, and Lookahead NVMe `pread()` directly into `MTLBuffer` slots!
    fn forward_one(&mut self, token_id: u32, pos: usize, with_greedy_head: bool) -> Result<(), String> {
        let n_layers = self.cfg.num_hidden_layers;
        let k = self.cfg.top_k;

        if self.arena.is_resident {
            let mut cmd = self.ctx.begin_cmd()?;
            self.encode_embed(&mut cmd, token_id);
            for l in 0..n_layers {
                self.encode_layer_pre_moe(&mut cmd, l, pos);
                self.encode_layer_moe(&mut cmd, l, &self.top_ids_all, (l * k * 4) as u64);
            }
            self.encode_final_norm(&mut cmd);
            if with_greedy_head {
                self.encode_greedy_head(&mut cmd);
            }
            cmd.commit_and_wait()?;
            return Ok(());
        }

        // Streaming mode: ONE command buffer for the ENTIRE 40-layer forward pass + head!
        let base_seq = self.event_seq;
        self.event_seq += n_layers as u64;

        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_embed(&mut cmd, token_id);
        for l in 0..n_layers {
            let seq = base_seq + l as u64 + 1;
            self.encode_layer_pre_moe(&mut cmd, l, pos);
            cmd.signal_event(&self.gpu_ready_ev, seq);
            cmd.wait_event(&self.cpu_ready_ev, seq);
            self.encode_layer_moe(&mut cmd, l, &self.slot_ids_all, (l * k * 4) as u64);
        }
        self.encode_final_norm(&mut cmd);
        if with_greedy_head {
            self.encode_greedy_head(&mut cmd);
        }
        let pending = cmd.commit_async();

        let mut prev_slots = [0u32; 8];
        let mut active_slots = [0u32; 8];
        let mut has_prev = false;

        for l in 0..n_layers {
            let seq = base_seq + l as u64 + 1;
            // Ultra-low-latency (~200 ns!) spin-poll on Apple Silicon unified-memory MTLSharedEvent
            while self.gpu_ready_ev.value() < seq {
                std::hint::spin_loop();
            }

            // Unpin layer `l-1` now that GPU already completed `l-1` MoE & `l` pre-MoE!
            if has_prev {
                self.arena.unpin_layer(l - 1, &prev_slots[..k]);
            }

            let base_i = l * k;
            let mut eids = [0u32; 8];
            eids[..k].copy_from_slice(&self.top_ids_all.as_slice::<u32>(n_layers * k)[base_i..base_i + k]);

            // Immediately enqueue async Lookahead Prefetch for layer `l+1` directly into its `MTLBuffer`!
            if l + 1 < n_layers {
                let mut la = [0u32; 8];
                la[..k].copy_from_slice(&self.la_ids_all.as_slice::<u32>(n_layers * k)[base_i..base_i + k]);
                self.arena.prefetch_async(l + 1, &la[..k]);
            }

            // Resolve & pin layer `l` experts directly into `MTLBuffer` slots (~0.5 us on cache hit!)
            self.arena.resolve_and_pin(l, &eids[..k], &mut active_slots[..k])?;
            self.slot_ids_all.as_mut_slice::<u32>(n_layers * k)[base_i..base_i + k]
                .copy_from_slice(&active_slots[..k]);

            // Resume GPU immediately without ever flushing the command stream!
            self.cpu_ready_ev.signal_cpu(seq);

            prev_slots = active_slots;
            has_prev = true;
        }

        pending.wait()?;
        if has_prev {
            self.arena.unpin_layer(n_layers - 1, &prev_slots[..k]);
        }
        Ok(())
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        let k = self.cfg.top_k;
        if self.arena.is_resident {
            for chunk in tokens.chunks(16) {
                let mut cmd = self.ctx.begin_cmd()?;
                for &tok in chunk {
                    let pos = self.kv_len;
                    if pos >= self.max_seq {
                        return Err("KV cache overflow".into());
                    }
                    self.encode_embed(&mut cmd, tok);
                    for l in 0..self.cfg.num_hidden_layers {
                        self.encode_layer_pre_moe(&mut cmd, l, pos);
                        self.encode_layer_moe(&mut cmd, l, &self.top_ids_all, (l * k * 4) as u64);
                    }
                    self.encode_final_norm(&mut cmd);
                    self.kv_len += 1;
                }
                cmd.commit_and_wait()?;
            }
            return Ok(());
        }
        for &tok in tokens {
            let pos = self.kv_len;
            if pos >= self.max_seq {
                return Err("KV cache overflow".into());
            }
            self.forward_one(tok, pos, false)?;
            self.kv_len += 1;
        }
        Ok(())
    }

    pub fn current_greedy(&mut self) -> Result<u32, String> {
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_greedy_head(&mut cmd);
        cmd.commit_and_wait()?;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    pub fn step_greedy(&mut self, token_id: u32) -> Result<u32, String> {
        let pos = self.kv_len;
        if pos >= self.max_seq {
            return Err("KV cache overflow".into());
        }
        self.forward_one(token_id, pos, true)?;
        self.kv_len += 1;
        Ok(self.argmax_out.as_slice::<u32>(1)[0])
    }

    /// Sample next token from current `norm_out` using `SpectralLMHead` (M=1536 exact candidates!) or full logits.
    pub fn sample_current(&mut self, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        let mut cmd = self.ctx.begin_cmd()?;
        if let Some(ref sp) = self.spectral {
            let n_cands = sp.n_buckets * sp.top_k;
            let vr_args = VrProjArgs { hidden_size: self.cfg.hidden_size as u32, rank: sp.rank as u32, _p0: 0, _p1: 0 };
            cmd.dispatch(&self.pipes.matvec_vr_t_f16, (((sp.rank + 3) / 4) as u32, 1, 1), (128, 1, 1), &[&sp.v_r, &self.norm_out, &self.z_rank], &vr_args);
            let u_args = QmvArgs { out_dim: self.cfg.vocab_size as u32, in_dim: sp.rank as u32, is_bf16: 0, flags: 0 };
            cmd.dispatch(&self.pipes.qmv_q4_small_k, (((self.cfg.vocab_size + 127) / 128) as u32, 1, 1), (128, 1, 1), &[&sp.u_r_w, &sp.u_r_s, &sp.u_r_b, &self.z_rank, &self.approx_logits], &u_args);
            let b_args = BucketArgs { vocab_size: self.cfg.vocab_size as u32, n_buckets: sp.n_buckets as u32, _p0: 0, _p1: 0 };
            cmd.dispatch(&self.pipes.strided_bucket_top3, (((sp.n_buckets + 63) / 64) as u32, 1, 1), (64, 1, 1), &[&self.approx_logits, &self.cand_ids], &b_args);
            let s_args = SparseLmArgs { n_cands: n_cands as u32, hidden_size: self.cfg.hidden_size as u32, is_bf16: if self.lm_head.is_bf16 { 1 } else { 0 }, _pad: 0 };
            cmd.dispatch(&self.pipes.sparse_lm_head_q4, (((n_cands + 3) / 4) as u32, 1, 1), (128, 1, 1), &[&self.lm_head.w, &self.lm_head.s, &self.lm_head.b, &self.norm_out, &self.cand_ids, &self.cand_logits], &s_args);
            cmd.commit_and_wait()?;
            Ok(sampler.sample_sparse(self.cand_ids.as_slice::<u32>(n_cands), self.cand_logits.as_slice::<f32>(n_cands), history))
        } else {
            self.encode_qmv(&mut cmd, &self.lm_head, &self.norm_out, &self.full_logits, false);
            cmd.commit_and_wait()?;
            Ok(sampler.sample_dense(self.full_logits.as_slice::<f32>(self.cfg.vocab_size), history))
        }
    }

    pub fn step_sample(&mut self, token_id: u32, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        let pos = self.kv_len;
        if pos >= self.max_seq {
            return Err("KV cache overflow".into());
        }
        self.forward_one(token_id, pos, false)?;
        self.kv_len += 1;
        self.sample_current(sampler, history)
    }

    /// Exact full-vocab logits after feeding 1 token (used to compute real held-out Perplexity!).
    pub fn forward_full_logits(&mut self, token_id: u32) -> Result<&[f32], String> {
        let pos = self.kv_len;
        self.forward_one(token_id, pos, false)?;
        self.kv_len += 1;
        let mut cmd = self.ctx.begin_cmd()?;
        self.encode_qmv(&mut cmd, &self.lm_head, &self.norm_out, &self.full_logits, false);
        cmd.commit_and_wait()?;
        Ok(self.full_logits.as_slice::<f32>(self.cfg.vocab_size))
    }

    /// Compute exact held-out perplexity on a token sequence (matches `mlx-lm` `cross_entropy`!).
    pub fn eval_ppl(&mut self, tokens: &[u32]) -> Result<f64, String> {
        if tokens.len() < 2 {
            return Err("need at least 2 tokens for PPL".into());
        }
        self.reset_state();
        let mut total_nll = 0.0f64;
        let n = tokens.len() - 1;
        for i in 0..n {
            let logits = self.forward_full_logits(tokens[i])?;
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

    pub fn arena_stats(&self) -> ArenaStats {
        self.arena.stats()
    }
}
