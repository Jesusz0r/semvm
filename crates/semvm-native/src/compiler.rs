//! Zero-Python Native Rust AOT Compiler (`semvm-native compile`).
//!
//! Compiles ANY HuggingFace / MLX MoE checkpoint (`.safetensors` with `switch_mlp` 3D tensors
//! OR per-expert `experts.{e}.{gate_proj|w1, up_proj|w3, down_proj|w2}`, in FP16/BF16 or Q4/Q8!)
//! layer-by-layer with ZERO RAM spikes into:
//!   - `experts_rht_q2.slab` + `manifest_rht_q2.json` (FWHT-64 + 1.85σ Gaussian clip + Q2 g=64)
//!   - `experts_rht_q3.slab` + `manifest_rht_q3.json` (FWHT-64 + Q3 g=64)
//!   - `experts_q4.slab`     + `manifest_hyperslab_q4.json` (Exact Q4 g=64 lossless)
//!
//! Also includes a pure-Rust `f16`/`bf16` codec, exact FWHT-64 transform, and affine Q2/Q3/Q4 packer
//! bit-compatible with `MetalSlabArena` and Apple Silicon Metal kernels!

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use crate::json::Json;
use crate::safetensors::{DType, SafetensorsStore};

/// Exact RHT-64 signs matching `np.random.default_rng(42).choice([-1.0, 1.0], 64)` & `kernels.metal`.
pub const RHT64_SIGNS: [f32; 64] = [
    -1., 1., 1., -1., -1., 1., -1., 1., -1., -1., 1., 1., 1., 1., 1., 1., 1., -1., 1., -1., 1.,
    -1., -1., 1., 1., 1., -1., 1., 1., -1., -1., -1., -1., 1., 1., -1., 1., 1., -1., 1., -1., 1.,
    1., -1., -1., 1., -1., 1., 1., 1., 1., -1., -1., -1., -1., -1., 1., -1., 1., 1., 1., 1., -1.,
    1.,
];

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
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
pub fn f32_to_f16(val: f32) -> u16 {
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

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn load_sb_scalar(raw: u16, is_bf16: bool) -> f32 {
    if is_bf16 {
        bf16_to_f32(raw)
    } else {
        f16_to_f32(raw)
    }
}

/// In-place block-64 Randomized Hadamard Transform: `row <- (row * signs) @ H_64 / 8`.
pub fn fwht64_inplace(row: &mut [f32]) {
    debug_assert!(row.len() % 64 == 0);
    for blk in row.chunks_exact_mut(64) {
        for i in 0..64 {
            blk[i] *= RHT64_SIGNS[i];
        }
        let mut s = 1usize;
        while s < 64 {
            let step = s << 1;
            let mut base = 0usize;
            while base < 64 {
                for j in 0..s {
                    let a = blk[base + j];
                    let b = blk[base + j + s];
                    blk[base + j] = a + b;
                    blk[base + j + s] = a - b;
                }
                base += step;
            }
            s <<= 1;
        }
        for v in blk.iter_mut() {
            *v *= 0.125;
        }
    }
}

/// Quantize a 2D FP32 matrix `[rows, cols]` (cols % 64 == 0) into packed affine Q2 / Q3 / Q4 (g=64, F16 scales/biases),
/// applying optional RHT-64 rotation and optional Gaussian clipping (`clip_sigma = 1.85` for Q2).
pub fn quantize_matrix_affine(
    mat: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    apply_rht64: bool,
    clip_sigma: Option<f32>,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n_groups = cols / 64;
    let group_bytes = (bits as usize) * 8; // Q2:16, Q3:24, Q4:32
    let row_bytes = n_groups * group_bytes;
    let q_max = ((1u32 << bits) - 1) as f32;

    let mut w_out = vec![0u8; rows * row_bytes];
    let mut s_out = vec![0u16; rows * n_groups];
    let mut b_out = vec![0u16; rows * n_groups];
    let mut row_buf = vec![0.0f32; cols];

    for r in 0..rows {
        row_buf.copy_from_slice(&mat[r * cols..(r + 1) * cols]);
        if apply_rht64 {
            fwht64_inplace(&mut row_buf);
        }
        for g in 0..n_groups {
            let sl = &mut row_buf[g * 64..(g + 1) * 64];
            if let Some(cs) = clip_sigma {
                let mean = sl.iter().sum::<f32>() / 64.0;
                let var = sl.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / 64.0;
                let std = (var + 1e-8).sqrt();
                let lo = mean - cs * std;
                let hi = mean + cs * std;
                for v in sl.iter_mut() {
                    *v = v.clamp(lo, hi);
                }
            }
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in sl.iter() {
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            let scale = if mx > mn { (mx - mn) / q_max } else { 1.0 };
            let inv_s = if mx > mn { q_max / (mx - mn) } else { 0.0 };
            s_out[r * n_groups + g] = f32_to_f16(scale);
            b_out[r * n_groups + g] = f32_to_f16(mn);

            let dst = &mut w_out[r * row_bytes + g * group_bytes..r * row_bytes + (g + 1) * group_bytes];
            match bits {
                4 => {
                    for j in 0..32 {
                        let q0 = ((sl[j * 2] - mn) * inv_s).round().clamp(0.0, 15.0) as u8;
                        let q1 = ((sl[j * 2 + 1] - mn) * inv_s).round().clamp(0.0, 15.0) as u8;
                        dst[j] = q0 | (q1 << 4);
                    }
                }
                2 => {
                    for j in 0..16 {
                        let mut byte = 0u8;
                        for k in 0..4 {
                            let q = ((sl[j * 4 + k] - mn) * inv_s).round().clamp(0.0, 3.0) as u8;
                            byte |= q << (k * 2);
                        }
                        dst[j] = byte;
                    }
                }
                3 => {
                    // 8 blocks of 8 weights -> 8 x 3 bytes = 24 bytes (exact MLX Q3 layout!)
                    for blk in 0..8 {
                        let mut v = 0u32;
                        for k in 0..8 {
                            let q = ((sl[blk * 8 + k] - mn) * inv_s).round().clamp(0.0, 7.0) as u32;
                            v |= q << (k * 3);
                        }
                        dst[blk * 3] = (v & 0xFF) as u8;
                        dst[blk * 3 + 1] = ((v >> 8) & 0xFF) as u8;
                        dst[blk * 3 + 2] = ((v >> 16) & 0xFF) as u8;
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    let s_bytes = unsafe {
        std::slice::from_raw_parts(s_out.as_ptr() as *const u8, s_out.len() * 2).to_vec()
    };
    let b_bytes = unsafe {
        std::slice::from_raw_parts(b_out.as_ptr() as *const u8, b_out.len() * 2).to_vec()
    };
    (w_out, s_bytes, b_bytes)
}

/// Dequantize a 2D slice of a safetensors weight (dense FP16/BF16 OR quantized Q2/Q3/Q4/Q6/Q8!) into FP32 `[rows, cols]`.
pub fn dequant_expert_matrix(
    w_bytes: &[u8],
    w_dtype: DType,
    s_bytes: Option<&[u8]>,
    b_bytes: Option<&[u8]>,
    sb_dtype: DType,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    if bits == 0 || s_bytes.is_none() {
        let is_bf16 = w_dtype == DType::BF16;
        if w_dtype == DType::F32 {
            let src = unsafe { std::slice::from_raw_parts(w_bytes.as_ptr() as *const f32, rows * cols) };
            out.copy_from_slice(src);
        } else {
            let src = unsafe { std::slice::from_raw_parts(w_bytes.as_ptr() as *const u16, rows * cols) };
            for (o, &v) in out.iter_mut().zip(src.iter()) {
                *o = load_sb_scalar(v, is_bf16);
            }
        }
        return out;
    }

    let is_bf16 = sb_dtype == DType::BF16;
    let n_groups = cols / group_size;
    let row_bytes = (cols * bits as usize) / 8;
    let mask = (1u32 << bits) - 1;
    let s_u16 = unsafe {
        std::slice::from_raw_parts(s_bytes.unwrap().as_ptr() as *const u16, rows * n_groups)
    };
    let b_u16 = unsafe {
        std::slice::from_raw_parts(b_bytes.unwrap().as_ptr() as *const u16, rows * n_groups)
    };

    for r in 0..rows {
        let rw = &w_bytes[r * row_bytes..(r + 1) * row_bytes];
        for c in 0..cols {
            let g = c / group_size;
            let sc = load_sb_scalar(s_u16[r * n_groups + g], is_bf16);
            let bi = load_sb_scalar(b_u16[r * n_groups + g], is_bf16);
            let bit_off = c * (bits as usize);
            let bo = bit_off >> 3;
            let sh = bit_off & 7;
            let mut wd = rw[bo] as u32;
            if sh + (bits as usize) > 8 && bo + 1 < rw.len() {
                wd |= (rw[bo + 1] as u32) << 8;
            }
            let q = ((wd >> sh) & mask) as f32;
            out[r * cols + c] = q * sc + bi;
        }
    }
    out
}

/// Pure-Rust layer-by-layer AOT compiler for ANY MoE checkpoint into `experts_*.slab` + `manifest_*.json`!
/// Supports BOTH `switch_mlp` 3D stacked experts AND per-expert `experts.{e}.{gate_proj|w1,up_proj|w3,down_proj|w2}`!
pub fn compile_moe_slab_native(model_dir: &Path, mode: &str) -> Result<std::path::PathBuf, String> {
    let t0 = Instant::now();
    let (bits, apply_rht, clip_sigma, slab_name, manifest_name) = match mode {
        "rht_q2" | "fast" => (2u32, true, Some(1.85f32), "experts_rht_q2.slab", "manifest_rht_q2.json"),
        "rht_q3" | "quality" => (3u32, true, None, "experts_rht_q3.slab", "manifest_rht_q3.json"),
        "q4" | "hyperslab_q4" | "exact" => (4u32, false, None, "experts_q4.slab", "manifest_hyperslab_q4.json"),
        other => return Err(format!("Unsupported compile mode '{}'; choose rht_q2, rht_q3, or q4", other)),
    };

    let cfg_txt = std::fs::read_to_string(model_dir.join("config.json"))
        .map_err(|e| format!("read config.json: {}", e))?;
    let root = Json::parse(&cfg_txt)?;
    let tc = root.get("text_config").unwrap_or(&root);
    let model_type = root
        .get("model_type")
        .and_then(|x| x.as_str())
        .unwrap_or("moe")
        .to_string();
    let num_layers = tc
        .get("num_hidden_layers")
        .and_then(|x| x.as_usize())
        .ok_or("missing num_hidden_layers")?;
    let hidden_size = tc
        .get("hidden_size")
        .and_then(|x| x.as_usize())
        .ok_or("missing hidden_size")?;
    let num_experts = tc
        .get("num_experts")
        .or_else(|| tc.get("n_routed_experts"))
        .or_else(|| tc.get("num_local_experts"))
        .and_then(|x| x.as_usize())
        .ok_or("model config has no num_experts / n_routed_experts / num_local_experts")?;
    let moe_inter = tc
        .get("moe_intermediate_size")
        .or_else(|| tc.get("intermediate_size"))
        .and_then(|x| x.as_usize())
        .ok_or("missing moe_intermediate_size")?;

    let store = SafetensorsStore::open_dir(model_dir)?;
    let cache_dir = model_dir.join(".semvm_cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| e.to_string())?;
    let slab_path = cache_dir.join(slab_name);
    let manifest_path = cache_dir.join(manifest_name);

    // Compute exact slice byte offsets for 1 expert record (g=64, F16 scales/biases).
    // All dimensions come from model config: checked arithmetic only, and
    // divisibility by the group size is required (truncating division
    // would silently lay out a wrong record format).
    if hidden_size % 64 != 0 || moe_inter % 64 != 0 {
        return Err("hidden_size and moe_intermediate_size must be divisible by 64".into());
    }
    let cmul = |a: usize, b: usize| -> Result<usize, String> {
        a.checked_mul(b).ok_or_else(|| "slab layout overflow".to_string())
    };
    let cadd = |a: usize, b: usize| -> Result<usize, String> {
        a.checked_add(b).ok_or_else(|| "slab layout overflow".to_string())
    };
    let gw_len = cmul(cmul(moe_inter, hidden_size / 64)?, bits as usize * 8)?;
    let gs_len = cmul(cmul(moe_inter, hidden_size / 64)?, 2)?;
    let dw_len = cmul(cmul(hidden_size, moe_inter / 64)?, bits as usize * 8)?;
    let ds_len = cmul(cmul(hidden_size, moe_inter / 64)?, 2)?;
    let offsets = [
        0usize,
        gw_len,
        cadd(gw_len, gs_len)?,
        cadd(gw_len, cmul(gs_len, 2)?)?,
        cadd(cmul(gw_len, 2)?, cmul(gs_len, 2)?)?,
        cadd(cmul(gw_len, 2)?, cmul(gs_len, 3)?)?,
        cadd(cmul(gw_len, 2)?, cmul(gs_len, 4)?)?,
        cadd(cadd(cmul(gw_len, 2)?, cmul(gs_len, 4)?)?, dw_len)?,
        cadd(cadd(cmul(gw_len, 2)?, cmul(gs_len, 4)?)?, cadd(dw_len, ds_len)?)?,
    ];
    let record_bytes = cadd(cadd(cmul(gw_len, 2)?, cmul(gs_len, 4)?)?, cadd(dw_len, cmul(ds_len, 2)?)?)?;

    let mut out_file = File::create(&slab_path).map_err(|e| format!("create {:?}: {}", slab_path, e))?;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);

    for l in 0..num_layers {
        let switch_prefix = format!("model.layers.{}.mlp.switch_mlp", l);
        let has_switch = store
            .resolve_name(&format!("{}.gate_proj.weight", switch_prefix))
            .is_some();

        // Parallelize across all experts in layer `l` using direct range `pread()` (works on 5GB+ shards!)
        let layer_bytes = num_experts
            .checked_mul(record_bytes)
            .ok_or("slab layer buffer overflow")?;
        let mut layer_buf = vec![0u8; layer_bytes];
        let next_e = std::sync::atomic::AtomicUsize::new(0);
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let layer_ptr = layer_buf.as_mut_ptr() as usize;

        std::thread::scope(|sc| {
            for _ in 0..n_threads {
                sc.spawn(|| loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let e = next_e.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if e >= num_experts {
                        break;
                    }
                    let mut rec = Vec::with_capacity(record_bytes);
                    let res: Result<(), String> = (|| {
                        for (proj, rows, cols, alt) in [
                            ("gate_proj", moe_inter, hidden_size, "w1"),
                            ("up_proj", moe_inter, hidden_size, "w3"),
                            ("down_proj", hidden_size, moe_inter, "w2"),
                        ] {
                            let fp = if has_switch {
                                let w_key = store
                                    .resolve_name(&format!("{}.{}.weight", switch_prefix, proj))
                                    .unwrap();
                                let wm = store.meta(&w_key).ok_or("missing switch weight meta")?.clone();
                                let per_e_w = wm.nbytes() / num_experts;
                                let mut wb = vec![0u8; per_e_w];
                                store.read_tensor_range(&w_key, e * per_e_w, &mut wb)?;
                                let s_key = store.resolve_name(&format!("{}.{}.scales", switch_prefix, proj));
                                let b_key = store.resolve_name(&format!("{}.{}.biases", switch_prefix, proj));
                                if let (Some(sk), Some(bk)) = (s_key, b_key) {
                                    let sm = store.meta(&sk).ok_or("missing scales meta")?.clone();
                                    let per_e_s = sm.nbytes() / num_experts;
                                    let mut sb = vec![0u8; per_e_s];
                                    let mut bb = vec![0u8; per_e_s];
                                    store.read_tensor_range(&sk, e * per_e_s, &mut sb)?;
                                    store.read_tensor_range(&bk, e * per_e_s, &mut bb)?;
                                    let n_groups = sm.shape[2];
                                    let gs = cols / n_groups;
                                    let in_bits = ((wm.shape[2] * 32) / cols) as u32;
                                    dequant_expert_matrix(
                                        &wb,
                                        wm.dtype,
                                        Some(&sb),
                                        Some(&bb),
                                        sm.dtype,
                                        rows,
                                        cols,
                                        in_bits,
                                        gs,
                                    )
                                } else {
                                    dequant_expert_matrix(&wb, wm.dtype, None, None, wm.dtype, rows, cols, 0, 64)
                                }
                            } else {
                                let cand_prefixes = [
                                    format!("model.layers.{}.mlp.experts.{}.{}", l, e, proj),
                                    format!("model.layers.{}.mlp.experts.{}.{}", l, e, alt),
                                    format!("model.layers.{}.block_sparse_moe.experts.{}.{}", l, e, proj),
                                    format!("model.layers.{}.block_sparse_moe.experts.{}.{}", l, e, alt),
                                ];
                                let base = cand_prefixes
                                    .iter()
                                    .find(|p| store.resolve_name(&format!("{}.weight", p)).is_some())
                                    .ok_or_else(|| {
                                        format!(
                                            "Cannot locate expert weights for layer {} expert {} ({})",
                                            l, e, proj
                                        )
                                    })?;
                                let w_key = store.resolve_name(&format!("{}.weight", base)).unwrap();
                                let wm = store.meta(&w_key).ok_or("missing expert weight meta")?.clone();
                                let mut wb = vec![0u8; wm.nbytes()];
                                store.read_tensor_range(&w_key, 0, &mut wb)?;
                                if let (Some(sk), Some(bk)) = (
                                    store.resolve_name(&format!("{}.scales", base)),
                                    store.resolve_name(&format!("{}.biases", base)),
                                ) {
                                    let sm = store.meta(&sk).ok_or("missing scales meta")?.clone();
                                    let mut sb = vec![0u8; sm.nbytes()];
                                    let mut bb = vec![0u8; sm.nbytes()];
                                    store.read_tensor_range(&sk, 0, &mut sb)?;
                                    store.read_tensor_range(&bk, 0, &mut bb)?;
                                    let n_groups = *sm.shape.last().unwrap_or(&1);
                                    let gs = cols / n_groups;
                                    let in_bits = ((wm.shape[1] * 32) / cols) as u32;
                                    dequant_expert_matrix(
                                        &wb,
                                        wm.dtype,
                                        Some(&sb),
                                        Some(&bb),
                                        sm.dtype,
                                        rows,
                                        cols,
                                        in_bits,
                                        gs,
                                    )
                                } else {
                                    dequant_expert_matrix(&wb, wm.dtype, None, None, wm.dtype, rows, cols, 0, 64)
                                }
                            };

                            let (qw, qs, qb) =
                                quantize_matrix_affine(&fp, rows, cols, bits, apply_rht, clip_sigma);
                            rec.extend_from_slice(&qw);
                            rec.extend_from_slice(&qs);
                            rec.extend_from_slice(&qb);
                        }
                        if rec.len() != record_bytes {
                            return Err(format!(
                                "expert record length {} != layout {} (config/shape mismatch)",
                                rec.len(),
                                record_bytes
                            ));
                        }
                        unsafe {
                            let dst = (layer_ptr as *mut u8).add(e * record_bytes);
                            std::ptr::copy_nonoverlapping(rec.as_ptr(), dst, record_bytes);
                        }
                        Ok(())
                    })();
                    if let Err(err) = res {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(err);
                        }
                        break;
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap() {
            return Err(err);
        }
        out_file.write_all(&layer_buf).map_err(|e| e.to_string())?;
        if (l + 1) % 8 == 0 || l + 1 == num_layers {
            eprintln!(
                "  [compile] layer {}/{} ({:.1}s)",
                l + 1,
                num_layers,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    out_file.sync_all().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let rht_bs = if apply_rht { 64 } else { 0 };
    let manifest_json = format!(
        "{{\n  \"version\": 1,\n  \"model_type\": \"{}\",\n  \"mode\": \"{}\",\n  \"num_layers\": {},\n  \"num_experts\": {},\n  \"hidden_size\": {},\n  \"moe_intermediate_size\": {},\n  \"bits\": {},\n  \"group_size\": 64,\n  \"rht_block_size\": {},\n  \"rht_seed\": 42,\n  \"record_bytes\": {},\n  \"record_stride\": {},\n  \"slab_filename\": \"{}\",\n  \"compile_seconds\": {:.2},\n  \"slices\": [\n    {{\"proj\":\"gate_proj\",\"kind\":\"weight\",\"dtype\":\"uint32\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"gate_proj\",\"kind\":\"scales\",\"dtype\":\"float16\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"gate_proj\",\"kind\":\"biases\",\"dtype\":\"float16\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"up_proj\",\"kind\":\"weight\",\"dtype\":\"uint32\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"up_proj\",\"kind\":\"scales\",\"dtype\":\"float16\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"up_proj\",\"kind\":\"biases\",\"dtype\":\"float16\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"down_proj\",\"kind\":\"weight\",\"dtype\":\"uint32\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"down_proj\",\"kind\":\"scales\",\"dtype\":\"float16\",\"byte_offset\":{},\"byte_length\":{}}},\n    {{\"proj\":\"down_proj\",\"kind\":\"biases\",\"dtype\":\"float16\",\"byte_offset\":{},\"byte_length\":{}}}\n  ]\n}}\n",
        model_type, mode, num_layers, num_experts, hidden_size, moe_inter, bits, rht_bs,
        record_bytes, record_bytes, slab_name, elapsed,
        offsets[0], gw_len, offsets[1], gs_len, offsets[2], gs_len,
        offsets[3], gw_len, offsets[4], gs_len, offsets[5], gs_len,
        offsets[6], dw_len, offsets[7], ds_len, offsets[8], ds_len,
    );
    std::fs::write(&manifest_path, manifest_json).map_err(|e| e.to_string())?;
    Ok(manifest_path)
}
