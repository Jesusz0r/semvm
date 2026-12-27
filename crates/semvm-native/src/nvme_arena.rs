//! True Zero-Copy Async NVMe -> `MTLBuffer` Streaming Arena with `MTLSharedEvent`.
//!
//! Eliminates ALL Python/MLX bottlenecks on Beyond-RAM MoE execution:
//!   - 1 contiguous `MTLBuffer` (`StorageModeShared`) per layer: `[cap_slots, record_bytes]`.
//!   - Direct `pread()` from NVMe SSD straight into `MTLBuffer.contents() + slot * record_bytes`
//!     (ZERO intermediate `Vec<u8>`, ZERO `memcpy`, ZERO `mx.stack`, ZERO Python!).
//!   - Background Rust worker pool executes Lookahead Prefetch for layer `l+1` directly into
//!     non-pinned LRU slots of layer `l+1`'s `MTLBuffer` while Apple M4 GPU executes layer `l`.
//!   - Intrusive O(1) LRU with explicit `SlotState` (`Empty`/`Loading`/`Ready`/`Failed`) and
//!     strict IO error propagation so corrupt/truncated slabs never feed garbage to the GPU (IO-01).
//!   - Exact separate accounting of demand vs speculative prefetch NVMe bytes & hits (IO-03).

use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::compiler::{dequant_expert_matrix, quantize_matrix_affine};
use crate::gguf::GgufFile;
use crate::json::Json;
use crate::metal::{MetalBuf, MetalCtx};
use crate::safetensors::{DType, SafetensorsStore};

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct SlabManifest {
    pub mode: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub bits: u32,
    pub rht_block_size: usize,
    pub record_bytes: usize,
    pub record_stride: usize,
    pub is_bf16: bool,
    pub has_gate: bool,
    pub slab_filename: String,
    pub gate_w_off: u32,
    pub gate_s_off: u32,
    pub gate_b_off: u32,
    pub up_w_off: u32,
    pub up_s_off: u32,
    pub up_b_off: u32,
    pub down_w_off: u32,
    pub down_s_off: u32,
    pub down_b_off: u32,
}

impl SlabManifest {
    pub fn load(manifest_path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(manifest_path)
            .map_err(|e| format!("read {:?}: {}", manifest_path, e))?;
        let j = Json::parse(&txt)?;
        let mode = j.get("mode").and_then(|x| x.as_str()).unwrap_or("rht_q2").to_string();
        let num_layers = j.get("num_layers").and_then(|x| x.as_usize()).ok_or("missing num_layers")?;
        let num_experts = j.get("num_experts").and_then(|x| x.as_usize()).ok_or("missing num_experts")?;
        let hidden_size = j.get("hidden_size").and_then(|x| x.as_usize()).ok_or("missing hidden_size")?;
        let moe_intermediate_size = j.get("moe_intermediate_size").and_then(|x| x.as_usize()).ok_or("missing moe_intermediate_size")?;
        let bits = j.get("bits").and_then(|x| x.as_usize()).ok_or("missing bits")? as u32;
        let rht_block_size = j.get("rht_block_size").and_then(|x| x.as_usize()).unwrap_or(0);
        let record_bytes = j.get("record_bytes").and_then(|x| x.as_usize()).ok_or("missing record_bytes")?;
        let record_stride = j.get("record_stride").and_then(|x| x.as_usize()).unwrap_or(record_bytes);
        let slab_filename = j.get("slab_filename").and_then(|x| x.as_str()).ok_or("missing slab_filename")?.to_string();

        if num_layers == 0 || num_experts == 0 || record_bytes == 0 || record_stride < record_bytes {
            return Err(format!(
                "invalid slab manifest geometry: L={}, E={}, rec={}, stride={}",
                num_layers, num_experts, record_bytes, record_stride
            ));
        }

        let slices = j.get("slices").and_then(|x| x.as_arr()).ok_or("missing slices")?;
        let mut gate_w_off = 0u32;
        let mut gate_s_off = 0u32;
        let mut gate_b_off = 0u32;
        let mut up_w_off = 0u32;
        let mut up_s_off = 0u32;
        let mut up_b_off = 0u32;
        let mut down_w_off = 0u32;
        let mut down_s_off = 0u32;
        let mut down_b_off = 0u32;
        let mut is_bf16 = false;

        for sl in slices {
            let proj = sl.get("proj").and_then(|x| x.as_str()).unwrap_or("");
            let kind = sl.get("kind").and_then(|x| x.as_str()).unwrap_or("");
            let dtype = sl.get("dtype").and_then(|x| x.as_str()).unwrap_or("");
            let off = sl.get("byte_offset").and_then(|x| x.as_usize()).unwrap_or(0) as u32;
            if kind == "scales" && dtype == "bfloat16" {
                is_bf16 = true;
            }
            match (proj, kind) {
                ("gate_proj", "weight") => gate_w_off = off,
                ("gate_proj", "scales") => gate_s_off = off,
                ("gate_proj", "biases") => gate_b_off = off,
                ("up_proj", "weight") => up_w_off = off,
                ("up_proj", "scales") => up_s_off = off,
                ("up_proj", "biases") => up_b_off = off,
                ("down_proj", "weight") => down_w_off = off,
                ("down_proj", "scales") => down_s_off = off,
                ("down_proj", "biases") => down_b_off = off,
                _ => {}
            }
        }

        Ok(Self {
            mode,
            num_layers,
            num_experts,
            hidden_size,
            moe_intermediate_size,
            bits,
            rht_block_size,
            record_bytes,
            record_stride,
            is_bf16,
            has_gate: true,
            slab_filename,
            gate_w_off,
            gate_s_off,
            gate_b_off,
            up_w_off,
            up_s_off,
            up_b_off,
            down_w_off,
            down_s_off,
            down_b_off,
        })
    }

    /// Build an in-memory manifest with exact 9-slice (SwiGLU/GeGLU) or 6-slice (2-proj ReLU^2) offsets!
    #[allow(dead_code)]
    pub fn synthetic(
        mode: &str,
        num_layers: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_intermediate_size: usize,
        bits: u32,
        rht_block_size: usize,
        is_bf16: bool,
    ) -> Self {
        Self::synthetic_with_gate(
            mode,
            num_layers,
            num_experts,
            hidden_size,
            moe_intermediate_size,
            bits,
            rht_block_size,
            is_bf16,
            true,
        )
    }

    pub fn synthetic_with_gate(
        mode: &str,
        num_layers: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_intermediate_size: usize,
        bits: u32,
        rht_block_size: usize,
        is_bf16: bool,
        has_gate: bool,
    ) -> Self {
        let gw_len = moe_intermediate_size * (hidden_size / 64) * (bits as usize * 8);
        let gs_len = moe_intermediate_size * (hidden_size / 64) * 2;
        let dw_len = hidden_size * (moe_intermediate_size / 64) * (bits as usize * 8);
        let ds_len = hidden_size * (moe_intermediate_size / 64) * 2;
        let (gate_w_off, gate_s_off, gate_b_off, up_w_off, up_s_off, up_b_off, down_w_off, down_s_off, down_b_off, record_bytes) =
            if has_gate {
                (
                    0u32,
                    gw_len as u32,
                    (gw_len + gs_len) as u32,
                    (gw_len + 2 * gs_len) as u32,
                    (2 * gw_len + 2 * gs_len) as u32,
                    (2 * gw_len + 3 * gs_len) as u32,
                    (2 * gw_len + 4 * gs_len) as u32,
                    (2 * gw_len + 4 * gs_len + dw_len) as u32,
                    (2 * gw_len + 4 * gs_len + dw_len + ds_len) as u32,
                    2 * gw_len + 4 * gs_len + dw_len + 2 * ds_len,
                )
            } else {
                // 2-projection MoE (up/fc1 + down/fc2): 33% smaller expert records!
                (
                    0u32,
                    0u32,
                    0u32,
                    0u32,
                    gw_len as u32,
                    (gw_len + gs_len) as u32,
                    (gw_len + 2 * gs_len) as u32,
                    (gw_len + 2 * gs_len + dw_len) as u32,
                    (gw_len + 2 * gs_len + dw_len + ds_len) as u32,
                    gw_len + 2 * gs_len + dw_len + 2 * ds_len,
                )
            };
        Self {
            mode: mode.to_string(),
            num_layers,
            num_experts,
            hidden_size,
            moe_intermediate_size,
            bits,
            rht_block_size,
            record_bytes,
            record_stride: record_bytes,
            is_bf16,
            has_gate,
            slab_filename: String::new(),
            gate_w_off,
            gate_s_off,
            gate_b_off,
            up_w_off,
            up_s_off,
            up_b_off,
            down_w_off,
            down_s_off,
            down_b_off,
        }
    }

    pub fn dst_offs(&self) -> [u32; 9] {
        [
            self.gate_w_off,
            self.gate_s_off,
            self.gate_b_off,
            self.up_w_off,
            self.up_s_off,
            self.up_b_off,
            self.down_w_off,
            self.down_s_off,
            self.down_b_off,
        ]
    }
}

#[derive(Debug, Clone, Copy)]
struct DirectSliceLoc {
    fd: i32,
    file_off: usize,
    nbytes: usize,
}

#[derive(Debug, Clone)]
enum DirectProjSource {
    Stacked {
        w: DirectSliceLoc,
        s: Option<DirectSliceLoc>,
        b: Option<DirectSliceLoc>,
        per_e_w: usize,
        per_e_s: usize,
        per_e_b: usize,
        w_dtype: DType,
        sb_dtype: DType,
        in_bits: u32,
        group_size: usize,
        rows: usize,
        cols: usize,
    },
    PerExpert {
        experts: Vec<(DirectSliceLoc, Option<DirectSliceLoc>, Option<DirectSliceLoc>)>,
        w_dtype: DType,
        sb_dtype: DType,
        in_bits: u32,
        group_size: usize,
        rows: usize,
        cols: usize,
    },
}

#[derive(Debug, Clone)]
struct DirectExpertMap {
    /// `layers[l]` = `Some([Option<gate_proj>, Some(up_proj/fc1), Some(down_proj/fc2)])`, or `None` for non-MoE layers!
    layers: Vec<Option<[Option<DirectProjSource>; 3]>>,
    pub source_is_bf16: bool,
    pub all_q4_g64: bool,
    pub has_gate: bool,
}

impl DirectExpertMap {
    fn load_stacked_proj(
        store: &SafetensorsStore,
        prefix: &str,
        num_experts: usize,
        rows: usize,
        cols: usize,
        source_is_bf16: &mut bool,
        all_q4_g64: &mut bool,
    ) -> Result<DirectProjSource, String> {
        let wk = store
            .resolve_name(&format!("{}.weight", prefix))
            .ok_or_else(|| format!("missing stacked MoE {}.weight", prefix))?;
        let (wfd, woff, wlen, wm) = store.tensor_location(&wk)?;
        let per_e_w = wlen / num_experts;
        if let (Some(sk), Some(bk)) = (
            store.resolve_name(&format!("{}.scales", prefix)),
            store.resolve_name(&format!("{}.biases", prefix)),
        ) {
            let (sfd, soff, slen, sm) = store.tensor_location(&sk)?;
            let (bfd, boff, blen, _bm) = store.tensor_location(&bk)?;
            let n_groups = *sm.shape.last().unwrap_or(&1);
            let gs = cols / n_groups.max(1);
            let in_bits = ((*wm.shape.last().unwrap_or(&0) * 32) / cols.max(1)) as u32;
            if sm.dtype == DType::BF16 {
                *source_is_bf16 = true;
            }
            if in_bits != 4 || gs != 64 {
                *all_q4_g64 = false;
            }
            Ok(DirectProjSource::Stacked {
                w: DirectSliceLoc { fd: wfd, file_off: woff, nbytes: wlen },
                s: Some(DirectSliceLoc { fd: sfd, file_off: soff, nbytes: slen }),
                b: Some(DirectSliceLoc { fd: bfd, file_off: boff, nbytes: blen }),
                per_e_w,
                per_e_s: slen / num_experts,
                per_e_b: blen / num_experts,
                w_dtype: wm.dtype,
                sb_dtype: sm.dtype,
                in_bits,
                group_size: gs,
                rows,
                cols,
            })
        } else {
            *all_q4_g64 = false;
            if wm.dtype == DType::BF16 {
                *source_is_bf16 = true;
            }
            Ok(DirectProjSource::Stacked {
                w: DirectSliceLoc { fd: wfd, file_off: woff, nbytes: wlen },
                s: None,
                b: None,
                per_e_w,
                per_e_s: 0,
                per_e_b: 0,
                w_dtype: wm.dtype,
                sb_dtype: wm.dtype,
                in_bits: if wm.dtype == DType::F32 { 32 } else { 16 },
                group_size: 64,
                rows,
                cols,
            })
        }
    }

    fn detect(
        store: &SafetensorsStore,
        num_layers: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
    ) -> Result<Self, String> {
        let mut layers = Vec::with_capacity(num_layers);
        let mut source_is_bf16 = false;
        let mut all_q4_g64 = true;
        let mut has_gate = false;
        let mut moe_layer_count = 0usize;

        for l in 0..num_layers {
            let sw_mlp = format!("model.layers.{}.mlp.switch_mlp", l);
            let sw_mix = format!("backbone.layers.{}.mixer.switch_mlp", l);

            // Case 1: Stacked 3-projection SwiGLU/GeGLU (`switch_mlp.{gate_proj, up_proj, down_proj}`)
            let sw3_prefix = [&sw_mlp, &sw_mix]
                .into_iter()
                .find(|p| store.resolve_name(&format!("{}.gate_proj.weight", p)).is_some());
            if let Some(sp) = sw3_prefix {
                has_gate = true;
                moe_layer_count += 1;
                let p0 = Self::load_stacked_proj(store, &format!("{}.gate_proj", sp), num_experts, moe_inter, hidden_size, &mut source_is_bf16, &mut all_q4_g64)?;
                let p1 = Self::load_stacked_proj(store, &format!("{}.up_proj", sp), num_experts, moe_inter, hidden_size, &mut source_is_bf16, &mut all_q4_g64)?;
                let p2 = Self::load_stacked_proj(store, &format!("{}.down_proj", sp), num_experts, hidden_size, moe_inter, &mut source_is_bf16, &mut all_q4_g64)?;
                layers.push(Some([Some(p0), Some(p1), Some(p2)]));
                continue;
            }

            // Case 2: Stacked 2-projection ReLU^2 (`switch_mlp.{fc1, fc2}` or `{up_proj, down_proj}`)
            let sw2_fc = [&sw_mix, &sw_mlp]
                .into_iter()
                .find(|p| store.resolve_name(&format!("{}.fc1.weight", p)).is_some());
            if let Some(sp) = sw2_fc {
                moe_layer_count += 1;
                let p1 = Self::load_stacked_proj(store, &format!("{}.fc1", sp), num_experts, moe_inter, hidden_size, &mut source_is_bf16, &mut all_q4_g64)?;
                let p2 = Self::load_stacked_proj(store, &format!("{}.fc2", sp), num_experts, hidden_size, moe_inter, &mut source_is_bf16, &mut all_q4_g64)?;
                layers.push(Some([None, Some(p1), Some(p2)]));
                continue;
            }
            let sw2_ud = [&sw_mix, &sw_mlp]
                .into_iter()
                .find(|p| store.resolve_name(&format!("{}.up_proj.weight", p)).is_some());
            if let Some(sp) = sw2_ud {
                moe_layer_count += 1;
                let p1 = Self::load_stacked_proj(store, &format!("{}.up_proj", sp), num_experts, moe_inter, hidden_size, &mut source_is_bf16, &mut all_q4_g64)?;
                let p2 = Self::load_stacked_proj(store, &format!("{}.down_proj", sp), num_experts, hidden_size, moe_inter, &mut source_is_bf16, &mut all_q4_g64)?;
                layers.push(Some([None, Some(p1), Some(p2)]));
                continue;
            }

            // Case 3: Per-expert tensors (`experts.0.{gate_proj|w1, up_proj|w3, down_proj|w2}`)
            let has_per_expert_up = [
                format!("model.layers.{}.mlp.experts.0.up_proj.weight", l),
                format!("model.layers.{}.mlp.experts.0.w3.weight", l),
                format!("model.layers.{}.block_sparse_moe.experts.0.up_proj.weight", l),
                format!("model.layers.{}.block_sparse_moe.experts.0.w3.weight", l),
                format!("backbone.layers.{}.mixer.experts.0.up_proj.weight", l),
            ]
            .iter()
            .any(|k| store.resolve_name(k).is_some());

            if !has_per_expert_up {
                // Non-MoE layer in a hybrid model (e.g., Mamba-2, Attention, or Dense MLP layer)
                layers.push(None);
                continue;
            }

            let layer_has_gate = [
                format!("model.layers.{}.mlp.experts.0.gate_proj.weight", l),
                format!("model.layers.{}.mlp.experts.0.w1.weight", l),
                format!("model.layers.{}.block_sparse_moe.experts.0.gate_proj.weight", l),
                format!("model.layers.{}.block_sparse_moe.experts.0.w1.weight", l),
                format!("backbone.layers.{}.mixer.experts.0.gate_proj.weight", l),
            ]
            .iter()
            .any(|k| store.resolve_name(k).is_some());
            if layer_has_gate {
                has_gate = true;
            }
            moe_layer_count += 1;

            let mut projs: [Option<DirectProjSource>; 3] = [None, None, None];
            for (pi, (proj, rows, cols, alt)) in [
                ("gate_proj", moe_inter, hidden_size, "w1"),
                ("up_proj", moe_inter, hidden_size, "w3"),
                ("down_proj", hidden_size, moe_inter, "w2"),
            ]
            .into_iter()
            .enumerate()
            {
                if pi == 0 && !layer_has_gate {
                    continue;
                }
                let mut experts = Vec::with_capacity(num_experts);
                let mut w_dtype = DType::F16;
                let mut sb_dtype = DType::F16;
                let mut in_bits = 16u32;
                let mut group_size = 64usize;
                for e in 0..num_experts {
                    let cand_prefixes = [
                        format!("model.layers.{}.mlp.experts.{}.{}", l, e, proj),
                        format!("model.layers.{}.mlp.experts.{}.{}", l, e, alt),
                        format!("model.layers.{}.block_sparse_moe.experts.{}.{}", l, e, proj),
                        format!("model.layers.{}.block_sparse_moe.experts.{}.{}", l, e, alt),
                        format!("backbone.layers.{}.mixer.experts.{}.{}", l, e, proj),
                    ];
                    let base = cand_prefixes
                        .iter()
                        .find(|p| store.resolve_name(&format!("{}.weight", p)).is_some())
                        .ok_or_else(|| {
                            format!("Cannot locate expert weights for layer {} expert {} ({})", l, e, proj)
                        })?;
                    let wk = store.resolve_name(&format!("{}.weight", base)).unwrap();
                    let (wfd, woff, wlen, wm) = store.tensor_location(&wk)?;
                    w_dtype = wm.dtype;
                    if let (Some(sk), Some(bk)) = (
                        store.resolve_name(&format!("{}.scales", base)),
                        store.resolve_name(&format!("{}.biases", base)),
                    ) {
                        let (sfd, soff, slen, sm) = store.tensor_location(&sk)?;
                        let (bfd, boff, blen, _bm) = store.tensor_location(&bk)?;
                        sb_dtype = sm.dtype;
                        let n_groups = *sm.shape.last().unwrap_or(&1);
                        group_size = cols / n_groups.max(1);
                        in_bits = ((*wm.shape.last().unwrap_or(&0) * 32) / cols.max(1)) as u32;
                        if sm.dtype == DType::BF16 {
                            source_is_bf16 = true;
                        }
                        if in_bits != 4 || group_size != 64 {
                            all_q4_g64 = false;
                        }
                        experts.push((
                            DirectSliceLoc { fd: wfd, file_off: woff, nbytes: wlen },
                            Some(DirectSliceLoc { fd: sfd, file_off: soff, nbytes: slen }),
                            Some(DirectSliceLoc { fd: bfd, file_off: boff, nbytes: blen }),
                        ));
                    } else {
                        all_q4_g64 = false;
                        sb_dtype = wm.dtype;
                        in_bits = if wm.dtype == DType::F32 { 32 } else { 16 };
                        if wm.dtype == DType::BF16 {
                            source_is_bf16 = true;
                        }
                        experts.push((
                            DirectSliceLoc { fd: wfd, file_off: woff, nbytes: wlen },
                            None,
                            None,
                        ));
                    }
                }
                projs[pi] = Some(DirectProjSource::PerExpert {
                    experts,
                    w_dtype,
                    sb_dtype,
                    in_bits,
                    group_size,
                    rows,
                    cols,
                });
            }
            layers.push(Some(projs));
        }

        if moe_layer_count == 0 {
            return Err("No MoE expert layers detected in safetensors checkpoint".into());
        }

        Ok(Self {
            layers,
            source_is_bf16,
            all_q4_g64,
            has_gate,
        })
    }

    /// Zero-copy `pread()` of 1 Q4 g=64 expert's 9 (or 6 for 2-proj) slices straight into an `MTLBuffer` slot!
    fn read_q4_expert(&self, layer: usize, eid: u32, dst: *mut u8, dst_offs: &[u32; 9]) -> Result<(), String> {
        let Some(ref layer_projs) = self.layers[layer] else {
            return Ok(());
        };
        let e = eid as usize;
        for p in 0..3 {
            let Some(ref proj) = layer_projs[p] else {
                continue;
            };
            let (w_loc, s_loc, b_loc) = match proj {
                DirectProjSource::Stacked { w, s, b, per_e_w, per_e_s, per_e_b, .. } => {
                    let s = s.ok_or("direct Q4 streaming requires quantized scales")?;
                    let b = b.ok_or("direct Q4 streaming requires quantized biases")?;
                    (
                        DirectSliceLoc { fd: w.fd, file_off: w.file_off + e * per_e_w, nbytes: *per_e_w },
                        DirectSliceLoc { fd: s.fd, file_off: s.file_off + e * per_e_s, nbytes: *per_e_s },
                        DirectSliceLoc { fd: b.fd, file_off: b.file_off + e * per_e_b, nbytes: *per_e_b },
                    )
                }
                DirectProjSource::PerExpert { experts, .. } => {
                    let (w, s, b) = experts[e];
                    (
                        w,
                        s.ok_or("direct Q4 streaming requires quantized scales")?,
                        b.ok_or("direct Q4 streaming requires quantized biases")?,
                    )
                }
            };
            let base_i = p * 3;
            unsafe {
                pread_exact_raw(w_loc.fd, dst.add(dst_offs[base_i] as usize), w_loc.nbytes, w_loc.file_off as i64)?;
                pread_exact_raw(s_loc.fd, dst.add(dst_offs[base_i + 1] as usize), s_loc.nbytes, s_loc.file_off as i64)?;
                pread_exact_raw(b_loc.fd, dst.add(dst_offs[base_i + 2] as usize), b_loc.nbytes, b_loc.file_off as i64)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub enum GgufExpertLoc {
    Stacked { fd: i32, base_off: usize, per_e_bytes: usize },
    PerExpert { experts: Vec<(i32, usize, usize)> },
}

#[derive(Debug, Clone)]
pub struct GgufMoeLayerSource {
    pub gate: Option<GgufExpertLoc>,
    pub up: GgufExpertLoc,
    pub down: GgufExpertLoc,
    pub gate_off: u32,
    pub up_off: u32,
    pub down_off: u32,
    pub record_bytes: usize,
}

impl GgufMoeLayerSource {
    fn read_loc(loc: &GgufExpertLoc, eid: usize, dst: *mut u8) -> Result<(), String> {
        let (fd, off, len) = match loc {
            GgufExpertLoc::Stacked { fd, base_off, per_e_bytes } => (*fd, *base_off + eid * *per_e_bytes, *per_e_bytes),
            GgufExpertLoc::PerExpert { experts } => experts[eid],
        };
        pread_exact_raw(fd, dst, len, off as i64)
    }

    fn read_expert(&self, eid: u32, dst: *mut u8) -> Result<(), String> {
        let e = eid as usize;
        unsafe {
            if let Some(ref g) = self.gate {
                Self::read_loc(g, e, dst.add(self.gate_off as usize))?;
            }
            Self::read_loc(&self.up, e, dst.add(self.up_off as usize))?;
            Self::read_loc(&self.down, e, dst.add(self.down_off as usize))?;
        }
        Ok(())
    }
}

enum ReadSource {
    SlabFile {
        _file: File,
        fd: i32,
        rec_stride: usize,
        n_experts: usize,
        rec_bytes: usize,
    },
    DirectSafetensors {
        _store: Arc<SafetensorsStore>,
        map: DirectExpertMap,
        dst_offs: [u32; 9],
    },
    DirectGguf {
        _gguf: Arc<GgufFile>,
        layers: Vec<Option<GgufMoeLayerSource>>,
    },
    ResidentOnly,
}

unsafe impl Send for ReadSource {}
unsafe impl Sync for ReadSource {}

impl ReadSource {
    fn layer_record_bytes(&self, layer: usize, default_rec: usize) -> usize {
        match self {
            ReadSource::DirectGguf { layers, .. } => layers
                .get(layer)
                .and_then(|opt| opt.as_ref().map(|s| s.record_bytes))
                .unwrap_or(default_rec),
            _ => default_rec,
        }
    }

    fn read_expert(&self, layer: usize, eid: u32, dst: *mut u8) -> Result<(), String> {
        match self {
            ReadSource::SlabFile { fd, rec_stride, n_experts, rec_bytes, .. } => {
                let off = ((layer * n_experts + eid as usize) * rec_stride) as i64;
                pread_exact_raw(*fd, dst, *rec_bytes, off)
            }
            ReadSource::DirectSafetensors { map, dst_offs, .. } => {
                map.read_q4_expert(layer, eid, dst, dst_offs)
            }
            ReadSource::DirectGguf { layers, .. } => {
                let Some(ref src) = layers[layer] else {
                    return Ok(());
                };
                src.read_expert(eid, dst)
            }
            ReadSource::ResidentOnly => Err("read_expert called on ResidentOnly arena".into()),
        }
    }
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

/// Exact `pread()` loop directly into a raw `MTLBuffer` destination pointer.
fn pread_exact_raw(fd: i32, dst: *mut u8, len: usize, mut offset: i64) -> Result<(), String> {
    extern "C" {
        fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
    }
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            pread(
                fd,
                dst.add(done) as *mut std::ffi::c_void,
                len - done,
                offset,
            )
        };
        if n <= 0 {
            return Err(format!("pread failed at offset {} (rc={}, remaining={})", offset, n, len - done));
        }
        done += n as usize;
        offset += n as i64;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotState {
    Empty,
    Loading,
    Ready,
    Failed,
}

/// Per-layer intrusive O(1) LRU state protecting a single `MTLBuffer` of `cap_slots` slots.
struct LayerLru {
    cap: usize,
    /// `expert_to_slot[eid]` = slot index or `u32::MAX` if not resident.
    expert_to_slot: Vec<u32>,
    /// `slot_to_expert[slot]` = expert_id or `u32::MAX` if free.
    slot_to_expert: Vec<u32>,
    /// Explicit slot lifecycle state (IO-01).
    slot_state: Vec<SlotState>,
    /// Last IO error on a `Failed` slot.
    slot_error: Vec<Option<String>>,
    /// True if this slot was populated by a background prefetch (for exact IO-03 telemetry).
    slot_from_prefetch: Vec<bool>,
    /// `slot_pinned[slot]`: true while GPU is reading this slot in the current token!
    slot_pinned: Vec<bool>,
    /// Doubly-linked LRU list indices (`head` = MRU, `tail` = LRU).
    prev: Vec<u32>,
    next: Vec<u32>,
    head: u32,
    tail: u32,
    used: usize,
    /// Raw pointer to `MTLBuffer.contents()` (valid for lifetime of `MetalSlabArena`).
    buf_ptr: usize,
}

const NONE: u32 = u32::MAX;

impl LayerLru {
    fn new(num_experts: usize, cap: usize, buf_ptr: usize) -> Self {
        Self {
            cap,
            expert_to_slot: vec![NONE; num_experts],
            slot_to_expert: vec![NONE; cap],
            slot_state: vec![SlotState::Empty; cap],
            slot_error: vec![None; cap],
            slot_from_prefetch: vec![false; cap],
            slot_pinned: vec![false; cap],
            prev: vec![NONE; cap],
            next: vec![NONE; cap],
            head: NONE,
            tail: NONE,
            used: 0,
            buf_ptr,
        }
    }

    fn detach(&mut self, slot: u32) {
        let p = self.prev[slot as usize];
        let n = self.next[slot as usize];
        if p != NONE {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != NONE {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[slot as usize] = NONE;
        self.next[slot as usize] = NONE;
    }

    fn push_front(&mut self, slot: u32) {
        self.prev[slot as usize] = NONE;
        self.next[slot as usize] = self.head;
        if self.head != NONE {
            self.prev[self.head as usize] = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    fn touch(&mut self, slot: u32) {
        if self.head == slot {
            return;
        }
        self.detach(slot);
        self.push_front(slot);
    }

    /// Count how many free or evictable (unpinned, non-loading) slots are currently available.
    fn count_evictable_slots(&self) -> usize {
        let mut avail = self.cap.saturating_sub(self.used);
        let mut cur = self.tail;
        while cur != NONE {
            let ci = cur as usize;
            if !self.slot_pinned[ci] && self.slot_state[ci] != SlotState::Loading {
                avail += 1;
            }
            cur = self.prev[ci];
        }
        avail
    }

    /// Allocate a free slot or evict the least-recently-used unpinned, non-loading slot.
    fn alloc_slot(&mut self, expert_id: u32) -> Option<u32> {
        if self.used < self.cap {
            let slot = self.used as u32;
            self.used += 1;
            self.slot_to_expert[slot as usize] = expert_id;
            self.expert_to_slot[expert_id as usize] = slot;
            self.slot_error[slot as usize] = None;
            self.slot_from_prefetch[slot as usize] = false;
            self.push_front(slot);
            return Some(slot);
        }
        // Walk from LRU tail to find first evictable slot
        let mut cur = self.tail;
        while cur != NONE {
            let ci = cur as usize;
            if !self.slot_pinned[ci] && self.slot_state[ci] != SlotState::Loading {
                let old_eid = self.slot_to_expert[ci];
                if old_eid != NONE && self.expert_to_slot[old_eid as usize] == cur {
                    self.expert_to_slot[old_eid as usize] = NONE;
                }
                self.slot_to_expert[ci] = expert_id;
                self.expert_to_slot[expert_id as usize] = cur;
                self.slot_error[ci] = None;
                self.slot_from_prefetch[ci] = false;
                self.touch(cur);
                return Some(cur);
            }
            cur = self.prev[ci];
        }
        None
    }

    fn mark_failed(&mut self, slot: u32, expert_id: u32, err: String) {
        let si = slot as usize;
        if self.expert_to_slot.get(expert_id as usize).copied() == Some(slot) {
            self.expert_to_slot[expert_id as usize] = NONE;
        }
        if self.slot_to_expert[si] == expert_id {
            self.slot_to_expert[si] = NONE;
        }
        self.slot_state[si] = SlotState::Failed;
        self.slot_error[si] = Some(err);
        self.slot_from_prefetch[si] = false;
    }
}

struct PrefetchJob {
    layer: usize,
    expert_id: u32,
    slot: u32,
    is_prefetch: bool,
}

struct SharedState {
    layers: Vec<LayerLru>,
    queue: VecDeque<PrefetchJob>,
    shutdown: bool,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct ArenaStats {
    pub hits: u64,
    pub misses: u64,
    pub prefetch_hits: u64,
    pub prefetch_ready_hits: u64,
    pub prefetch_inflight_hits: u64,
    pub nvme_bytes: u64,
    pub demand_bytes: u64,
    pub prefetch_bytes: u64,
    pub nvme_ns: u64,
}

#[allow(dead_code)]
pub struct MetalSlabArena {
    pub manifest: SlabManifest,
    pub cap_slots: usize,
    pub is_resident: bool,
    pub layer_bufs: Vec<MetalBuf>,
    source: Arc<ReadSource>,
    state: Arc<(Mutex<SharedState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    hits: AtomicU64,
    misses: AtomicU64,
    prefetch_ready_hits: AtomicU64,
    prefetch_inflight_hits: AtomicU64,
    demand_bytes: Arc<AtomicU64>,
    prefetch_bytes: Arc<AtomicU64>,
    nvme_ns: AtomicU64,
    stop_flag: Arc<AtomicBool>,
}

impl MetalSlabArena {
    /// Validate manifest + backing `.slab` file bounds on disk (works headless without Metal).
    pub fn validate_slab_file(manifest_path: &Path) -> Result<(SlabManifest, PathBuf, File), String> {
        let manifest = SlabManifest::load(manifest_path)?;
        let slab_path = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(&manifest.slab_filename);
        let file = File::open(&slab_path)
            .map_err(|e| format!("open slab {:?}: {}", slab_path, e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat slab {:?}: {}", slab_path, e))?
            .len() as usize;
        let total_records = manifest
            .num_layers
            .checked_mul(manifest.num_experts)
            .ok_or("slab manifest L*E overflow")?;
        let min_required = (total_records - 1)
            .checked_mul(manifest.record_stride)
            .and_then(|x| x.checked_add(manifest.record_bytes))
            .ok_or("slab manifest byte-size overflow")?;
        if file_len < min_required {
            return Err(format!(
                "truncated slab {:?}: file_len={} < required {} bytes (L={}, E={}, stride={}, rec={})",
                slab_path, file_len, min_required, manifest.num_layers, manifest.num_experts, manifest.record_stride, manifest.record_bytes
            ));
        }
        Ok((manifest, slab_path, file))
    }

    /// Open `.slab` + validate file bounds + allocate `MTLBuffer` per layer.
    /// Propagates any IO error cleanly in BOTH resident and streaming modes (IO-01).
    pub fn open(
        ctx: &MetalCtx,
        manifest_path: &Path,
        cap_slots: usize,
        num_io_threads: usize,
    ) -> Result<Self, String> {
        let (manifest, _slab_path, file) = Self::validate_slab_file(manifest_path)?;

        let fd = file.as_raw_fd();
        let cap = cap_slots.clamp(16.min(manifest.num_experts), manifest.num_experts);
        let is_resident = cap >= manifest.num_experts;

        let layer_bytes = cap
            .checked_mul(manifest.record_bytes)
            .ok_or("slab layer buffer byte-size overflow")?;
        let mut layer_bufs = Vec::with_capacity(manifest.num_layers);
        let mut lrus = Vec::with_capacity(manifest.num_layers);

        for _ in 0..manifest.num_layers {
            let buf = ctx.alloc_uninit(layer_bytes)?;
            let ptr = buf.as_mut_ptr_shared() as usize;
            lrus.push(LayerLru::new(manifest.num_experts, cap, ptr));
            layer_bufs.push(buf);
        }

        let demand_bytes = Arc::new(AtomicU64::new(0));
        let prefetch_bytes = Arc::new(AtomicU64::new(0));

        if is_resident {
            let rec_bytes = manifest.record_bytes;
            let rec_stride = manifest.record_stride;
            let n_experts = manifest.num_experts;
            let n_layers = manifest.num_layers;
            let ptrs: Vec<usize> = layer_bufs.iter().map(|b| b.as_mut_ptr_shared() as usize).collect();

            let next_layer = AtomicU64::new(0);
            let load_err: Mutex<Option<String>> = Mutex::new(None);
            let n_threads = num_io_threads.clamp(1, 8);
            thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| loop {
                        if load_err.lock().unwrap().is_some() {
                            break;
                        }
                        let l = next_layer.fetch_add(1, Ordering::Relaxed) as usize;
                        if l >= n_layers {
                            break;
                        }
                        let dst = ptrs[l] as *mut u8;
                        let layer_off = (l * n_experts * rec_stride) as i64;
                        let res = if rec_bytes == rec_stride {
                            pread_exact_raw(fd, dst, n_experts * rec_bytes, layer_off)
                        } else {
                            let mut r = Ok(());
                            for e in 0..n_experts {
                                let off = layer_off + (e * rec_stride) as i64;
                                r = unsafe { pread_exact_raw(fd, dst.add(e * rec_bytes), rec_bytes, off) };
                                if r.is_err() {
                                    break;
                                }
                            }
                            r
                        };
                        if let Err(e) = res {
                            let mut g = load_err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(format!("slab resident load layer {} failed: {}", l, e));
                            }
                            break;
                        }
                    });
                }
            });
            if let Some(err) = load_err.into_inner().unwrap() {
                return Err(err);
            }

            return Ok(Self {
                manifest,
                cap_slots: cap,
                is_resident: true,
                layer_bufs,
                source: Arc::new(ReadSource::ResidentOnly),
                state: Arc::new((
                    Mutex::new(SharedState {
                        layers: lrus,
                        queue: VecDeque::new(),
                        shutdown: false,
                    }),
                    Condvar::new(),
                )),
                workers: Vec::new(),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                prefetch_ready_hits: AtomicU64::new(0),
                prefetch_inflight_hits: AtomicU64::new(0),
                demand_bytes,
                prefetch_bytes,
                nvme_ns: AtomicU64::new(0),
                stop_flag: Arc::new(AtomicBool::new(false)),
            });
        }

        let source = Arc::new(ReadSource::SlabFile {
            _file: file,
            fd,
            rec_stride: manifest.record_stride,
            n_experts: manifest.num_experts,
            rec_bytes: manifest.record_bytes,
        });
        Self::finish_streaming_arena(manifest, cap, layer_bufs, lrus, source, num_io_threads)
    }

    fn finish_streaming_arena(
        manifest: SlabManifest,
        cap: usize,
        layer_bufs: Vec<MetalBuf>,
        lrus: Vec<LayerLru>,
        source: Arc<ReadSource>,
        num_io_threads: usize,
    ) -> Result<Self, String> {
        let demand_bytes = Arc::new(AtomicU64::new(0));
        let prefetch_bytes = Arc::new(AtomicU64::new(0));
        let state = Arc::new((
            Mutex::new(SharedState {
                layers: lrus,
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        let rec_bytes = manifest.record_bytes;

        for _ in 0..num_io_threads.clamp(2, 8) {
            let st = Arc::clone(&state);
            let src = Arc::clone(&source);
            let db_ctr = Arc::clone(&demand_bytes);
            let pb_ctr = Arc::clone(&prefetch_bytes);
            let h = thread::spawn(move || {
                loop {
                    let job = {
                        let (lock, cvar) = &*st;
                        let mut guard = lock.lock().unwrap();
                        while guard.queue.is_empty() && !guard.shutdown {
                            guard = cvar.wait(guard).unwrap();
                        }
                        if guard.shutdown {
                            break;
                        }
                        guard.queue.pop_front()
                    };
                    if let Some(j) = job {
                        let buf_ptr = {
                            let (lock, _) = &*st;
                            let guard = lock.lock().unwrap();
                            guard.layers[j.layer].buf_ptr
                        };
                        let layer_rec = src.layer_record_bytes(j.layer, rec_bytes);
                        let dst = unsafe { (buf_ptr as *mut u8).add(j.slot as usize * layer_rec) };
                        let read_res = src.read_expert(j.layer, j.expert_id, dst);

                        let (lock, cvar) = &*st;
                        let mut guard = lock.lock().unwrap();
                        match read_res {
                            Ok(()) => {
                                if j.is_prefetch {
                                    pb_ctr.fetch_add(layer_rec as u64, Ordering::Relaxed);
                                } else {
                                    db_ctr.fetch_add(layer_rec as u64, Ordering::Relaxed);
                                }
                                guard.layers[j.layer].slot_state[j.slot as usize] = SlotState::Ready;
                                guard.layers[j.layer].slot_error[j.slot as usize] = None;
                            }
                            Err(e) => {
                                guard.layers[j.layer].mark_failed(j.slot, j.expert_id, e);
                            }
                        }
                        cvar.notify_all();
                    }
                }
            });
            workers.push(h);
        }

        Ok(Self {
            manifest,
            cap_slots: cap,
            is_resident: false,
            layer_bufs,
            source,
            state,
            workers,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetch_ready_hits: AtomicU64::new(0),
            prefetch_inflight_hits: AtomicU64::new(0),
            demand_bytes,
            prefetch_bytes,
            nvme_ns: AtomicU64::new(0),
            stop_flag,
        })
    }

    /// ZERO-DISK-DUPLICATION native GGUF MoE streaming directly from single or multi-shard `.gguf` files!
    /// Streams raw GGML/OCP expert slices (`gate`, `up`, `down` — supporting per-layer mixed quant types!)
    /// straight into per-layer LRU `MTLBuffer` slots with Lookahead Prefetch and zero repacking.
    pub fn open_direct_gguf_streaming(
        ctx: &MetalCtx,
        gguf: Arc<GgufFile>,
        layers: Vec<Option<GgufMoeLayerSource>>,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
        cap_slots: usize,
        min_slots: usize,
        num_io_threads: usize,
    ) -> Result<Self, String> {
        let num_layers = layers.len();
        let cap = cap_slots.clamp(min_slots.max(1).min(num_experts), num_experts);
        let max_rec = layers
            .iter()
            .filter_map(|o| o.as_ref().map(|s| s.record_bytes))
            .max()
            .unwrap_or(64);
        let has_gate = layers
            .iter()
            .any(|o| o.as_ref().map(|s| s.gate.is_some()).unwrap_or(false));
        let manifest = SlabManifest {
            mode: "gguf_direct".into(),
            num_layers,
            num_experts,
            hidden_size,
            moe_intermediate_size: moe_inter,
            bits: 4,
            rht_block_size: 0,
            record_bytes: max_rec,
            record_stride: max_rec,
            is_bf16: false,
            has_gate,
            slab_filename: String::new(),
            gate_w_off: 0,
            gate_s_off: 0,
            gate_b_off: 0,
            up_w_off: 0,
            up_s_off: 0,
            up_b_off: 0,
            down_w_off: 0,
            down_s_off: 0,
            down_b_off: 0,
        };
        let mut layer_bufs = Vec::with_capacity(num_layers);
        let mut lrus = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if let Some(ref src) = layers[l] {
                let layer_bytes = cap
                    .checked_mul(src.record_bytes)
                    .ok_or("direct GGUF arena layer buffer overflow")?;
                let buf = ctx.alloc_uninit(layer_bytes)?;
                let ptr = buf.as_mut_ptr_shared() as usize;
                lrus.push(LayerLru::new(num_experts, cap, ptr));
                layer_bufs.push(buf);
            } else {
                let buf = ctx.alloc(16)?;
                let ptr = buf.as_mut_ptr_shared() as usize;
                lrus.push(LayerLru::new(num_experts, 0, ptr));
                layer_bufs.push(buf);
            }
        }
        let source = Arc::new(ReadSource::DirectGguf { _gguf: gguf, layers });
        Self::finish_streaming_arena(manifest, cap, layer_bufs, lrus, source, num_io_threads)
    }

    /// ZERO-DISK-DUPLICATION streaming directly from original `.safetensors` shards (Q4 g=64)!
    /// Creates ZERO files on disk — streams expert slices straight from original shards into `MTLBuffer` LRU slots.
    pub fn open_direct_streaming(
        ctx: &MetalCtx,
        store: Arc<SafetensorsStore>,
        num_layers: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
        cap_slots: usize,
        num_io_threads: usize,
    ) -> Result<Self, String> {
        let map = DirectExpertMap::detect(&store, num_layers, num_experts, hidden_size, moe_inter)?;
        if !map.all_q4_g64 {
            return Err("direct safetensors NVMe streaming requires Q4 g=64 source experts; use fast/quality on-the-fly GPU repack or compile a .slab".into());
        }
        let manifest = SlabManifest::synthetic_with_gate(
            "q4_direct",
            num_layers,
            num_experts,
            hidden_size,
            moe_inter,
            4,
            0,
            map.source_is_bf16,
            map.has_gate,
        );
        let cap = cap_slots.clamp(16.min(num_experts), num_experts);
        let layer_bytes = cap
            .checked_mul(manifest.record_bytes)
            .ok_or("direct arena layer buffer overflow")?;
        let mut layer_bufs = Vec::with_capacity(num_layers);
        let mut lrus = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if map.layers[l].is_some() {
                let buf = ctx.alloc_uninit(layer_bytes)?;
                let ptr = buf.as_mut_ptr_shared() as usize;
                lrus.push(LayerLru::new(num_experts, cap, ptr));
                layer_bufs.push(buf);
            } else {
                let buf = ctx.alloc(16)?;
                let ptr = buf.as_mut_ptr_shared() as usize;
                lrus.push(LayerLru::new(num_experts, 0, ptr));
                layer_bufs.push(buf);
            }
        }

        if cap >= num_experts {
            // Resident direct load from safetensors (zero disk duplication!)
            let dst_offs = manifest.dst_offs();
            let rec_bytes = manifest.record_bytes;
            let ptrs: Vec<usize> = layer_bufs.iter().map(|b| b.as_mut_ptr_shared() as usize).collect();
            let next_layer = AtomicU64::new(0);
            let load_err: Mutex<Option<String>> = Mutex::new(None);
            let n_threads = num_io_threads.clamp(1, 8);
            thread::scope(|s| {
                for _ in 0..n_threads {
                    s.spawn(|| loop {
                        if load_err.lock().unwrap().is_some() {
                            break;
                        }
                        let l = next_layer.fetch_add(1, Ordering::Relaxed) as usize;
                        if l >= num_layers {
                            break;
                        }
                        if map.layers[l].is_none() {
                            continue;
                        }
                        let base_ptr = ptrs[l] as *mut u8;
                        for e in 0..num_experts {
                            let dst = unsafe { base_ptr.add(e * rec_bytes) };
                            if let Err(err) = map.read_q4_expert(l, e as u32, dst, &dst_offs) {
                                let mut g = load_err.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(format!("direct Q4 resident load L{} E{}: {}", l, e, err));
                                }
                                return;
                            }
                        }
                    });
                }
            });
            if let Some(err) = load_err.into_inner().unwrap() {
                return Err(err);
            }
            return Ok(Self {
                manifest,
                cap_slots: cap,
                is_resident: true,
                layer_bufs,
                source: Arc::new(ReadSource::ResidentOnly),
                state: Arc::new((
                    Mutex::new(SharedState {
                        layers: lrus,
                        queue: VecDeque::new(),
                        shutdown: false,
                    }),
                    Condvar::new(),
                )),
                workers: Vec::new(),
                hits: AtomicU64::new(0),
                misses: AtomicU64::new(0),
                prefetch_ready_hits: AtomicU64::new(0),
                prefetch_inflight_hits: AtomicU64::new(0),
                demand_bytes: Arc::new(AtomicU64::new(0)),
                prefetch_bytes: Arc::new(AtomicU64::new(0)),
                nvme_ns: AtomicU64::new(0),
                stop_flag: Arc::new(AtomicBool::new(false)),
            });
        }

        let dst_offs = manifest.dst_offs();
        let source = Arc::new(ReadSource::DirectSafetensors {
            _store: store,
            map,
            dst_offs,
        });
        Self::finish_streaming_arena(manifest, cap, layer_bufs, lrus, source, num_io_threads)
    }

    /// ZERO-DISK-DUPLICATION on-the-fly Apple Metal GPU repacker:
    /// Streams 1 layer at a time from original `.safetensors` (Q4/Q8/F16/BF16) into a small
    /// reusable scratch buffer and runs `repack_expert_to_rht_affine` (zero-barrier SIMD warp)
    /// directly into the final resident `RHT-Q2` / `RHT-Q3` / `Q4` `MTLBuffer`s (~0.2s GPU total,
    /// 0 bytes written to disk!).
    pub fn open_direct_resident_gpu(
        ctx: &MetalCtx,
        store: &SafetensorsStore,
        num_layers: usize,
        num_experts: usize,
        hidden_size: usize,
        moe_inter: usize,
        mode: &str,
        num_io_threads: usize,
    ) -> Result<Self, String> {
        let (bits, apply_rht, clip_sigma, rht_blk) = match mode {
            "rht_q2" | "fast" => (2u32, true, 1.85f32, 64usize),
            "rht_q3" | "quality" => (3u32, true, 0.0f32, 64usize),
            "q4" | "exact" => (4u32, false, 0.0f32, 0usize),
            other => return Err(format!("unsupported zero-disk resident mode '{}'", other)),
        };

        let map = DirectExpertMap::detect(store, num_layers, num_experts, hidden_size, moe_inter)?;
        // GPU repack always outputs F16 scales/biases matching `switch_*_q2_f16` / `q3_f16` / `q4_f16`!
        let manifest = SlabManifest::synthetic_with_gate(
            mode,
            num_layers,
            num_experts,
            hidden_size,
            moe_inter,
            bits,
            rht_blk,
            false,
            map.has_gate,
        );
        let dst_offs = manifest.dst_offs();

        let layer_bytes = num_experts
            .checked_mul(manifest.record_bytes)
            .ok_or("resident arena layer buffer overflow")?;
        let mut layer_bufs = Vec::with_capacity(num_layers);
        let mut lrus = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            if map.layers[l].is_some() {
                let buf = ctx.alloc_uninit(layer_bytes)?;
                let ptr = buf.as_mut_ptr_shared() as usize;
                lrus.push(LayerLru::new(num_experts, num_experts, ptr));
                layer_bufs.push(buf);
            } else {
                let buf = ctx.alloc(16)?;
                let ptr = buf.as_mut_ptr_shared() as usize;
                lrus.push(LayerLru::new(num_experts, 0, ptr));
                layer_bufs.push(buf);
            }
        }

        // Size one reusable scratch buffer triple for the largest projection of 1 layer
        let mut max_w_bytes = 64usize;
        let mut max_sb_bytes = 64usize;
        for l in 0..num_layers {
            let Some(ref lprojs) = map.layers[l] else { continue; };
            for p in 0..3 {
                let Some(ref proj) = lprojs[p] else { continue; };
                match proj {
                    DirectProjSource::Stacked { w, s, .. } => {
                        max_w_bytes = max_w_bytes.max(w.nbytes);
                        if let Some(sl) = s {
                            max_sb_bytes = max_sb_bytes.max(sl.nbytes);
                        }
                    }
                    DirectProjSource::PerExpert { experts, .. } => {
                        let w_tot: usize = experts.iter().map(|x| x.0.nbytes).sum();
                        let s_tot: usize = experts.iter().filter_map(|x| x.1.map(|l| l.nbytes)).sum();
                        max_w_bytes = max_w_bytes.max(w_tot);
                        max_sb_bytes = max_sb_bytes.max(s_tot);
                    }
                }
            }
        }
        let mut scratch_w = ctx.alloc_uninit(max_w_bytes)?;
        let mut scratch_s = ctx.alloc_uninit(max_sb_bytes)?;
        let mut scratch_b = ctx.alloc_uninit(max_sb_bytes)?;
        let repack_pipe = ctx.pipeline("repack_expert_to_rht_affine")?;

        for l in 0..num_layers {
            let Some(ref lprojs) = map.layers[l] else { continue; };
            for p in 0..3 {
                let Some(ref proj) = lprojs[p] else { continue; };
                let (in_bits, group_size, w_dtype, sb_dtype, rows, cols) = match proj {
                    DirectProjSource::Stacked { in_bits, group_size, w_dtype, sb_dtype, rows, cols, .. } => {
                        (*in_bits, *group_size, *w_dtype, *sb_dtype, *rows, *cols)
                    }
                    DirectProjSource::PerExpert { in_bits, group_size, w_dtype, sb_dtype, rows, cols, .. } => {
                        (*in_bits, *group_size, *w_dtype, *sb_dtype, *rows, *cols)
                    }
                };
                let gpu_supported =
                    (cols % 64 == 0)
                        && ((in_bits == 4 && group_size == 64)
                            || (in_bits == 8 && group_size == 64)
                            || (in_bits == 16 && (w_dtype == DType::F16 || w_dtype == DType::BF16)));

                if gpu_supported {
                    let sw_ptr = scratch_w.as_mut_ptr();
                    let ss_ptr = scratch_s.as_mut_ptr();
                    let sb_ptr = scratch_b.as_mut_ptr();
                    match proj {
                        DirectProjSource::Stacked { w, s, b, .. } => {
                            // Single contiguous pread() for all experts of this projection!
                            pread_exact_raw(w.fd, sw_ptr, w.nbytes, w.file_off as i64)?;
                            if let (Some(sl), Some(bl)) = (s, b) {
                                pread_exact_raw(sl.fd, ss_ptr, sl.nbytes, sl.file_off as i64)?;
                                pread_exact_raw(bl.fd, sb_ptr, bl.nbytes, bl.file_off as i64)?;
                            }
                        }
                        DirectProjSource::PerExpert { experts, .. } => {
                            let mut w_off = 0usize;
                            let mut s_off = 0usize;
                            let mut b_off = 0usize;
                            for &(wl, sl, bl) in experts {
                                unsafe {
                                    pread_exact_raw(wl.fd, sw_ptr.add(w_off), wl.nbytes, wl.file_off as i64)?;
                                    w_off += wl.nbytes;
                                    if let (Some(sloc), Some(bloc)) = (sl, bl) {
                                        pread_exact_raw(sloc.fd, ss_ptr.add(s_off), sloc.nbytes, sloc.file_off as i64)?;
                                        pread_exact_raw(bloc.fd, sb_ptr.add(b_off), bloc.nbytes, bloc.file_off as i64)?;
                                        s_off += sloc.nbytes;
                                        b_off += bloc.nbytes;
                                    }
                                }
                            }
                        }
                    }

                    let in_is_bf16 = if in_bits == 16 {
                        w_dtype == DType::BF16
                    } else {
                        sb_dtype == DType::BF16
                    };
                    let base_i = p * 3;
                    let args = RepackRhtArgs {
                        num_experts: num_experts as u32,
                        rows: rows as u32,
                        cols: cols as u32,
                        in_bits,
                        in_is_bf16: if in_is_bf16 { 1 } else { 0 },
                        out_bits: bits,
                        apply_rht: if apply_rht { 1 } else { 0 },
                        clip_sigma,
                        record_bytes: manifest.record_bytes as u32,
                        dst_w_off: dst_offs[base_i],
                        dst_s_off: dst_offs[base_i + 1],
                        dst_b_off: dst_offs[base_i + 2],
                    };
                    let mut cmd = ctx.begin_cmd()?;
                    cmd.dispatch(
                        &repack_pipe,
                        ((cols / 64) as u32, rows as u32, num_experts as u32),
                        (32, 1, 1),
                        &[&scratch_w, &scratch_s, &scratch_b, &layer_bufs[l]],
                        &args,
                    );
                    cmd.commit_and_wait()?;
                } else {
                    // Generic CPU fallback for exotic source quantizations (e.g. Q6 / g=32 / F32) — still 0 bytes on disk!
                    let base_ptr = layer_bufs[l].as_mut_ptr_shared() as usize;
                    let rec_bytes = manifest.record_bytes;
                    let base_i = p * 3;
                    let next_e = AtomicU64::new(0);
                    let err_mu: Mutex<Option<String>> = Mutex::new(None);
                    let nt = num_io_threads.clamp(1, 8);
                    thread::scope(|sc| {
                        for _ in 0..nt {
                            sc.spawn(|| loop {
                                if err_mu.lock().unwrap().is_some() {
                                    break;
                                }
                                let e = next_e.fetch_add(1, Ordering::Relaxed) as usize;
                                if e >= num_experts {
                                    break;
                                }
                                let r: Result<(), String> = (|| {
                                    let (w_loc, s_loc, b_loc) = match proj {
                                        DirectProjSource::Stacked { w, s, b, per_e_w, per_e_s, per_e_b, .. } => (
                                            DirectSliceLoc { fd: w.fd, file_off: w.file_off + e * per_e_w, nbytes: *per_e_w },
                                            s.map(|sl| DirectSliceLoc { fd: sl.fd, file_off: sl.file_off + e * per_e_s, nbytes: *per_e_s }),
                                            b.map(|bl| DirectSliceLoc { fd: bl.fd, file_off: bl.file_off + e * per_e_b, nbytes: *per_e_b }),
                                        ),
                                        DirectProjSource::PerExpert { experts, .. } => experts[e],
                                    };
                                    let mut wb = vec![0u8; w_loc.nbytes];
                                    pread_exact_raw(w_loc.fd, wb.as_mut_ptr(), wb.len(), w_loc.file_off as i64)?;
                                    let sb_vec = if let Some(sl) = s_loc {
                                        let mut v = vec![0u8; sl.nbytes];
                                        pread_exact_raw(sl.fd, v.as_mut_ptr(), v.len(), sl.file_off as i64)?;
                                        Some(v)
                                    } else {
                                        None
                                    };
                                    let bb_vec = if let Some(bl) = b_loc {
                                        let mut v = vec![0u8; bl.nbytes];
                                        pread_exact_raw(bl.fd, v.as_mut_ptr(), v.len(), bl.file_off as i64)?;
                                        Some(v)
                                    } else {
                                        None
                                    };
                                    let fp = dequant_expert_matrix(
                                        &wb,
                                        w_dtype,
                                        sb_vec.as_deref(),
                                        bb_vec.as_deref(),
                                        sb_dtype,
                                        rows,
                                        cols,
                                        if sb_vec.is_some() { in_bits } else { 0 },
                                        group_size,
                                    );
                                    let cs = if clip_sigma > 0.0 { Some(clip_sigma) } else { None };
                                    let (qw, qs, qb) = quantize_matrix_affine(&fp, rows, cols, bits, apply_rht, cs);
                                    unsafe {
                                        let dst_rec = (base_ptr as *mut u8).add(e * rec_bytes);
                                        std::ptr::copy_nonoverlapping(qw.as_ptr(), dst_rec.add(dst_offs[base_i] as usize), qw.len());
                                        std::ptr::copy_nonoverlapping(qs.as_ptr(), dst_rec.add(dst_offs[base_i + 1] as usize), qs.len());
                                        std::ptr::copy_nonoverlapping(qb.as_ptr(), dst_rec.add(dst_offs[base_i + 2] as usize), qb.len());
                                    }
                                    Ok(())
                                })();
                                if let Err(msg) = r {
                                    let mut g = err_mu.lock().unwrap();
                                    if g.is_none() {
                                        *g = Some(msg);
                                    }
                                    break;
                                }
                            });
                        }
                    });
                    if let Some(err) = err_mu.into_inner().unwrap() {
                        return Err(err);
                    }
                }
            }
        }

        // Scratch buffers drop here automatically (~170 MB freed immediately!)
        Ok(Self {
            manifest,
            cap_slots: num_experts,
            is_resident: true,
            layer_bufs,
            source: Arc::new(ReadSource::ResidentOnly),
            state: Arc::new((
                Mutex::new(SharedState {
                    layers: lrus,
                    queue: VecDeque::new(),
                    shutdown: false,
                }),
                Condvar::new(),
            )),
            workers: Vec::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prefetch_ready_hits: AtomicU64::new(0),
            prefetch_inflight_hits: AtomicU64::new(0),
            demand_bytes: Arc::new(AtomicU64::new(0)),
            prefetch_bytes: Arc::new(AtomicU64::new(0)),
            nvme_ns: AtomicU64::new(0),
            stop_flag: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Schedule background zero-copy `pread()` directly into `layer`'s `MTLBuffer` slots for predicted experts!
    /// Strictly bounds background queue depth (`<= 4`) so prefetches NEVER starve demand reads on SSD!
    pub fn prefetch_async(&self, layer: usize, expert_ids: &[u32]) {
        if self.is_resident || layer >= self.manifest.num_layers {
            return;
        }
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().unwrap();
        if guard.queue.len() >= 4 {
            return;
        }
        let mut pushed = 0usize;
        for &eid in expert_ids {
            if guard.queue.len() >= 4 {
                break;
            }
            let ei = eid as usize;
            if ei >= self.manifest.num_experts {
                continue;
            }
            if guard.layers[layer].expert_to_slot[ei] != NONE {
                continue; // Already resident or already loading!
            }
            if let Some(slot) = guard.layers[layer].alloc_slot(eid) {
                guard.layers[layer].slot_state[slot as usize] = SlotState::Loading;
                guard.layers[layer].slot_from_prefetch[slot as usize] = true;
                guard.queue.push_back(PrefetchJob {
                    layer,
                    expert_id: eid,
                    slot,
                    is_prefetch: true,
                });
                pushed += 1;
            }
        }
        if pushed > 0 {
            cvar.notify_all();
        }
    }

    /// Unpin previously active slots of `layer` once the GPU finishes executing `layer`.
    pub fn unpin_layer(&self, layer: usize, slots: &[u32]) {
        if self.is_resident || layer >= self.manifest.num_layers {
            return;
        }
        let (lock, _) = &*self.state;
        let mut guard = lock.lock().unwrap();
        let lru = &mut guard.layers[layer];
        for &s in slots {
            if (s as usize) < lru.cap {
                lru.slot_pinned[s as usize] = false;
            }
        }
    }

    /// Resolve `expert_ids[0..K]` into `MTLBuffer` slot indices `slots_out[0..K]`.
    /// Propagates any IO error cleanly and unpins all slots pinned during the failed call (IO-01).
    pub fn resolve_and_pin(
        &self,
        layer: usize,
        expert_ids: &[u32],
        slots_out: &mut [u32],
    ) -> Result<(), String> {
        if layer >= self.manifest.num_layers {
            return Err(format!("layer {} out of range ({})", layer, self.manifest.num_layers));
        }
        for &eid in expert_ids {
            if (eid as usize) >= self.manifest.num_experts {
                return Err(format!("expert_id {} out of range ({})", eid, self.manifest.num_experts));
            }
        }
        if self.is_resident {
            slots_out[..expert_ids.len()].copy_from_slice(expert_ids);
            return Ok(());
        }

        let t0 = std::time::Instant::now();
        let mut to_read: Vec<(u32, u32, usize)> = Vec::new(); // (eid, slot, buf_ptr)
        let mut wait_slots: Vec<u32> = Vec::new();
        let mut pinned_here: Vec<u32> = Vec::with_capacity(expert_ids.len());

        {
            let (lock, _) = &*self.state;
            let mut guard = lock.lock().unwrap();
            let lru = &mut guard.layers[layer];
            let buf_ptr = lru.buf_ptr;

            // Pass 1: pin existing hits FIRST so Pass 2 evictions never evict another active expert in this batch!
            let mut n_misses = 0usize;
            for (i, &eid) in expert_ids.iter().enumerate() {
                let s = lru.expert_to_slot[eid as usize];
                if s != NONE && lru.slot_state[s as usize] != SlotState::Failed {
                    lru.touch(s);
                    if !lru.slot_pinned[s as usize] {
                        lru.slot_pinned[s as usize] = true;
                        pinned_here.push(s);
                    }
                    slots_out[i] = s;
                    if lru.slot_state[s as usize] == SlotState::Loading {
                        wait_slots.push(s);
                        if lru.slot_from_prefetch[s as usize] {
                            self.prefetch_inflight_hits.fetch_add(1, Ordering::Relaxed);
                            lru.slot_from_prefetch[s as usize] = false;
                        }
                    } else if lru.slot_from_prefetch[s as usize] {
                        self.prefetch_ready_hits.fetch_add(1, Ordering::Relaxed);
                        lru.slot_from_prefetch[s as usize] = false;
                    }
                    self.hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    slots_out[i] = NONE;
                    n_misses += 1;
                }
            }

            // Transactional all-or-nothing capacity check BEFORE mutating any slot state or mapping (IO-01)!
            if n_misses > 0 {
                // Count unique misses (in case caller passed duplicate expert IDs)
                let mut unique_misses = 0usize;
                for (i, &eid) in expert_ids.iter().enumerate() {
                    if slots_out[i] == NONE
                        && !expert_ids[..i].contains(&eid)
                    {
                        unique_misses += 1;
                    }
                }
                if lru.count_evictable_slots() < unique_misses {
                    for &ps in &pinned_here {
                        lru.slot_pinned[ps as usize] = false;
                    }
                    return Err(format!(
                        "no evictable slot in layer {} (need {}, available {})",
                        layer,
                        unique_misses,
                        lru.count_evictable_slots()
                    ));
                }
            }

            // Pass 2: allocate slots for misses and pin them (guaranteed to succeed atomically!)
            for (i, &eid) in expert_ids.iter().enumerate() {
                if slots_out[i] == NONE {
                    // Handle duplicate expert ID in the same batch without allocating twice
                    let existing = lru.expert_to_slot[eid as usize];
                    if existing != NONE && lru.slot_state[existing as usize] != SlotState::Failed {
                        slots_out[i] = existing;
                        continue;
                    }
                    let s = lru
                        .alloc_slot(eid)
                        .expect("transactional capacity check guaranteed evictable slot");
                    lru.slot_pinned[s as usize] = true;
                    lru.slot_state[s as usize] = SlotState::Loading;
                    pinned_here.push(s);
                    slots_out[i] = s;
                    to_read.push((eid, s, buf_ptr));
                    self.misses.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let mut first_err: Option<String> = None;

        if !to_read.is_empty() {
            let rec_bytes = self.source.layer_record_bytes(layer, self.manifest.record_bytes);

            // Push misses 1..N to the FRONT of the persistent worker queue
            if to_read.len() > 1 {
                let (lock, cvar) = &*self.state;
                let mut guard = lock.lock().unwrap();
                for &(eid, slot, _) in &to_read[1..] {
                    guard.queue.push_front(PrefetchJob {
                        layer,
                        expert_id: eid,
                        slot,
                        is_prefetch: false,
                    });
                    wait_slots.push(slot);
                }
                cvar.notify_all();
            }

            // Execute miss 0 directly on caller thread in parallel with workers!
            let (eid0, slot0, buf_ptr0) = to_read[0];
            let dst0 = unsafe { (buf_ptr0 as *mut u8).add(slot0 as usize * rec_bytes) };
            let read0 = self.source.read_expert(layer, eid0, dst0);

            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap();
            match read0 {
                Ok(()) => {
                    self.demand_bytes.fetch_add(rec_bytes as u64, Ordering::Relaxed);
                    guard.layers[layer].slot_state[slot0 as usize] = SlotState::Ready;
                    guard.layers[layer].slot_error[slot0 as usize] = None;
                }
                Err(e) => {
                    guard.layers[layer].mark_failed(slot0, eid0, e.clone());
                    first_err = Some(e);
                }
            }
            cvar.notify_all();
        }

        // Wait for all worker reads (miss 1..N + in-flight prefetches) with bounded timeout (IO-01/IO-02)
        if !wait_slots.is_empty() {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while wait_slots
                .iter()
                .any(|&s| guard.layers[layer].slot_state[s as usize] == SlotState::Loading)
            {
                let now = std::time::Instant::now();
                if now >= deadline {
                    if first_err.is_none() {
                        first_err = Some(format!(
                            "timeout waiting for slab IO worker on layer {}",
                            layer
                        ));
                    }
                    break;
                }
                let (g, _) = cvar.wait_timeout(guard, deadline - now).unwrap();
                guard = g;
            }
            for &s in &wait_slots {
                if guard.layers[layer].slot_state[s as usize] == SlotState::Failed && first_err.is_none() {
                    first_err = Some(
                        guard.layers[layer].slot_error[s as usize]
                            .clone()
                            .unwrap_or_else(|| format!("slab IO error on layer {} slot {}", layer, s)),
                    );
                }
            }
        }

        if let Some(err) = first_err {
            self.unpin_layer(layer, &pinned_here);
            return Err(err);
        }

        if !to_read.is_empty() || !wait_slots.is_empty() {
            self.nvme_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Ok(())
    }

    pub fn stats(&self) -> ArenaStats {
        let ready = self.prefetch_ready_hits.load(Ordering::Relaxed);
        let inflight = self.prefetch_inflight_hits.load(Ordering::Relaxed);
        let db = self.demand_bytes.load(Ordering::Relaxed);
        let pb = self.prefetch_bytes.load(Ordering::Relaxed);
        ArenaStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            prefetch_hits: ready + inflight,
            prefetch_ready_hits: ready,
            prefetch_inflight_hits: inflight,
            nvme_bytes: db + pb,
            demand_bytes: db,
            prefetch_bytes: pb,
            nvme_ns: self.nvme_ns.load(Ordering::Relaxed),
        }
    }

    pub fn reset_stats(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
        self.prefetch_ready_hits.store(0, Ordering::Relaxed);
        self.prefetch_inflight_hits.store(0, Ordering::Relaxed);
        self.demand_bytes.store(0, Ordering::Relaxed);
        self.prefetch_bytes.store(0, Ordering::Relaxed);
        self.nvme_ns.store(0, Ordering::Relaxed);
    }
}

impl Drop for MetalSlabArena {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        {
            let (lock, cvar) = &*self.state;
            let mut guard = lock.lock().unwrap();
            guard.shutdown = true;
            cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Hardware-relative automatic Beyond-RAM MoE slab planner scaling across any host RAM tier
/// (24 GB, 64 GB, 128 GB, 512 GB) without hardcoding model sizes or names.
pub fn plan_slab_profile(
    model_dir: &Path,
    working_set_bytes: u64,
    profile: &str,
    ram_budget_gb: Option<f64>,
) -> Result<(PathBuf, usize, String), String> {
    let cache_dir = model_dir.join(".semvm_cache");
    let ws_gb = working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let budget_gb = ram_budget_gb.unwrap_or(ws_gb * 0.85);
    let base_overhead_gb = 2.0;
    let expert_budget_bytes =
        ((budget_gb - base_overhead_gb).max(1.5) * 1024.0 * 1024.0 * 1024.0) as usize;

    let find_slab = |candidates: &[&str]| -> Option<PathBuf> {
        candidates
            .iter()
            .map(|n| cache_dir.join(n))
            .find(|p| p.exists())
    };

    let q4_path = find_slab(&["manifest_q4.json", "manifest_hyperslab_q4.json"]);
    let q3_path = find_slab(&["manifest_rht_q3.json"]);
    let q2_path = find_slab(&["manifest_rht_q2.json"]);

    let (mpath, label, force_slots): (PathBuf, &str, Option<usize>) = match profile {
        "fast" | "rht_q2" => (
            q2_path.ok_or_else(|| format!("Missing compiled slab manifest in {:?}", cache_dir))?,
            "fast (RHT-Q2 Resident)",
            None,
        ),
        "quality" | "rht_q3" => (
            q3_path.ok_or_else(|| format!("Missing compiled slab manifest in {:?}", cache_dir))?,
            "quality (RHT-Q3 Resident)",
            None,
        ),
        "exact" | "q4" => (
            q4_path.ok_or_else(|| format!("Missing compiled slab manifest in {:?}", cache_dir))?,
            "exact (HyperSlab Q4)",
            None,
        ),
        "stream_q2" => (
            q2_path.ok_or_else(|| format!("Missing compiled slab manifest in {:?}", cache_dir))?,
            "stream_q2 (RHT-Q2 Zero-Copy NVMe)",
            Some(112),
        ),
        "stream_q4" => (
            q4_path.ok_or_else(|| format!("Missing compiled slab manifest in {:?}", cache_dir))?,
            "stream_q4 (Q4 Zero-Copy NVMe)",
            Some(64),
        ),
        _ => {
            // Auto: pick highest-precision compiled slab whose resident footprint fits in expert_budget_bytes!
            let fits = |p: &Path| -> bool {
                SlabManifest::load(p)
                    .map(|m| m.num_layers * m.num_experts * m.record_bytes <= expert_budget_bytes)
                    .unwrap_or(false)
            };
            if let Some(p) = q4_path.as_ref().filter(|p| fits(p)) {
                (p.clone(), "auto -> Q4 Resident", None)
            } else if let Some(p) = q3_path.as_ref().filter(|p| fits(p)) {
                (p.clone(), "auto -> RHT-Q3 Resident", None)
            } else if let Some(p) = q2_path.as_ref().filter(|p| fits(p)) {
                (p.clone(), "auto -> RHT-Q2 Resident", None)
            } else if let Some(p) = q2_path {
                (p, "auto -> RHT-Q2 Streaming", None)
            } else if let Some(p) = q3_path {
                (p, "auto -> RHT-Q3 Streaming", None)
            } else if let Some(p) = q4_path {
                (p, "auto -> Q4 Streaming", None)
            } else {
                return Err(format!("Missing compiled slab manifest in {:?}", cache_dir));
            }
        }
    };

    let m = SlabManifest::load(&mpath)?;
    let cap_slots = if let Some(forced) = force_slots {
        forced.min(m.num_experts)
    } else if ram_budget_gb.is_some() || profile == "exact" || profile == "q4" || profile == "auto" {
        let per_layer_bytes = expert_budget_bytes / m.num_layers.max(1);
        (per_layer_bytes / m.record_bytes.max(1)).clamp(16, m.num_experts)
    } else {
        m.num_experts
    };
    Ok((
        mpath,
        cap_slots,
        format!("{} [{}/{} slots]", label, cap_slots, m.num_experts),
    ))
}

/// Zero-disk-duplication hardware-relative MoE execution plan:
/// Chooses on-the-fly GPU RHT-Q2/RHT-Q3 resident repack OR direct-from-safetensors NVMe streaming
/// based on host Metal working set & `--profile` / `--ram-budget`, requiring ZERO `.slab` files on disk!
#[derive(Debug, Clone)]
pub enum DirectMoePlan {
    ResidentGpu { mode: String, label: String },
    DirectStreamQ4 { cap_slots: usize, label: String },
}

/// Inspect a safetensors checkpoint directory to return `(num_moe_layers, has_gate)`.
pub fn detect_moe_layout(
    model_dir: &Path,
    num_layers: usize,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
) -> Option<(usize, bool)> {
    let store = SafetensorsStore::open_dir(model_dir).ok()?;
    let map = DirectExpertMap::detect(&store, num_layers, num_experts, hidden_size, moe_inter).ok()?;
    let n_moe = map.layers.iter().filter(|l| l.is_some()).count();
    Some((n_moe, map.has_gate))
}

#[allow(dead_code)]
pub fn plan_direct_moe_profile(
    num_layers: usize,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    working_set_bytes: u64,
    profile: &str,
    ram_budget_gb: Option<f64>,
) -> DirectMoePlan {
    plan_direct_moe_profile_ext(
        num_layers,
        num_experts,
        hidden_size,
        moe_inter,
        true,
        working_set_bytes,
        profile,
        ram_budget_gb,
    )
}

pub fn plan_direct_moe_profile_ext(
    num_moe_layers: usize,
    num_experts: usize,
    hidden_size: usize,
    moe_inter: usize,
    has_gate: bool,
    working_set_bytes: u64,
    profile: &str,
    ram_budget_gb: Option<f64>,
) -> DirectMoePlan {
    let ws_gb = working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let budget_gb = ram_budget_gb.unwrap_or(ws_gb * 0.85);
    let base_overhead_gb = 2.4;
    let expert_budget_bytes =
        ((budget_gb - base_overhead_gb).max(1.5) * 1024.0 * 1024.0 * 1024.0) as usize;

    let total_bytes = |bits: u32| -> usize {
        let m = SlabManifest::synthetic_with_gate(
            "m",
            num_moe_layers,
            num_experts,
            hidden_size,
            moe_inter,
            bits,
            0,
            false,
            has_gate,
        );
        num_moe_layers * num_experts * m.record_bytes
    };
    let rec_q4 = SlabManifest::synthetic_with_gate(
        "q4",
        num_moe_layers,
        num_experts,
        hidden_size,
        moe_inter,
        4,
        0,
        false,
        has_gate,
    )
    .record_bytes;

    let stream_slots = |forced: Option<usize>| -> usize {
        if let Some(f) = forced {
            f.min(num_experts)
        } else {
            let per_layer = expert_budget_bytes / num_moe_layers.max(1);
            (per_layer / rec_q4.max(1)).clamp(16.min(num_experts), num_experts)
        }
    };

    match profile {
        "fast" | "rht_q2" => DirectMoePlan::ResidentGpu {
            mode: "rht_q2".into(),
            label: format!("fast (RHT-Q2 Zero-Disk GPU) [{}/{} slots]", num_experts, num_experts),
        },
        "quality" | "rht_q3" => DirectMoePlan::ResidentGpu {
            mode: "rht_q3".into(),
            label: format!("quality (RHT-Q3 Zero-Disk GPU) [{}/{} slots]", num_experts, num_experts),
        },
        "stream_q4" => {
            let cap = stream_slots(Some(64));
            DirectMoePlan::DirectStreamQ4 {
                cap_slots: cap,
                label: format!("stream_q4 (Direct Safetensors NVMe) [{}/{} slots]", cap, num_experts),
            }
        }
        "exact" | "q4" => {
            let cap = stream_slots(None);
            DirectMoePlan::DirectStreamQ4 {
                cap_slots: cap,
                label: format!("exact (Direct Safetensors Q4) [{}/{} slots]", cap, num_experts),
            }
        }
        _ => {
            // Auto: pick highest-precision zero-disk resident mode fitting in Metal budget, else direct Q4 streaming!
            if total_bytes(4) <= expert_budget_bytes {
                DirectMoePlan::DirectStreamQ4 {
                    cap_slots: num_experts,
                    label: format!("auto -> Q4 Direct Resident [{}/{} slots]", num_experts, num_experts),
                }
            } else if total_bytes(3) <= expert_budget_bytes {
                DirectMoePlan::ResidentGpu {
                    mode: "rht_q3".into(),
                    label: format!("auto -> RHT-Q3 Zero-Disk GPU [{}/{} slots]", num_experts, num_experts),
                }
            } else if total_bytes(2) <= expert_budget_bytes {
                DirectMoePlan::ResidentGpu {
                    mode: "rht_q2".into(),
                    label: format!("auto -> RHT-Q2 Zero-Disk GPU [{}/{} slots]", num_experts, num_experts),
                }
            } else {
                let cap = stream_slots(None);
                DirectMoePlan::DirectStreamQ4 {
                    cap_slots: cap,
                    label: format!("auto -> Q4 Direct NVMe Streaming [{}/{} slots]", cap, num_experts),
                }
            }
        }
    }
}
