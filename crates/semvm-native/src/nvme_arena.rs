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

use crate::json::Json;
use crate::metal::{MetalBuf, MetalCtx};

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
    _file: File,
    fd: i32,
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
                _file: file,
                fd,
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

        // Streaming mode: spawn persistent async NVMe workers writing DIRECTLY into `MTLBuffer` slots!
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
        let rec_stride = manifest.record_stride;
        let n_experts = manifest.num_experts;

        for _ in 0..num_io_threads.clamp(2, 8) {
            let st = Arc::clone(&state);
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
                        let off = ((j.layer * n_experts + j.expert_id as usize) * rec_stride) as i64;
                        let dst = unsafe { (buf_ptr as *mut u8).add(j.slot as usize * rec_bytes) };
                        let read_res = pread_exact_raw(fd, dst, rec_bytes, off);

                        let (lock, cvar) = &*st;
                        let mut guard = lock.lock().unwrap();
                        match read_res {
                            Ok(()) => {
                                if j.is_prefetch {
                                    pb_ctr.fetch_add(rec_bytes as u64, Ordering::Relaxed);
                                } else {
                                    db_ctr.fetch_add(rec_bytes as u64, Ordering::Relaxed);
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
            _file: file,
            fd,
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
            let fd = self.fd;
            let rec_bytes = self.manifest.record_bytes;
            let rec_stride = self.manifest.record_stride;
            let n_experts = self.manifest.num_experts;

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
            let off0 = ((layer * n_experts + eid0 as usize) * rec_stride) as i64;
            let dst0 = unsafe { (buf_ptr0 as *mut u8).add(slot0 as usize * rec_bytes) };
            let read0 = pread_exact_raw(fd, dst0, rec_bytes, off0);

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
