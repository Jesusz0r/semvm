//! True Zero-Copy Unified-Memory Expert Arena (`ZeroCopyArena`) for Apple Silicon.
//!
//! Eliminates ALL Python dict/LRU overhead, NumPy intermediate copies, and `mx.stack` GPU
//! allocations from Beyond-RAM MoE streaming:
//!   - Each layer pre-allocates 9 fixed `MTLBuffer`-backed MLX arrays of shape `[C, ...]`
//!     and registers their raw unified-memory base pointers `(base_ptr[0..9], part_bytes[0..9])`.
//!   - On cache HIT: O(1) flat array lookup + intrusive doubly-linked LRU update (~30 ns!).
//!   - On cache MISS:
//!       * If already fetched by the background Lookahead Prefetcher -> scatters 9 slices from
//!         staging RAM directly into the `MTLBuffer` slot pointers (~35 us).
//!       * Otherwise -> issues ONE POSIX `preadv(fd, iovec[9], 9, offset)` syscall (across up
//!         to 4 parallel threads) scattering NVMe bytes DIRECTLY into the 9 `MTLBuffer` slots
//!         with ZERO intermediate copy!
//!   - Returns `out_slots[0..K]` (`0..C-1`) directly to `mx.gather_qmm` — ZERO `mx.stack`!

use std::os::raw::{c_int, c_void};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

use crate::slab::SlabReader;

pub const NUM_EXPERT_PARTS: usize = 9;

#[repr(C)]
#[derive(Clone, Copy)]
struct IoVec {
    iov_base: *mut c_void,
    iov_len: usize,
}

extern "C" {
    fn preadv(fd: c_int, iov: *const IoVec, iovcnt: c_int, offset: i64) -> isize;
}

fn preadv_exact(
    fd: c_int,
    ptrs: &[*mut u8; NUM_EXPERT_PARTS],
    lens: &[usize; NUM_EXPERT_PARTS],
    mut offset: i64,
) -> Result<(), String> {
    let total: usize = lens.iter().sum();
    let mut iovs: [IoVec; NUM_EXPERT_PARTS] = [IoVec {
        iov_base: std::ptr::null_mut(),
        iov_len: 0,
    }; NUM_EXPERT_PARTS];
    for p in 0..NUM_EXPERT_PARTS {
        iovs[p] = IoVec {
            iov_base: ptrs[p] as *mut c_void,
            iov_len: lens[p],
        };
    }

    let mut done = 0usize;
    let mut start_idx = 0usize;
    while done < total {
        let n = unsafe {
            preadv(
                fd,
                iovs[start_idx..].as_ptr(),
                (NUM_EXPERT_PARTS - start_idx) as c_int,
                offset,
            )
        };
        if n < 0 {
            return Err(format!("preadv failed at offset {}", offset));
        }
        if n == 0 {
            return Err(format!("unexpected EOF in preadv at offset {}", offset));
        }
        let mut adv = n as usize;
        done += adv;
        offset += adv as i64;
        while start_idx < NUM_EXPERT_PARTS && adv >= iovs[start_idx].iov_len {
            adv -= iovs[start_idx].iov_len;
            start_idx += 1;
        }
        if start_idx < NUM_EXPERT_PARTS && adv > 0 {
            iovs[start_idx].iov_base = unsafe { (iovs[start_idx].iov_base as *mut u8).add(adv) } as *mut c_void;
            iovs[start_idx].iov_len -= adv;
        }
    }
    Ok(())
}

/// O(1) Intrusive Doubly-Linked LRU Table + 9 Raw `MTLBuffer` Base Pointers for ONE MoE Layer.
struct LayerArena {
    /// `expert_to_slot[eid] == -1` if cold, else `0..capacity-1`.
    expert_to_slot: Vec<i32>,
    /// `slot_to_expert[slot] == -1` if empty, else `0..num_experts-1`.
    slot_to_expert: Vec<i32>,
    prev: Vec<i32>,
    next: Vec<i32>,
    head: i32, // MRU
    tail: i32, // LRU (eviction victim)
    /// Raw unified-memory pointers to the 9 pre-allocated `[C, ...]` Metal arrays!
    part_bases: [usize; NUM_EXPERT_PARTS],
    part_bytes: [usize; NUM_EXPERT_PARTS],
    part_slab_offsets: [usize; NUM_EXPERT_PARTS],
    registered: bool,
}

impl LayerArena {
    fn new(num_experts: usize, capacity: usize) -> Self {
        // Clamp: capacity arrives from FFI (`semvm_arena_create` u32) and
        // drives three vec allocations per layer; an absurd value must
        // not abort the process on allocation failure. 2^20 slots is far
        // beyond any real expert-cache geometry (and resolve_batch
        // rejects batches exceeding the effective capacity).
        let cap = capacity.clamp(1, 1 << 20);
        let mut prev = vec![-1i32; cap];
        let mut next = vec![-1i32; cap];
        for i in 0..cap {
            if i > 0 {
                prev[i] = (i - 1) as i32;
            }
            if i + 1 < cap {
                next[i] = (i + 1) as i32;
            }
        }
        Self {
            expert_to_slot: vec![-1; num_experts],
            slot_to_expert: vec![-1; cap],
            prev,
            next,
            head: 0,
            tail: (cap - 1) as i32,
            part_bases: [0; NUM_EXPERT_PARTS],
            part_bytes: [0; NUM_EXPERT_PARTS],
            part_slab_offsets: [0; NUM_EXPERT_PARTS],
            registered: false,
        }
    }

    #[inline]
    fn move_to_head(&mut self, slot: usize) {
        let s = slot as i32;
        if s == self.head {
            return;
        }
        let p = self.prev[slot];
        let n = self.next[slot];
        if p >= 0 {
            self.next[p as usize] = n;
        }
        if n >= 0 {
            self.prev[n as usize] = p;
        } else {
            self.tail = p;
        }
        self.prev[slot] = -1;
        self.next[slot] = self.head;
        if self.head >= 0 {
            self.prev[self.head as usize] = s;
        }
        self.head = s;
        if self.tail < 0 {
            self.tail = s;
        }
    }

    #[inline]
    fn evict_tail_and_assign(&mut self, new_eid: u32) -> usize {
        let victim = self.tail as usize;
        let old_eid = self.slot_to_expert[victim];
        if old_eid >= 0 {
            self.expert_to_slot[old_eid as usize] = -1;
        }
        self.slot_to_expert[victim] = new_eid as i32;
        self.expert_to_slot[new_eid as usize] = victim as i32;
        self.move_to_head(victim);
        victim
    }

    #[inline]
    fn slot_ptrs(&self, slot: usize) -> [*mut u8; NUM_EXPERT_PARTS] {
        // Safety: register_layer_buffers rejects base+span overflow for
        // slot < slots, and every caller passes an assigned in-range slot.
        debug_assert!(slot < self.slot_to_expert.len());
        let mut ptrs = [std::ptr::null_mut(); NUM_EXPERT_PARTS];
        for p in 0..NUM_EXPERT_PARTS {
            ptrs[p] = (self.part_bases[p] + slot * self.part_bytes[p]) as *mut u8;
        }
        ptrs
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CArenaStats {
    pub total_requests: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub prefetch_hits: u64,
    pub sync_reads: u64,
    pub bytes_read: u64,
    pub total_io_us: u64,
}

pub struct ZeroCopyArena {
    reader: *const SlabReader,
    num_layers: u32,
    layers: Vec<LayerArena>,
    total_requests: AtomicU64,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    prefetch_hits: AtomicU64,
    sync_reads: AtomicU64,
    bytes_read: AtomicU64,
    total_io_us: AtomicU64,
}

impl ZeroCopyArena {
    pub fn new(reader: *const SlabReader, num_layers: u32, num_experts: u32, capacity: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers as usize);
        for _ in 0..num_layers {
            layers.push(LayerArena::new(num_experts as usize, capacity));
        }
        Self {
            reader,
            num_layers,
            layers,
            total_requests: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            sync_reads: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            total_io_us: AtomicU64::new(0),
        }
    }

    pub fn register_layer_buffers(
        &mut self,
        layer: u32,
        bases: &[usize; NUM_EXPERT_PARTS],
        bytes: &[usize; NUM_EXPERT_PARTS],
        slab_offsets: &[usize; NUM_EXPERT_PARTS],
    ) -> Result<(), String> {
        let l = layer as usize;
        if l >= self.layers.len() {
            return Err("layer out of bounds".into());
        }
        // Fail closed on address arithmetic that slot_ptrs()/prefetch
        // copies rely on: base + slot*bytes must not wrap for any slot.
        let slots = self.layers[l].slot_to_expert.len();
        for p in 0..NUM_EXPERT_PARTS {
            let span = bytes[p]
                .checked_mul(slots)
                .ok_or_else(|| format!("expert part {p} span overflow"))?;
            bases[p]
                .checked_add(span)
                .ok_or_else(|| format!("expert part {p} base+span overflow"))?;
            slab_offsets[p]
                .checked_add(bytes[p])
                .ok_or_else(|| format!("expert slab offset {p} overflow"))?;
        }
        self.layers[l].part_bases = *bases;
        self.layers[l].part_bytes = *bytes;
        self.layers[l].part_slab_offsets = *slab_offsets;
        self.layers[l].registered = true;
        Ok(())
    }

    /// Non-blocking Lookahead Prefetch for predicted expert IDs of `layer` that are currently COLD!
    pub fn prefetch_cold(&self, layer: u32, pred_ids: &[u32]) {
        if layer >= self.num_layers || pred_ids.is_empty() {
            return;
        }
        let la = &self.layers[layer as usize];
        let mut cold: [u32; 32] = [0; 32];
        let mut n_cold = 0usize;
        for &eid in pred_ids {
            if (eid as usize) < la.expert_to_slot.len()
                && la.expert_to_slot[eid as usize] < 0
                && n_cold < cold.len()
            {
                cold[n_cold] = eid;
                n_cold += 1;
            }
        }
        if n_cold > 0 {
            unsafe {
                (*self.reader).prefetch(layer, &cold[..n_cold]);
            }
        }
    }

    /// Check if `(layer, eid)` is currently resident in the Metal arena (O(1), < 5 ns).
    #[inline]
    pub fn is_resident(&self, layer: u32, eid: u32) -> bool {
        let l = layer as usize;
        let e = eid as usize;
        l < self.layers.len() && e < self.layers[l].expert_to_slot.len() && self.layers[l].expert_to_slot[e] >= 0
    }

    /// Resolve a batch of `expert_ids` into resident Metal `out_slots[0..n]`!
    /// Guarantees ZERO intra-batch evictions (all distinct experts in `expert_ids` fit inside
    /// `capacity`; callers chunk prefill batches when `unique > capacity`).
    pub fn resolve_batch(
        &mut self,
        layer: u32,
        expert_ids: &[u32],
        out_slots: &mut [u32],
    ) -> Result<(), String> {
        let l = layer as usize;
        if l >= self.layers.len() || !self.layers[l].registered {
            return Err("layer arena not registered".into());
        }
        let n = expert_ids.len();
        if out_slots.len() < n {
            return Err("out_slots too small".into());
        }
        self.total_requests.fetch_add(n as u64, Ordering::Relaxed);

        let la = &mut self.layers[l];
        let mut misses: Vec<(u32, usize)> = Vec::new(); // (eid, assigned_slot)

        // Enforce the zero-intra-batch-eviction contract instead of
        // trusting callers to chunk: with more distinct experts than
        // slots, a later miss would evict a slot already handed out in
        // this batch (out_slots silently pointing at overwritten data).
        {
            let mut uniq: Vec<u32> = expert_ids.to_vec();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() > la.slot_to_expert.len() {
                return Err(format!(
                    "batch has {} distinct experts > arena capacity {} (chunk the batch)",
                    uniq.len(),
                    la.slot_to_expert.len()
                ));
            }
        }

        // Pass 1: Pin all existing hits at MRU head FIRST so misses cannot evict them!
        for &eid in expert_ids {
            let e = eid as usize;
            if e >= la.expert_to_slot.len() {
                return Err(format!("expert {} out of bounds", eid));
            }
            let sl = la.expert_to_slot[e];
            if sl >= 0 {
                la.move_to_head(sl as usize);
            }
        }

        // Pass 2: Assign slots for unique misses & populate `out_slots`!
        let mut hits_cnt = 0u64;
        let mut misses_cnt = 0u64;
        for (i, &eid) in expert_ids.iter().enumerate() {
            let e = eid as usize;
            let sl = la.expert_to_slot[e];
            if sl >= 0 {
                out_slots[i] = sl as u32;
                hits_cnt += 1;
            } else {
                let assigned = la.evict_tail_and_assign(eid);
                out_slots[i] = assigned as u32;
                misses.push((eid, assigned));
                misses_cnt += 1;
            }
        }
        self.cache_hits.fetch_add(hits_cnt, Ordering::Relaxed);
        self.cache_misses.fetch_add(misses_cnt, Ordering::Relaxed);

        if misses.is_empty() {
            return Ok(());
        }

        // Pass 3: Populate missed slots directly into the 9 `MTLBuffer` pointers!
        let reader = unsafe { &*self.reader };
        let part_bytes = la.part_bytes;
        let part_slab_offs = la.part_slab_offsets;
        let rec_bytes: usize = part_bytes.iter().sum();

        // First harvest any ready/in-flight prefetched records from `SlabReader`!
        let mut sync_misses: Vec<(u32, [*mut u8; NUM_EXPERT_PARTS])> = Vec::new();
        for &(eid, slot) in &misses {
            let dst_ptrs = la.slot_ptrs(slot);
            if let Some(buf) = reader.take_prefetched(layer, eid) {
                for p in 0..NUM_EXPERT_PARTS {
                    let off = part_slab_offs[p];
                    let len = part_bytes[p];
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr().add(off), dst_ptrs[p], len);
                    }
                }
                self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                self.bytes_read.fetch_add(rec_bytes as u64, Ordering::Relaxed);
            } else {
                sync_misses.push((eid, dst_ptrs));
            }
        }

        if sync_misses.is_empty() {
            return Ok(());
        }

        // Direct ZERO-COPY `preadv()` from NVMe straight into the 9 `MTLBuffer` slot pointers!
        let fd = reader.raw_fd();
        let t0 = Instant::now();
        if sync_misses.len() == 1 {
            let (eid, ptrs) = sync_misses[0];
            let off = reader.record_offset(layer, eid);
            preadv_exact(fd, &ptrs, &part_bytes, off)?;
        } else {
            // Convert pointers to `usize` for safe Send across scoped threads
            let jobs: Vec<(u32, [usize; NUM_EXPERT_PARTS])> = sync_misses
                .iter()
                .map(|&(eid, ptrs)| {
                    let mut u = [0usize; NUM_EXPERT_PARTS];
                    for p in 0..NUM_EXPERT_PARTS {
                        u[p] = ptrs[p] as usize;
                    }
                    (eid, u)
                })
                .collect();
            let err_slot: Mutex<Option<String>> = Mutex::new(None);
            let chunk_sz = (jobs.len() + 3) / 4;
            thread::scope(|s| {
                for chunk in jobs.chunks(chunk_sz) {
                    let err_ref = &err_slot;
                    s.spawn(move || {
                        for &(eid, u_ptrs) in chunk {
                            let mut ptrs = [std::ptr::null_mut(); NUM_EXPERT_PARTS];
                            for p in 0..NUM_EXPERT_PARTS {
                                ptrs[p] = u_ptrs[p] as *mut u8;
                            }
                            let off = reader.record_offset(layer, eid);
                            if let Err(e) = preadv_exact(fd, &ptrs, &part_bytes, off) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                        }
                    });
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(e);
            }
        }
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.total_io_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.sync_reads
            .fetch_add(sync_misses.len() as u64, Ordering::Relaxed);
        self.bytes_read
            .fetch_add((sync_misses.len() * rec_bytes) as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn stats(&self) -> CArenaStats {
        CArenaStats {
            total_requests: self.total_requests.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            sync_reads: self.sync_reads.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            total_io_us: self.total_io_us.load(Ordering::Relaxed),
        }
    }
}

// ---------------------------------------------------------------------------
// C-ABI FFI for Zero-Copy Unified-Memory Arena
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_create(
    reader_ptr: *const SlabReader,
    num_layers: u32,
    num_experts: u32,
    capacity: u32,
) -> *mut ZeroCopyArena {
    if reader_ptr.is_null() || num_layers == 0 || num_experts == 0 || capacity == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(ZeroCopyArena::new(
        reader_ptr,
        num_layers,
        num_experts,
        capacity as usize,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_free(ptr: *mut ZeroCopyArena) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_register_layer(
    ptr: *mut ZeroCopyArena,
    layer: u32,
    bases_ptr: *const usize,
    bytes_ptr: *const usize,
    slab_offs_ptr: *const usize,
) -> i32 {
    if ptr.is_null() || bases_ptr.is_null() || bytes_ptr.is_null() || slab_offs_ptr.is_null() {
        return -1;
    }
    let arena = &mut *ptr;
    let b_sl = slice::from_raw_parts(bases_ptr, NUM_EXPERT_PARTS);
    let l_sl = slice::from_raw_parts(bytes_ptr, NUM_EXPERT_PARTS);
    let o_sl = slice::from_raw_parts(slab_offs_ptr, NUM_EXPERT_PARTS);
    let mut bases = [0usize; NUM_EXPERT_PARTS];
    let mut bytes = [0usize; NUM_EXPERT_PARTS];
    let mut offs = [0usize; NUM_EXPERT_PARTS];
    bases.copy_from_slice(b_sl);
    bytes.copy_from_slice(l_sl);
    offs.copy_from_slice(o_sl);
    match arena.register_layer_buffers(layer, &bases, &bytes, &offs) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_prefetch_cold(
    ptr: *const ZeroCopyArena,
    layer: u32,
    pred_ids_ptr: *const u32,
    n_preds: usize,
) {
    if ptr.is_null() || pred_ids_ptr.is_null() || n_preds == 0 {
        return;
    }
    let arena = &*ptr;
    let preds = slice::from_raw_parts(pred_ids_ptr, n_preds);
    arena.prefetch_cold(layer, preds);
}

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_is_resident(
    ptr: *const ZeroCopyArena,
    layer: u32,
    eid: u32,
) -> u8 {
    if ptr.is_null() {
        return 0;
    }
    u8::from((*ptr).is_resident(layer, eid))
}

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_resolve_batch(
    ptr: *mut ZeroCopyArena,
    layer: u32,
    expert_ids_ptr: *const u32,
    n_experts: usize,
    out_slots_ptr: *mut u32,
) -> i32 {
    if ptr.is_null() || expert_ids_ptr.is_null() || out_slots_ptr.is_null() {
        return -1;
    }
    let arena = &mut *ptr;
    let ids = slice::from_raw_parts(expert_ids_ptr, n_experts);
    let out = slice::from_raw_parts_mut(out_slots_ptr, n_experts);
    match arena.resolve_batch(layer, ids, out) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_arena_stats(
    ptr: *const ZeroCopyArena,
    out: *mut CArenaStats,
) -> i32 {
    if ptr.is_null() || out.is_null() {
        return -1;
    }
    *out = (*ptr).stats();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(cap: usize) -> ZeroCopyArena {
        ZeroCopyArena::new(std::ptr::null(), 1, 8, cap)
    }

    #[test]
    fn register_rejects_address_overflow() {
        let mut a = arena(4);
        // base + span wraps: 9 parts of 16 bytes over 4 slots near usize::MAX.
        let bases = [usize::MAX - 8; NUM_EXPERT_PARTS];
        let bytes = [16usize; NUM_EXPERT_PARTS];
        let offs = [0usize; NUM_EXPERT_PARTS];
        assert!(a.register_layer_buffers(0, &bases, &bytes, &offs).is_err());
        // Slab offset overflow.
        let bases = [0x1000usize; NUM_EXPERT_PARTS];
        let offs = [usize::MAX; NUM_EXPERT_PARTS];
        assert!(a.register_layer_buffers(0, &bases, &bytes, &offs).is_err());
        // Sane registration succeeds.
        let offs = [0usize; NUM_EXPERT_PARTS];
        assert!(a.register_layer_buffers(0, &bases, &bytes, &offs).is_ok());
    }

    #[test]
    fn batch_distinct_over_capacity_rejected() {
        let mut a = arena(2);
        let bases = [0x1000usize; NUM_EXPERT_PARTS];
        let bytes = [16usize; NUM_EXPERT_PARTS];
        let offs = [0usize; NUM_EXPERT_PARTS];
        a.register_layer_buffers(0, &bases, &bytes, &offs).unwrap();
        let mut out = [0u32; 3];
        let err = a.resolve_batch(0, &[0, 1, 2], &mut out).unwrap_err();
        assert!(err.contains("distinct experts"), "got: {err}");
        // Duplicates do not count: with both experts resident, a batch of
        // 3 ids / 2 distinct fits capacity 2 and resolves as pure hits
        // (no IO, hence no reader dereference).
        a.layers[0].expert_to_slot[0] = 0;
        a.layers[0].expert_to_slot[1] = 1;
        let mut out2 = [0u32; 3];
        a.resolve_batch(0, &[0, 0, 1], &mut out2).unwrap();
        assert_eq!(out2, [0, 0, 1]);
    }

    #[test]
    fn capacity_is_clamped() {
        let la = LayerArena::new(4, usize::MAX);
        assert_eq!(la.slot_to_expert.len(), 1 << 20);
        let la = LayerArena::new(4, 0);
        assert_eq!(la.slot_to_expert.len(), 1);
    }
}
