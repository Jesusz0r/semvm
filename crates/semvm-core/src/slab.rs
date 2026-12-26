//! Native Zero-Dependency Rust Multi-Threaded NVMe Expert Slab Reader (`HyperSlab`).
//!
//! Designed for hardware-agnostic "beyond-RAM" MoE / Dense model streaming on Apple Silicon:
//! - Opens a 4 KB-aligned contiguous `.slab` binary file where each `(layer, expert_id)` record
//!   lives at exact byte offset `(layer * num_experts + expert_id) * record_stride`.
//! - Uses POSIX `pread()` across a dedicated background worker pool (queue depth 4) so multiple
//!   cold expert reads overlap in parallel on the Apple Silicon NVMe controller AND overlap with
//!   Metal GPU execution of the current layer via inter-layer lookahead prefetching!
//! - Zero external crates, zero Python GIL contention, zero per-read heap churn.

use std::collections::{HashMap, VecDeque};
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::slice;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

// Minimal POSIX bindings (macOS / Linux compatible, zero external crates)
extern "C" {
    fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn pread(fd: c_int, buf: *mut c_void, count: usize, offset: i64) -> isize;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

const O_RDONLY: c_int = 0;
#[cfg(target_os = "macos")]
const F_NOCACHE: c_int = 48;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CSlabStats {
    pub bytes_read: u64,
    pub prefetch_hits: u64,
    pub sync_reads: u64,
    pub total_io_us: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RecordKey {
    layer: u32,
    expert: u32,
}

struct PrefetchState {
    queue: VecDeque<RecordKey>,
    /// Bounded staging map of prefetched raw records (`key -> Vec<u8>`).
    ready: HashMap<RecordKey, Vec<u8>>,
    /// Order of insertion for bounded eviction (prevents unbounded staging RAM).
    fifo: VecDeque<RecordKey>,
    in_flight: HashMap<RecordKey, ()>,
    shutdown: bool,
}

pub struct SlabReader {
    fd: c_int,
    num_layers: u32,
    num_experts: u32,
    record_bytes: usize,
    record_stride: usize,
    max_prefetch_slots: usize,
    shared: Arc<(Mutex<PrefetchState>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    bytes_read: Arc<AtomicU64>,
    prefetch_hits: AtomicU64,
    sync_reads: AtomicU64,
    total_io_us: Arc<AtomicU64>,
    closed: AtomicBool,
}

fn pread_exact(fd: c_int, dst: &mut [u8], mut offset: i64) -> Result<(), String> {
    let mut done = 0usize;
    while done < dst.len() {
        let n = unsafe {
            pread(
                fd,
                dst[done..].as_mut_ptr() as *mut c_void,
                dst.len() - done,
                offset,
            )
        };
        if n < 0 {
            return Err(format!("pread failed at offset {}", offset));
        }
        if n == 0 {
            return Err(format!(
                "unexpected EOF in slab at offset {} (read {}/{})",
                offset,
                done,
                dst.len()
            ));
        }
        done += n as usize;
        offset += n as i64;
    }
    Ok(())
}

impl SlabReader {
    pub fn open_file(
        path: &str,
        num_layers: u32,
        num_experts: u32,
        record_bytes: usize,
        record_stride: usize,
        num_threads: usize,
        max_prefetch_slots: usize,
        use_nocache: bool,
    ) -> Result<Self, String> {
        if record_bytes == 0 {
            return Err("record_bytes must be nonzero".into());
        }
        // Clamp prefetch capacities: they drive HashMap/VecDeque
        // preallocation above; an absurd caller value must not abort
        // the process on allocation failure.
        let prefetch_cap = max_prefetch_slots.clamp(16, 1 << 16);
        let c_path = CString::new(path).map_err(|_| "invalid slab path (nul byte)")?;
        let fd = unsafe { open(c_path.as_ptr(), O_RDONLY) };
        if fd < 0 {
            return Err(format!("failed to open slab file '{}'", path));
        }
        #[cfg(target_os = "macos")]
        if use_nocache {
            unsafe {
                let _ = fcntl(fd, F_NOCACHE, 1 as c_int);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = use_nocache;

        let shared = Arc::new((
            Mutex::new(PrefetchState {
                queue: VecDeque::with_capacity(64),
                ready: HashMap::with_capacity(prefetch_cap),
                fifo: VecDeque::with_capacity(prefetch_cap),
                in_flight: HashMap::with_capacity(32),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let bytes_read = Arc::new(AtomicU64::new(0));
        let total_io_us = Arc::new(AtomicU64::new(0));
        let cap_slots = prefetch_cap;

        let n_workers = num_threads.clamp(1, 8);
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let sh = Arc::clone(&shared);
            let br = Arc::clone(&bytes_read);
            let tio = Arc::clone(&total_io_us);
            let handle = thread::spawn(move || loop {
                let key = {
                    let (lock, cvar) = &*sh;
                    let mut st = lock.lock().unwrap();
                    while st.queue.is_empty() && !st.shutdown {
                        st = cvar.wait(st).unwrap();
                    }
                    if st.shutdown {
                        return;
                    }
                    match st.queue.pop_front() {
                        Some(k) => k,
                        None => continue,
                    }
                };

                let off = ((key.layer as u64 * num_experts as u64 + key.expert as u64)
                    * record_stride as u64) as i64;
                let mut buf = vec![0u8; record_bytes];
                let t0 = Instant::now();
                let ok = pread_exact(fd, &mut buf, off).is_ok();
                let elapsed_us = t0.elapsed().as_micros() as u64;
                if ok {
                    br.fetch_add(record_bytes as u64, Ordering::Relaxed);
                    tio.fetch_add(elapsed_us, Ordering::Relaxed);
                }

                let (lock, cvar) = &*sh;
                let mut st = lock.lock().unwrap();
                st.in_flight.remove(&key);
                if ok {
                    if !st.ready.contains_key(&key) {
                        while st.fifo.len() >= cap_slots {
                            if let Some(old) = st.fifo.pop_front() {
                                st.ready.remove(&old);
                            }
                        }
                        st.fifo.push_back(key);
                        st.ready.insert(key, buf);
                    }
                }
                cvar.notify_all();
            });
            workers.push(handle);
        }

        Ok(Self {
            fd,
            num_layers,
            num_experts,
            record_bytes,
            record_stride,
            max_prefetch_slots: cap_slots,
            shared,
            workers,
            bytes_read,
            prefetch_hits: AtomicU64::new(0),
            sync_reads: AtomicU64::new(0),
            total_io_us,
            closed: AtomicBool::new(false),
        })
    }

    #[inline]
    pub fn raw_fd(&self) -> c_int {
        self.fd
    }

    #[inline]
    pub fn record_offset(&self, layer: u32, expert: u32) -> i64 {
        self.offset_of(layer, expert)
    }

    /// Harvest a ready or actively in-flight prefetched record without blocking on unstarted queue items.
    pub fn take_prefetched(&self, layer: u32, expert: u32) -> Option<Vec<u8>> {
        let key = RecordKey { layer, expert };
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap();
        if let Some(buf) = st.ready.remove(&key) {
            return Some(buf);
        }
        if st.in_flight.contains_key(&key) {
            if let Some(pos) = st.queue.iter().position(|k| k == &key) {
                // Cancel unstarted queued prefetch before caller performs synchronous read (IO-04)!
                st.queue.remove(pos);
                st.in_flight.remove(&key);
                return None;
            }
            while st.in_flight.contains_key(&key) && !st.ready.contains_key(&key) {
                st = cvar.wait(st).unwrap();
            }
            return st.ready.remove(&key);
        }
        None
    }

    #[inline]
    fn offset_of(&self, layer: u32, expert: u32) -> i64 {
        ((layer as u64 * self.num_experts as u64 + expert as u64) * self.record_stride as u64)
            as i64
    }

    /// Non-blocking lookahead prefetch request for `(layer, expert_ids[0..n])`.
    pub fn prefetch(&self, layer: u32, expert_ids: &[u32]) {
        if layer >= self.num_layers || expert_ids.is_empty() {
            return;
        }
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock().unwrap();
        let mut added = false;
        for &eid in expert_ids {
            if eid >= self.num_experts {
                continue;
            }
            let key = RecordKey { layer, expert: eid };
            if st.ready.contains_key(&key) || st.in_flight.contains_key(&key) {
                continue;
            }
            if st.queue.len() >= self.max_prefetch_slots {
                break;
            }
            st.in_flight.insert(key, ());
            st.queue.push_back(key);
            added = true;
        }
        if added {
            cvar.notify_all();
        }
    }

    /// Read a batch of experts for `layer` into caller-provided flat buffer `dst`
    /// (`dst.len() == expert_ids.len() * record_bytes`).
    /// Consumes ready/in-flight prefetched records when available; reads remaining misses
    /// concurrently via parallel `pread()` threads!
    pub fn read_batch(&self, layer: u32, expert_ids: &[u32], dst: &mut [u8]) -> Result<(), String> {
        if layer >= self.num_layers {
            return Err(format!("layer {} out of bounds ({})", layer, self.num_layers));
        }
        let n = expert_ids.len();
        if dst.len() < n * self.record_bytes {
            return Err("destination buffer too small for slab batch".into());
        }
        if n == 0 {
            return Ok(());
        }

        let mut missing: Vec<(usize, u32)> = Vec::with_capacity(n);

        // 1. Harvest ready prefetches (or wait briefly if already in-flight on a worker thread!)
        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap();
            for (slot, &eid) in expert_ids.iter().enumerate() {
                if eid >= self.num_experts {
                    return Err(format!("expert {} out of bounds ({})", eid, self.num_experts));
                }
                let key = RecordKey { layer, expert: eid };
                // If it's still sitting unstarted in queue, skip waiting and read directly below.
                if let Some(buf) = st.ready.remove(&key) {
                    let out = &mut dst[slot * self.record_bytes..(slot + 1) * self.record_bytes];
                    out.copy_from_slice(&buf);
                    self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                } else if st.in_flight.contains_key(&key) && !st.queue.contains(&key) {
                    // Actively being read by a worker thread right now -> wait for completion!
                    while st.in_flight.contains_key(&key) && !st.ready.contains_key(&key) {
                        st = cvar.wait(st).unwrap();
                    }
                    if let Some(buf) = st.ready.remove(&key) {
                        let out =
                            &mut dst[slot * self.record_bytes..(slot + 1) * self.record_bytes];
                        out.copy_from_slice(&buf);
                        self.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        missing.push((slot, eid));
                    }
                } else {
                    missing.push((slot, eid));
                }
            }
        }

        if missing.is_empty() {
            return Ok(());
        }

        // 2. Parallel synchronous `pread()` for any remaining misses using scoped threads!
        let rec_bytes = self.record_bytes;
        let fd = self.fd;
        if missing.len() == 1 {
            let (slot, eid) = missing[0];
            let off = self.offset_of(layer, eid);
            let t0 = Instant::now();
            pread_exact(fd, &mut dst[slot * rec_bytes..(slot + 1) * rec_bytes], off)?;
            self.total_io_us
                .fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            self.bytes_read
                .fetch_add(rec_bytes as u64, Ordering::Relaxed);
            self.sync_reads.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }

        // Multi-threaded parallel pread across up to 4 threads for high NVMe queue depth!
        let base_ptr = dst.as_mut_ptr() as usize;
        let t0 = Instant::now();
        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        let n_miss = missing.len();
        thread::scope(|s| {
            let chunk_sz = (n_miss + 3) / 4;
            for chunk in missing.chunks(chunk_sz) {
                let err_ref = &err_slot;
                s.spawn(move || {
                    for &(slot, eid) in chunk {
                        let off = self.offset_of(layer, eid);
                        let slice_mut = unsafe {
                            slice::from_raw_parts_mut(
                                (base_ptr + slot * rec_bytes) as *mut u8,
                                rec_bytes,
                            )
                        };
                        if let Err(e) = pread_exact(fd, slice_mut, off) {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            return;
                        }
                    }
                });
            }
        });
        let elapsed_us = t0.elapsed().as_micros() as u64;
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        self.total_io_us.fetch_add(elapsed_us, Ordering::Relaxed);
        self.bytes_read
            .fetch_add((n_miss * rec_bytes) as u64, Ordering::Relaxed);
        self.sync_reads
            .fetch_add(n_miss as u64, Ordering::Relaxed);
        Ok(())
    }

    pub fn stats(&self) -> CSlabStats {
        CSlabStats {
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            prefetch_hits: self.prefetch_hits.load(Ordering::Relaxed),
            sync_reads: self.sync_reads.load(Ordering::Relaxed),
            total_io_us: self.total_io_us.load(Ordering::Relaxed),
        }
    }

    pub fn shutdown(&mut self) {
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.shutdown = true;
            cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        if self.fd >= 0 {
            unsafe {
                close(self.fd);
            }
            self.fd = -1;
        }
    }
}

impl Drop for SlabReader {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ---------------------------------------------------------------------------
// C-ABI FFI for Python / MLX Beyond-RAM Runtime
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn semvm_slab_open(
    path_ptr: *const u8,
    path_len: usize,
    num_layers: u32,
    num_experts: u32,
    record_bytes: usize,
    record_stride: usize,
    num_threads: u32,
    max_prefetch_slots: u32,
    use_nocache: u8,
) -> *mut SlabReader {
    if path_ptr.is_null() || path_len == 0 || record_bytes == 0 || record_stride < record_bytes {
        return std::ptr::null_mut();
    }
    let Ok(path) = std::str::from_utf8(slice::from_raw_parts(path_ptr, path_len)) else {
        return std::ptr::null_mut();
    };
    match SlabReader::open_file(
        path,
        num_layers,
        num_experts,
        record_bytes,
        record_stride,
        num_threads as usize,
        max_prefetch_slots as usize,
        use_nocache != 0,
    ) {
        Ok(r) => Box::into_raw(Box::new(r)),
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_slab_close(ptr: *mut SlabReader) {
    if !ptr.is_null() {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_slab_prefetch(
    ptr: *const SlabReader,
    layer: u32,
    expert_ids_ptr: *const u32,
    n_experts: usize,
) {
    if ptr.is_null() || expert_ids_ptr.is_null() || n_experts == 0 {
        return;
    }
    let reader = &*ptr;
    let ids = slice::from_raw_parts(expert_ids_ptr, n_experts);
    reader.prefetch(layer, ids);
}

#[no_mangle]
pub unsafe extern "C" fn semvm_slab_read_batch(
    ptr: *const SlabReader,
    layer: u32,
    expert_ids_ptr: *const u32,
    n_experts: usize,
    dst_ptr: *mut u8,
    dst_len: usize,
) -> i32 {
    if ptr.is_null() || expert_ids_ptr.is_null() || dst_ptr.is_null() {
        return -1;
    }
    let reader = &*ptr;
    let ids = slice::from_raw_parts(expert_ids_ptr, n_experts);
    let dst = slice::from_raw_parts_mut(dst_ptr, dst_len);
    match reader.read_batch(layer, ids, dst) {
        Ok(()) => 0,
        Err(_) => -2,
    }
}

#[no_mangle]
pub unsafe extern "C" fn semvm_slab_stats(ptr: *const SlabReader, out: *mut CSlabStats) -> i32 {
    if ptr.is_null() || out.is_null() {
        return -1;
    }
    *out = (*ptr).stats();
    0
}
