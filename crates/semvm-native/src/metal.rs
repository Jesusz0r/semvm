//! Safe RAII Rust wrappers around Apple Silicon Metal (`metal_bridge.mm`).
//! Zero Python, zero MLX: direct `MTLDevice`, `MTLBuffer` (`StorageModeShared` / `NoCopy`),
//! `MTLCommandBuffer`, and `MTLSharedEvent`.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::ptr::NonNull;

#[repr(C)]
struct OpaqueCtx {
    _private: [u8; 0],
}
#[repr(C)]
pub(crate) struct OpaqueBuf {
    _private: [u8; 0],
}
#[repr(C)]
struct OpaquePipe {
    _private: [u8; 0],
}
#[repr(C)]
struct OpaqueEvent {
    _private: [u8; 0],
}
#[repr(C)]
struct OpaqueCmd {
    _private: [u8; 0],
}

extern "C" {
    fn sm_ctx_create(msl_src: *const c_char, msl_len: usize) -> *mut OpaqueCtx;
    fn sm_ctx_destroy(ctx: *mut OpaqueCtx);
    fn sm_ctx_info(
        ctx: *const OpaqueCtx,
        name_out: *mut c_char,
        name_cap: usize,
        working_set_out: *mut u64,
        max_buf_out: *mut u64,
        allocated_out: *mut u64,
    );
    fn sm_ctx_allocated_bytes(ctx: *const OpaqueCtx) -> u64;

    fn sm_pipeline_create(ctx: *const OpaqueCtx, fn_name: *const c_char) -> *mut OpaquePipe;
    fn sm_pipeline_destroy(p: *mut OpaquePipe);

    fn sm_buf_alloc(ctx: *const OpaqueCtx, bytes: u64) -> *mut OpaqueBuf;
    fn sm_buf_alloc_uninit(ctx: *const OpaqueCtx, bytes: u64) -> *mut OpaqueBuf;
    #[allow(dead_code)]
    fn sm_buf_wrap_nocopy(ctx: *const OpaqueCtx, ptr: *mut c_void, bytes: u64) -> *mut OpaqueBuf;
    fn sm_buf_contents(b: *const OpaqueBuf) -> *mut c_void;
    fn sm_buf_length(b: *const OpaqueBuf) -> u64;
    fn sm_buf_destroy(b: *mut OpaqueBuf);

    fn sm_event_create(ctx: *const OpaqueCtx) -> *mut OpaqueEvent;
    fn sm_event_destroy(e: *mut OpaqueEvent);
    fn sm_event_signal_cpu(e: *mut OpaqueEvent, value: u64);
    fn sm_event_value(e: *const OpaqueEvent) -> u64;

    fn sm_cmd_begin(ctx: *const OpaqueCtx) -> *mut OpaqueCmd;
    fn sm_cmd_wait_event(w: *mut OpaqueCmd, ev: *mut OpaqueEvent, value: u64);
    fn sm_cmd_signal_event(w: *mut OpaqueCmd, ev: *mut OpaqueEvent, value: u64);
    fn sm_cmd_dispatch(
        w: *mut OpaqueCmd,
        pipe: *const OpaquePipe,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
        bufs: *const *const OpaqueBuf,
        offsets: *const u64,
        num_bufs: u32,
        push_bytes: *const c_void,
        push_len: u32,
        push_slot: u32,
    );
    fn sm_cmd_commit(w: *mut OpaqueCmd);
    fn sm_cmd_discard(w: *mut OpaqueCmd);
    fn sm_cmd_wait_and_destroy(w: *mut OpaqueCmd) -> i32;
    fn sm_cmd_commit_and_wait(w: *mut OpaqueCmd) -> i32;
}

pub const MSL_SOURCE: &str = include_str!("../metal/kernels.metal");

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub working_set_bytes: u64,
    pub max_buffer_bytes: u64,
    pub allocated_bytes: u64,
}

pub struct MetalCtx {
    raw: NonNull<OpaqueCtx>,
}

unsafe impl Send for MetalCtx {}
unsafe impl Sync for MetalCtx {}

impl MetalCtx {
    pub fn new() -> Result<Self, String> {
        Self::from_source(MSL_SOURCE)
    }

    pub fn from_source(src: &str) -> Result<Self, String> {
        let ptr = unsafe { sm_ctx_create(src.as_ptr() as *const c_char, src.len()) };
        NonNull::new(ptr)
            .map(|raw| Self { raw })
            .ok_or_else(|| "Failed to initialize Metal device or compile MSL library".into())
    }

    pub fn info(&self) -> DeviceInfo {
        let mut name_buf = [0i8; 256];
        let mut ws = 0u64;
        let mut max_buf = 0u64;
        let mut alloc = 0u64;
        unsafe {
            sm_ctx_info(
                self.raw.as_ptr(),
                name_buf.as_mut_ptr(),
                name_buf.len(),
                &mut ws,
                &mut max_buf,
                &mut alloc,
            );
        }
        let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        DeviceInfo {
            name,
            working_set_bytes: ws,
            max_buffer_bytes: max_buf,
            allocated_bytes: alloc,
        }
    }

    pub fn allocated_bytes(&self) -> u64 {
        unsafe { sm_ctx_allocated_bytes(self.raw.as_ptr()) }
    }

    pub fn pipeline(&self, fn_name: &str) -> Result<MetalPipeline, String> {
        let cname = CString::new(fn_name).map_err(|_| "invalid kernel name")?;
        let ptr = unsafe { sm_pipeline_create(self.raw.as_ptr(), cname.as_ptr()) };
        NonNull::new(ptr)
            .map(|raw| MetalPipeline { raw })
            .ok_or_else(|| format!("Failed to build Metal pipeline '{}'", fn_name))
    }

    pub fn alloc(&self, bytes: usize) -> Result<MetalBuf, String> {
        let ptr = unsafe { sm_buf_alloc(self.raw.as_ptr(), bytes as u64) };
        NonNull::new(ptr)
            .map(|raw| MetalBuf { raw })
            .ok_or_else(|| format!("Failed to allocate MTLBuffer of {} bytes", bytes))
    }

    pub fn alloc_uninit(&self, bytes: usize) -> Result<MetalBuf, String> {
        let ptr = unsafe { sm_buf_alloc_uninit(self.raw.as_ptr(), bytes as u64) };
        NonNull::new(ptr)
            .map(|raw| MetalBuf { raw })
            .ok_or_else(|| format!("Failed to allocate uninit MTLBuffer of {} bytes", bytes))
    }

    pub fn alloc_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuf, String> {
        let bytes = std::mem::size_of_val(data);
        let mut buf = self.alloc(bytes.max(16))?;
        if bytes > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr() as *const u8,
                    buf.as_mut_ptr(),
                    bytes,
                );
            }
        }
        Ok(buf)
    }

    /// Wrap an existing page-aligned pointer (e.g. `mmap` region) with ZERO copy.
    /// Safety: caller must guarantee `ptr` remains valid and page-aligned for the lifetime of the returned `MetalBuf`.
    #[allow(dead_code)]
    pub unsafe fn wrap_nocopy(&self, ptr: *mut u8, bytes: usize) -> Result<MetalBuf, String> {
        let raw_ptr = sm_buf_wrap_nocopy(self.raw.as_ptr(), ptr as *mut c_void, bytes as u64);
        NonNull::new(raw_ptr)
            .map(|raw| MetalBuf { raw })
            .ok_or_else(|| format!("Failed to wrap NoCopy MTLBuffer of {} bytes", bytes))
    }

    pub fn create_event(&self) -> Result<MetalEvent, String> {
        let ptr = unsafe { sm_event_create(self.raw.as_ptr()) };
        NonNull::new(ptr)
            .map(|raw| MetalEvent { raw })
            .ok_or_else(|| "Failed to create MTLSharedEvent".into())
    }

    pub fn begin_cmd(&self) -> Result<MetalCmd, String> {
        let ptr = unsafe { sm_cmd_begin(self.raw.as_ptr()) };
        NonNull::new(ptr)
            .map(|raw| MetalCmd { raw: Some(raw) })
            .ok_or_else(|| "Failed to create MTLCommandBuffer".into())
    }
}

impl Drop for MetalCtx {
    fn drop(&mut self) {
        unsafe { sm_ctx_destroy(self.raw.as_ptr()) };
    }
}

pub struct MetalPipeline {
    raw: NonNull<OpaquePipe>,
}

unsafe impl Send for MetalPipeline {}
unsafe impl Sync for MetalPipeline {}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        unsafe { sm_pipeline_destroy(self.raw.as_ptr()) };
    }
}

pub struct MetalBuf {
    raw: NonNull<OpaqueBuf>,
}

unsafe impl Send for MetalBuf {}
unsafe impl Sync for MetalBuf {}

impl MetalBuf {
    #[inline]
    pub fn len(&self) -> usize {
        unsafe { sm_buf_length(self.raw.as_ptr()) as usize }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        unsafe { sm_buf_contents(self.raw.as_ptr()) as *const u8 }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        unsafe { sm_buf_contents(self.raw.as_ptr()) as *mut u8 }
    }

    #[inline]
    pub fn as_mut_ptr_shared(&self) -> *mut u8 {
        unsafe { sm_buf_contents(self.raw.as_ptr()) as *mut u8 }
    }

    #[inline]
    pub fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        // Clamp instead of trusting count: an over-long count in release
        // would fabricate a slice past the buffer (UB on read).
        let max_count = self.len() / std::mem::size_of::<T>().max(1);
        let count = count.min(max_count);
        unsafe { std::slice::from_raw_parts(self.as_ptr() as *const T, count) }
    }

    #[inline]
    pub fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
        let max_count = self.len() / std::mem::size_of::<T>().max(1);
        let count = count.min(max_count);
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut T, count) }
    }

    #[inline]
    pub(crate) fn raw_ptr(&self) -> *const OpaqueBuf {
        self.raw.as_ptr()
    }
}

impl Drop for MetalBuf {
    fn drop(&mut self) {
        unsafe { sm_buf_destroy(self.raw.as_ptr()) };
    }
}

pub struct MetalEvent {
    raw: NonNull<OpaqueEvent>,
}

unsafe impl Send for MetalEvent {}
unsafe impl Sync for MetalEvent {}

impl MetalEvent {
    #[inline]
    pub fn signal_cpu(&self, value: u64) {
        unsafe { sm_event_signal_cpu(self.raw.as_ptr(), value) };
    }

    #[inline]
    pub fn value(&self) -> u64 {
        unsafe { sm_event_value(self.raw.as_ptr()) }
    }
}

impl Drop for MetalEvent {
    fn drop(&mut self) {
        unsafe { sm_event_destroy(self.raw.as_ptr()) };
    }
}

pub struct MetalCmd {
    raw: Option<NonNull<OpaqueCmd>>,
}

impl MetalCmd {
    #[inline]
    pub fn wait_event(&mut self, ev: &MetalEvent, value: u64) {
        if let Some(raw) = self.raw {
            unsafe { sm_cmd_wait_event(raw.as_ptr(), ev.raw.as_ptr(), value) };
        }
    }

    #[inline]
    pub fn signal_event(&mut self, ev: &MetalEvent, value: u64) {
        if let Some(raw) = self.raw {
            unsafe { sm_cmd_signal_event(raw.as_ptr(), ev.raw.as_ptr(), value) };
        }
    }

    #[inline]
    pub fn dispatch<P: Copy>(
        &mut self,
        pipe: &MetalPipeline,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
        bufs: &[&MetalBuf],
        push: &P,
    ) {
        let mut ptrs = [std::ptr::null::<OpaqueBuf>(); 24];
        let offs = [0u64; 24];
        assert!(bufs.len() <= 24);
        for (i, b) in bufs.iter().enumerate() {
            ptrs[i] = b.raw_ptr();
        }
        self.dispatch_raw(pipe, grid, tg, &ptrs[..bufs.len()], &offs[..bufs.len()], push);
    }

    #[inline]
    pub fn dispatch_with_offsets<P: Copy>(
        &mut self,
        pipe: &MetalPipeline,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
        bufs: &[(&MetalBuf, u64)],
        push: &P,
    ) {
        let mut ptrs = [std::ptr::null::<OpaqueBuf>(); 24];
        let mut offs = [0u64; 24];
        assert!(bufs.len() <= 24);
        for (i, (b, off)) in bufs.iter().enumerate() {
            ptrs[i] = b.raw_ptr();
            offs[i] = *off;
        }
        self.dispatch_raw(pipe, grid, tg, &ptrs[..bufs.len()], &offs[..bufs.len()], push);
    }

    #[inline]
    fn dispatch_raw<P: Copy>(
        &mut self,
        pipe: &MetalPipeline,
        grid: (u32, u32, u32),
        tg: (u32, u32, u32),
        ptrs: &[*const OpaqueBuf],
        offs: &[u64],
        push: &P,
    ) {
        if let Some(raw) = self.raw {
            let push_len = std::mem::size_of::<P>() as u32;
            let push_ptr = if push_len > 0 {
                push as *const P as *const c_void
            } else {
                std::ptr::null()
            };
            unsafe {
                sm_cmd_dispatch(
                    raw.as_ptr(),
                    pipe.raw.as_ptr(),
                    grid.0,
                    grid.1,
                    grid.2,
                    tg.0,
                    tg.1,
                    tg.2,
                    ptrs.as_ptr(),
                    offs.as_ptr(),
                    ptrs.len() as u32,
                    push_ptr,
                    push_len,
                    ptrs.len() as u32,
                );
            }
        }
    }

    /// Submit command buffer asynchronously and return handle to wait on later.
    pub fn commit_async(mut self) -> PendingCmd {
        let raw = self.raw.take().expect("cmd already committed");
        unsafe { sm_cmd_commit(raw.as_ptr()) };
        PendingCmd { raw: Some(raw) }
    }

    /// Commit and block until GPU completes.
    pub fn commit_and_wait(mut self) -> Result<(), String> {
        let raw = self.raw.take().expect("cmd already committed");
        let rc = unsafe { sm_cmd_commit_and_wait(raw.as_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("Metal command buffer failed (rc={})", rc))
        }
    }
}

impl Drop for MetalCmd {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            // Uncommitted command buffer: MUST discard without waitUntilCompleted (prevents deadlock!).
            unsafe { sm_cmd_discard(raw.as_ptr()) };
        }
    }
}

pub struct PendingCmd {
    raw: Option<NonNull<OpaqueCmd>>,
}

impl PendingCmd {
    pub fn wait(mut self) -> Result<(), String> {
        let raw = self.raw.take().expect("already waited");
        let rc = unsafe { sm_cmd_wait_and_destroy(raw.as_ptr()) };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("Metal pending command buffer failed (rc={})", rc))
        }
    }
}

impl Drop for PendingCmd {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            unsafe { sm_cmd_wait_and_destroy(raw.as_ptr()) };
        }
    }
}

/// Query total physical RAM (bytes) of this macOS host via `sysctl hw.memsize`.
pub fn host_physical_ram_bytes() -> u64 {
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut mem: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let key = b"hw.memsize\0";
    let rc = unsafe {
        sysctlbyname(
            key.as_ptr() as *const c_char,
            &mut mem as *mut u64 as *mut c_void,
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && mem > 0 {
        mem
    } else {
        24 * 1024 * 1024 * 1024
    }
}

/// Query current process resident set size (RSS) in bytes via `mach_task_basic_info`.
pub fn process_rss_bytes() -> u64 {
    #[repr(C)]
    struct Rusage {
        ru_utime: [i64; 2],
        ru_stime: [i64; 2],
        ru_maxrss: i64,
        _rest: [i64; 13],
    }
    extern "C" {
        fn getrusage(who: i32, r_usage: *mut Rusage) -> i32;
    }
    let mut ru = std::mem::MaybeUninit::<Rusage>::zeroed();
    let rc = unsafe { getrusage(0, ru.as_mut_ptr()) };
    if rc == 0 {
        // On macOS, `ru_maxrss` is in bytes!
        unsafe { ru.assume_init().ru_maxrss as u64 }
    } else {
        0
    }
}
