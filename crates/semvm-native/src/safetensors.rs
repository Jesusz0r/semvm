//! Zero-dependency `mmap` `.safetensors` reader & writer (single-file and sharded checkpoints).
//! Supports loading individual tensors directly into `MetalBuf` without touching skipped keys
//! (crucial for 35B+ Beyond-RAM MoE checkpoints where `switch_mlp` lives in `.slab` on NVMe).

use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use crate::compiler::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::json::Json;
use crate::metal::{MetalBuf, MetalCtx};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    U32,
    I32,
    U8,
    I64,
    U64,
}

impl DType {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "U32" => Ok(DType::U32),
            "I32" => Ok(DType::I32),
            "U8" => Ok(DType::U8),
            "I64" => Ok(DType::I64),
            "U64" => Ok(DType::U64),
            other => Err(format!("unsupported safetensors dtype '{}'", other)),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            DType::F32 => "F32",
            DType::F16 => "F16",
            DType::BF16 => "BF16",
            DType::U32 => "U32",
            DType::I32 => "I32",
            DType::U8 => "U8",
            DType::I64 => "I64",
            DType::U64 => "U64",
        }
    }

    #[allow(dead_code)]
    pub fn elem_size(&self) -> usize {
        match self {
            DType::F32 | DType::U32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::U8 => 1,
            DType::I64 | DType::U64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

#[allow(dead_code)]
impl TensorMeta {
    pub fn nbytes(&self) -> usize {
        self.data_end.saturating_sub(self.data_start)
    }
}

struct MmapFile {
    ptr: *mut u8,
    len: usize,
    file: File,
    use_nocache_pread: bool,
}

unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    fn open(path: &Path) -> Result<Self, String> {
        const PROT_READ: i32 = 0x1;
        const MAP_PRIVATE: i32 = 0x2;
        const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;
        const F_NOCACHE: i32 = 48; // macOS direct-I/O flag: bypasses UBC page-cache duplication!
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut std::ffi::c_void;
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        let file = File::open(path).map_err(|e| format!("open {:?}: {}", path, e))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {:?}: {}", path, e))?
            .len() as usize;
        if len == 0 {
            return Err(format!("empty safetensors file {:?}", path));
        }
        // For large shards (> 1 GB), bypass macOS page cache via F_NOCACHE + pread directly into MTLBuffer
        // so loading a 15-20 GB model never creates a 35 GB double-buffered UBC+MTLBuffer RAM spike!
        let use_nocache_pread = len > (1024 * 1024 * 1024);
        if use_nocache_pread {
            unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
        }
        let map_len = if use_nocache_pread { len.min(16 * 1024 * 1024) } else { len };
        let ptr = unsafe { mmap(std::ptr::null_mut(), map_len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap failed on {:?}", path));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len: map_len,
            file,
            use_nocache_pread,
        })
    }

    #[inline]
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn read_exact_at(&self, offset: usize, dst: *mut u8, len: usize) -> Result<(), String> {
        extern "C" {
            fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
        }
        let fd = self.file.as_raw_fd();
        let mut done = 0usize;
        while done < len {
            let n = unsafe {
                pread(
                    fd,
                    dst.add(done) as *mut std::ffi::c_void,
                    len - done,
                    (offset + done) as i64,
                )
            };
            if n <= 0 {
                return Err(format!("pread failed at offset {} (read {})", offset + done, n));
            }
            done += n as usize;
        }
        Ok(())
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        unsafe {
            munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

pub struct SafetensorsFile {
    mmap: MmapFile,
    data_base: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mmap = MmapFile::open(path)?;
        let raw = mmap.bytes();
        if raw.len() < 8 {
            return Err(format!("truncated safetensors header in {:?}", path));
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_base = 8usize
            .checked_add(header_len)
            .ok_or_else(|| format!("corrupt safetensors header_len {} in {:?}", header_len, path))?;
        if data_base > raw.len() {
            return Err(format!("corrupt safetensors header_len {} in {:?}", header_len, path));
        }
        let header_str = std::str::from_utf8(&raw[8..data_base])
            .map_err(|_| format!("invalid utf8 header in {:?}", path))?;
        let json = Json::parse(header_str)?;
        let obj = json.as_obj().ok_or("safetensors header is not JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = DType::from_str(
                v.get("dtype")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| format!("missing dtype for '{}'", k))?,
            )?;
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| format!("missing shape for '{}'", k))?
                .iter()
                .map(|x| x.as_usize().unwrap_or(0))
                .collect();
            let offs = v
                .get("data_offsets")
                .and_then(|x| x.as_arr())
                .ok_or_else(|| format!("missing data_offsets for '{}'", k))?;
            if offs.len() != 2 {
                return Err(format!("invalid data_offsets for '{}'", k));
            }
            let s = offs[0].as_usize().ok_or("bad offset start")?;
            let e = offs[1].as_usize().ok_or("bad offset end")?;
            // Reject corrupt ranges at open: every reader computes e-s and
            // data_base+offset unchecked, and tensors beyond the mmap
            // window are still legal here (pread path reads them).
            if e < s {
                return Err(format!("invalid data_offsets for '{}': end < start", k));
            }
            data_base
                .checked_add(e)
                .ok_or_else(|| format!("data_offsets overflow for '{}'", k))?;
            tensors.insert(
                k.clone(),
                TensorMeta {
                    dtype,
                    shape,
                    data_start: s,
                    data_end: e,
                },
            );
        }
        Ok(Self {
            mmap,
            data_base,
            tensors,
        })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found", name))?;
        let start = self
            .data_base
            .checked_add(meta.data_start)
            .ok_or_else(|| format!("tensor '{}' offset overflow", name))?;
        let end = self
            .data_base
            .checked_add(meta.data_end)
            .ok_or_else(|| format!("tensor '{}' offset overflow", name))?;
        if end > self.mmap.len || start > end {
            return Err(format!(
                "tensor '{}' exceeds partial mmap window (use read_tensor_range for >1GB shards)",
                name
            ));
        }
        Ok((meta, &self.mmap.bytes()[start..end]))
    }

    /// Read an arbitrary byte slice `[rel_offset .. rel_offset + dst.len()]` of tensor `name`
    /// directly via `pread()` (or mmap copy for small files) — ZERO page-cache bloat on 5 GB+ shards!
    pub fn read_tensor_range(
        &self,
        name: &str,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> Result<TensorMeta, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found", name))?;
        let nbytes = meta.data_end - meta.data_start;
        if rel_offset.saturating_add(dst.len()) > nbytes {
            return Err(format!(
                "read_tensor_range out of bounds on '{}': {}+{} > {}",
                name,
                rel_offset,
                dst.len(),
                nbytes
            ));
        }
        if !dst.is_empty() {
            let file_off = self.data_base + meta.data_start + rel_offset;
            let end = file_off.checked_add(dst.len());
            let in_window = matches!(end, Some(e) if e <= self.mmap.len);
            if self.mmap.use_nocache_pread || !in_window {
                self.mmap.read_exact_at(file_off, dst.as_mut_ptr(), dst.len())?;
            } else {
                dst.copy_from_slice(&self.mmap.bytes()[file_off..end.unwrap()]);
            }
        }
        Ok(meta.clone())
    }

    /// Return raw `(fd, file_offset, nbytes, meta)` for zero-copy direct `pread()` (e.g. Direct MoE Arena).
    pub fn tensor_location(&self, name: &str) -> Result<(i32, usize, usize, TensorMeta), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found", name))?;
        let nbytes = meta.data_end - meta.data_start;
        let file_off = self.data_base + meta.data_start;
        Ok((self.mmap.file.as_raw_fd(), file_off, nbytes, meta.clone()))
    }

    pub fn load_metal(&self, ctx: &MetalCtx, name: &str) -> Result<(TensorMeta, MetalBuf), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found", name))?;
        let nbytes = meta.data_end - meta.data_start;
        let mut buf = ctx.alloc_uninit(nbytes)?;
        if nbytes > 0 {
            let file_off = self.data_base + meta.data_start;
            let end = file_off.checked_add(nbytes);
            let in_window = matches!(end, Some(e) if e <= self.mmap.len);
            if self.mmap.use_nocache_pread || !in_window {
                self.mmap.read_exact_at(file_off, buf.as_mut_ptr(), nbytes)?;
            } else {
                let bytes = &self.mmap.bytes()[file_off..end.unwrap()];
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.as_mut_ptr(), nbytes);
                }
            }
        }
        Ok((meta.clone(), buf))
    }
}

/// Unified multi-shard or single-file safetensors checkpoint store.
pub struct SafetensorsStore {
    shards: Vec<SafetensorsFile>,
    index: HashMap<String, usize>,
}

#[allow(dead_code)]
impl SafetensorsStore {
    pub fn open_dir(dir: &Path) -> Result<Self, String> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut shard_paths: Vec<PathBuf> = Vec::new();
        if index_path.exists() {
            let txt = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("read {:?}: {}", index_path, e))?;
            let json = Json::parse(&txt)?;
            let wm = json
                .get("weight_map")
                .and_then(|x| x.as_obj())
                .ok_or("missing weight_map in index.json")?;
            let mut seen = std::collections::BTreeSet::new();
            for v in wm.values() {
                if let Some(f) = v.as_str() {
                    seen.insert(f.to_string());
                }
            }
            for f in seen {
                shard_paths.push(dir.join(f));
            }
        } else {
            let single = dir.join("model.safetensors");
            if single.exists() {
                shard_paths.push(single);
            } else {
                // Collect any *.safetensors files sorted
                let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
                    .map_err(|e| format!("readdir {:?}: {}", dir, e))?
                    .filter_map(|e| e.ok().map(|x| x.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                    .collect();
                entries.sort();
                shard_paths = entries;
            }
        }
        if shard_paths.is_empty() {
            return Err(format!("No .safetensors files found in {:?}", dir));
        }

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut index = HashMap::new();
        for (i, p) in shard_paths.iter().enumerate() {
            let sf = SafetensorsFile::open(p)?;
            for k in sf.tensors.keys() {
                index.insert(k.clone(), i);
            }
            shards.push(sf);
        }
        Ok(Self { shards, index })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        let &si = self.index.get(name)?;
        self.shards[si].tensors.get(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found in checkpoint", name))?;
        self.shards[si].tensor_bytes(name)
    }

    pub fn read_tensor_range(
        &self,
        name: &str,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> Result<TensorMeta, String> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found in checkpoint", name))?;
        self.shards[si].read_tensor_range(name, rel_offset, dst)
    }

    pub fn tensor_location(&self, name: &str) -> Result<(i32, usize, usize, TensorMeta), String> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found in checkpoint", name))?;
        self.shards[si].tensor_location(name)
    }

    pub fn load_metal(&self, ctx: &MetalCtx, name: &str) -> Result<(TensorMeta, MetalBuf), String> {
        let &si = self
            .index
            .get(name)
            .ok_or_else(|| format!("tensor '{}' not found in checkpoint", name))?;
        self.shards[si].load_metal(ctx, name)
    }

    /// Resolve a tensor that may have a `"language_model."` or `"model.language_model."` prefix (VLM checkpoints).
    pub fn resolve_name(&self, name: &str) -> Option<String> {
        if self.contains(name) {
            return Some(name.to_string());
        }
        let prefixed = format!("language_model.{}", name);
        if self.contains(&prefixed) {
            return Some(prefixed);
        }
        if let Some(rest) = name.strip_prefix("model.") {
            let p2 = format!("model.language_model.{}", rest);
            if self.contains(&p2) {
                return Some(p2);
            }
        }
        None
    }

    pub fn load_metal_flex(
        &self,
        ctx: &MetalCtx,
        name: &str,
    ) -> Result<(TensorMeta, MetalBuf), String> {
        let key = self
            .resolve_name(name)
            .ok_or_else(|| format!("tensor '{}' (or language_model.{}) not found", name, name))?;
        self.load_metal(ctx, &key)
    }

    /// Load a tensor strictly as FP32 `MetalBuf`, converting `F16`/`BF16` -> `F32` cleanly!
    /// Prevents silent dtype misinterpretation (e.g. BF16 `A_log` or `e_score_correction_bias` read as F32).
    pub fn load_metal_f32(&self, ctx: &MetalCtx, name: &str) -> Result<(TensorMeta, MetalBuf), String> {
        let key = self
            .resolve_name(name)
            .ok_or_else(|| format!("tensor '{}' (or language_model.{}) not found", name, name))?;
        let meta = self
            .meta(&key)
            .ok_or_else(|| format!("tensor '{}' metadata missing", key))?
            .clone();
        match meta.dtype {
            DType::F32 => self.load_metal(ctx, &key),
            DType::F16 | DType::BF16 => {
                let nbytes = meta.nbytes();
                let mut raw = vec![0u8; nbytes];
                self.read_tensor_range(&key, 0, &mut raw)?;
                let mut f32s = Vec::with_capacity(nbytes / 2);
                if meta.dtype == DType::BF16 {
                    for ch in raw.chunks_exact(2) {
                        f32s.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                    }
                } else {
                    for ch in raw.chunks_exact(2) {
                        f32s.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                    }
                }
                let buf = ctx.alloc_from_slice(&f32s)?;
                Ok((meta, buf))
            }
            other => Err(format!("tensor '{}' has unsupported dtype {:?} for F32 load", key, other)),
        }
    }

    /// Load a 16-bit tensor (`F16` or `BF16`, converting `F32` -> `F16` if needed), returning `(MetalBuf, is_bf16)`.
    pub fn load_metal_16(&self, ctx: &MetalCtx, name: &str) -> Result<(MetalBuf, bool), String> {
        let key = self
            .resolve_name(name)
            .ok_or_else(|| format!("tensor '{}' (or language_model.{}) not found", name, name))?;
        let meta = self
            .meta(&key)
            .ok_or_else(|| format!("tensor '{}' metadata missing", key))?
            .clone();
        match meta.dtype {
            DType::F16 => Ok((self.load_metal(ctx, &key)?.1, false)),
            DType::BF16 => Ok((self.load_metal(ctx, &key)?.1, true)),
            DType::F32 => {
                let nbytes = meta.nbytes();
                let mut raw = vec![0u8; nbytes];
                self.read_tensor_range(&key, 0, &mut raw)?;
                let mut f16s = Vec::with_capacity(nbytes / 4);
                for ch in raw.chunks_exact(4) {
                    f16s.push(f32_to_f16(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
                }
                Ok((ctx.alloc_from_slice(&f16s)?, false))
            }
            other => Err(format!("tensor '{}' has unsupported dtype {:?} for 16-bit load", key, other)),
        }
    }

    /// Load a 16-bit tensor converted to match `want_bf16` (`F16` if false, `BF16` if true).
    pub fn load_metal_16_matching(
        &self,
        ctx: &MetalCtx,
        name: &str,
        want_bf16: bool,
    ) -> Result<MetalBuf, String> {
        let key = self
            .resolve_name(name)
            .ok_or_else(|| format!("tensor '{}' (or language_model.{}) not found", name, name))?;
        let meta = self
            .meta(&key)
            .ok_or_else(|| format!("tensor '{}' metadata missing", key))?
            .clone();
        if (want_bf16 && meta.dtype == DType::BF16) || (!want_bf16 && meta.dtype == DType::F16) {
            return Ok(self.load_metal(ctx, &key)?.1);
        }
        let nbytes = meta.nbytes();
        let mut raw = vec![0u8; nbytes];
        self.read_tensor_range(&key, 0, &mut raw)?;
        let f32s: Vec<f32> = match meta.dtype {
            DType::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            DType::F16 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            DType::BF16 => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => return Err(format!("tensor '{}' has unsupported dtype {:?} for bias", key, other)),
        };
        let out: Vec<u16> = if want_bf16 {
            f32s.iter().map(|&v| ((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) as u16).collect()
        } else {
            f32s.iter().map(|&v| f32_to_f16(v)).collect()
        };
        ctx.alloc_from_slice(&out)
    }

    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }
}

/// Minimal `.safetensors` writer (used by Layer 2 `PersistentMemoryStore`).
pub fn write_safetensors(
    path: &Path,
    tensors: &[(&str, DType, &[usize], &[u8])],
) -> Result<(), String> {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (idx, (name, dtype, shape, bytes)) in tensors.iter().enumerate() {
        if idx > 0 {
            header.push(',');
        }
        let end = offset + bytes.len();
        header.push('"');
        header.push_str(name);
        header.push_str("\":{\"dtype\":\"");
        header.push_str(dtype.as_str());
        header.push_str("\",\"shape\":[");
        for (si, dim) in shape.iter().enumerate() {
            if si > 0 {
                header.push(',');
            }
            header.push_str(&dim.to_string());
        }
        header.push_str(&format!("],\"data_offsets\":[{},{}]}}", offset, end));
        offset = end;
    }
    header.push('}');
    // Pad header to 8-byte boundary with spaces (standard safetensors convention)
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let hbytes = header.as_bytes();
    let mut f = File::create(path).map_err(|e| format!("create {:?}: {}", path, e))?;
    f.write_all(&(hbytes.len() as u64).to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(hbytes).map_err(|e| e.to_string())?;
    for (_, _, _, bytes) in tensors {
        f.write_all(bytes).map_err(|e| e.to_string())?;
    }
    f.sync_all().map_err(|e| e.to_string())?;
    Ok(())
}
