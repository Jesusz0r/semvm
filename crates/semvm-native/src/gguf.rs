//! Zero-Dependency Pure-Rust GGUF v2/v3 Binary Loader for Apple Silicon Metal.
//!
//! Loads ANY `.gguf` checkpoint directly (`mmap` + `F_NOCACHE` `pread` for >1 GB files)
//! WITHOUT `config.json`, WITHOUT `tokenizer.json`, and WITHOUT conversion:
//!   - Parses GGUF v2/v3 headers, metadata KV pairs, and tensor directory
//!   - Extracts `ModelSpec` automatically (`llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `mistral`)
//!   - Extracts full embedded `BpeTokenizer` (ByteLevel BPE / Metaspace BPE / Unigram) + Jinja2 `chat_template`!
//!   - Loads raw GGML quantized blocks directly into unified-memory `MetalBuf`
//!     (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`)!

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

use crate::compiler::f32_to_f16;
use crate::metal::{MetalBuf, MetalCtx};
use crate::tokenizer::{BpeTokenizer, ChatStyle, TokenizerMode};
use crate::universal::ModelSpec;

// GGML Quantization Type IDs (matching ggml.h 1:1)
pub const GGML_F32: u32 = 0;
pub const GGML_F16: u32 = 1;
pub const GGML_Q4_0: u32 = 2;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q3_K: u32 = 11;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q5_K: u32 = 13;
pub const GGML_Q6_K: u32 = 14;
pub const GGML_IQ4_XS: u32 = 23;
pub const GGML_BF16: u32 = 30;

/// Internal code stored on `UniversalLinear.gguf_type` (`0` = MLX safetensors, non-zero = GGUF).
pub fn ggml_to_kernel_code(ggml_type: u32) -> Result<u32, String> {
    match ggml_type {
        GGML_F32 => Ok(100),
        GGML_F16 => Ok(GGML_F16),
        GGML_Q4_0 => Ok(GGML_Q4_0),
        GGML_Q8_0 => Ok(GGML_Q8_0),
        GGML_Q3_K => Ok(GGML_Q3_K),
        GGML_Q4_K => Ok(GGML_Q4_K),
        GGML_Q5_K => Ok(GGML_Q5_K),
        GGML_Q6_K => Ok(GGML_Q6_K),
        GGML_IQ4_XS => Ok(GGML_IQ4_XS),
        GGML_BF16 => Ok(GGML_BF16),
        other => Err(format!("unsupported GGML quantization type {}", other)),
    }
}

#[allow(dead_code)]
pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        GGML_F32 => "F32",
        GGML_F16 => "F16",
        GGML_Q4_0 => "Q4_0",
        GGML_Q8_0 => "Q8_0",
        GGML_Q3_K => "Q3_K",
        GGML_Q4_K => "Q4_K",
        GGML_Q5_K => "Q5_K",
        GGML_Q6_K => "Q6_K",
        GGML_IQ4_XS => "IQ4_XS",
        GGML_BF16 => "BF16",
        _ => "UNKNOWN",
    }
}

pub fn ggml_block_info(t: u32) -> Result<(usize, usize), String> {
    // Returns (elements_per_block, bytes_per_block)
    match t {
        GGML_F32 => Ok((1, 4)),
        GGML_F16 | GGML_BF16 => Ok((1, 2)),
        GGML_Q4_0 => Ok((32, 18)),
        GGML_Q8_0 => Ok((32, 34)),
        GGML_Q3_K => Ok((256, 110)),
        GGML_Q4_K => Ok((256, 144)),
        GGML_Q5_K => Ok((256, 176)),
        GGML_Q6_K => Ok((256, 210)),
        GGML_IQ4_XS => Ok((256, 136)),
        other => Err(format!("unsupported GGML block type {}", other)),
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GgufVal {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    ArrStr(Vec<String>),
    ArrF32(Vec<f32>),
    ArrI32(Vec<i32>),
    ArrU32(Vec<u32>),
    Other,
}

impl GgufVal {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufVal::U64(v) => Some(*v),
            GgufVal::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            GgufVal::F64(v) => Some(*v),
            GgufVal::U64(v) => Some(*v as f64),
            GgufVal::I64(v) => Some(*v as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub dims: Vec<usize>, // GGML order: dims[0] = inner (in_dim), dims[1] = outer (out_dim)
    pub ggml_type: u32,
    pub offset: usize, // relative to data_start
    #[allow(dead_code)]
    pub row_bytes: usize,
    pub nbytes: usize,
}

struct Cursor<'a> {
    b: &'a [u8],
    pos: usize,
}

const GGUF_MAX_STR_LEN: usize = 16 * 1024 * 1024;
const GGUF_MAX_ARR_LEN: usize = 2_000_000;
const GGUF_MAX_HEADER_BYTES: usize = 256 * 1024 * 1024;

impl<'a> Cursor<'a> {
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| format!("GGUF cursor overflow at {} + {}", self.pos, n))?;
        if end > self.b.len() {
            return Err(format!("GGUF unexpected EOF at {}", self.pos));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.read_bytes(1)?[0]) }
    fn i8(&mut self) -> Result<i8, String> { Ok(self.read_bytes(1)?[0] as i8) }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn i16(&mut self) -> Result<i16, String> { Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn i32(&mut self) -> Result<i32, String> { Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn i64(&mut self) -> Result<i64, String> { Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn f32(&mut self) -> Result<f32, String> { Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap())) }
    fn f64(&mut self) -> Result<f64, String> { Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap())) }
    fn string(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "GGUF string length overflow")?;
        if len > GGUF_MAX_STR_LEN {
            return Err(format!("GGUF string length {} exceeds limit {}", len, GGUF_MAX_STR_LEN));
        }
        let raw = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufVal, String> {
        match vtype {
            0 => Ok(GgufVal::U64(self.u8()? as u64)),
            1 => Ok(GgufVal::I64(self.i8()? as i64)),
            2 => Ok(GgufVal::U64(self.u16()? as u64)),
            3 => Ok(GgufVal::I64(self.i16()? as i64)),
            4 => Ok(GgufVal::U64(self.u32()? as u64)),
            5 => Ok(GgufVal::I64(self.i32()? as i64)),
            6 => Ok(GgufVal::F64(self.f32()? as f64)),
            7 => Ok(GgufVal::Bool(self.u8()? != 0)),
            8 => Ok(GgufVal::Str(self.string()?)),
            9 => {
                let elem_t = self.u32()?;
                let count = usize::try_from(self.u64()?).map_err(|_| "GGUF array length overflow")?;
                if count > GGUF_MAX_ARR_LEN {
                    return Err(format!(
                        "GGUF array length {} exceeds safety limit {}",
                        count, GGUF_MAX_ARR_LEN
                    ));
                }
                match elem_t {
                    8 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count { v.push(self.string()?); }
                        Ok(GgufVal::ArrStr(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count { v.push(self.f32()?); }
                        Ok(GgufVal::ArrF32(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count { v.push(self.i32()?); }
                        Ok(GgufVal::ArrI32(v))
                    }
                    4 => {
                        let mut v = Vec::with_capacity(count.min(4096));
                        for _ in 0..count { v.push(self.u32()?); }
                        Ok(GgufVal::ArrU32(v))
                    }
                    other => {
                        for _ in 0..count { let _ = self.read_value(other)?; }
                        Ok(GgufVal::Other)
                    }
                }
            }
            10 => Ok(GgufVal::U64(self.u64()?)),
            11 => Ok(GgufVal::I64(self.i64()?)),
            12 => Ok(GgufVal::F64(self.f64()?)),
            other => Err(format!("unknown GGUF metadata value type {}", other)),
        }
    }
}

#[allow(dead_code)]
pub struct GgufFile {
    file: File,
    pub version: u32,
    pub data_start: usize,
    pub metadata: HashMap<String, GgufVal>,
    pub tensors: HashMap<String, GgufTensorInfo>,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        const F_NOCACHE: i32 = 48;
        extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
        }
        let file = File::open(path).map_err(|e| format!("open GGUF {:?}: {}", path, e))?;
        let file_len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
        if file_len > (1024 * 1024 * 1024) {
            unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
        }
        // Incremental header read: start small (4 MiB) and grow if metadata/directory exceeds buffer!
        let mut hdr_len = file_len.min(4 * 1024 * 1024);
        let mut hdr = Vec::new();
        let (version, data_start, metadata, tensors) = loop {
            let prev_len = hdr.len();
            hdr.resize(hdr_len, 0u8);
            let mut done = prev_len;
            while done < hdr_len {
                let n = unsafe {
                    pread(
                        file.as_raw_fd(),
                        hdr.as_mut_ptr().add(done) as *mut std::ffi::c_void,
                        hdr_len - done,
                        done as i64,
                    )
                };
                if n <= 0 {
                    return Err("pread failed reading GGUF header".into());
                }
                done += n as usize;
            }

            let parse_res = (|| -> Result<(u32, usize, HashMap<String, GgufVal>, HashMap<String, GgufTensorInfo>), String> {
                let mut c = Cursor { b: &hdr, pos: 0 };
                let magic = c.read_bytes(4)?;
                if magic != b"GGUF" {
                    return Err(format!("not a GGUF file: {:?}", path));
                }
                let version = c.u32()?;
                if version < 2 || version > 3 {
                    return Err(format!("unsupported GGUF version {}", version));
                }
                let tensor_count = usize::try_from(c.u64()?).map_err(|_| "GGUF tensor_count overflow")?;
                let kv_count = usize::try_from(c.u64()?).map_err(|_| "GGUF kv_count overflow")?;
                if tensor_count > 1_000_000 || kv_count > 1_000_000 {
                    return Err("GGUF header counts exceed safety bounds".into());
                }

                let mut metadata = HashMap::with_capacity(kv_count.min(4096));
                for _ in 0..kv_count {
                    let key = c.string()?;
                    let vtype = c.u32()?;
                    let val = c.read_value(vtype)?;
                    metadata.insert(key, val);
                }

                let alignment = metadata
                    .get("general.alignment")
                    .and_then(|v| v.as_usize())
                    .unwrap_or(32)
                    .max(1);

                let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
                for _ in 0..tensor_count {
                    let name = c.string()?;
                    if tensors.contains_key(&name) {
                        return Err(format!("GGUF duplicate tensor name '{}'", name));
                    }
                    let n_dims = c.u32()? as usize;
                    if n_dims == 0 || n_dims > 8 {
                        return Err(format!("GGUF tensor '{}' has invalid ndims={}", name, n_dims));
                    }
                    let mut dims = Vec::with_capacity(n_dims);
                    for _ in 0..n_dims {
                        let d = usize::try_from(c.u64()?).map_err(|_| "GGUF dim overflow")?;
                        if d == 0 {
                            return Err(format!("GGUF tensor '{}' has zero dimension", name));
                        }
                        dims.push(d);
                    }
                    let ggml_type = c.u32()?;
                    let offset = usize::try_from(c.u64()?).map_err(|_| "GGUF tensor offset overflow")?;
                    if alignment > 1 && (offset % alignment) != 0 {
                        return Err(format!(
                            "GGUF tensor '{}' offset {} is not aligned to general.alignment={}",
                            name, offset, alignment
                        ));
                    }
                    // GGF-01 & GGF-02: strict block divisibility per inner row, reject unknown types, checked mul!
                    let (blk_e, blk_b) = ggml_block_info(ggml_type).map_err(|e| {
                        format!("GGUF tensor '{}': {}", name, e)
                    })?;
                    let inner = dims[0];
                    if inner % blk_e != 0 {
                        return Err(format!(
                            "GGUF tensor '{}' width {} is not divisible by block size {} for type {}",
                            name, inner, blk_e, ggml_type
                        ));
                    }
                    let row_bytes = (inner / blk_e)
                        .checked_mul(blk_b)
                        .ok_or_else(|| format!("GGUF tensor '{}' row_bytes overflow", name))?;
                    let mut n_rows = 1usize;
                    for &d in &dims[1..] {
                        n_rows = n_rows
                            .checked_mul(d)
                            .ok_or_else(|| format!("GGUF tensor '{}' n_rows overflow", name))?;
                    }
                    let nbytes = row_bytes
                        .checked_mul(n_rows)
                        .ok_or_else(|| format!("GGUF tensor '{}' nbytes overflow", name))?;
                    tensors.insert(
                        name,
                        GgufTensorInfo {
                            dims,
                            ggml_type,
                            offset,
                            row_bytes,
                            nbytes,
                        },
                    );
                }

                let rem = c.pos % alignment;
                let data_start = if rem == 0 {
                    c.pos
                } else {
                    c.pos.checked_add(alignment - rem).ok_or("GGUF data_start overflow")?
                };
                if data_start > file_len {
                    return Err(format!(
                        "GGUF data_start {} exceeds file length {}",
                        data_start, file_len
                    ));
                }
                for (name, info) in &tensors {
                    let end = data_start
                        .checked_add(info.offset)
                        .and_then(|x| x.checked_add(info.nbytes))
                        .ok_or_else(|| format!("GGUF tensor '{}' file range overflow", name))?;
                    if end > file_len {
                        return Err(format!(
                            "GGUF tensor '{}' range [{}..{}] exceeds file length {} (truncated payload)",
                            name,
                            data_start + info.offset,
                            end,
                            file_len
                        ));
                    }
                }
                Ok((version, data_start, metadata, tensors))
            })();

            let max_hdr = file_len.min(GGUF_MAX_HEADER_BYTES);
            match parse_res {
                Ok(parsed) => break parsed,
                Err(e) if e.contains("unexpected EOF") && hdr_len < max_hdr => {
                    hdr_len = (hdr_len.saturating_mul(2)).min(max_hdr);
                }
                Err(e) => return Err(e),
            }
        };

        Ok(Self {
            file,
            version,
            data_start,
            metadata,
            tensors,
        })
    }

    pub fn arch(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama")
    }

    pub fn get_meta(&self, suffix: &str) -> Option<&GgufVal> {
        let full = format!("{}.{}", self.arch(), suffix);
        self.metadata.get(&full).or_else(|| self.metadata.get(suffix))
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
    }

    pub fn read_tensor_bytes(&self, name: &str) -> Result<(&GgufTensorInfo, Vec<u8>), String> {
        extern "C" {
            fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
        }
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF tensor '{}' not found", name))?;
        let mut out = vec![0u8; info.nbytes];
        let mut done = 0usize;
        let base_off = self.data_start + info.offset;
        while done < info.nbytes {
            let n = unsafe {
                pread(
                    self.file.as_raw_fd(),
                    out.as_mut_ptr().add(done) as *mut std::ffi::c_void,
                    info.nbytes - done,
                    (base_off + done) as i64,
                )
            };
            if n <= 0 {
                return Err(format!("pread failed for GGUF tensor '{}'", name));
            }
            done += n as usize;
        }
        Ok((info, out))
    }

    /// Load raw GGUF tensor bytes straight into a Metal buffer (for quantized weights).
    pub fn load_metal_raw(&self, ctx: &MetalCtx, name: &str) -> Result<(GgufTensorInfo, MetalBuf), String> {
        extern "C" {
            fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
        }
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF tensor '{}' not found", name))?;
        let mut buf = ctx.alloc_uninit(info.nbytes)?;
        let mut done = 0usize;
        let base_off = self.data_start + info.offset;
        while done < info.nbytes {
            let n = unsafe {
                pread(
                    self.file.as_raw_fd(),
                    buf.as_mut_ptr().add(done) as *mut std::ffi::c_void,
                    info.nbytes - done,
                    (base_off + done) as i64,
                )
            };
            if n <= 0 {
                return Err(format!("pread failed loading GGUF tensor '{}' to Metal", name));
            }
            done += n as usize;
        }
        Ok((info.clone(), buf))
    }

    /// Load a 1D norm/bias tensor as FP16 `MetalBuf` (converts F32 -> F16 automatically if stored in F32!).
    pub fn load_norm_or_bias_f16(&self, ctx: &MetalCtx, name: &str) -> Result<(MetalBuf, bool), String> {
        let (info, raw) = self.read_tensor_bytes(name)?;
        match info.ggml_type {
            GGML_F16 => Ok((ctx.alloc_from_slice(&raw)?, false)),
            GGML_BF16 => Ok((ctx.alloc_from_slice(&raw)?, true)),
            GGML_F32 => {
                let count = raw.len() / 4;
                let mut f16s = Vec::with_capacity(count);
                for ch in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes(ch.try_into().unwrap());
                    f16s.push(f32_to_f16(v));
                }
                Ok((ctx.alloc_from_slice(&f16s)?, false))
            }
            other => Err(format!("unsupported 1D norm/bias dtype {} for '{}'", other, name)),
        }
    }

    pub fn build_model_spec(&self) -> Result<ModelSpec, String> {
        let arch = self.arch().to_string();
        let hidden_size = self
            .get_meta("embedding_length")
            .and_then(|v| v.as_usize())
            .ok_or("GGUF missing embedding_length")?;
        let num_hidden_layers = self
            .get_meta("block_count")
            .and_then(|v| v.as_usize())
            .ok_or("GGUF missing block_count")?;
        let num_attention_heads = self
            .get_meta("attention.head_count")
            .and_then(|v| v.as_usize())
            .ok_or("GGUF missing attention.head_count")?;
        let num_key_value_heads = self
            .get_meta("attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .unwrap_or(num_attention_heads);
        let head_dim = self
            .get_meta("attention.key_length")
            .and_then(|v| v.as_usize())
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));
        if let Some(val_dim) = self.get_meta("attention.value_length").and_then(|v| v.as_usize()) {
            if val_dim != head_dim {
                return Err(format!(
                    "GGUF asymmetric attention.value_length={} != attention.key_length={} is not supported (GEO-01)",
                    val_dim, head_dim
                ));
            }
        }
        let intermediate_size = self
            .get_meta("feed_forward_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size * 4);

        let emb_info = self
            .tensors
            .get("token_embd.weight")
            .ok_or("GGUF missing token_embd.weight")?;
        let vocab_size = *emb_info.dims.get(1).unwrap_or(&0);
        let tie_word_embeddings = !self.tensors.contains_key("output.weight");

        let is_gemma = arch.contains("gemma");
        let rms_norm_eps = self
            .get_meta("attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32;
        let rope_theta = self
            .get_meta("rope.freq_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(1_000_000.0) as f32;
        let rot_dim = self
            .get_meta("rope.dimension_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(head_dim);
        // llama.cpp GGUF converts Llama weights to traditional interleaved RoPE only for llama arch,
        // while Qwen2/Qwen3/Gemma use Neox half-split RoPE!
        let rope_traditional = arch == "llama" || arch == "mistral";
        let sw = self
            .get_meta("attention.sliding_window")
            .and_then(|v| v.as_usize())
            .unwrap_or(0) as u32;
        let attn_softcap = self
            .get_meta("attn_logit_softcapping")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;
        let final_logit_softcap = self
            .get_meta("final_logit_softcapping")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32;

        Ok(ModelSpec {
            model_type: format!("gguf:{}", arch),
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rot_dim,
            rope_theta,
            rope_traditional,
            rms_norm_eps,
            post_norm_eps: rms_norm_eps,
            norm_weight_offset: 0.0, // GGUF already folds Gemma +1 offset into norm weights!
            final_norm_offset: 0.0,
            embed_scale: if is_gemma { (hidden_size as f32).sqrt() } else { 1.0 },
            embed_rms_norm: false,
            scaleless_qk_norm: false,
            qk_scale_factor: 1.0,
            layer_use_rope: vec![true; num_hidden_layers],
            layer_sliding_window: vec![sw; num_hidden_layers],
            intermediate_size,
            vocab_size,
            tie_word_embeddings,
            use_geglu: is_gemma,
            use_relu2: false,
            attn_softcap,
            output_multiplier: 1.0,
            final_logit_softcap,
            num_experts: 0,
            top_k: 0,
            moe_intermediate_size: intermediate_size,
            norm_topk_prob: true,
            use_sigmoid_router: false,
            routed_scaling_factor: 1.0,
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            mamba_num_heads: 0,
            mamba_head_dim: 0,
            mamba_state_size: 0,
            mamba_n_groups: 0,
            mamba_dt_min: 0.0,
            mamba_dt_max: 1e30,
            hc_count: 1,
            hc_lowrank: 0,
            gdn_gate_sigmoid: false,
            ngram_size: 0,
            heads_per_ngram: 0,
            ngram_vocab_size_base: 0,
            ple_embed_dim: 0,
            ple_conv_kernel_size: 4,
            ple_seed: 1234,
            ple_eos_token_id: 0,
            ple_layer_ids: Vec::new(),
        })
    }

    pub fn build_tokenizer(&self) -> Result<BpeTokenizer, String> {
        let tokens = match self.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufVal::ArrStr(v)) => v,
            _ => return Err("GGUF missing tokenizer.ggml.tokens".into()),
        };
        let tok_model = self
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let mode = if tok_model == "gpt2" || tok_model == "bpe" {
            TokenizerMode::ByteLevelBpe
        } else if self.metadata.contains_key("tokenizer.ggml.merges") {
            TokenizerMode::MetaspaceBpe
        } else {
            TokenizerMode::Unigram
        };
        let merges: Vec<(String, String)> = match self.metadata.get("tokenizer.ggml.merges") {
            Some(GgufVal::ArrStr(v)) => v
                .iter()
                .filter_map(|s| s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string())))
                .collect(),
            _ => Vec::new(),
        };
        let scores: Vec<f32> = match self.metadata.get("tokenizer.ggml.scores") {
            Some(GgufVal::ArrF32(v)) => v.clone(),
            _ => Vec::new(),
        };
        let token_types: Vec<i32> = match self.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufVal::ArrI32(v)) => v.clone(),
            Some(GgufVal::ArrU32(v)) => v.iter().map(|&x| x as i32).collect(),
            _ => Vec::new(),
        };
        let bos_id = self
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let eos_id = self
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as u32;
        let chat_tmpl = self.chat_template().map(|s| s.to_string());

        let mut eos_ids = HashSet::new();
        eos_ids.insert(eos_id);
        let arch = self.arch();
        let chat_style = if arch.contains("gemma") {
            ChatStyle::Gemma
        } else if arch.contains("llama") {
            ChatStyle::Llama4
        } else if arch.contains("deepseek") {
            ChatStyle::DeepSeek
        } else {
            ChatStyle::ChatMl
        };

        Ok(BpeTokenizer::from_gguf_parts(
            mode,
            chat_style,
            tokens,
            &merges,
            &scores,
            &token_types,
            bos_id,
            eos_id,
            eos_ids,
            chat_tmpl,
        ))
    }
}
