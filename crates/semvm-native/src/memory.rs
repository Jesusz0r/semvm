//! Native Layer 2: Persistent O(1) Parametric Memory (`PersistentMemoryStore`)
//! Implements Shared-Covariance Tensor Sherman-Morrison RLS + Exact Spectral Separator (`q^T P q < 1.0`)
//! in pure Rust with binary `.safetensors` + `.json` disk persistence.

use std::collections::HashMap;
use std::path::Path;

use crate::json::Json;
use crate::safetensors::{write_safetensors, DType, SafetensorsFile};

pub struct PersistentMemoryStore {
    pub d_key: usize,
    pub d_val: usize,
    pub n_banks: usize,
    pub lambda_reg: f32,
    /// Inverse covariance matrices `P_b [d_key, d_key]` per bank (row-major FP32)
    p_banks: Vec<Vec<f32>>,
    /// Weight matrices `W_b [d_key, d_val]` per bank (row-major FP32)
    w_banks: Vec<Vec<f32>>,
    /// Stored human-readable facts with cached embeddings for exact & associative recall
    pub facts: Vec<StoredFact>,
    pub fact_index: HashMap<String, usize>,
    /// Per-bank indices into `facts` for fast O(|bank|) associative lookup without re-hashing
    bank_facts: Vec<Vec<usize>>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct StoredFact {
    pub key: String,
    pub value: String,
    pub bank: usize,
    pub key_vec: Vec<f32>,
    pub val_vec: Vec<f32>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RecallResult {
    pub found: bool,
    pub spectral_score: f32, // q^T P q; < 1.0 indicates known fact in subspace!
    pub value_vec: Vec<f32>,
    pub matched_fact: Option<(String, String)>,
}

#[inline]
fn fnv1a_seeded(bytes: &[u8], seed: u64) -> u64 {
    let mut h = seed;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub const MEMORY_FORMAT_VERSION: u32 = 2;

/// Deterministic normalized feature hash embedding (`dim` dims) for zero-dependency key/value vectorization.
/// Case-sensitive UTF-8 byte identity matches `bank_for_key` and `fact_index` 1:1 so `"Q"` and `"q"` never collide (RLS-02).
/// Uses boundary-padded n-grams (2/3-grams), whole tokens, and 4 independent full-string probes so
/// even 1-byte punctuation keys (`"/"`, `"?"`, `"."`) produce distinct, near-orthogonal unit vectors (RLS-01).
pub fn hash_key_embedding(text: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    if dim == 0 {
        return v;
    }
    let padded = format!("^{}$", text);
    let pbytes = padded.as_bytes();

    // 4 independent full-string probes so short/punctuation keys never collapse onto the same axis
    const SEEDS: [u64; 4] = [
        0xcbf29ce484222325,
        0x9e3779b97f4a7c15,
        0x517cc1b727220a95,
        0x2545f4914f6cdd1d,
    ];
    for &seed in &SEEDS {
        let h = fnv1a_seeded(pbytes, seed);
        let idx = (h as usize) % dim;
        let sign = if ((h >> 32) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += 2.0 * sign;
    }

    // Character 2-grams and 3-grams over boundary-padded string
    for win in pbytes.windows(2) {
        let h = fnv1a_seeded(win, 0x100000001b3u64.wrapping_mul(0x55));
        let idx = (h as usize) % dim;
        let sign = if ((h >> 32) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += 0.75 * sign;
    }
    for win in pbytes.windows(3) {
        let h = fnv1a_seeded(win, 0xcbf29ce484222325);
        let idx = (h as usize) % dim;
        let sign = if ((h >> 32) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += sign;
    }
    // Whole alphanumeric tokens (case-sensitive)
    for tok in text.split(|c: char| !c.is_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        let h = fnv1a_seeded(tok.as_bytes(), 0x84222325cbf29ce4);
        let idx = (h as usize) % dim;
        let sign = if ((h >> 31) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += 2.0 * sign;
    }

    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in &mut v {
            *x /= norm;
        }
    } else {
        // Fallback deterministic probe (extremely unlikely with 4 full-string probes)
        let h = fnv1a_seeded(text.as_bytes(), 0xdeadbeefcafebabe);
        v[(h as usize) % dim] = 1.0;
    }
    v
}

fn bank_for_key(key: &str, n_banks: usize) -> usize {
    let h = fnv1a_seeded(key.as_bytes(), 0xcbf29ce484222325);
    (h as usize) % n_banks.max(1)
}

impl PersistentMemoryStore {
    pub fn new(d_key: usize, d_val: usize, n_banks: usize, lambda_reg: f32) -> Self {
        let inv_lam = 1.0 / lambda_reg.max(1e-6);
        let mut p_banks = Vec::with_capacity(n_banks);
        let mut w_banks = Vec::with_capacity(n_banks);
        for _ in 0..n_banks {
            let mut p = vec![0.0f32; d_key * d_key];
            for i in 0..d_key {
                p[i * d_key + i] = inv_lam;
            }
            p_banks.push(p);
            w_banks.push(vec![0.0f32; d_key * d_val]);
        }
        Self {
            d_key,
            d_val,
            n_banks,
            lambda_reg,
            p_banks,
            w_banks,
            facts: Vec::new(),
            fact_index: HashMap::new(),
            bank_facts: vec![Vec::new(); n_banks],
        }
    }

    /// Fixed O(1) parametric tensor memory (`P_banks` + `W_banks` in bytes).
    pub fn memory_bytes(&self) -> usize {
        self.n_banks * (self.d_key * self.d_key + self.d_key * self.d_val) * 4
    }

    /// Auxiliary metadata & cached fact-table memory in bytes (reported honestly alongside `memory_bytes`).
    #[allow(dead_code)]
    pub fn metadata_bytes(&self) -> usize {
        let mut total = self.facts.len() * std::mem::size_of::<StoredFact>();
        for f in &self.facts {
            total += f.key.len() + f.value.len() + (f.key_vec.len() + f.val_vec.len()) * 4;
        }
        total += self.fact_index.len() * (std::mem::size_of::<String>() + std::mem::size_of::<usize>());
        total
    }

    /// Exact Sherman-Morrison Rank-1 RLS Write (O(d_key^2 + d_key*d_val), zero forgetting up to d_key*n_banks!).
    pub fn write_vec(&mut self, bank: usize, k: &[f32], v: &[f32]) -> Result<(), String> {
        if k.len() != self.d_key || v.len() != self.d_val || bank >= self.n_banks {
            return Err("dimension or bank mismatch in RLS write".into());
        }
        let d = self.d_key;
        let dv = self.d_val;
        let p = &mut self.p_banks[bank];
        let w = &mut self.w_banks[bank];

        // 1. pk = P @ k
        let mut pk = vec![0.0f32; d];
        for i in 0..d {
            let row = &p[i * d..(i + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {
                s += row[j] * k[j];
            }
            pk[i] = s;
        }
        // 2. denom = 1.0 + k^T P k
        let mut kpk = 0.0f32;
        for i in 0..d {
            kpk += k[i] * pk[i];
        }
        let inv_denom = 1.0 / (1.0 + kpk);

        // 3. err = v - W^T k
        let mut err = v.to_vec();
        for i in 0..d {
            let ki = k[i];
            if ki == 0.0 {
                continue;
            }
            let wrow = &w[i * dv..(i + 1) * dv];
            for j in 0..dv {
                err[j] -= ki * wrow[j];
            }
        }

        // 4. Gain g = pk * inv_denom; W += outer(g, err)
        for i in 0..d {
            let gi = pk[i] * inv_denom;
            let wrow = &mut w[i * dv..(i + 1) * dv];
            for j in 0..dv {
                wrow[j] += gi * err[j];
            }
        }

        // 5. P -= outer(pk, pk) * inv_denom
        for i in 0..d {
            let gi = pk[i] * inv_denom;
            let prow = &mut p[i * d..(i + 1) * d];
            for j in 0..d {
                prow[j] -= gi * pk[j];
            }
        }
        Ok(())
    }

    /// Exact closed-form rank-1 value overwrite for an already-inserted key `k` (RLS-02).
    /// Since `K` is unchanged, `P = (K^T K + lambda I)^{-1}` is invariant and:
    ///   `W_new = P (K^T Y_old + k (v_new - v_old)^T) = W_old + (P @ k) (v_new - v_old)^T`.
    /// This matches rebuilding RLS from scratch with `(k, v_new)` to FP32 machine precision!
    pub fn update_val_vec(&mut self, bank: usize, k: &[f32], delta_v: &[f32]) -> Result<(), String> {
        if k.len() != self.d_key || delta_v.len() != self.d_val || bank >= self.n_banks {
            return Err("dimension or bank mismatch in RLS overwrite".into());
        }
        let d = self.d_key;
        let dv = self.d_val;
        let p = &self.p_banks[bank];
        let w = &mut self.w_banks[bank];

        let mut pk = vec![0.0f32; d];
        for i in 0..d {
            let row = &p[i * d..(i + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {
                s += row[j] * k[j];
            }
            pk[i] = s;
        }
        for i in 0..d {
            let pki = pk[i];
            if pki == 0.0 {
                continue;
            }
            let wrow = &mut w[i * dv..(i + 1) * dv];
            for j in 0..dv {
                wrow[j] += pki * delta_v[j];
            }
        }
        Ok(())
    }

    /// Exact Spectral Query (`v_hat = W^T q` and spectral novelty `score = q^T P q`).
    /// Known keys have `q^T P q < 1.0` (exact ~0.001–0.5), unknown orthogonal keys have `q^T P q >> 1.0` (~1/lambda)!
    pub fn query_vec(&self, bank: usize, q: &[f32]) -> (f32, Vec<f32>) {
        let d = self.d_key;
        let dv = self.d_val;
        let p = &self.p_banks[bank];
        let w = &self.w_banks[bank];

        let mut score = 0.0f32;
        for i in 0..d {
            let qi = q[i];
            if qi == 0.0 {
                continue;
            }
            let prow = &p[i * d..(i + 1) * d];
            let mut s = 0.0f32;
            for j in 0..d {
                s += prow[j] * q[j];
            }
            score += qi * s;
        }

        let mut out = vec![0.0f32; dv];
        for i in 0..d {
            let qi = q[i];
            if qi == 0.0 {
                continue;
            }
            let wrow = &w[i * dv..(i + 1) * dv];
            for j in 0..dv {
                out[j] += qi * wrow[j];
            }
        }
        (score, out)
    }

    /// High-level API: store or overwrite a `(key, value)` fact into its hashed RLS bank.
    /// Overwriting an existing key applies exact difference update `W += (P k)(v_new - v_old)^T` (RLS-02).
    pub fn write_fact(&mut self, key: &str, value: &str) -> Result<(), String> {
        let bank = bank_for_key(key, self.n_banks);
        let k_vec = hash_key_embedding(key, self.d_key);
        let v_vec = hash_key_embedding(value, self.d_val);

        if let Some(&idx) = self.fact_index.get(key) {
            let old_bank = self.facts[idx].bank;
            if old_bank == bank {
                let delta_v: Vec<f32> = v_vec
                    .iter()
                    .zip(self.facts[idx].val_vec.iter())
                    .map(|(nv, ov)| nv - ov)
                    .collect();
                self.update_val_vec(bank, &k_vec, &delta_v)?;
            } else {
                self.write_vec(bank, &k_vec, &v_vec)?;
                self.bank_facts[old_bank].retain(|&i| i != idx);
                self.bank_facts[bank].push(idx);
            }
            self.facts[idx] = StoredFact {
                key: key.to_string(),
                value: value.to_string(),
                bank,
                key_vec: k_vec,
                val_vec: v_vec,
            };
        } else {
            self.write_vec(bank, &k_vec, &v_vec)?;
            let idx = self.facts.len();
            self.facts.push(StoredFact {
                key: key.to_string(),
                value: value.to_string(),
                bank,
                key_vec: k_vec,
                val_vec: v_vec,
            });
            self.fact_index.insert(key.to_string(), idx);
            self.bank_facts[bank].push(idx);
        }
        Ok(())
    }

    /// Exact O(1) dictionary lookup by key (zero false positives/negatives).
    #[allow(dead_code)]
    pub fn lookup_exact(&self, key: &str) -> Option<&str> {
        self.fact_index.get(key).map(|&idx| self.facts[idx].value.as_str())
    }

    fn match_associative_from_query(&self, bank: usize, score: f32, v_hat: Vec<f32>) -> RecallResult {
        let found = score < 1.0;
        let matched_fact = if found {
            let mut best: Option<(f32, &StoredFact)> = None;
            let v_norm: f32 = v_hat.iter().map(|x| x * x).sum::<f32>().sqrt();
            if v_norm > 1e-6 {
                for &idx in &self.bank_facts[bank] {
                    let f = &self.facts[idx];
                    let dot: f32 = v_hat.iter().zip(f.val_vec.iter()).map(|(a, b)| a * b).sum();
                    let sim = dot / v_norm;
                    if best.map_or(true, |(bs, _)| sim > bs) {
                        best = Some((sim, f));
                    }
                }
            }
            best.and_then(|(sim, f)| {
                if sim >= 0.45 {
                    Some((f.key.clone(), f.value.clone()))
                } else {
                    None
                }
            })
        } else {
            None
        };
        RecallResult {
            found: found && matched_fact.is_some(),
            spectral_score: score,
            value_vec: v_hat,
            matched_fact,
        }
    }

    /// Pure RLS associative query: spectral separator `q^T P q < 1.0` + cached value-vector cosine match
    /// over ONLY the target bank's facts (O(|bank| * d_val), zero re-hashing — RLS-03).
    #[allow(dead_code)]
    pub fn recall_associative(&self, key: &str) -> RecallResult {
        let bank = bank_for_key(key, self.n_banks);
        let q = hash_key_embedding(key, self.d_key);
        let (score, v_hat) = self.query_vec(bank, &q);
        self.match_associative_from_query(bank, score, v_hat)
    }

    /// High-level API: hybrid exact + RLS parametric recall (single `query_vec` pass — RLS-04).
    /// Checks exact key index first (avoiding bank saturation false positives/negatives) while always
    /// returning the live RLS `spectral_score` and `value_vec` without recomputing `query_vec`.
    pub fn recall(&self, key: &str) -> RecallResult {
        let bank = bank_for_key(key, self.n_banks);
        let q = hash_key_embedding(key, self.d_key);
        let (score, v_hat) = self.query_vec(bank, &q);
        if let Some(&idx) = self.fact_index.get(key) {
            let f = &self.facts[idx];
            return RecallResult {
                found: true,
                spectral_score: score,
                value_vec: v_hat,
                matched_fact: Some((f.key.clone(), f.value.clone())),
            };
        }
        self.match_associative_from_query(bank, score, v_hat)
    }

    /// Persist full RLS state (`P_banks`, `W_banks`) as `.safetensors` + versioned `.json` atomically (RLS-03).
    pub fn save(&self, base_path: &Path) -> Result<(), String> {
        let st_path = base_path.with_extension("safetensors");
        let meta_path = base_path.with_extension("json");
        let st_tmp = base_path.with_extension("safetensors.tmp");
        let meta_tmp = base_path.with_extension("json.tmp");

        let mut p_flat = Vec::with_capacity(self.n_banks * self.d_key * self.d_key);
        let mut w_flat = Vec::with_capacity(self.n_banks * self.d_key * self.d_val);
        for p in &self.p_banks {
            p_flat.extend_from_slice(p);
        }
        for w in &self.w_banks {
            w_flat.extend_from_slice(w);
        }
        let p_bytes = unsafe {
            std::slice::from_raw_parts(p_flat.as_ptr() as *const u8, p_flat.len() * 4)
        };
        let w_bytes = unsafe {
            std::slice::from_raw_parts(w_flat.as_ptr() as *const u8, w_flat.len() * 4)
        };
        let p_shape = [self.n_banks, self.d_key, self.d_key];
        let w_shape = [self.n_banks, self.d_key, self.d_val];
        write_safetensors(
            &st_tmp,
            &[
                ("P", DType::F32, &p_shape, p_bytes),
                ("W", DType::F32, &w_shape, w_bytes),
            ],
        )?;

        let mut js = format!(
            "{{\"format_version\":{},\"d_key\":{},\"d_val\":{},\"n_banks\":{},\"lambda_reg\":{},\"facts\":[",
            MEMORY_FORMAT_VERSION, self.d_key, self.d_val, self.n_banks, self.lambda_reg
        );
        for (i, f) in self.facts.iter().enumerate() {
            if i > 0 {
                js.push(',');
            }
            js.push_str(&format!(
                "{{\"key\":\"{}\",\"value\":\"{}\",\"bank\":{}}}",
                escape_json(&f.key),
                escape_json(&f.value),
                f.bank
            ));
        }
        js.push_str("]}");
        std::fs::write(&meta_tmp, js).map_err(|e| {
            let _ = std::fs::remove_file(&st_tmp);
            format!("write {:?}: {}", meta_tmp, e)
        })?;
        std::fs::rename(&st_tmp, &st_path).map_err(|e| {
            let _ = std::fs::remove_file(&st_tmp);
            let _ = std::fs::remove_file(&meta_tmp);
            format!("publish {:?}: {}", st_path, e)
        })?;
        std::fs::rename(&meta_tmp, &meta_path).map_err(|e| {
            let _ = std::fs::remove_file(&meta_tmp);
            format!("publish {:?}: {}", meta_path, e)
        })?;
        Ok(())
    }

    pub fn load(base_path: &Path) -> Result<Self, String> {
        let st_path = base_path.with_extension("safetensors");
        let meta_path = base_path.with_extension("json");
        let txt = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read {:?}: {}", meta_path, e))?;
        let j = Json::parse(&txt)?;
        let fmt_ver = j.get("format_version").and_then(|x| x.as_usize()).unwrap_or(1) as u32;
        let d_key = j.get("d_key").and_then(|x| x.as_usize()).ok_or("missing d_key")?;
        let d_val = j.get("d_val").and_then(|x| x.as_usize()).ok_or("missing d_val")?;
        let n_banks = j.get("n_banks").and_then(|x| x.as_usize()).ok_or("missing n_banks")?;
        let lambda_reg = j.get("lambda_reg").and_then(|x| x.as_f64()).unwrap_or(1e-3) as f32;

        // RLS-03: If loading a legacy v1 store (case-folded hash_key_embedding), automatically rebuild
        // P/W cleanly from the persisted facts so P/W matrices match v2 embeddings 100% consistently!
        if fmt_ver != MEMORY_FORMAT_VERSION {
            let mut migrated = Self::new(d_key, d_val, n_banks, lambda_reg);
            if let Some(arr) = j.get("facts").and_then(|x| x.as_arr()) {
                for item in arr {
                    if let (Some(k), Some(v)) = (
                        item.get("key").and_then(|x| x.as_str()),
                        item.get("value").and_then(|x| x.as_str()),
                    ) {
                        migrated.write_fact(k, v)?;
                    }
                }
            }
            return Ok(migrated);
        }

        let sf = SafetensorsFile::open(&st_path)?;
        let (_, p_raw) = sf.tensor_bytes("P")?;
        let (_, w_raw) = sf.tensor_bytes("W")?;
        let p_slice = unsafe {
            std::slice::from_raw_parts(p_raw.as_ptr() as *const f32, p_raw.len() / 4)
        };
        let w_slice = unsafe {
            std::slice::from_raw_parts(w_raw.as_ptr() as *const f32, w_raw.len() / 4)
        };

        let p_stride = d_key * d_key;
        let w_stride = d_key * d_val;
        if p_slice.len() != n_banks * p_stride || w_slice.len() != n_banks * w_stride {
            return Err("corrupt memory .safetensors tensor sizes".into());
        }
        let mut p_banks = Vec::with_capacity(n_banks);
        let mut w_banks = Vec::with_capacity(n_banks);
        for b in 0..n_banks {
            p_banks.push(p_slice[b * p_stride..(b + 1) * p_stride].to_vec());
            w_banks.push(w_slice[b * w_stride..(b + 1) * w_stride].to_vec());
        }

        let mut facts = Vec::new();
        let mut fact_index = HashMap::new();
        let mut bank_facts = vec![Vec::new(); n_banks];
        if let Some(arr) = j.get("facts").and_then(|x| x.as_arr()) {
            for item in arr {
                if let (Some(k), Some(v)) = (
                    item.get("key").and_then(|x| x.as_str()),
                    item.get("value").and_then(|x| x.as_str()),
                ) {
                    let bank = item
                        .get("bank")
                        .and_then(|x| x.as_usize())
                        .filter(|&b| b < n_banks)
                        .unwrap_or_else(|| bank_for_key(k, n_banks));
                    let idx = facts.len();
                    facts.push(StoredFact {
                        key: k.to_string(),
                        value: v.to_string(),
                        bank,
                        key_vec: hash_key_embedding(k, d_key),
                        val_vec: hash_key_embedding(v, d_val),
                    });
                    fact_index.insert(k.to_string(), idx);
                    bank_facts[bank].push(idx);
                }
            }
        }

        Ok(Self {
            d_key,
            d_val,
            n_banks,
            lambda_reg,
            p_banks,
            w_banks,
            facts,
            fact_index,
            bank_facts,
        })
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
