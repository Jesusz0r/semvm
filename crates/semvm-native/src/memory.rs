//! Native Layer 2: Persistent O(1) Parametric Memory (`PersistentMemoryStore`)
//! Implements Shared-Covariance Tensor Sherman-Morrison RLS + Exact Spectral Separator (`q^T P q < 1.0`)
//! in pure Rust with binary `.safetensors` + `.json` disk persistence (interoperable with `semvm` Python).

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
    /// Stored human-readable facts per bank for hybrid prompt injection & inspection
    pub facts: Vec<StoredFact>,
    pub fact_index: HashMap<String, usize>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct StoredFact {
    pub key: String,
    pub value: String,
    pub bank: usize,
    pub key_vec: Vec<f32>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RecallResult {
    pub found: bool,
    pub spectral_score: f32, // q^T P q; < 1.0 indicates known fact in subspace!
    pub value_vec: Vec<f32>,
    pub matched_fact: Option<(String, String)>,
}

/// Deterministic normalized feature hash embedding (`d_key` dims) for zero-dependency key vectorization.
pub fn hash_key_embedding(text: &str, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    let lower = text.to_ascii_lowercase();
    // Character 3-grams + whole words for high orthogonality across distinct entity keys
    let bytes = lower.as_bytes();
    for win in bytes.windows(3) {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in win {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let idx = (h as usize) % dim;
        let sign = if ((h >> 32) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += sign;
    }
    for tok in lower.split(|c: char| !c.is_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        let mut h: u64 = 0x84222325cbf29ce4;
        for &b in tok.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let idx = (h as usize) % dim;
        let sign = if ((h >> 31) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += 2.0 * sign;
    }
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in &mut v {
            *x /= norm;
        }
    } else if !v.is_empty() {
        v[0] = 1.0;
    }
    v
}

fn bank_for_key(key: &str, n_banks: usize) -> usize {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in key.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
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
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.n_banks * (self.d_key * self.d_key + self.d_key * self.d_val) * 4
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

    /// High-level API: store a `(key, value)` fact into its hashed RLS bank.
    pub fn write_fact(&mut self, key: &str, value: &str) -> Result<(), String> {
        let bank = bank_for_key(key, self.n_banks);
        let k_vec = hash_key_embedding(key, self.d_key);
        let v_vec = hash_key_embedding(value, self.d_val);
        self.write_vec(bank, &k_vec, &v_vec)?;
        let fact = StoredFact {
            key: key.to_string(),
            value: value.to_string(),
            bank,
            key_vec: k_vec,
        };
        if let Some(&idx) = self.fact_index.get(key) {
            self.facts[idx] = fact;
        } else {
            let idx = self.facts.len();
            self.facts.push(fact);
            self.fact_index.insert(key.to_string(), idx);
        }
        Ok(())
    }

    /// High-level API: query by key using exact RLS spectral separator (`q^T P q < 1.0`).
    pub fn recall(&self, key: &str) -> RecallResult {
        let bank = bank_for_key(key, self.n_banks);
        let q = hash_key_embedding(key, self.d_key);
        let (score, v_hat) = self.query_vec(bank, &q);
        let found = score < 1.0;
        let matched_fact = if found {
            // Match closest stored fact in the same bank by cosine similarity on retrieved value vector
            let mut best: Option<(f32, &StoredFact)> = None;
            let v_norm: f32 = v_hat.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
            for f in &self.facts {
                if f.bank != bank {
                    continue;
                }
                let fv = hash_key_embedding(&f.value, self.d_val);
                let dot: f32 = v_hat.iter().zip(fv.iter()).map(|(a, b)| a * b).sum();
                let sim = dot / v_norm;
                if best.map_or(true, |(bs, _)| sim > bs) {
                    best = Some((sim, f));
                }
            }
            best.map(|(_, f)| (f.key.clone(), f.value.clone()))
        } else {
            None
        };
        RecallResult {
            found,
            spectral_score: score,
            value_vec: v_hat,
            matched_fact,
        }
    }

    /// Persist full RLS state (`P_banks`, `W_banks`) as `.safetensors` + metadata/facts as `.json`.
    pub fn save(&self, base_path: &Path) -> Result<(), String> {
        let st_path = base_path.with_extension("safetensors");
        let meta_path = base_path.with_extension("json");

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
            &st_path,
            &[
                ("P", DType::F32, &p_shape, p_bytes),
                ("W", DType::F32, &w_shape, w_bytes),
            ],
        )?;

        // Write JSON metadata + fact table
        let mut js = format!(
            "{{\"d_key\":{},\"d_val\":{},\"n_banks\":{},\"lambda_reg\":{},\"facts\":[",
            self.d_key, self.d_val, self.n_banks, self.lambda_reg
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
        std::fs::write(&meta_path, js).map_err(|e| format!("write {:?}: {}", meta_path, e))?;
        Ok(())
    }

    pub fn load(base_path: &Path) -> Result<Self, String> {
        let st_path = base_path.with_extension("safetensors");
        let meta_path = base_path.with_extension("json");
        let txt = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read {:?}: {}", meta_path, e))?;
        let j = Json::parse(&txt)?;
        let d_key = j.get("d_key").and_then(|x| x.as_usize()).ok_or("missing d_key")?;
        let d_val = j.get("d_val").and_then(|x| x.as_usize()).ok_or("missing d_val")?;
        let n_banks = j.get("n_banks").and_then(|x| x.as_usize()).ok_or("missing n_banks")?;
        let lambda_reg = j.get("lambda_reg").and_then(|x| x.as_f64()).unwrap_or(1e-3) as f32;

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
        let mut p_banks = Vec::with_capacity(n_banks);
        let mut w_banks = Vec::with_capacity(n_banks);
        for b in 0..n_banks {
            p_banks.push(p_slice[b * p_stride..(b + 1) * p_stride].to_vec());
            w_banks.push(w_slice[b * w_stride..(b + 1) * w_stride].to_vec());
        }

        let mut facts = Vec::new();
        let mut fact_index = HashMap::new();
        if let Some(arr) = j.get("facts").and_then(|x| x.as_arr()) {
            for item in arr {
                if let (Some(k), Some(v)) = (
                    item.get("key").and_then(|x| x.as_str()),
                    item.get("value").and_then(|x| x.as_str()),
                ) {
                    let bank = item
                        .get("bank")
                        .and_then(|x| x.as_usize())
                        .unwrap_or_else(|| bank_for_key(k, n_banks));
                    let idx = facts.len();
                    facts.push(StoredFact {
                        key: k.to_string(),
                        value: v.to_string(),
                        bank,
                        key_vec: hash_key_embedding(k, d_key),
                    });
                    fact_index.insert(k.to_string(), idx);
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
            c => out.push(c),
        }
    }
    out
}
