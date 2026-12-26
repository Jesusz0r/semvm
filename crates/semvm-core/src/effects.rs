//! Blood-inspired Typed Algebraic Effects, Static Capabilities, Byte-Level Refinements,
//! and Definition-Addressed Verification Cache (`DefCache`) for Layer 3 (`semvm-core`).
//!
//! Core concepts adapted for 100% model-agnostic local LLM decoding:
//! 1. **Algebraic Effects & Capabilities (`EffectSet` / `CapabilityPolicy` / `fails`):**
//!    Every tool declares its required effects (`needs`: `FS_READ`, `FS_WRITE`, `NET`, `EXEC`,
//!    `DB_READ`, `DB_WRITE`, `SECRETS`, `CLOCK`) and typed error domain (`fails`).
//!    Tools whose effects are not a subset of the caller's `CapabilityPolicy::granted` are
//!    structurally pruned from the `ToolCallVM` DFA before a single logit is sampled.
//! 2. **Byte-Level Parameter Refinements (`ParamRefinement`):**
//!    `NoPathTraversal`, `RequiredPrefix`, `MaxLen`, and sound `i128` prefix-interval `IntRange`
//!    are enforced byte-by-byte inside the DFA frontier (zero prompt-injection escapes!).
//! 3. **Definition-Addressed Verification Cache (`DefCache`):**
//!    Content-hashed (`FNV-1a 64-bit` + byte length) verification memoization for `EGTS` and
//!    invariant checking across backtracking branches in sub-microsecond time.

use std::collections::{HashMap, VecDeque};

/// Bitmask of typed algebraic effects (`needs` capabilities).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct EffectSet(pub u32);

impl EffectSet {
    pub const PURE: Self = Self(0);
    pub const FS_READ: Self = Self(1 << 0);
    pub const FS_WRITE: Self = Self(1 << 1);
    pub const NET: Self = Self(1 << 2);
    pub const EXEC: Self = Self(1 << 3);
    pub const DB_READ: Self = Self(1 << 4);
    pub const DB_WRITE: Self = Self(1 << 5);
    pub const SECRETS: Self = Self(1 << 6);
    pub const CLOCK: Self = Self(1 << 7);
    pub const ALL: Self = Self(0xFF);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, required: Self) -> bool {
        (self.0 & required.0) == required.0
    }

    #[inline]
    pub const fn is_subset_of(self, granted: Self) -> bool {
        (self.0 & !granted.0) == 0
    }

    #[inline]
    pub const fn missing_from(self, granted: Self) -> Self {
        Self(self.0 & !granted.0)
    }

    #[inline]
    pub const fn is_pure(self) -> bool {
        self.0 == 0
    }

    pub fn parse_one(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "pure" | "none" => Ok(Self::PURE),
            "fs_read" | "fs.read" | "read" => Ok(Self::FS_READ),
            "fs_write" | "fs.write" | "write" => Ok(Self::FS_WRITE),
            "net" | "network" | "http" => Ok(Self::NET),
            "exec" | "shell" | "bash" | "proc" | "process" => Ok(Self::EXEC),
            "db_read" | "db.read" | "sql_read" => Ok(Self::DB_READ),
            "db_write" | "db.write" | "sql_write" => Ok(Self::DB_WRITE),
            "secrets" | "env" | "auth" => Ok(Self::SECRETS),
            "clock" | "time" => Ok(Self::CLOCK),
            "all" | "*" => Ok(Self::ALL),
            other => Err(format!("unknown effect/capability '{}'", other)),
        }
    }

    pub fn from_names<'a, I>(names: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut acc = Self::PURE;
        for n in names {
            let trimmed = n.trim();
            if trimmed.is_empty() {
                continue;
            }
            acc = acc.union(Self::parse_one(trimmed)?);
        }
        Ok(acc)
    }

    pub fn parse_csv(csv: &str) -> Result<Self, String> {
        Self::from_names(csv.split(','))
    }

    pub fn to_names(self) -> Vec<&'static str> {
        if self.0 == 0 {
            return vec!["pure"];
        }
        let mut out = Vec::new();
        if self.contains(Self::FS_READ) { out.push("fs_read"); }
        if self.contains(Self::FS_WRITE) { out.push("fs_write"); }
        if self.contains(Self::NET) { out.push("net"); }
        if self.contains(Self::EXEC) { out.push("exec"); }
        if self.contains(Self::DB_READ) { out.push("db_read"); }
        if self.contains(Self::DB_WRITE) { out.push("db_write"); }
        if self.contains(Self::SECRETS) { out.push("secrets"); }
        if self.contains(Self::CLOCK) { out.push("clock"); }
        out
    }
}

/// Byte-level parameter refinement enforced inside `ToolCallVM`'s DFA frontier.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ParamRefinement {
    #[default]
    None,
    /// Sound digit-by-digit closed integer interval `[min, max]`.
    IntRange {
        min: Option<i64>,
        max: Option<i64>,
    },
    /// String constraints enforced byte-by-byte during decoding:
    /// - `prefix`: string MUST start with this exact literal prefix (also unlocks zero-draft burst!)
    /// - `no_path_traversal`: forbids leading `/`, `\`, `..` path segments, backslashes, and `\u0000`
    /// - `max_len`: maximum UTF-8 byte length of the unescaped string body
    StringConstraint {
        prefix: Option<String>,
        no_path_traversal: bool,
        max_len: Option<usize>,
    },
}

impl ParamRefinement {
    /// Sound prefix reachability for integer intervals `[min, max]`.
    /// Returns `true` iff `prefix` (e.g. `"-"`, `"0"`, `"12"`, `"-4"`) can be extended with
    /// zero or more decimal digits to at least one integer `v` satisfying `lo <= v <= hi`.
    pub fn int_prefix_can_reach(prefix: &str, min: Option<i64>, max: Option<i64>) -> bool {
        let lo = min.map(|x| x as i128).unwrap_or(i64::MIN as i128);
        let hi = max.map(|x| x as i128).unwrap_or(i64::MAX as i128);
        if lo > hi {
            return false;
        }
        if prefix.is_empty() {
            return true;
        }
        if prefix == "-" {
            return lo < 0;
        }
        if prefix == "0" {
            return lo <= 0 && 0 <= hi;
        }
        if prefix == "-0" {
            // RFC 8259 allows -0 as 0, check 0 in [lo, hi]
            return lo <= 0 && 0 <= hi;
        }
        let Ok(val) = prefix.parse::<i128>() else {
            return false;
        };
        if val == 0 {
            return lo <= 0 && 0 <= hi;
        }
        // Check extensions by `d` additional digits (`d = 0..=18`).
        let mut pow10: i128 = 1;
        for _d in 0..=18u32 {
            if val > 0 {
                let Some(ext_lo) = val.checked_mul(pow10) else { break; };
                let ext_hi = ext_lo.saturating_add(pow10 - 1);
                if ext_lo <= hi && ext_hi >= lo {
                    return true;
                }
                if ext_lo > hi {
                    break;
                }
            } else {
                let Some(ext_hi) = val.checked_mul(pow10) else { break; };
                let ext_lo = ext_hi.saturating_sub(pow10 - 1);
                if ext_lo <= hi && ext_hi >= lo {
                    return true;
                }
                if ext_hi < lo {
                    break;
                }
            }
            match pow10.checked_mul(10) {
                Some(p) => pow10 = p,
                None => break,
            }
        }
        false
    }

    /// Exact closed-value check when finishing an integer parameter.
    pub fn int_value_satisfies(text: &str, min: Option<i64>, max: Option<i64>) -> bool {
        let Ok(val) = text.parse::<i128>() else {
            return false;
        };
        if let Some(lo) = min {
            if val < lo as i128 {
                return false;
            }
        }
        if let Some(hi) = max {
            if val > hi as i128 {
                return false;
            }
        }
        true
    }

    /// Check whether a raw unescaped string prefix is valid under `StringConstraint`.
    pub fn string_prefix_valid(
        decoded: &[u8],
        prefix: Option<&str>,
        no_path_traversal: bool,
        max_len: Option<usize>,
    ) -> bool {
        if let Some(ml) = max_len {
            if decoded.len() > ml {
                return false;
            }
        }
        if let Some(req) = prefix {
            let rb = req.as_bytes();
            let cmp_len = decoded.len().min(rb.len());
            if decoded[..cmp_len] != rb[..cmp_len] {
                return false;
            }
        }
        if no_path_traversal {
            if decoded.contains(&0u8) || decoded.contains(&b'\\') {
                return false;
            }
            if decoded.first().copied() == Some(b'/') {
                return false;
            }
            // Reject any `..` path segment (at start, after `/`, or embedded as `../` / `/..`)
            for seg in decoded.split(|&b| b == b'/') {
                if seg == b".." {
                    return false;
                }
            }
            // Reject `..` even as an incomplete trailing segment (e.g. `"src/.."` before `/` or `"`)
            if decoded.ends_with(b"/..") || decoded == b".." {
                return false;
            }
        }
        true
    }

    /// Check whether closing the string at `decoded` satisfies `StringConstraint`.
    pub fn string_complete_valid(
        decoded: &[u8],
        prefix: Option<&str>,
        no_path_traversal: bool,
        max_len: Option<usize>,
    ) -> bool {
        if !Self::string_prefix_valid(decoded, prefix, no_path_traversal, max_len) {
            return false;
        }
        if let Some(req) = prefix {
            if !decoded.starts_with(req.as_bytes()) {
                return false;
            }
        }
        if no_path_traversal && decoded.is_empty() {
            return false;
        }
        true
    }
}

/// Cross-argument post-condition invariant (Blood-style property contract).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolInvariant {
    /// Two parameters must not have identical values (e.g. `from != to`, `old_str != new_str`).
    DistinctParams(String, String),
    /// First integer parameter must be <= second integer parameter (e.g. `start_line <= end_line`).
    IntLe(String, String),
    /// Named string parameter must not be empty.
    NonEmpty(String),
}

impl ToolInvariant {
    /// Evaluate invariant against parsed JSON key/value map `(name -> raw_json_value_text)`.
    pub fn check_raw_map(&self, args: &HashMap<String, String>) -> Result<(), String> {
        match self {
            Self::DistinctParams(a, b) => {
                if let (Some(va), Some(vb)) = (args.get(a), args.get(b)) {
                    if va == vb {
                        return Err(format!("invariant violated: '{}' must differ from '{}'", a, b));
                    }
                }
                Ok(())
            }
            Self::IntLe(a, b) => {
                if let (Some(va), Some(vb)) = (args.get(a), args.get(b)) {
                    if let (Ok(ia), Ok(ib)) = (va.trim().parse::<i128>(), vb.trim().parse::<i128>()) {
                        if ia > ib {
                            return Err(format!(
                                "invariant violated: '{}' ({}) must be <= '{}' ({})",
                                a, ia, b, ib
                            ));
                        }
                    }
                }
                Ok(())
            }
            Self::NonEmpty(k) => {
                if let Some(v) = args.get(k) {
                    if v == "\"\"" || v.is_empty() {
                        return Err(format!("invariant violated: '{}' must be non-empty", k));
                    }
                }
                Ok(())
            }
        }
    }
}

/// Static capability policy enforced at decode time by `ToolCallVM` and the HTTP server.
#[derive(Debug, Clone)]
pub struct CapabilityPolicy {
    pub granted: EffectSet,
    pub deny_tools: Vec<String>,
    pub invariants: Vec<ToolInvariant>,
}

impl Default for CapabilityPolicy {
    fn default() -> Self {
        Self {
            granted: EffectSet::ALL,
            deny_tools: Vec::new(),
            invariants: Vec::new(),
        }
    }
}

impl CapabilityPolicy {
    pub fn with_effects(granted: EffectSet) -> Self {
        Self {
            granted,
            deny_tools: Vec::new(),
            invariants: Vec::new(),
        }
    }

    pub fn allows_tool(&self, name: &str, effects: EffectSet) -> bool {
        if self.deny_tools.iter().any(|d| d == name) {
            return false;
        }
        effects.is_subset_of(self.granted)
    }
}

/// Content-addressed canonical key (`FNV-1a 64-bit` + exact byte length) inspired by Blood's
/// definition-addressed incremental verification engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DefKey {
    pub hash64: u64,
    pub len: usize,
}

impl DefKey {
    pub fn from_bytes(bytes: &[u8]) -> Self {
        // Canonical FNV-1a 64-bit hash (deterministic across runs and architectures)
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        Self {
            hash64: h,
            len: bytes.len(),
        }
    }

    /// Hash a canonicalized definition string (normalizing ASCII whitespace runs for AST equivalence).
    pub fn from_canonical_str(s: &str) -> Self {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut n = 0usize;
        let mut in_ws = false;
        for &b in s.trim().as_bytes() {
            if b.is_ascii_whitespace() {
                if !in_ws {
                    h ^= b' ' as u64;
                    h = h.wrapping_mul(0x100000001b3);
                    n += 1;
                    in_ws = true;
                }
            } else {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
                n += 1;
                in_ws = false;
            }
        }
        Self { hash64: h, len: n }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyRecord {
    pub passed: bool,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DefCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub entries: usize,
}

/// Bounded content-addressed verification cache for sub-microsecond EGTS & tool-invariant memoization.
#[derive(Debug, Clone)]
pub struct DefCache {
    capacity: usize,
    map: HashMap<DefKey, VerifyRecord>,
    order: VecDeque<DefKey>,
    hits: u64,
    misses: u64,
}

impl DefCache {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(16);
        Self {
            capacity: cap,
            map: HashMap::with_capacity(cap),
            order: VecDeque::with_capacity(cap),
            hits: 0,
            misses: 0,
        }
    }

    fn touch(&mut self, key: &DefKey) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            if let Some(k) = self.order.remove(pos) {
                self.order.push_back(k);
            }
        }
    }

    pub fn get(&mut self, key: DefKey) -> Option<&VerifyRecord> {
        if self.map.contains_key(&key) {
            self.hits += 1;
            // True LRU: a hit refreshes recency (was FIFO: hot entries
            // were evicted by later cold inserts regardless of use).
            self.touch(&key);
            self.map.get(&key)
        } else {
            self.misses += 1;
            None
        }
    }

    pub fn insert(&mut self, key: DefKey, rec: VerifyRecord) {
        if self.map.contains_key(&key) {
            self.touch(&key);
            self.map.insert(key, rec);
            return;
        }
        if self.map.len() >= self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(key);
        self.map.insert(key, rec);
    }

    /// Evaluate or fetch cached verification result by canonical content hash in O(1).
    pub fn verify_or_insert<F>(&mut self, canonical_def: &str, check: F) -> VerifyRecord
    where
        F: FnOnce() -> Result<(), String>,
    {
        let key = DefKey::from_canonical_str(canonical_def);
        if let Some(rec) = self.get(key) {
            return rec.clone();
        }
        let rec = match check() {
            Ok(()) => VerifyRecord { passed: true, detail: None },
            Err(e) => VerifyRecord { passed: false, detail: Some(e) },
        };
        self.insert(key, rec.clone());
        rec
    }

    pub fn stats(&self) -> DefCacheStats {
        DefCacheStats {
            hits: self.hits,
            misses: self.misses,
            entries: self.map.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec() -> VerifyRecord {
        VerifyRecord { passed: true, detail: None }
    }

    #[test]
    fn def_cache_evicts_lru_not_fifo() {
        // DefCache::new clamps capacity to at least 16.
        let mut c = DefCache::new(2);
        let a = DefKey::from_canonical_str("def a");
        let b = DefKey::from_canonical_str("def b");
        c.insert(a, rec());
        c.insert(b, rec());
        for i in 0..14 {
            c.insert(DefKey::from_canonical_str(&format!("def f{i}")), rec());
        }
        // Cache now holds 16 entries [a, b, f0..f13]; refresh a, then the
        // next insert must evict b (LRU), not a (FIFO would evict a).
        assert!(c.get(a).is_some(), "hit refreshes recency");
        let d = DefKey::from_canonical_str("def z");
        c.insert(d, rec());
        assert!(c.get(a).is_some(), "recently used entry must survive");
        assert!(c.get(b).is_none(), "least recently used entry must be evicted");
        assert!(c.get(d).is_some());
    }
}
