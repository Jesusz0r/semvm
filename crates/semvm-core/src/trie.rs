//! Compact, cache-friendly CSR Byte Token Trie + sparse-clear bitset mask.
//!
//! Designed for sub-millisecond semantic frontier projection over LLM vocabularies
//! of 128k–152k BPE tokens without ever scanning the full vocabulary.

/// Sparse-clear bitmask over token IDs `[0, vocab_size)`.
///
/// Clearing is `O(|allowed_ids|)` instead of `O(|V| / 64)`, avoiding a full-vocab
/// memset on every decoding step.
#[derive(Debug, Clone)]
pub struct TokenMask {
    bits: Vec<u64>,
    allowed: Vec<u32>,
    vocab_size: usize,
}

impl TokenMask {
    pub fn new(vocab_size: usize) -> Self {
        let words = (vocab_size + 63) / 64;
        Self {
            bits: vec![0u64; words],
            allowed: Vec::with_capacity(256),
            vocab_size,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        for &id in &self.allowed {
            let word = (id as usize) >> 6;
            self.bits[word] = 0;
        }
        self.allowed.clear();
    }

    #[inline]
    pub fn insert(&mut self, token_id: u32) {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return;
        }
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (self.bits[word] & bit) == 0 {
            self.bits[word] |= bit;
            self.allowed.push(token_id);
        }
    }

    #[inline]
    pub fn contains(&self, token_id: u32) -> bool {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return false;
        }
        (self.bits[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.allowed.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.allowed.is_empty()
    }

    #[inline]
    pub fn allowed_ids(&self) -> &[u32] {
        &self.allowed
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Write a dense `u8` mask (`1` = allowed, `0` = masked) for C-ABI / MLX interop.
    pub fn write_dense_u8(&self, out: &mut [u8]) {
        assert!(out.len() >= self.vocab_size);
        out[..self.vocab_size].fill(0);
        for &id in &self.allowed {
            out[id as usize] = 1;
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct FrozenNode {
    edge_start: u32,
    edge_len: u16,
    tok_start: u32,
    tok_len: u16,
}

/// Pre-bucketed token lists for open-ended lexical classes (identifiers, numbers, strings, ws),
/// built once when loading the tokenizer so open-ended slots never scan `|V|`.
#[derive(Debug, Clone, Default)]
pub struct TokenBuckets {
    pub pure_ws: Vec<u32>,
    /// Tokens valid to start a brand new identifier (no leading space): `[A-Za-z_][A-Za-z0-9_]*`
    pub ident_start: Vec<u32>,
    /// Leading-space version: `' ' + [A-Za-z_][A-Za-z0-9_]*`
    pub ws_ident_start: Vec<u32>,
    /// Pure identifier continuation: `[A-Za-z0-9_]+`
    pub ident_cont: Vec<u32>,
    /// Identifier run followed by a terminator byte then anything:
    /// `[A-Za-z0-9_]+[ :;,.(\t\n)][...]` — tokens that complete an open
    /// identifier AND cross its terminator inside one token (e.g.
    /// `"return "`, `"age:"`). Verified per-token by MaskEngine.
    pub ident_cont_term: Vec<u32>,
    /// Pure digits `[0-9]+`
    pub digits: Vec<u32>,
    /// Leading-space digits `' ' + [0-9]+`
    pub ws_digits: Vec<u32>,
    /// Valid float fragments (`[0-9]+`, `.`, `[0-9]+\.[0-9]*`, `\.[0-9]+`)
    pub float_start: Vec<u32>,
    pub ws_float_start: Vec<u32>,
    pub float_cont: Vec<u32>,
    /// Safe printable string body tokens (no unescaped `"`, `\`, `\n`, `\r`)
    pub string_body: Vec<u32>,
    /// Tokens that end a string literal cleanly (`"` or `";` or `")` or `",` etc.)
    pub string_close: Vec<u32>,
}

/// Frozen CSR Byte Trie over an LLM's exact BPE vocabulary.
#[derive(Debug, Clone)]
pub struct TokenTrie {
    vocab_size: usize,
    eos_token_id: u32,
    /// Direct O(1) first-byte dispatch table from root (`u32::MAX` = absent).
    root_edges: [u32; 256],
    nodes: Vec<FrozenNode>,
    edges: Vec<(u8, u32)>,
    exact_tokens: Vec<u32>,
    /// Flat concatenated UTF-8/byte storage for every token ID.
    vocab_blob: Vec<u8>,
    /// Byte offsets into `vocab_blob` (`len == vocab_size + 1`).
    vocab_offsets: Vec<u32>,
    pub buckets: TokenBuckets,
}

struct BuildNode {
    children: Vec<(u8, usize)>,
    tokens: Vec<u32>,
}

impl TokenTrie {
    /// Build a frozen CSR `TokenTrie` from `(token_id, bytes)` pairs.
    /// `vocab_size` must be strictly greater than all token IDs.
    pub fn build(vocab_size: usize, eos_token_id: u32, tokens: &[(&[u8], u32)]) -> Self {
        let mut build_nodes = Vec::with_capacity(vocab_size * 2);
        build_nodes.push(BuildNode {
            children: Vec::new(),
            tokens: Vec::new(),
        });

        let mut raw_by_id: Vec<&[u8]> = vec![&[]; vocab_size];
        for &(bytes, id) in tokens {
            let id_usize = id as usize;
            if id_usize >= vocab_size {
                continue;
            }
            raw_by_id[id_usize] = bytes;
            if bytes.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in bytes {
                let next = match build_nodes[cur].children.binary_search_by_key(&b, |&(k, _)| k) {
                    Ok(pos) => build_nodes[cur].children[pos].1,
                    Err(pos) => {
                        let new_idx = build_nodes.len();
                        build_nodes.push(BuildNode {
                            children: Vec::new(),
                            tokens: Vec::new(),
                        });
                        build_nodes[cur].children.insert(pos, (b, new_idx));
                        new_idx
                    }
                };
                cur = next;
            }
            build_nodes[cur].tokens.push(id);
        }

        // Flatten vocab bytes for O(1) zero-alloc lookup by token_id.
        let total_bytes: usize = raw_by_id.iter().map(|b| b.len()).sum();
        let mut vocab_blob = Vec::with_capacity(total_bytes);
        let mut vocab_offsets = Vec::with_capacity(vocab_size + 1);
        for bytes in &raw_by_id {
            vocab_offsets.push(vocab_blob.len() as u32);
            vocab_blob.extend_from_slice(bytes);
        }
        vocab_offsets.push(vocab_blob.len() as u32);

        // Freeze trie into flat CSR arrays.
        let mut nodes = Vec::with_capacity(build_nodes.len());
        let mut edges = Vec::with_capacity(build_nodes.len());
        let mut exact_tokens = Vec::with_capacity(tokens.len());
        let mut root_edges = [u32::MAX; 256];

        for (i, bn) in build_nodes.iter().enumerate() {
            let edge_start = edges.len() as u32;
            let edge_len = bn.children.len() as u16;
            for &(b, child) in &bn.children {
                edges.push((b, child as u32));
                if i == 0 {
                    root_edges[b as usize] = child as u32;
                }
            }
            let tok_start = exact_tokens.len() as u32;
            let tok_len = bn.tokens.len() as u16;
            exact_tokens.extend_from_slice(&bn.tokens);

            nodes.push(FrozenNode {
                edge_start,
                edge_len,
                tok_start,
                tok_len,
            });
        }

        // Pre-bucket lexical classes.
        let buckets = Self::build_buckets(&raw_by_id, eos_token_id);

        Self {
            vocab_size,
            eos_token_id,
            root_edges,
            nodes,
            edges,
            exact_tokens,
            vocab_blob,
            vocab_offsets,
            buckets,
        }
    }

    fn build_buckets(raw_by_id: &[&[u8]], eos_token_id: u32) -> TokenBuckets {
        let mut b = TokenBuckets::default();
        for (id_usize, &bytes) in raw_by_id.iter().enumerate() {
            let id = id_usize as u32;
            if bytes.is_empty() || id == eos_token_id {
                continue;
            }
            if bytes.iter().all(|&c| matches!(c, b' ' | b'\t' | b'\n' | b'\r')) {
                b.pure_ws.push(id);
                continue;
            }
            if is_ident_start_slice(bytes) {
                b.ident_start.push(id);
            }
            if bytes.len() >= 2 && bytes[0] == b' ' && is_ident_start_slice(&bytes[1..]) {
                b.ws_ident_start.push(id);
            }
            if bytes.iter().all(|&c| is_ident_cont_byte(c)) {
                b.ident_cont.push(id);
            }
            {
                let ident_len = bytes.iter().take_while(|&&c| is_ident_cont_byte(c)).count();
                if ident_len >= 1
                    && ident_len < bytes.len()
                    && matches!(bytes[ident_len], b' ' | b':' | b';' | b',' | b'.' | b')' | b'(' | b'\t' | b'\n')
                {
                    b.ident_cont_term.push(id);
                }
            }
            if bytes.iter().all(|&c| c.is_ascii_digit()) {
                b.digits.push(id);
                b.float_start.push(id);
                b.float_cont.push(id);
            } else if bytes.len() >= 2
                && bytes[0] == b' '
                && bytes[1..].iter().all(|&c| c.is_ascii_digit())
            {
                b.ws_digits.push(id);
                b.ws_float_start.push(id);
            } else if is_float_fragment(bytes) {
                if bytes[0].is_ascii_digit() {
                    b.float_start.push(id);
                }
                b.float_cont.push(id);
            } else if bytes.len() >= 2 && bytes[0] == b' ' && is_float_fragment(&bytes[1..]) {
                if bytes[1].is_ascii_digit() {
                    b.ws_float_start.push(id);
                }
            }
            // Negative numeric starts ("-", "-3", "-1.5", " -3", ...): valid
            // float starts where the VM accepts them (MaskEngine verifies
            // per token with can_accept_bytes). Without this, "-" fell into
            // no bucket and Tier2 missed it at numeric RHS (relay_t7 sweep).
            let neg_core: Option<&[u8]> = if bytes[0] == b'-' {
                Some(&bytes[1..])
            } else if bytes.len() >= 2 && bytes[0] == b' ' && bytes[1] == b'-' {
                Some(&bytes[2..])
            } else {
                None
            };
            if let Some(core) = neg_core {
                if core.is_empty()
                    || core.iter().all(|c| c.is_ascii_digit())
                    || is_float_fragment(core)
                {
                    if bytes[0] == b' ' {
                        b.ws_float_start.push(id);
                    } else {
                        b.float_start.push(id);
                    }
                }
            }

            // Safe printable string body tokens (keep strings clean ASCII/UTF-8 without quotes/control)
            if bytes
                .iter()
                .all(|&c| c >= 0x20 && c != 0x7f && c != b'"' && c != b'\\')
            {
                b.string_body.push(id);
            }
            if bytes == b"\"" {
                b.string_close.push(id);
            }
        }
        b
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> &[u8] {
        let idx = token_id as usize;
        if idx >= self.vocab_size {
            return &[];
        }
        let start = self.vocab_offsets[idx] as usize;
        let end = self.vocab_offsets[idx + 1] as usize;
        &self.vocab_blob[start..end]
    }

    #[inline]
    fn step_node(&self, node_idx: u32, byte: u8) -> Option<u32> {
        if node_idx == 0 {
            let next = self.root_edges[byte as usize];
            return if next == u32::MAX { None } else { Some(next) };
        }
        let n = self.nodes[node_idx as usize];
        let start = n.edge_start as usize;
        let end = start + n.edge_len as usize;
        let slice = &self.edges[start..end];
        // Linear scan for tiny fanout (cache-friendlier), binary search for wider fanout.
        if slice.len() <= 12 {
            for &(k, child) in slice {
                if k == byte {
                    return Some(child);
                }
                if k > byte {
                    return None;
                }
            }
            None
        } else {
            slice
                .binary_search_by_key(&byte, |&(k, _)| k)
                .ok()
                .map(|pos| slice[pos].1)
        }
    }

    #[inline]
    fn emit_node_tokens(&self, node_idx: u32, mask: &mut TokenMask) {
        let n = self.nodes[node_idx as usize];
        if n.tok_len > 0 {
            let start = n.tok_start as usize;
            let end = start + n.tok_len as usize;
            for &tok in &self.exact_tokens[start..end] {
                mask.insert(tok);
            }
        }
    }

    /// Greedy longest-match BPE-like tokenization of `bytes` using the frozen `TokenTrie`.
    /// Used by the Zero-Draft-Model Semantic Drafter to turn forced/speculative byte strings
    /// into exact valid vocabulary token IDs in ~1 microsecond!
    pub fn greedy_encode(&self, bytes: &[u8], max_tokens: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_tokens);
        let mut pos = 0usize;
        while pos < bytes.len() && out.len() < max_tokens {
            let mut cur = 0u32;
            let mut best_tok: Option<u32> = None;
            let mut best_end = pos;
            for i in pos..bytes.len() {
                let Some(next) = self.step_node(cur, bytes[i]) else {
                    break;
                };
                cur = next;
                let n = self.nodes[cur as usize];
                if n.tok_len > 0 {
                    best_tok = Some(self.exact_tokens[n.tok_start as usize]);
                    best_end = i + 1;
                }
            }
            match best_tok {
                Some(tid) => {
                    out.push(tid);
                    pos = best_end;
                }
                None => break,
            }
        }
        out
    }

    /// Walk along `bytes`, inserting every token ID that is a non-empty prefix of `bytes`.
    /// Returns `Some(terminal_node_idx)` if the full sequence `bytes` exists in the trie.
    pub fn walk_prefix_tokens(&self, bytes: &[u8], mask: &mut TokenMask) -> Option<u32> {
        if bytes.is_empty() {
            return Some(0);
        }
        let mut cur = 0u32;
        for &b in bytes {
            cur = self.step_node(cur, b)?;
            self.emit_node_tokens(cur, mask);
        }
        Some(cur)
    }

    /// Traverse strict descendants of `start_node` up to `max_depth` additional bytes
    /// and `max_emitted` tokens, invoking `cb(token_id)` for each descendant token.
    ///
    /// Used to catch BPE boundary-overshoot tokens like `"user_id."` or `"return "`.
    pub fn visit_descendant_tokens(
        &self,
        start_node: u32,
        max_depth: usize,
        max_emitted: usize,
        cb: &mut impl FnMut(u32),
    ) {
        if max_depth == 0 || max_emitted == 0 {
            return;
        }
        let mut stack: Vec<(u32, usize)> = Vec::with_capacity(32);
        let root_n = self.nodes[start_node as usize];
        let r_start = root_n.edge_start as usize;
        let r_end = r_start + root_n.edge_len as usize;
        for &(_, child) in &self.edges[r_start..r_end] {
            stack.push((child, 1));
        }

        let mut emitted = 0usize;
        while let Some((node_idx, depth)) = stack.pop() {
            let n = self.nodes[node_idx as usize];
            if n.tok_len > 0 {
                let ts = n.tok_start as usize;
                let te = ts + n.tok_len as usize;
                for &tok in &self.exact_tokens[ts..te] {
                    cb(tok);
                    emitted += 1;
                    if emitted >= max_emitted {
                        return;
                    }
                }
            }
            if depth < max_depth {
                let es = n.edge_start as usize;
                let ee = es + n.edge_len as usize;
                for &(_, child) in &self.edges[es..ee] {
                    stack.push((child, depth + 1));
                }
            }
        }
    }
}

#[inline]
fn is_ident_start_byte(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

#[inline]
fn is_ident_cont_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[inline]
fn is_ident_start_slice(bytes: &[u8]) -> bool {
    !bytes.is_empty()
        && is_ident_start_byte(bytes[0])
        && bytes[1..].iter().all(|&c| is_ident_cont_byte(c))
}

#[inline]
fn is_float_fragment(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let mut dots = 0usize;
    for &b in bytes {
        if b == b'.' {
            dots += 1;
            if dots > 1 {
                return false;
            }
        } else if !b.is_ascii_digit() {
            return false;
        }
    }
    dots == 1
}
