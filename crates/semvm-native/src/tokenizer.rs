//! Universal Pure-Rust Tokenizer (`tokenizer.json` + `config.json` / `tokenizer_config.json`).
//! Zero external crates, zero Python.
//! Supports ALL modern HuggingFace / MLX tokenizers:
//!   - **ByteLevel BPE** (Qwen3 / Qwen3.5 / Llama 3 & 4 / DeepSeek-V3 & R1 / GLM-4.5+ / Kimi / GPT-OSS)
//!   - **Metaspace (`▁`) BPE** (Gemma 3 & 4 / Mistral 3 & 4 / SentencePiece-BPE)
//!   - **Unigram (Viterbi DP)** (SentencePiece Unigram models)
//!   - Automatic `bos_token_id`, multiple `eos_token_ids`, and family-aware chat templates!

use std::collections::{HashMap, HashSet};
use std::path::Path;

use semvm_core::trie::TokenTrie;

use crate::jinja::JinjaTemplate;
use crate::json::Json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerMode {
    ByteLevelBpe,
    MetaspaceBpe,
    Unigram,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatStyle {
    ChatMl,   // Qwen3 / Qwen3.5 / Qwen2.5 / GLM
    Llama4,   // Llama 3 / Llama 4 (<|begin_of_text|><|start_header_id|>...)
    Gemma,    // Gemma 3 / Gemma 4 (<bos><start_of_turn>user...)
    DeepSeek, // DeepSeek-V3 / R1 (<｜User｜>...<｜Assistant｜>)
    Raw,
}

#[allow(dead_code)]
pub struct BpeTokenizer {
    pub mode: TokenizerMode,
    pub chat_style: ChatStyle,
    vocab: HashMap<String, u32>,
    unigram_scores: HashMap<String, f32>,
    id_to_piece: Vec<String>,
    id_to_bytes: Vec<Vec<u8>>,
    merges: HashMap<(String, String), u32>,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashMap<u32, String>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    add_prefix_space: bool,
    pub bos_id: Option<u32>,
    pub eos_id: u32,
    pub eos_ids: HashSet<u32>,
    pub bos_str: String,
    pub eos_str: String,
    pub chat_template: Option<JinjaTemplate>,
    pub chat_template_error: Option<String>,
    pub vocab_size: usize,
}

fn build_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        enc[b as usize] = ch;
        dec.insert(ch, b);
    }
    (enc, dec)
}

fn decode_piece_bytes(
    piece: &str,
    mode: TokenizerMode,
    byte_decoder: &HashMap<char, u8>,
) -> Vec<u8> {
    if mode == TokenizerMode::ByteLevelBpe {
        let mut raw = Vec::with_capacity(piece.len());
        for ch in piece.chars() {
            if let Some(&b) = byte_decoder.get(&ch) {
                raw.push(b);
            } else {
                let mut tmp = [0u8; 4];
                raw.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
        return raw;
    }
    // Metaspace (`▁` = U+2581) + `<0xHH>` byte-fallback tokens (Gemma 3/4, Mistral 3/4, SentencePiece)
    if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
        if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
            return vec![b];
        }
    }
    piece.replace('\u{2581}', " ").into_bytes()
}

fn detect_mode(json: &Json) -> (TokenizerMode, bool) {
    let model = json.get("model");
    let mtype = model
        .and_then(|m| m.get("type"))
        .and_then(|x| x.as_str())
        .unwrap_or("BPE");
    if mtype.eq_ignore_ascii_case("Unigram") {
        return (TokenizerMode::Unigram, true);
    }
    // Inspect decoder / pre_tokenizer / normalizer for ByteLevel vs Metaspace (`▁`)
    let txt_hint = format!(
        "{:?}{:?}",
        json.get("decoder").and_then(|d| d.get("type")).and_then(|x| x.as_str()),
        json.get("pre_tokenizer")
            .and_then(|p| p.get("type"))
            .and_then(|x| x.as_str())
    );
    if txt_hint.contains("Metaspace") {
        return (TokenizerMode::MetaspaceBpe, true);
    }
    if let Some(seq) = json
        .get("decoder")
        .and_then(|d| d.get("decoders"))
        .and_then(|x| x.as_arr())
    {
        for dec in seq {
            if dec.get("type").and_then(|x| x.as_str()) == Some("Replace") {
                if dec
                    .get("pattern")
                    .and_then(|p| p.get("String"))
                    .and_then(|x| x.as_str())
                    == Some("\u{2581}")
                {
                    return (TokenizerMode::MetaspaceBpe, true);
                }
            }
        }
    }
    // Also probe vocab for `▁the` vs `Ġthe`
    if let Some(vobj) = model.and_then(|m| m.get("vocab")).and_then(|x| x.as_obj()) {
        if vobj.contains_key("\u{2581}the") && !vobj.contains_key("\u{0120}the") {
            return (TokenizerMode::MetaspaceBpe, true);
        }
    }
    (TokenizerMode::ByteLevelBpe, false)
}

impl BpeTokenizer {
    pub fn from_path(path: &Path) -> Result<Self, String> {
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("gguf") {
            let gf = crate::gguf::GgufFile::open(path)?;
            return gf.build_tokenizer();
        }
        Self::from_dir(path)
    }

    pub fn from_gguf_parts(
        mode: TokenizerMode,
        chat_style: ChatStyle,
        tokens: &[String],
        merges_list: &[(String, String)],
        scores: &[f32],
        token_types: &[i32],
        bos_id: Option<u32>,
        eos_id: u32,
        mut eos_ids: HashSet<u32>,
        chat_template_src: Option<String>,
    ) -> Self {
        let (byte_encoder, byte_decoder) = build_byte_tables();
        let vocab_size = tokens.len();
        let mut vocab = HashMap::with_capacity(vocab_size);
        let mut unigram_scores = HashMap::new();
        let mut id_to_piece = Vec::with_capacity(vocab_size);
        let mut id_to_bytes = Vec::with_capacity(vocab_size);
        let mut special_tokens = Vec::new();
        let mut special_ids = HashMap::new();

        for (id, piece) in tokens.iter().enumerate() {
            let uid = id as u32;
            vocab.insert(piece.clone(), uid);
            if let Some(&sc) = scores.get(id) {
                unigram_scores.insert(piece.clone(), sc);
            }
            let is_ctrl = token_types.get(id).copied().unwrap_or(1) == 3
                || (piece.starts_with("<|") && piece.ends_with("|>"))
                || matches!(piece.as_str(), "<s>" | "</s>" | "<bos>" | "<eos>" | "<start_of_turn>" | "<end_of_turn>");
            id_to_piece.push(piece.clone());
            if is_ctrl {
                special_tokens.push((piece.clone(), uid));
                special_ids.insert(uid, piece.clone());
                id_to_bytes.push(piece.as_bytes().to_vec());
            } else {
                id_to_bytes.push(decode_piece_bytes(piece, mode, &byte_decoder));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, (a, b)) in merges_list.iter().enumerate() {
            merges.insert((a.clone(), b.clone()), rank as u32);
        }

        for tok in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|eot_id|>",
            "<|eot|>",
            "<|eom_id|>",
            "<|eom|>",
            "<end_of_turn>",
            "</s>",
            "<eos>",
        ] {
            if let Some(&id) = vocab.get(tok) {
                eos_ids.insert(id);
            }
        }
        eos_ids.insert(eos_id);
        let bos_str = bos_id
            .and_then(|id| id_to_piece.get(id as usize).cloned())
            .unwrap_or_default();
        let eos_str = id_to_piece.get(eos_id as usize).cloned().unwrap_or_default();
        let (chat_template, chat_template_error) = match chat_template_src {
            Some(src) => match JinjaTemplate::parse(&src) {
                Ok(t) => (Some(t), None),
                Err(e) => (None, Some(format!("failed to parse GGUF chat_template: {}", e))),
            },
            None => (None, None),
        };

        Self {
            mode,
            chat_style,
            vocab,
            unigram_scores,
            id_to_piece,
            id_to_bytes,
            merges,
            special_tokens,
            special_ids,
            byte_encoder,
            byte_decoder,
            add_prefix_space: mode != TokenizerMode::ByteLevelBpe,
            bos_id,
            eos_id,
            eos_ids,
            bos_str,
            eos_str,
            chat_template,
            chat_template_error,
            vocab_size,
        }
    }

    pub fn from_dir(model_dir: &Path) -> Result<Self, String> {
        let tok_path = model_dir.join("tokenizer.json");
        let txt = std::fs::read_to_string(&tok_path)
            .map_err(|e| format!("read {:?}: {}", tok_path, e))?;
        let json = Json::parse(&txt)?;
        let mut tok = Self::from_json(&json)?;

        let mut add_eos_json = |eos_val: &Json, set_primary: bool| {
            match eos_val {
                Json::Int(n) if *n >= 0 => {
                    let id = *n as u32;
                    tok.eos_ids.insert(id);
                    if set_primary {
                        tok.eos_id = id;
                    }
                }
                Json::Num(n) if *n >= 0.0 => {
                    let id = *n as u32;
                    tok.eos_ids.insert(id);
                    if set_primary {
                        tok.eos_id = id;
                    }
                }
                Json::Arr(arr) => {
                    for (idx, item) in arr.iter().enumerate() {
                        if let Some(id) = item.as_usize() {
                            tok.eos_ids.insert(id as u32);
                            if set_primary && idx == 0 {
                                tok.eos_id = id as u32;
                            }
                        }
                    }
                }
                _ => {}
            }
        };

        // Enrich `bos_id`, `eos_ids`, `chat_style`, and Jinja2 `chat_template`!
        if let Ok(cfg_txt) = std::fs::read_to_string(model_dir.join("config.json")) {
            if let Ok(cfg) = Json::parse(&cfg_txt) {
                let tc = cfg.get("text_config").unwrap_or(&cfg);
                if let Some(bos) = tc
                    .get("bos_token_id")
                    .or_else(|| cfg.get("bos_token_id"))
                    .and_then(|x| x.as_usize())
                {
                    tok.bos_id = Some(bos as u32);
                    if let Some(p) = tok.id_to_piece.get(bos) {
                        tok.bos_str = p.clone();
                    }
                }
                // Union EOS IDs from BOTH `text_config` and top-level `config.json` (VLMs put `<|im_end|>` at root and `<|endoftext|>` in `text_config`).
                let mut primary_set = false;
                if let Some(eos_val) = cfg.get("eos_token_id") {
                    add_eos_json(eos_val, true);
                    primary_set = true;
                }
                if let Some(eos_val) = tc.get("eos_token_id") {
                    add_eos_json(eos_val, !primary_set);
                }
                let mtype = cfg
                    .get("model_type")
                    .and_then(|x| x.as_str())
                    .unwrap_or("");
                if mtype.contains("gemma") {
                    tok.chat_style = ChatStyle::Gemma;
                } else if mtype.contains("llama") {
                    tok.chat_style = ChatStyle::Llama4;
                } else if mtype.contains("deepseek") {
                    tok.chat_style = ChatStyle::DeepSeek;
                } else if mtype.contains("qwen") || mtype.contains("glm") {
                    tok.chat_style = ChatStyle::ChatMl;
                }
            }
        }
        // Also union `generation_config.json` EOS IDs (HuggingFace chat turn terminators).
        if let Ok(gen_txt) = std::fs::read_to_string(model_dir.join("generation_config.json")) {
            if let Ok(gen_cfg) = Json::parse(&gen_txt) {
                if let Some(eos_val) = gen_cfg.get("eos_token_id") {
                    add_eos_json(eos_val, false);
                }
            }
        }
        // Load exact Jinja2 chat_template from `chat_template.jinja` or `tokenizer_config.json`!
        let mut tmpl_src: Option<String> = None;
        if let Ok(s) = std::fs::read_to_string(model_dir.join("chat_template.jinja")) {
            if !s.trim().is_empty() {
                tmpl_src = Some(s);
            }
        }
        let extract_tok_str = |v: &Json| -> Option<String> {
            v.as_str()
                .map(|s| s.to_string())
                .or_else(|| v.get("content").and_then(|c| c.as_str()).map(|s| s.to_string()))
        };
        if let Ok(tc_txt) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) {
            if let Ok(tc_j) = Json::parse(&tc_txt) {
                if let Some(eos_s) = tc_j.get("eos_token").and_then(extract_tok_str) {
                    tok.eos_str = eos_s.clone();
                    if let Some(&id) = tok.vocab.get(&eos_s) {
                        tok.eos_ids.insert(id);
                    }
                }
                if let Some(bos_s) = tc_j.get("bos_token").and_then(extract_tok_str) {
                    tok.bos_str = bos_s;
                }
                if tmpl_src.is_none() {
                    if let Some(ct) = tc_j.get("chat_template").and_then(|x| x.as_str()) {
                        tmpl_src = Some(ct.to_string());
                    }
                }
            }
        }
        if let Some(src) = tmpl_src {
            match JinjaTemplate::parse(&src) {
                Ok(parsed) => tok.chat_template = Some(parsed),
                Err(e) => {
                    eprintln!("[semvm] warning: failed to parse chat_template: {}", e);
                    tok.chat_template_error = Some(format!("failed to parse chat_template: {}", e));
                }
            }
        }
        Ok(tok)
    }

    pub fn from_json(json: &Json) -> Result<Self, String> {
        let (mode, add_prefix_space) = detect_mode(json);
        let (byte_encoder, byte_decoder) = build_byte_tables();
        let model = json.get("model").ok_or("missing model in tokenizer.json")?;

        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut unigram_scores: HashMap<String, f32> = HashMap::new();
        let mut max_id = 0usize;

        match model.get("vocab") {
            Some(Json::Obj(vocab_obj)) => {
                for (k, v) in vocab_obj {
                    if let Some(id) = v.as_usize() {
                        if id > max_id {
                            max_id = id;
                        }
                        vocab.insert(k.clone(), id as u32);
                    }
                }
            }
            Some(Json::Arr(vocab_arr)) => {
                // Unigram tokenizer: vocab is `[[piece, score], ...]`
                for (id, item) in vocab_arr.iter().enumerate() {
                    if let Some(pair) = item.as_arr() {
                        if let Some(piece) = pair.first().and_then(|x| x.as_str()) {
                            let score = pair.get(1).and_then(|x| x.as_f64()).unwrap_or(-10.0) as f32;
                            vocab.insert(piece.to_string(), id as u32);
                            unigram_scores.insert(piece.to_string(), score);
                            if id > max_id {
                                max_id = id;
                            }
                        }
                    }
                }
            }
            _ => return Err("missing model.vocab in tokenizer.json".into()),
        }

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        let mut special_ids: HashMap<u32, String> = HashMap::new();
        if let Some(added) = json.get("added_tokens").and_then(|x| x.as_arr()) {
            for item in added {
                if let (Some(content), Some(id)) = (
                    item.get("content").and_then(|x| x.as_str()),
                    item.get("id").and_then(|x| x.as_usize()),
                ) {
                    if id > max_id {
                        max_id = id;
                    }
                    special_tokens.push((content.to_string(), id as u32));
                    special_ids.insert(id as u32, content.to_string());
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let vocab_size = max_id + 1;
        let mut id_to_piece = vec![String::new(); vocab_size];
        let mut id_to_bytes = vec![Vec::new(); vocab_size];

        for (k, &id) in &vocab {
            id_to_piece[id as usize] = k.clone();
            id_to_bytes[id as usize] = decode_piece_bytes(k, mode, &byte_decoder);
        }
        for (content, id) in &special_tokens {
            vocab.insert(content.clone(), *id);
            id_to_piece[*id as usize] = content.clone();
            id_to_bytes[*id as usize] = content.as_bytes().to_vec();
        }

        let mut merges = HashMap::new();
        if let Some(merges_arr) = model.get("merges").and_then(|x| x.as_arr()) {
            merges.reserve(merges_arr.len());
            for (rank, entry) in merges_arr.iter().enumerate() {
                match entry {
                    Json::Str(s) => {
                        if let Some((a, b)) = s.split_once(' ') {
                            merges.insert((a.to_string(), b.to_string()), rank as u32);
                        }
                    }
                    Json::Arr(pair) if pair.len() == 2 => {
                        if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                            merges.insert((a.to_string(), b.to_string()), rank as u32);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut eos_ids = HashSet::new();
        for tok in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|eot_id|>",
            "<|eot|>",
            "<|eom_id|>",
            "<|eom|>",
            "<end_of_turn>",
            "</s>",
            "<eos>",
            "<｜end▁of▁sentence｜>",
        ] {
            if let Some(&id) = vocab.get(tok) {
                eos_ids.insert(id);
            }
        }
        let eos_id = vocab
            .get("<|im_end|>")
            .or_else(|| vocab.get("<|eot|>"))
            .or_else(|| vocab.get("<|eot_id|>"))
            .or_else(|| vocab.get("<end_of_turn>"))
            .or_else(|| vocab.get("</s>"))
            .or_else(|| vocab.get("<|end_of_text|>"))
            .or_else(|| vocab.get("<|endoftext|>"))
            .copied()
            .unwrap_or(0);
        eos_ids.insert(eos_id);

        let bos_id = vocab
            .get("<|begin_of_text|>")
            .or_else(|| vocab.get("<bos>"))
            .or_else(|| vocab.get("<s>"))
            .copied();

        let bos_str = bos_id
            .and_then(|id| id_to_piece.get(id as usize).cloned())
            .unwrap_or_default();
        let eos_str = id_to_piece.get(eos_id as usize).cloned().unwrap_or_default();

        let chat_style = if vocab.contains_key("<|im_start|>") {
            ChatStyle::ChatMl
        } else if vocab.contains_key("<|start_header_id|>") {
            ChatStyle::Llama4
        } else if vocab.contains_key("<start_of_turn>") {
            ChatStyle::Gemma
        } else if vocab.contains_key("<｜User｜>") {
            ChatStyle::DeepSeek
        } else {
            ChatStyle::Raw
        };

        Ok(Self {
            mode,
            chat_style,
            vocab,
            unigram_scores,
            id_to_piece,
            id_to_bytes,
            merges,
            special_tokens,
            special_ids,
            byte_encoder,
            byte_decoder,
            add_prefix_space,
            bos_id,
            eos_id,
            eos_ids,
            bos_str,
            eos_str,
            chat_template: None,
            chat_template_error: None,
            vocab_size,
        })
    }

    pub fn has_token(&self, tok: &str) -> bool {
        self.vocab.contains_key(tok)
    }

    pub fn token_id_exact(&self, tok: &str) -> Option<u32> {
        self.vocab.get(tok).copied()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len().saturating_mul(4).min(1 << 20));
        for &id in ids {
            let idx = id as usize;
            if idx >= self.id_to_bytes.len() {
                continue;
            }
            if skip_special && self.special_ids.contains_key(&id) {
                continue;
            }
            bytes.extend_from_slice(&self.id_to_bytes[idx]);
        }
        let s = String::from_utf8_lossy(&bytes).into_owned();
        if self.mode != TokenizerMode::ByteLevelBpe && self.add_prefix_space && s.starts_with(' ') {
            s[1..].to_string()
        } else {
            s
        }
    }

    #[allow(dead_code)]
    pub fn decode_token(&self, id: u32) -> String {
        let idx = id as usize;
        if idx >= self.id_to_bytes.len() {
            return String::new();
        }
        String::from_utf8_lossy(&self.id_to_bytes[idx]).into_owned()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special_ids.contains_key(&id)
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        let idx = id as usize;
        if idx < self.id_to_bytes.len() {
            &self.id_to_bytes[idx]
        } else {
            &[]
        }
    }

    /// Encode text with special-token splitting + automatic ByteLevel BPE / Metaspace BPE / Unigram!
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        let len = text.len();

        while pos < len {
            let mut matched_special: Option<(usize, u32)> = None;
            let rest = &text[pos..];
            if matches!(text.as_bytes()[pos], b'<' | b'[') {
                for (tok, id) in &self.special_tokens {
                    if rest.starts_with(tok.as_str()) {
                        matched_special = Some((tok.len(), *id));
                        break;
                    }
                }
            }
            if let Some((slen, sid)) = matched_special {
                out.push(sid);
                pos += slen;
                continue;
            }

            let mut chunk_end = len;
            let mut scan = pos;
            while scan < len {
                let b = text.as_bytes()[scan];
                if (b == b'<' || b == b'[')
                    && self
                        .special_tokens
                        .iter()
                        .any(|(t, _)| text[scan..].starts_with(t.as_str()))
                {
                    chunk_end = scan;
                    break;
                }
                scan += text[scan..].chars().next().unwrap().len_utf8();
            }
            if chunk_end == pos {
                chunk_end = pos + text[pos..].chars().next().unwrap().len_utf8();
            }

            let normal = &text[pos..chunk_end];
            match self.mode {
                TokenizerMode::ByteLevelBpe => {
                    for piece in byte_bpe_pretokenize(normal) {
                        self.bpe_encode_byte_piece(piece, &mut out);
                    }
                }
                TokenizerMode::MetaspaceBpe => {
                    let normalized = if self.add_prefix_space && pos == 0 {
                        format!("\u{2581}{}", normal.replace(' ', "\u{2581}"))
                    } else {
                        normal.replace(' ', "\u{2581}")
                    };
                    self.bpe_encode_char_piece(&normalized, &mut out);
                }
                TokenizerMode::Unigram => {
                    let normalized = if self.add_prefix_space && pos == 0 {
                        format!("\u{2581}{}", normal.replace(' ', "\u{2581}"))
                    } else {
                        normal.replace(' ', "\u{2581}")
                    };
                    self.unigram_encode_viterbi(&normalized, &mut out);
                }
            }
            pos = chunk_end;
        }
        out
    }

    /// Apply exact model `chat_template` (via native Jinja2 AST evaluator) if available.
    /// Propagates Jinja template errors (e.g. `raise_exception(...)` or syntax/filter errors)
    /// instead of silently masking them; falls back to family formatting ONLY when no template exists (JIN-03).
    pub fn apply_chat_template(
        &self,
        messages: &[Json],
        tools: Option<&[Json]>,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Result<String, String> {
        if let Some(ref err) = self.chat_template_error {
            return Err(err.clone());
        }
        if let Some(ref tmpl) = self.chat_template {
            return tmpl.render_chat(
                messages,
                tools,
                &self.bos_str,
                &self.eos_str,
                add_generation_prompt,
                enable_thinking,
            );
        }
        // Fallback: family-aware concatenation (only when model defines no Jinja2 chat_template)
        let mut sys = String::new();
        let mut turns: Vec<(String, String)> = Vec::new();
        for m in messages {
            let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("user");
            let content = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
            if role == "system" {
                if !sys.is_empty() { sys.push('\n'); }
                sys.push_str(content);
            } else {
                turns.push((role.to_string(), content.to_string()));
            }
        }
        if let Some(t_arr) = tools {
            if !t_arr.is_empty() {
                if !sys.is_empty() { sys.push_str("\n\n"); }
                sys.push_str("# Tools\n<tools>\n");
                for t in t_arr {
                    sys.push_str(&crate::jinja::Val::from_json(t).to_json_string());
                    sys.push('\n');
                }
                sys.push_str("</tools>");
            }
        }
        let dt = !enable_thinking && self.has_token("<think>");
        if turns.len() == 1 && turns[0].0 == "user" {
            return Ok(self.format_chat(
                if sys.is_empty() { "You are a helpful assistant." } else { &sys },
                &turns[0].1,
                dt,
            ));
        }
        let mut out = String::new();
        if !sys.is_empty() {
            out.push_str(&format!("<|im_start|>system\n{}<|im_end|>\n", sys));
        }
        for (role, content) in turns {
            out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
        }
        if add_generation_prompt {
            out.push_str("<|im_start|>assistant\n");
            if dt {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        Ok(out)
    }

    /// Family-aware chat prompt formatting (auto-selected from model/tokenizer!).
    pub fn format_chat(&self, system: &str, user: &str, disable_thinking: bool) -> String {
        match self.chat_style {
            ChatStyle::ChatMl => {
                let mut s = format!(
                    "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                    system, user
                );
                if disable_thinking {
                    s.push_str("<think>\n\n</think>\n\n");
                }
                s
            }
            ChatStyle::Llama4 => format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                system, user
            ),
            ChatStyle::Gemma => format!(
                "<bos><start_of_turn>user\n{}\n\n{}<end_of_turn>\n<start_of_turn>model\n",
                system, user
            ),
            ChatStyle::DeepSeek => format!(
                "{}\n<｜User｜>{}<｜Assistant｜>",
                system, user
            ),
            ChatStyle::Raw => format!("{}\n\n{}\n", system, user),
        }
    }

    pub fn build_trie(&self, model_vocab_size: usize) -> TokenTrie {
        let total = model_vocab_size.max(self.vocab_size);
        // vocab_size comes from parsed tokenizer data: never preallocate
        // or index beyond the byte table we actually loaded.
        let n_ids = self.vocab_size.min(self.id_to_bytes.len());
        let mut pairs: Vec<(&[u8], u32)> = Vec::with_capacity(n_ids);
        for id in 0..n_ids {
            if self.special_ids.contains_key(&(id as u32)) {
                continue;
            }
            let b = &self.id_to_bytes[id];
            if !b.is_empty() {
                pairs.push((b.as_slice(), id as u32));
            }
        }
        TokenTrie::build(total, self.eos_id, &pairs)
    }

    fn run_bpe_merges(&self, mut syms: Vec<String>) -> Vec<String> {
        if syms.len() <= 1 {
            return syms;
        }
        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx: Option<usize> = None;
            for i in 0..syms.len() - 1 {
                let key = (syms[i].clone(), syms[i + 1].clone());
                if let Some(&rank) = self.merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else { break };
            let first = syms[idx].clone();
            let second = syms[idx + 1].clone();
            let mut merged = String::with_capacity(first.len() + second.len());
            merged.push_str(&first);
            merged.push_str(&second);

            let mut next_syms = Vec::with_capacity(syms.len());
            let mut i = 0usize;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == first && syms[i + 1] == second {
                    next_syms.push(merged.clone());
                    i += 2;
                } else {
                    next_syms.push(syms[i].clone());
                    i += 1;
                }
            }
            syms = next_syms;
            if syms.len() == 1 {
                break;
            }
        }
        syms
    }

    fn bpe_encode_byte_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let syms: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_encoder[b as usize].to_string())
            .collect();
        for s in self.run_bpe_merges(syms) {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                for ch in s.chars() {
                    if let Some(&id) = self.vocab.get(&ch.to_string()) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn bpe_encode_char_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let syms: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        for s in self.run_bpe_merges(syms) {
            if let Some(&id) = self.vocab.get(&s) {
                out.push(id);
            } else {
                // `<0xHH>` SentencePiece byte fallback!
                for &b in s.as_bytes() {
                    let hex_tok = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.vocab.get(&hex_tok) {
                        out.push(id);
                    }
                }
            }
        }
    }

    fn unigram_encode_viterbi(&self, text: &str, out: &mut Vec<u32>) {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let n = chars.len();
        if n == 0 {
            return;
        }
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut best_prev = vec![(0usize, None::<u32>); n + 1];
        best_score[0] = 0.0;

        for i in 0..n {
            if !best_score[i].is_finite() {
                continue;
            }
            let start_b = chars[i].0;
            let max_end = (i + 32).min(n);
            let mut matched_any = false;
            for j in (i + 1)..=max_end {
                let end_b = if j < n { chars[j].0 } else { text.len() };
                let sub = &text[start_b..end_b];
                if let Some(&id) = self.vocab.get(sub) {
                    let sc = self.unigram_scores.get(sub).copied().unwrap_or(-10.0);
                    if best_score[i] + sc > best_score[j] {
                        best_score[j] = best_score[i] + sc;
                        best_prev[j] = (i, Some(id));
                    }
                    matched_any = true;
                }
            }
            if !matched_any {
                // Byte-fallback single character step
                let j = i + 1;
                if best_score[i] - 50.0 > best_score[j] {
                    best_score[j] = best_score[i] - 50.0;
                    best_prev[j] = (i, None);
                }
            }
        }

        let mut rev: Vec<u32> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let (prev, maybe_id) = best_prev[cur];
            if let Some(id) = maybe_id {
                rev.push(id);
            } else {
                let sb = chars[prev].0;
                let eb = if cur < n { chars[cur].0 } else { text.len() };
                for &b in text[sb..eb].as_bytes().iter().rev() {
                    let hex_tok = format!("<0x{:02X}>", b);
                    if let Some(&id) = self.vocab.get(&hex_tok) {
                        rev.push(id);
                    }
                }
            }
            cur = prev;
        }
        rev.reverse();
        out.extend(rev);
    }
}

/// Exact zero-dependency byte-level BPE pre-tokenizer scanner (GPT-4 / Tiktoken / Llama-3+ / Qwen).
fn byte_bpe_pretokenize(s: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;

    #[inline]
    fn is_letter(c: char) -> bool {
        c.is_alphabetic()
    }
    #[inline]
    fn is_number(c: char) -> bool {
        c.is_numeric()
    }
    #[inline]
    fn is_newline(c: char) -> bool {
        c == '\r' || c == '\n'
    }
    #[inline]
    fn is_ws(c: char) -> bool {
        c.is_whitespace()
    }
    #[inline]
    fn slice_range<'a>(s: &'a str, chars: &[(usize, char)], a: usize, b: usize) -> &'a str {
        let start = chars[a].0;
        let end = if b < chars.len() { chars[b].0 } else { s.len() };
        &s[start..end]
    }

    while i < n {
        let c = chars[i].1;
        if c == '\'' && i + 1 < n {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                out.push(slice_range(s, &chars, i, i + 2));
                i += 2;
                continue;
            }
            if i + 2 < n {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e')
                    || (c1 == 'v' && c2 == 'e')
                    || (c1 == 'l' && c2 == 'l')
                {
                    out.push(slice_range(s, &chars, i, i + 3));
                    i += 3;
                    continue;
                }
            }
        }
        if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(slice_range(s, &chars, i, j));
            i = j;
            continue;
        }
        if !is_newline(c) && !is_number(c) && i + 1 < n && is_letter(chars[i + 1].1) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(slice_range(s, &chars, i, j));
            i = j;
            continue;
        }
        if is_number(c) {
            out.push(slice_range(s, &chars, i, i + 1));
            i += 1;
            continue;
        }
        let is_punct = |ch: char| !is_ws(ch) && !is_letter(ch) && !is_number(ch);
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && is_newline(chars[j].1) {
                j += 1;
            }
            out.push(slice_range(s, &chars, i, j));
            i = j;
            continue;
        }
        if is_ws(c) {
            let mut ws_end = i;
            let mut last_nl: Option<usize> = None;
            while ws_end < n && is_ws(chars[ws_end].1) {
                if is_newline(chars[ws_end].1) {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl_idx) = last_nl {
                let mut j = nl_idx + 1;
                while j < ws_end && is_newline(chars[j].1) {
                    j += 1;
                }
                out.push(slice_range(s, &chars, i, j));
                i = j;
                continue;
            }
            if ws_end < n && ws_end > i + 1 {
                out.push(slice_range(s, &chars, i, ws_end - 1));
                i = ws_end - 1;
                continue;
            }
            out.push(slice_range(s, &chars, i, ws_end));
            i = ws_end;
            continue;
        }
        out.push(slice_range(s, &chars, i, i + 1));
        i += 1;
    }
    out
}
