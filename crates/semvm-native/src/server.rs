//! Native Zero-Dependency OpenAI + Ollama Compatible HTTP Chat Server (`semvm-native serve`).
//!
//! Endpoints:
//!   - `GET  /health`               — Live GPU/RAM/KV-cache telemetry
//!   - `GET  /v1/models`            — OpenAI model listing
//!   - `GET  /api/tags`             — Ollama model listing
//!   - `POST /v1/chat/completions`  — OpenAI Chat API (SSE streaming `text/event-stream` & non-streaming)
//!   - `POST /v1/completions`       — OpenAI Completions API
//!   - `POST /api/chat`             — Ollama Chat API (NDJSON streaming & non-streaming)
//!   - `POST /api/generate`         — Ollama Generate API (NDJSON streaming & non-streaming)
//!
//! Advanced features matching `mlx_lm.server` & `ollama`:
//!   - Configurable context window (`--ctx-size N`, per-request `num_ctx`)
//!   - Automatic **Prefix KV-Cache Reuse** across multi-turn chats with exact committed-KV tracking
//!   - Streaming UTF-8 multibyte accumulator + Stop-Sequence holdback buffer (HTTP-01, HTTP-02)
//!   - Strict JSON-Schema OpenAI Tool-Calling validation + SemVM Layer 3 constrained decoding (SSE & JSON)
//!   - 100% model-agnostic via `UniversalEngine` (Safetensors MLX mixed-precision, native GGUF, Dense, MoE, and Hybrid Linear-Attention)!

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use semvm_core::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
use semvm_core::trie::TokenTrie;

use crate::json::Json;
use crate::metal::process_rss_bytes;
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::BpeTokenizer;
use crate::universal::{KvCacheMode, ToolGenStatus, UniversalEngine, UniversalOptions};

pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub ctx_size: usize,
    pub kv_mode: KvCacheMode,
    pub profile: String,
    pub ram_budget_gb: Option<f64>,
    pub sparse_alpha: f32,
    pub use_spectral: bool,
}

struct ServerState {
    model_name: String,
    model_type: String,
    ctx_size: usize,
    tok: BpeTokenizer,
    trie: Option<TokenTrie>,
    engine: UniversalEngine,
    cached_tokens: Vec<u32>,
    total_requests: u64,
    total_gen_tokens: u64,
}

/// Streaming UTF-8 byte accumulator + stop-sequence holdback buffer (HTTP-01, HTTP-02).
/// Guarantees:
/// - Never splits multibyte UTF-8 characters across BPE tokens into `\u{FFFD}`
/// - Never emits stop-sequence bytes in streaming chunks or non-streaming text
/// - Stops at the earliest occurrence of any stop string, even if embedded mid-token
pub(crate) struct StreamEmitter {
    pending_bytes: Vec<u8>,
    pending_text: String,
    stops: Vec<String>,
    max_stop_len: usize,
    strip_first_space: bool,
    seen_any_text: bool,
}

impl StreamEmitter {
    pub(crate) fn new(stops: Vec<String>, strip_first_space: bool) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            pending_bytes: Vec::new(),
            pending_text: String::new(),
            stops,
            max_stop_len,
            strip_first_space,
            seen_any_text: false,
        }
    }

    fn drain_valid_utf8(&mut self, flush_incomplete: bool) {
        while !self.pending_bytes.is_empty() {
            match std::str::from_utf8(&self.pending_bytes) {
                Ok(s) => {
                    let owned = s.to_string();
                    self.pending_bytes.clear();
                    self.push_text_piece(&owned);
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        let owned = std::str::from_utf8(&self.pending_bytes[..valid])
                            .unwrap()
                            .to_string();
                        self.pending_bytes.drain(..valid);
                        self.push_text_piece(&owned);
                        continue;
                    }
                    if let Some(err_len) = e.error_len() {
                        self.pending_bytes.drain(..err_len);
                        self.push_text_piece("\u{FFFD}");
                    } else if flush_incomplete {
                        self.pending_bytes.clear();
                        self.push_text_piece("\u{FFFD}");
                    } else {
                        // Incomplete multi-byte UTF-8 sequence at end of token: wait for next token!
                        break;
                    }
                }
            }
        }
    }

    fn push_text_piece(&mut self, piece: &str) {
        if piece.is_empty() {
            return;
        }
        if !self.seen_any_text {
            self.seen_any_text = true;
            if self.strip_first_space && piece.starts_with(' ') {
                self.pending_text.push_str(&piece[1..]);
                return;
            }
        }
        self.pending_text.push_str(piece);
    }

    /// Push raw token bytes; returns `(safe_delta_to_emit, hit_stop)`.
    pub(crate) fn push_bytes(&mut self, bytes: &[u8]) -> (String, bool) {
        self.pending_bytes.extend_from_slice(bytes);
        self.drain_valid_utf8(false);

        if !self.stops.is_empty() {
            let mut earliest: Option<usize> = None;
            for st in &self.stops {
                if let Some(idx) = self.pending_text.find(st.as_str()) {
                    earliest = Some(match earliest {
                        Some(cur) => cur.min(idx),
                        None => idx,
                    });
                }
            }
            if let Some(cut) = earliest {
                let out = self.pending_text[..cut].to_string();
                self.pending_text.clear();
                self.pending_bytes.clear();
                return (out, true);
            }
        }

        if self.max_stop_len <= 1 {
            return (std::mem::take(&mut self.pending_text), false);
        }
        let hold = self.max_stop_len - 1;
        if self.pending_text.len() <= hold {
            return (String::new(), false);
        }
        let mut split = self.pending_text.len() - hold;
        while split > 0 && !self.pending_text.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            return (String::new(), false);
        }
        let emit = self.pending_text[..split].to_string();
        self.pending_text.drain(..split);
        (emit, false)
    }

    /// Flush remaining buffered text on EOS or max_tokens.
    pub(crate) fn finish(&mut self) -> String {
        self.drain_valid_utf8(true);
        if !self.stops.is_empty() {
            let mut earliest: Option<usize> = None;
            for st in &self.stops {
                if let Some(idx) = self.pending_text.find(st.as_str()) {
                    earliest = Some(match earliest {
                        Some(cur) => cur.min(idx),
                        None => idx,
                    });
                }
            }
            if let Some(cut) = earliest {
                let out = self.pending_text[..cut].to_string();
                self.pending_text.clear();
                return out;
            }
        }
        std::mem::take(&mut self.pending_text)
    }
}

/// Strictly validate and compile OpenAI `tools` JSON-Schema definitions into `ToolSpec`s (TOOL-04).
/// Uses a strict POSITIVE ALLOWLIST of supported schema keywords on both `parameters` and each
/// property, rejects contradictory `type` vs `enum` (e.g. `type: integer` + `enum: ["wrong"]`),
/// rejects unsupported constraints (`minProperties`, `minimum`, `pattern`, etc.), and verifies
/// `required ⊆ properties` + forced function name existence.
pub(crate) fn parse_tool_specs(tools_json: &[Json], force_name: Option<&str>) -> Result<Vec<ToolSpec>, String> {
    const ALLOWED_PARAMS_KEYS: &[&str] = &[
        "type",
        "properties",
        "required",
        "additionalProperties",
        "description",
        "title",
        "$schema",
    ];
    const ALLOWED_PROP_KEYS: &[&str] = &["type", "description", "title", "enum", "default"];

    let mut specs = Vec::new();
    let mut seen_names = std::collections::HashSet::new();
    for (idx, item) in tools_json.iter().enumerate() {
        let f = item.get("function").unwrap_or(item);
        let name = f
            .get("name")
            .and_then(|x| x.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("tools[{}]: missing non-empty function.name", idx))?;
        if !seen_names.insert(name.to_string()) {
            return Err(format!("duplicate tool name '{}'", name));
        }
        if let Some(req_name) = force_name {
            if name != req_name {
                continue;
            }
        }

        let mut required_set = std::collections::HashSet::new();
        if let Some(params_val) = f.get("parameters") {
            let params_obj = params_val
                .as_obj()
                .ok_or_else(|| format!("tool '{}': parameters must be a JSON object", name))?;
            for (pk, pv) in params_obj {
                if !ALLOWED_PARAMS_KEYS.contains(&pk.as_str()) {
                    return Err(format!(
                        "tool '{}': unsupported parameters schema keyword '{}'",
                        name, pk
                    ));
                }
                if pk == "type" && pv.as_str() != Some("object") {
                    return Err(format!(
                        "tool '{}': parameters.type must be 'object'",
                        name
                    ));
                }
            }
            if let Some(req_val) = params_obj.get("required") {
                let req_arr = req_val
                    .as_arr()
                    .ok_or_else(|| format!("tool '{}': parameters.required must be an array", name))?;
                for r in req_arr {
                    let rs = r
                        .as_str()
                        .ok_or_else(|| format!("tool '{}': required entries must be strings", name))?;
                    required_set.insert(rs.to_string());
                }
            }
        }

        let mut params = Vec::new();
        let mut prop_names = std::collections::HashSet::new();
        if let Some(props_val) = f.get("parameters").and_then(|p| p.get("properties")) {
            let props = props_val
                .as_obj()
                .ok_or_else(|| format!("tool '{}': parameters.properties must be an object", name))?;
            for (k, pv) in props {
                let pobj = pv
                    .as_obj()
                    .ok_or_else(|| format!("tool '{}': property '{}' schema must be an object", name, k))?;
                for (pk, _) in pobj {
                    if !ALLOWED_PROP_KEYS.contains(&pk.as_str()) {
                        return Err(format!(
                            "tool '{}': property '{}' uses unsupported JSON-Schema keyword '{}'",
                            name, k, pk
                        ));
                    }
                }
                prop_names.insert(k.clone());
                let explicit_ty = pobj.get("type").map(|v| {
                    v.as_str().ok_or_else(|| {
                        format!("tool '{}': property '{}' type must be a string", name, k)
                    })
                }).transpose()?;

                let ptype = if let Some(en_val) = pobj.get("enum") {
                    if let Some(ty) = explicit_ty {
                        if ty != "string" {
                            return Err(format!(
                                "tool '{}': property '{}' enum only supports type 'string', got '{}'",
                                name, k, ty
                            ));
                        }
                    }
                    let en = en_val
                        .as_arr()
                        .ok_or_else(|| format!("tool '{}': property '{}' enum must be an array", name, k))?;
                    if en.is_empty() {
                        return Err(format!("tool '{}': property '{}' enum must not be empty", name, k));
                    }
                    let mut vals = Vec::with_capacity(en.len());
                    for item in en {
                        let s = item.as_str().ok_or_else(|| {
                            format!(
                                "tool '{}': property '{}' enum only supports string values",
                                name, k
                            )
                        })?;
                        vals.push(s.to_string());
                    }
                    ParamType::Enum(vals)
                } else {
                    let ty = explicit_ty.ok_or_else(|| {
                        format!("tool '{}': property '{}' missing string 'type'", name, k)
                    })?;
                    match ty {
                        "string" => ParamType::String,
                        "integer" => ParamType::Integer,
                        "number" => ParamType::Number,
                        "boolean" => ParamType::Boolean,
                        other => {
                            return Err(format!(
                                "tool '{}': property '{}' has unsupported schema type '{}' (supported: string, integer, number, boolean, string enum)",
                                name, k, other
                            ));
                        }
                    }
                };
                params.push(ToolParam {
                    name: k.clone(),
                    ptype,
                    required: required_set.contains(k),
                });
            }
        }
        for req in &required_set {
            if !prop_names.contains(req) {
                return Err(format!(
                    "tool '{}': required property '{}' is not defined in parameters.properties",
                    name, req
                ));
            }
        }
        specs.push(ToolSpec {
            name: name.to_string(),
            params,
        });
    }
    if let Some(req_name) = force_name {
        if specs.is_empty() {
            return Err(format!("tool_choice requested unknown function '{}'", req_name));
        }
    }
    if specs.is_empty() {
        return Err("tools array is empty".into());
    }
    Ok(specs)
}

/// Final post-generation validation of `(fn_name, args_json)` against compiled `ToolSpec`s (TOOL-04).
pub(crate) fn validate_tool_call_args(
    specs: &[ToolSpec],
    fn_name: &str,
    args_json_str: &str,
) -> Result<(), String> {
    let spec = specs
        .iter()
        .find(|s| s.name == fn_name)
        .ok_or_else(|| format!("generated unknown tool '{}'", fn_name))?;
    let parsed = Json::parse(args_json_str)?;
    let obj = parsed
        .as_obj()
        .ok_or_else(|| "tool arguments must be a JSON object".to_string())?;
    for (k, v) in obj {
        let param = spec
            .params
            .iter()
            .find(|p| p.name == *k)
            .ok_or_else(|| format!("unexpected undeclared argument '{}'", k))?;
        let ok = match &param.ptype {
            ParamType::String => matches!(v, Json::Str(_)),
            ParamType::Integer => match v {
                Json::Int(_) => true,
                Json::BigNum(s) => !s.contains('.') && !s.contains('e') && !s.contains('E'),
                _ => false,
            },
            ParamType::Number => matches!(v, Json::Int(_) | Json::Num(_) | Json::BigNum(_)),
            ParamType::Boolean => matches!(v, Json::Bool(_)),
            ParamType::Enum(vals) => v.as_str().map(|s| vals.iter().any(|e| e == s)).unwrap_or(false),
        };
        if !ok {
            return Err(format!("argument '{}' failed final schema type check", k));
        }
    }
    for p in &spec.params {
        if p.required && !obj.contains_key(&p.name) {
            return Err(format!("missing required argument '{}'", p.name));
        }
    }
    Ok(())
}

pub(crate) fn extract_tool_call_json(raw: &str) -> Option<(String, String)> {
    let inner = if let Some(s) = raw.find("<tool_call>") {
        let rest = &raw[s + 11..];
        let end = rest.find("</tool_call>").unwrap_or(rest.len());
        rest[..end].trim()
    } else {
        raw.trim()
    };
    let parsed = Json::parse(inner).ok()?;
    let name = parsed.get("name")?.as_str()?.to_string();
    let args_val = parsed.get("arguments")?;
    let args_str = crate::jinja::Val::from_json(args_val).to_json_string();
    Some((name, args_str))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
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

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_sampling(body: &Json) -> (SamplingParams, usize, Vec<String>, bool, bool) {
    let opts = body.get("options");
    let get_num = |k: &str, alt: &str| -> Option<f64> {
        body.get(k)
            .and_then(|x| x.as_f64())
            .or_else(|| opts.and_then(|o| o.get(k)).and_then(|x| x.as_f64()))
            .or_else(|| opts.and_then(|o| o.get(alt)).and_then(|x| x.as_f64()))
    };
    let temperature = get_num("temperature", "temperature").unwrap_or(0.7) as f32;
    let top_p = get_num("top_p", "top_p").unwrap_or(0.9) as f32;
    let top_k = get_num("top_k", "top_k").unwrap_or(40.0) as usize;
    let min_p = get_num("min_p", "min_p").unwrap_or(0.05) as f32;
    let repeat_penalty = get_num("repeat_penalty", "repetition_penalty").unwrap_or(1.05) as f32;
    let seed = get_num("seed", "seed").unwrap_or(42.0) as u64;
    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(|x| x.as_usize())
        .or_else(|| opts.and_then(|o| o.get("num_predict")).and_then(|x| x.as_usize()))
        .unwrap_or(512);
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let disable_thinking = body
        .get("disable_thinking")
        .or_else(|| body.get("enable_thinking").map(|_| &Json::Null))
        .and_then(|x| x.as_bool())
        .unwrap_or_else(|| {
            body.get("enable_thinking")
                .and_then(|x| x.as_bool())
                .map(|b| !b)
                .unwrap_or(true)
        });

    let mut stops = Vec::new();
    if let Some(st) = body.get("stop").or_else(|| opts.and_then(|o| o.get("stop"))) {
        match st {
            Json::Str(s) => stops.push(s.clone()),
            Json::Arr(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        stops.push(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    (
        SamplingParams {
            temperature,
            top_p,
            top_k,
            min_p,
            repeat_penalty,
            repeat_last_n: 64,
            seed,
        },
        max_tokens,
        stops,
        stream,
        disable_thinking,
    )
}

fn format_messages(
    tok: &BpeTokenizer,
    messages: &[Json],
    tools: Option<&[Json]>,
    disable_thinking: bool,
) -> Result<String, String> {
    tok.apply_chat_template(messages, tools, true, !disable_thinking)
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        status,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), String> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|e| e.to_string())?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|e| e.to_string())?;
    if n == 0 {
        return Err("empty request".into());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".into());
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, String::from_utf8_lossy(&body).into_owned()))
}

fn handle_generate_request(
    state: &mut ServerState,
    stream: &mut TcpStream,
    path: &str,
    body_str: &str,
) {
    let body = match Json::parse(body_str) {
        Ok(j) => j,
        Err(e) => {
            write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };

    let (sp, max_tokens, stops, is_stream, disable_thinking) = parse_sampling(&body);
    let is_ollama = path.starts_with("/api/");
    let is_chat = path.contains("chat");
    let tools_arr = body.get("tools").and_then(|x| x.as_arr());
    let mut force_tool_vm = false;
    let mut forced_fn_name: Option<String> = None;
    if let Some(tc) = body.get("tool_choice") {
        match tc {
            Json::Str(s) if s == "required" => force_tool_vm = true,
            Json::Str(s) if s == "auto" || s == "none" => {}
            Json::Obj(_) => {
                let tc_type = tc.get("type").and_then(|x| x.as_str());
                let fname = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.is_empty());
                if tc_type != Some("function") || fname.is_none() {
                    write_http_json(
                        stream,
                        "400 Bad Request",
                        "{\"error\":\"tool_choice object requires type='function' and non-empty function.name\"}",
                    );
                    return;
                }
                force_tool_vm = true;
                forced_fn_name = fname.map(|s| s.to_string());
            }
            _ => {
                write_http_json(
                    stream,
                    "400 Bad Request",
                    "{\"error\":\"invalid tool_choice (expected 'auto', 'none', 'required', or {type:'function', function:{name:...}})\"}",
                );
                return;
            }
        }
    }

    // Validate tool schemas & forced tool name BEFORE prefill so invalid requests return HTTP 400 (TOOL-04)!
    let validated_tool_specs: Option<Vec<ToolSpec>> = if force_tool_vm && !is_ollama && is_chat {
        let Some(t_arr) = tools_arr else {
            write_http_json(
                stream,
                "400 Bad Request",
                "{\"error\":\"tool_choice requires a non-empty tools array\"}",
            );
            return;
        };
        match parse_tool_specs(t_arr, forced_fn_name.as_deref()) {
            Ok(specs) => Some(specs),
            Err(e) => {
                write_http_json(
                    stream,
                    "400 Bad Request",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                );
                return;
            }
        }
    } else {
        None
    };

    let prompt = if is_chat {
        if let Some(msgs) = body.get("messages").and_then(|x| x.as_arr()) {
            match format_messages(&state.tok, msgs, tools_arr, disable_thinking) {
                Ok(p) => p,
                Err(e) => {
                    write_http_json(
                        stream,
                        "400 Bad Request",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
                    );
                    return;
                }
            }
        } else {
            write_http_json(stream, "400 Bad Request", "{\"error\":\"missing messages array\"}");
            return;
        }
    } else {
        body.get("prompt")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string()
    };

    let mut prompt_ids = state.tok.encode(&prompt);
    // Respect context window cleanly (keep most recent tokens if prompt exceeds ctx_size)
    let avail_ctx = state.ctx_size.saturating_sub(16).max(32);
    if prompt_ids.len() > avail_ctx {
        prompt_ids = prompt_ids[prompt_ids.len() - avail_ctx..].to_vec();
    }

    // Automatic Prefix KV-Cache Reuse with strict causality & ring-residency verification (KV-02, KV-03, RHT-01)!
    let t_req = Instant::now();
    let mut lcp = 0usize;
    if !state.engine.has_recurrent_layers() && !state.cached_tokens.is_empty() {
        while lcp < prompt_ids.len().saturating_sub(1)
            && lcp < state.cached_tokens.len()
            && prompt_ids[lcp] == state.cached_tokens[lcp]
        {
            lcp += 1;
        }
    }
    if !state.engine.can_rewind_to(lcp) {
        lcp = 0;
    }
    if let Err(e) = state.engine.kv_rewind(lcp) {
        state.engine.reset_state();
        state.cached_tokens.clear();
        write_http_json(
            stream,
            "500 Internal Server Error",
            &format!("{{\"error\":\"{}\"}}", json_escape(&e)),
        );
        return;
    }
    let to_prefill = &prompt_ids[lcp..];
    let t_pf = Instant::now();
    if let Err(e) = state.engine.prefill(to_prefill) {
        state.engine.reset_state();
        state.cached_tokens.clear();
        write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
        return;
    }
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    let mut history = prompt_ids.clone();
    let mut committed_tokens = prompt_ids.clone();
    let mut sampler = Sampler::new(sp);
    let req_id = format!("chatcmpl-semvm-{}", state.total_requests + 1);
    let created = unix_ts();
    let model_name = state.model_name.clone();
    let max_gen = max_tokens.min(state.ctx_size.saturating_sub(prompt_ids.len()).max(1));

    // Layer 3 SemVM Constrained OpenAI Tool-Calling Path (TOOL-05, TOOL-06)
    if let Some(specs) = validated_tool_specs {
        if state.trie.is_none() {
            state.trie = Some(state.tok.build_trie(state.engine.spec.vocab_size));
        }
        let trie = state.trie.as_ref().unwrap();
        let use_xml = state.tok.has_token("<tool_call>");
        let (open_tag, close_tag) = if use_xml {
            ("<tool_call>\n", "\n</tool_call>")
        } else {
            ("", "")
        };
        let vm = ToolCallVM::new(specs.clone(), open_tag, close_tag);
        let t_dec = Instant::now();
        match state.engine.generate_tool_call(vm, trie, max_gen) {
            Ok(outcome) => {
                let dec_s = t_dec.elapsed().as_secs_f64();
                let gen_ids = outcome.tokens;
                let backtracks = outcome.backtracks;
                if outcome.kv_corrupted || outcome.status != ToolGenStatus::Complete {
                    state.engine.reset_state();
                    state.cached_tokens.clear();
                    let err_msg = match outcome.status {
                        ToolGenStatus::BudgetExhausted => {
                            format!("constrained tool call did not complete within max_tokens={}", max_gen)
                        }
                        _ => "constrained tool call generation failed to satisfy schema".into(),
                    };
                    write_http_json(
                        stream,
                        "422 Unprocessable Entity",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&err_msg)),
                    );
                    return;
                }
                let raw_text = state.tok.decode(&gen_ids, false);
                let Some((fn_name, fn_args)) = extract_tool_call_json(&raw_text) else {
                    state.engine.reset_state();
                    state.cached_tokens.clear();
                    write_http_json(
                        stream,
                        "500 Internal Server Error",
                        "{\"error\":\"generated tool call could not be parsed as valid JSON\"}",
                    );
                    return;
                };
                if let Err(ve) = validate_tool_call_args(&specs, &fn_name, &fn_args) {
                    state.engine.reset_state();
                    state.cached_tokens.clear();
                    write_http_json(
                        stream,
                        "500 Internal Server Error",
                        &format!("{{\"error\":\"{}\"}}", json_escape(&ve)),
                    );
                    return;
                }
                // Every token emitted by `generate_tool_call` was fed into `forward_one`, so KV matches `committed_tokens`!
                committed_tokens.extend_from_slice(&gen_ids);
                state.cached_tokens = committed_tokens;
                state.total_requests += 1;
                state.total_gen_tokens += gen_ids.len() as u64;
                let tps = gen_ids.len() as f64 / dec_s.max(1e-6);
                let metal_mb = state.engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0);
                let call_id = format!("call_semvm_{}", state.total_requests);
                eprintln!(
                    "[semvm-serve tool-vm] {} | tool={} | gen={} tok ({:.2} t/s) | backtracks={} | metal={:.1}MB",
                    path, fn_name, gen_ids.len(), tps, backtracks, metal_mb
                );
                if is_stream {
                    // OpenAI-compatible SSE streaming tool_calls chunks (TOOL-06)!
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                    let chunk1 = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"index\":0,\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                        req_id, created, json_escape(&model_name), call_id, json_escape(&fn_name), json_escape(&fn_args)
                    );
                    let chunk2 = format!(
                        "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                        req_id, created, json_escape(&model_name), prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(chunk1.as_bytes());
                    let _ = stream.write_all(chunk2.as_bytes());
                    let _ = stream.flush();
                } else {
                    let resp_body = format!(
                        "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"prefix_reused_tokens\":{},\"prefill_ms\":{:.2},\"tokens_per_second\":{:.2},\"semvm_backtracks\":{}}}}}",
                        req_id, created, json_escape(&model_name), call_id, json_escape(&fn_name), json_escape(&fn_args),
                        prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len(), lcp, prefill_ms, tps, backtracks
                    );
                    write_http_json(stream, "200 OK", &resp_body);
                }
                return;
            }
            Err(e) => {
                state.engine.reset_state();
                state.cached_tokens.clear();
                write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
                return;
            }
        }
    }

    if is_stream {
        let ct = if is_ollama { "application/x-ndjson" } else { "text/event-stream" };
        let hdr = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
            ct
        );
        if stream.write_all(hdr.as_bytes()).is_err() {
            // Prefill already mutated GPU KV cache: reset cleanly so cached_tokens never diverges (KV-03)!
            state.engine.reset_state();
            state.cached_tokens.clear();
            return;
        }
    }

    let t_dec = Instant::now();
    let mut gen_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(1024));
    let mut full_text = String::new();
    let mut finish_reason = "length";
    let mut decode_err: Option<String> = None;
    let strip_first = state.tok.mode != crate::tokenizer::TokenizerMode::ByteLevelBpe;
    let mut emitter = StreamEmitter::new(stops, strip_first);

    let emit_chunk = |stream: &mut TcpStream, piece: &str| -> bool {
        if !is_stream || piece.is_empty() {
            return true;
        }
        let chunk = if is_ollama {
            if is_chat {
                format!(
                    "{{\"model\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"done\":false}}\n",
                    json_escape(&model_name),
                    json_escape(piece)
                )
            } else {
                format!(
                    "{{\"model\":\"{}\",\"response\":\"{}\",\"done\":false}}\n",
                    json_escape(&model_name),
                    json_escape(piece)
                )
            }
        } else if is_chat {
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                req_id, created, json_escape(&model_name), json_escape(piece)
            )
        } else {
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":null}}]}}\n\n",
                req_id, created, json_escape(&model_name), json_escape(piece)
            )
        };
        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
    };

    for step in 0..max_gen {
        let next_tok = if step == 0 {
            state.engine.sample_current(&mut sampler, &history)
        } else {
            let prev = *gen_ids.last().unwrap();
            let res = state.engine.step_sample(prev, &mut sampler, &history);
            if res.is_ok() {
                // Only `prev` was actually fed through the GPU backbone into KV cache (KV-03)!
                committed_tokens.push(prev);
            }
            res
        };
        let tok_id = match next_tok {
            Ok(id) => id,
            Err(e) => {
                decode_err = Some(e);
                break;
            }
        };
        if state.tok.is_eos(tok_id) {
            finish_reason = "stop";
            break;
        }
        gen_ids.push(tok_id);
        history.push(tok_id);
        let raw_bytes = if state.tok.is_special(tok_id) {
            &[]
        } else {
            state.tok.token_bytes(tok_id)
        };
        let (piece, hit_stop) = emitter.push_bytes(raw_bytes);
        if !piece.is_empty() {
            full_text.push_str(&piece);
            if !emit_chunk(stream, &piece) {
                break;
            }
        }
        if hit_stop {
            finish_reason = "stop";
            break;
        }
    }

    if let Some(err) = decode_err {
        // Invalidate KV state so future requests never reuse corrupted cache (KV-03)!
        state.engine.reset_state();
        state.cached_tokens.clear();
        if !is_stream {
            write_http_json(
                stream,
                "500 Internal Server Error",
                &format!("{{\"error\":\"{}\"}}", json_escape(&err)),
            );
        } else {
            let err_chunk = if is_ollama {
                format!("{{\"error\":\"{}\",\"done\":true}}\n", json_escape(&err))
            } else {
                format!("data: {{\"error\":\"{}\"}}\n\ndata: [DONE]\n\n", json_escape(&err))
            };
            let _ = stream.write_all(err_chunk.as_bytes());
            let _ = stream.flush();
        }
        return;
    }

    let rem = emitter.finish();
    if !rem.is_empty() {
        full_text.push_str(&rem);
        let _ = emit_chunk(stream, &rem);
    }

    let dec_s = t_dec.elapsed().as_secs_f64();
    let total_ns = t_req.elapsed().as_nanos() as u64;
    // Store ONLY tokens actually committed to the KV cache (`committed_tokens.len() == engine.kv_len`)!
    state.cached_tokens = committed_tokens;
    state.total_requests += 1;
    state.total_gen_tokens += gen_ids.len() as u64;

    let tps = gen_ids.len() as f64 / dec_s.max(1e-6);
    let metal_mb = state.engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!(
        "[semvm-serve] {} | prompt={} (reused={}) prefill={:.1}ms | gen={} tok ({:.2} t/s) | metal={:.1}MB",
        path, prompt_ids.len(), lcp, prefill_ms, gen_ids.len(), tps, metal_mb
    );

    if is_stream {
        let tail = if is_ollama {
            format!(
                "{{\"model\":\"{}\",\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"prompt_eval_count\":{},\"eval_count\":{},\"eval_duration\":{}}}\n",
                json_escape(&model_name),
                finish_reason,
                total_ns,
                prompt_ids.len(),
                gen_ids.len(),
                (dec_s * 1e9) as u64
            )
        } else {
            format!(
                "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                req_id, created, json_escape(&model_name), finish_reason, prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len()
            )
        };
        let _ = stream.write_all(tail.as_bytes());
        let _ = stream.flush();
    } else {
        let resp_body = if is_ollama {
            if is_chat {
                format!(
                    "{{\"model\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"prompt_eval_count\":{},\"eval_count\":{},\"eval_duration\":{}}}",
                    json_escape(&model_name), json_escape(&full_text), finish_reason, total_ns, prompt_ids.len(), gen_ids.len(), (dec_s * 1e9) as u64
                )
            } else {
                format!(
                    "{{\"model\":\"{}\",\"response\":\"{}\",\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"prompt_eval_count\":{},\"eval_count\":{},\"eval_duration\":{}}}",
                    json_escape(&model_name), json_escape(&full_text), finish_reason, total_ns, prompt_ids.len(), gen_ids.len(), (dec_s * 1e9) as u64
                )
            }
        } else if is_chat {
            format!(
                "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"prefix_reused_tokens\":{},\"prefill_ms\":{:.2},\"tokens_per_second\":{:.2}}}}}",
                req_id, created, json_escape(&model_name), json_escape(&full_text), finish_reason,
                prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len(), lcp, prefill_ms, tps
            )
        } else {
            format!(
                "{{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                req_id, created, json_escape(&model_name), json_escape(&full_text), finish_reason,
                prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len()
            )
        };
        write_http_json(stream, "200 OK", &resp_body);
    }
}

pub fn run_server(model_dir: &Path, cfg: ServeConfig) -> Result<(), String> {
    let model_name = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("semvm-model")
        .to_string();
    let is_gguf = model_dir.is_file() && model_dir.extension().and_then(|s| s.to_str()) == Some("gguf");
    let model_type = if is_gguf {
        let gf = crate::gguf::GgufFile::open(model_dir)?;
        format!("gguf:{}", gf.arch())
    } else {
        let cfg_txt = std::fs::read_to_string(model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {}", e))?;
        let j = Json::parse(&cfg_txt)?;
        j.get("model_type")
            .and_then(|x| x.as_str())
            .unwrap_or("generic")
            .to_string()
    };

    let tok = BpeTokenizer::from_path(model_dir)?;
    let engine = UniversalEngine::load(
        model_dir,
        UniversalOptions {
            max_seq: cfg.ctx_size,
            sparse_alpha: cfg.sparse_alpha,
            use_spectral_head: cfg.use_spectral,
            slab_manifest: None,
            kv_mode: cfg.kv_mode,
            profile: cfg.profile.clone(),
            ram_budget_gb: cfg.ram_budget_gb,
            io_threads: 8,
        },
    )?;

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let metal_mb = engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0);
    println!("=== semvm-native HTTP Server Ready (OpenAI + Ollama API + SemVM Tool-Calling) ===");
    println!("  Listening    : http://{}", addr);
    println!("  Model        : {} ({})", model_name, model_type);
    println!("  Profile      : {} | KV={}", engine.active_profile, engine.active_kv_mode.name());
    println!("  Chat Template: {}", if tok.chat_template.is_some() { "Native Jinja2 AST" } else { "Family fallback" });
    println!("  Context Win  : {} tokens (Prefix KV-Cache Reuse {})", cfg.ctx_size, if engine.has_recurrent_layers() { "Reset-on-Diverge" } else { "ON" });
    println!("  Metal RAM    : {:.1} MB", metal_mb);
    println!("  Endpoints    : /v1/chat/completions (incl. tools), /v1/completions, /v1/models, /api/chat, /api/generate, /api/tags, /health");

    let mut state = ServerState {
        model_name,
        model_type,
        ctx_size: cfg.ctx_size,
        tok,
        trie: None,
        engine,
        cached_tokens: Vec::new(),
        total_requests: 0,
        total_gen_tokens: 0,
    };

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let (method, path, body) = match read_http_request(&mut stream) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if method == "OPTIONS" {
            write_http_json(&mut stream, "204 No Content", "");
            continue;
        }
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                let b = format!(
                    "{{\"status\":\"ok\",\"model\":\"{}\",\"model_type\":\"{}\",\"ctx_size\":{},\"kv_used\":{},\"metal_mb\":{:.1},\"rss_mb\":{:.1},\"requests\":{},\"tokens_generated\":{}}}",
                    json_escape(&state.model_name),
                    json_escape(&state.model_type),
                    state.ctx_size,
                    state.engine.kv_len,
                    state.engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
                    process_rss_bytes() as f64 / (1024.0 * 1024.0),
                    state.total_requests,
                    state.total_gen_tokens
                );
                write_http_json(&mut stream, "200 OK", &b);
            }
            ("GET", "/v1/models") => {
                let b = format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"owned_by\":\"semvm-native\",\"context_length\":{}}}]}}",
                    json_escape(&state.model_name),
                    state.ctx_size
                );
                write_http_json(&mut stream, "200 OK", &b);
            }
            ("GET", "/api/tags") => {
                let b = format!(
                    "{{\"models\":[{{\"name\":\"{}\",\"model\":\"{}\",\"details\":{{\"family\":\"{}\",\"context_length\":{}}}}}]}}",
                    json_escape(&state.model_name),
                    json_escape(&state.model_name),
                    json_escape(&state.model_type),
                    state.ctx_size
                );
                write_http_json(&mut stream, "200 OK", &b);
            }
            ("POST", "/v1/chat/completions")
            | ("POST", "/v1/completions")
            | ("POST", "/api/chat")
            | ("POST", "/api/generate") => {
                handle_generate_request(&mut state, &mut stream, &path, &body);
            }
            _ => {
                write_http_json(&mut stream, "404 Not Found", "{\"error\":\"endpoint not found\"}");
            }
        }
    }
    Ok(())
}
