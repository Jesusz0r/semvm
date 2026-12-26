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

use semvm_core::effects::{CapabilityPolicy, DefCache, EffectSet, ParamRefinement, ToolInvariant};
use semvm_core::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
use semvm_core::trie::TokenTrie;

use crate::json::Json;
use crate::metal::process_rss_bytes;
use crate::sampler::{propose_prompt_lookup, Sampler, SamplingParams};
use crate::tokenizer::BpeTokenizer;
use crate::universal::{EngineStateSnapshot, KvCacheMode, ToolGenStatus, UniversalEngine, UniversalOptions};

pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub ctx_size: usize,
    pub kv_mode: KvCacheMode,
    pub profile: String,
    pub ram_budget_gb: Option<f64>,
    pub sparse_alpha: f32,
    pub use_spectral: bool,
    pub capabilities: EffectSet,
    pub session_dir: Option<std::path::PathBuf>,
}

struct ServerState {
    model_name: String,
    model_type: String,
    ctx_size: usize,
    capabilities: EffectSet,
    def_cache: DefCache,
    tok: BpeTokenizer,
    trie: Option<TokenTrie>,
    engine: UniversalEngine,
    cached_tokens: Vec<u32>,
    sys_snapshot: Option<EngineStateSnapshot>,
    last_snapshot: Option<EngineStateSnapshot>,
    session_dir: Option<std::path::PathBuf>,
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

fn parse_effect_list(val: &Json) -> Result<EffectSet, String> {
    match val {
        Json::Str(s) => EffectSet::parse_csv(s),
        Json::Arr(arr) => {
            let mut names = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| "effects entries must be strings".to_string())?;
                names.push(s);
            }
            EffectSet::from_names(names)
        }
        _ => Err("effects must be an array of strings or comma-separated string".into()),
    }
}

fn parse_tool_invariants(body: &Json) -> Result<Vec<ToolInvariant>, String> {
    let Some(arr) = body.get("semvm_invariants").and_then(|x| x.as_arr()) else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("type")
            .and_then(|x| x.as_str())
            .ok_or_else(|| "semvm_invariants entry missing string 'type'".to_string())?;
        match kind {
            "distinct" => {
                let a = item.get("a").and_then(|x| x.as_str()).ok_or("distinct invariant missing 'a'")?;
                let b = item.get("b").and_then(|x| x.as_str()).ok_or("distinct invariant missing 'b'")?;
                out.push(ToolInvariant::DistinctParams(a.to_string(), b.to_string()));
            }
            "int_le" => {
                let a = item.get("a").and_then(|x| x.as_str()).ok_or("int_le invariant missing 'a'")?;
                let b = item.get("b").and_then(|x| x.as_str()).ok_or("int_le invariant missing 'b'")?;
                out.push(ToolInvariant::IntLe(a.to_string(), b.to_string()));
            }
            "non_empty" => {
                let p = item.get("param").and_then(|x| x.as_str()).ok_or("non_empty invariant missing 'param'")?;
                out.push(ToolInvariant::NonEmpty(p.to_string()));
            }
            other => return Err(format!("unknown semvm_invariants type '{}'", other)),
        }
    }
    Ok(out)
}

/// Strictly validate and compile OpenAI `tools` JSON-Schema definitions into `ToolSpec`s (TOOL-04),
/// including Blood-inspired typed algebraic effects (`x-effects`/`effects`), declared errors
/// (`x-fails`/`fails`), and DFA-enforced refinements (`minimum`, `maximum`, `maxLength`,
/// `x-prefix`, `x-no-path-traversal`).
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
    const ALLOWED_PROP_KEYS: &[&str] = &[
        "type",
        "description",
        "title",
        "enum",
        "default",
        "minimum",
        "maximum",
        "maxLength",
        "x-prefix",
        "x-no-path-traversal",
    ];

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

        let effects = if let Some(ev) = f
            .get("x-effects")
            .or_else(|| f.get("effects"))
            .or_else(|| item.get("x-effects"))
            .or_else(|| item.get("effects"))
        {
            parse_effect_list(ev).map_err(|e| format!("tool '{}': {}", name, e))?
        } else {
            EffectSet::PURE
        };
        let fails: Vec<String> = if let Some(fv) = f
            .get("x-fails")
            .or_else(|| f.get("fails"))
            .or_else(|| item.get("x-fails"))
        {
            let arr = fv
                .as_arr()
                .ok_or_else(|| format!("tool '{}': x-fails must be a string array", name))?;
            let mut out = Vec::with_capacity(arr.len());
            for x in arr {
                let s = x
                    .as_str()
                    .ok_or_else(|| format!("tool '{}': x-fails entries must be strings", name))?;
                out.push(s.to_string());
            }
            out
        } else {
            Vec::new()
        };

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

                // Compile Blood-style byte-level refinements for `integer` and `string` properties!
                let has_int_bounds = pobj.contains_key("minimum") || pobj.contains_key("maximum");
                let has_str_bounds = pobj.contains_key("maxLength")
                    || pobj.contains_key("x-prefix")
                    || pobj.contains_key("x-no-path-traversal");
                let refinement = if has_int_bounds {
                    if ptype != ParamType::Integer {
                        return Err(format!(
                            "tool '{}': property '{}' minimum/maximum is only supported on type 'integer'",
                            name, k
                        ));
                    }
                    let min = pobj
                        .get("minimum")
                        .map(|v| v.as_i64().ok_or_else(|| format!("tool '{}': property '{}' minimum must be an integer", name, k)))
                        .transpose()?;
                    let max = pobj
                        .get("maximum")
                        .map(|v| v.as_i64().ok_or_else(|| format!("tool '{}': property '{}' maximum must be an integer", name, k)))
                        .transpose()?;
                    if let (Some(lo), Some(hi)) = (min, max) {
                        if lo > hi {
                            return Err(format!(
                                "tool '{}': property '{}' has unsatisfiable range minimum ({}) > maximum ({})",
                                name, k, lo, hi
                            ));
                        }
                    }
                    ParamRefinement::IntRange { min, max }
                } else if has_str_bounds {
                    if ptype != ParamType::String {
                        return Err(format!(
                            "tool '{}': property '{}' string refinements are only supported on type 'string'",
                            name, k
                        ));
                    }
                    let prefix = pobj
                        .get("x-prefix")
                        .map(|v| {
                            v.as_str()
                                .map(|s| s.to_string())
                                .ok_or_else(|| format!("tool '{}': property '{}' x-prefix must be a string", name, k))
                        })
                        .transpose()?;
                    let no_path_traversal = pobj
                        .get("x-no-path-traversal")
                        .map(|v| {
                            v.as_bool()
                                .ok_or_else(|| format!("tool '{}': property '{}' x-no-path-traversal must be a boolean", name, k))
                        })
                        .transpose()?
                        .unwrap_or(false);
                    let max_len = pobj
                        .get("maxLength")
                        .map(|v| {
                            v.as_usize()
                                .ok_or_else(|| format!("tool '{}': property '{}' maxLength must be a non-negative integer", name, k))
                        })
                        .transpose()?;
                    if let (Some(ref pfx), Some(ml)) = (&prefix, max_len) {
                        if pfx.len() > ml {
                            return Err(format!(
                                "tool '{}': property '{}' x-prefix length exceeds maxLength",
                                name, k
                            ));
                        }
                    }
                    ParamRefinement::StringConstraint {
                        prefix,
                        no_path_traversal,
                        max_len,
                    }
                } else {
                    ParamRefinement::None
                };

                params.push(ToolParam {
                    name: k.clone(),
                    ptype,
                    required: required_set.contains(k),
                    refinement,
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
            effects,
            fails,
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

/// Final post-generation validation of `(fn_name, args_json)` against compiled `ToolSpec`s,
/// byte-level refinements, and Blood-style `CapabilityPolicy` + `ToolInvariant`s.
pub(crate) fn validate_tool_call_with_policy(
    specs: &[ToolSpec],
    policy: &CapabilityPolicy,
    fn_name: &str,
    args_json_str: &str,
) -> Result<(), String> {
    let spec = specs
        .iter()
        .find(|s| s.name == fn_name)
        .ok_or_else(|| format!("generated unknown tool '{}'", fn_name))?;
    if !policy.allows_tool(&spec.name, spec.effects) {
        let missing = spec.effects.missing_from(policy.granted).to_names().join(",");
        return Err(format!(
            "capability policy denied tool '{}' (missing effects: {})",
            spec.name, missing
        ));
    }
    let parsed = Json::parse(args_json_str)?;
    let obj = parsed
        .as_obj()
        .ok_or_else(|| "tool arguments must be a JSON object".to_string())?;
    let mut raw_map = std::collections::HashMap::with_capacity(obj.len());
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
        match &param.refinement {
            ParamRefinement::None => {}
            ParamRefinement::IntRange { min, max } => {
                let s = match v {
                    Json::Int(n) => n.to_string(),
                    Json::BigNum(s) => s.clone(),
                    _ => String::new(),
                };
                if !ParamRefinement::int_value_satisfies(&s, *min, *max) {
                    return Err(format!("argument '{}' ({}) violated integer range refinement", k, s));
                }
            }
            ParamRefinement::StringConstraint {
                prefix,
                no_path_traversal,
                max_len,
            } => {
                let s = v.as_str().unwrap_or("");
                if !ParamRefinement::string_complete_valid(
                    s.as_bytes(),
                    prefix.as_deref(),
                    *no_path_traversal,
                    *max_len,
                ) {
                    return Err(format!("argument '{}' violated string refinement", k));
                }
            }
        }
        raw_map.insert(k.clone(), crate::jinja::Val::from_json(v).to_json_string());
    }
    for p in &spec.params {
        if p.required && !obj.contains_key(&p.name) {
            return Err(format!("missing required argument '{}'", p.name));
        }
    }
    for inv in &policy.invariants {
        inv.check_raw_map(&raw_map)?;
    }
    Ok(())
}

pub(crate) fn extract_tool_call_json(raw: &str) -> Option<(String, String)> {
    let (_, calls) = extract_all_tool_calls(raw, None);
    calls.into_iter().next()
}

fn find_param_schema_type<'a>(tools: Option<&'a [Json]>, fn_name: &str, param_name: &str) -> Option<&'a str> {
    let tools = tools?;
    for item in tools {
        let f = item.get("function").unwrap_or(item);
        if f.get("name").and_then(|x| x.as_str()) == Some(fn_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get(param_name))
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str());
        }
    }
    None
}

fn coerce_xml_param_to_json(raw_val: &str, schema_ty: Option<&str>) -> String {
    let trimmed = raw_val.trim();
    match schema_ty {
        Some("integer") => {
            if trimmed.parse::<i64>().is_ok() {
                return trimmed.to_string();
            }
        }
        Some("number") => {
            if trimmed.parse::<f64>().is_ok() {
                return trimmed.to_string();
            }
        }
        Some("boolean") => {
            if trimmed == "true" || trimmed == "false" {
                return trimmed.to_string();
            }
        }
        Some("array") | Some("object") => {
            if Json::parse(trimmed).is_ok() {
                return trimmed.to_string();
            }
        }
        _ => {}
    }
    format!("\"{}\"", json_escape(raw_val))
}

fn parse_single_tool_call_block(inner: &str, tools: Option<&[Json]>) -> Option<(String, String)> {
    let trimmed = inner.trim();
    if trimmed.starts_with('{') {
        if let Ok(parsed) = Json::parse(trimmed) {
            let name = parsed.get("name")?.as_str()?.to_string();
            let args_val = parsed.get("arguments")?;
            let args_str = match args_val {
                Json::Str(s) => s.clone(),
                other => crate::jinja::Val::from_json(other).to_json_string(),
            };
            return Some((name, args_str));
        }
    }
    // Qwen3.5 / Qwen4 / Ornith XML format:
    // <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
    if let Some(fpos) = trimmed.find("<function=") {
        let after_fn = &trimmed[fpos + 10..];
        let gt = after_fn.find('>')?;
        let fn_name = after_fn[..gt].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let body_end = after_fn.find("</function>").unwrap_or(after_fn.len());
        let mut rest = &after_fn[gt + 1..body_end];
        let mut pairs: Vec<String> = Vec::new();
        while let Some(ppos) = rest.find("<parameter=") {
            let after_p = &rest[ppos + 11..];
            let Some(pgt) = after_p.find('>') else { break; };
            let pname = after_p[..pgt].trim();
            let val_start = &after_p[pgt + 1..];
            let (raw_val, next_rest) = if let Some(pend) = val_start.find("</parameter>") {
                (&val_start[..pend], &val_start[pend + 12..])
            } else {
                (val_start, "")
            };
            let clean_val = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val)
                .strip_suffix('\n')
                .unwrap_or_else(|| raw_val.strip_prefix('\n').unwrap_or(raw_val));
            let ty = find_param_schema_type(tools, &fn_name, pname);
            let jv = coerce_xml_param_to_json(clean_val, ty);
            pairs.push(format!("\"{}\":{}", json_escape(pname), jv));
            rest = next_rest;
        }
        return Some((fn_name, format!("{{{}}}", pairs.join(","))));
    }
    None
}

/// Extract clean assistant text and all `<tool_call>...</tool_call>` blocks (both XML & JSON formats).
pub(crate) fn extract_all_tool_calls(
    raw: &str,
    tools: Option<&[Json]>,
) -> (String, Vec<(String, String)>) {
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut rest = raw;
    while let Some(s) = rest.find("<tool_call>") {
        text.push_str(&rest[..s]);
        let after = &rest[s + 11..];
        let (inner, next) = if let Some(e) = after.find("</tool_call>") {
            (&after[..e], &after[e + 12..])
        } else {
            (after, "")
        };
        if let Some(call) = parse_single_tool_call_block(inner, tools) {
            calls.push(call);
        }
        rest = next;
    }
    text.push_str(rest);
    if calls.is_empty() && raw.trim().starts_with('{') {
        if let Some(call) = parse_single_tool_call_block(raw, tools) {
            return (String::new(), vec![call]);
        }
    }
    (text.trim().to_string(), calls)
}

/// Normalize OpenAI messages for Jinja templates:
/// - converts `role: "developer"` -> `"system"`
/// - parses JSON-string `tool_calls[*].function.arguments` into `Json::Obj` (required by Qwen4/Qwen3.5 templates!)
pub(crate) fn normalize_messages_for_template(messages: &[Json]) -> Vec<Json> {
    messages
        .iter()
        .map(|msg| {
            let Json::Obj(map) = msg else {
                return msg.clone();
            };
            let mut out = map.clone();
            if let Some(Json::Str(role)) = out.get("role") {
                if role == "developer" {
                    out.insert("role".into(), Json::Str("system".into()));
                }
            }
            if let Some(Json::Arr(tcs)) = out.get("tool_calls") {
                let norm_tcs: Vec<Json> = tcs
                    .iter()
                    .map(|tc| {
                        let Json::Obj(tmap) = tc else {
                            return tc.clone();
                        };
                        let mut nt = tmap.clone();
                        if let Some(Json::Obj(fmap)) = nt.get("function") {
                            let mut nf = fmap.clone();
                            if let Some(Json::Str(arg_s)) = nf.get("arguments") {
                                let trimmed = arg_s.trim();
                                let parsed_obj = if trimmed.is_empty() {
                                    Json::Obj(crate::json::OrderedMap::new())
                                } else {
                                    Json::parse(trimmed)
                                        .unwrap_or_else(|_| Json::Obj(crate::json::OrderedMap::new()))
                                };
                                nf.insert("arguments".into(), parsed_obj);
                            }
                            nt.insert("function".into(), Json::Obj(nf));
                        }
                        Json::Obj(nt)
                    })
                    .collect();
                out.insert("tool_calls".into(), Json::Arr(norm_tcs));
            }
            Json::Obj(out)
        })
        .collect()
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
    let repeat_last_n = get_num("repeat_last_n", "repeat_last_n").unwrap_or(256.0) as usize;
    let frequency_penalty = get_num("frequency_penalty", "frequency_penalty").unwrap_or(0.0) as f32;
    let presence_penalty = get_num("presence_penalty", "presence_penalty").unwrap_or(0.0) as f32;
    // DRY n-gram anti-loop defaults to 0.8 for stochastic chat/completions (disabled automatically for greedy temp==0)
    let dry_multiplier = get_num("dry_multiplier", "dry_multiplier")
        .unwrap_or(if temperature > 1e-4 { 0.8 } else { 0.0 }) as f32;
    let dry_base = get_num("dry_base", "dry_base").unwrap_or(1.75) as f32;
    let dry_allowed_length = get_num("dry_allowed_length", "dry_allowed_length").unwrap_or(2.0) as usize;
    let dry_penalty_last_n = get_num("dry_penalty_last_n", "dry_penalty_last_n").unwrap_or(1024.0) as usize;
    let seed = get_num("seed", "seed").unwrap_or(42.0) as u64;
    let max_tokens = body
        .get("max_tokens")
        .filter(|v| !matches!(v, Json::Null))
        .or_else(|| body.get("max_completion_tokens").filter(|v| !matches!(v, Json::Null)))
        .and_then(|x| x.as_usize())
        .or_else(|| opts.and_then(|o| o.get("num_predict")).and_then(|x| x.as_usize()))
        .unwrap_or(2048);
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
            repeat_last_n,
            frequency_penalty,
            presence_penalty,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_penalty_last_n,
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
    let norm = normalize_messages_for_template(messages);
    tok.apply_chat_template(&norm, tools, true, !disable_thinking)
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

fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String, Option<String>), String> {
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
    let mut is_chunked = false;
    let mut cap_header: Option<String> = None;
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
            } else if k.eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if k.eq_ignore_ascii_case("x-semvm-capabilities") {
                cap_header = Some(v.trim().to_string());
            }
        }
    }

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut size_line = String::new();
            if reader.read_line(&mut size_line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let hex_part = size_line.trim().split(';').next().unwrap_or("").trim();
            let sz = usize::from_str_radix(hex_part, 16).map_err(|_| format!("invalid chunk size '{}'", hex_part))?;
            if sz == 0 {
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            let start = body.len();
            body.resize(start + sz, 0);
            reader.read_exact(&mut body[start..]).map_err(|e| e.to_string())?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if content_len > 0 {
        body.resize(content_len, 0);
        reader.read_exact(&mut body).map_err(|e| e.to_string())?;
    }
    Ok((method, path, String::from_utf8_lossy(&body).into_owned(), cap_header))
}

fn handle_generate_request(
    state: &mut ServerState,
    stream: &mut TcpStream,
    path: &str,
    body_str: &str,
    cap_header: Option<&str>,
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

    // Build effective Blood-style CapabilityPolicy: intersection of server `--capabilities`,
    // HTTP `X-SemVM-Capabilities` header, and JSON `semvm_capabilities` (requests can only narrow, never escalate!).
    let mut eff_granted = state.capabilities;
    if let Some(h) = cap_header {
        match EffectSet::parse_csv(h) {
            Ok(req_eff) => eff_granted = EffectSet(eff_granted.0 & req_eff.0),
            Err(e) => {
                write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
                return;
            }
        }
    }
    if let Some(cv) = body.get("semvm_capabilities") {
        match parse_effect_list(cv) {
            Ok(req_eff) => eff_granted = EffectSet(eff_granted.0 & req_eff.0),
            Err(e) => {
                write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
                return;
            }
        }
    }
    let invariants = match parse_tool_invariants(&body) {
        Ok(inv) => inv,
        Err(e) => {
            write_http_json(stream, "400 Bad Request", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
            return;
        }
    };
    let policy = CapabilityPolicy {
        granted: eff_granted,
        deny_tools: Vec::new(),
        invariants,
    };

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

    // In auto mode, structurally filter tools whose declared `x-effects` exceed `policy.granted` BEFORE prefill!
    let filtered_auto_tools: Option<Vec<Json>> = if !force_tool_vm && policy.granted != EffectSet::ALL {
        tools_arr.map(|arr| {
            arr.iter()
                .filter(|item| {
                    let f = item.get("function").unwrap_or(item);
                    let eff = f
                        .get("x-effects")
                        .or_else(|| f.get("effects"))
                        .or_else(|| item.get("x-effects"))
                        .or_else(|| item.get("effects"))
                        .and_then(|v| parse_effect_list(v).ok())
                        .unwrap_or(EffectSet::PURE);
                    eff.is_subset_of(policy.granted)
                })
                .cloned()
                .collect()
        })
    } else {
        None
    };
    let effective_tools_arr: Option<&[Json]> = match (&filtered_auto_tools, tools_arr) {
        (Some(v), _) => Some(v.as_slice()),
        (None, Some(a)) => Some(a),
        (None, None) => None,
    };

    let prompt = if is_chat {
        if let Some(msgs) = body.get("messages").and_then(|x| x.as_arr()) {
            match format_messages(&state.tok, msgs, effective_tools_arr, disable_thinking) {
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

    let prompt_ids = state.tok.encode(&prompt);
    let avail_ctx = state.ctx_size.saturating_sub(16).max(32);
    if prompt_ids.len() > avail_ctx {
        let msg = format!(
            "Prompt has {} tokens, which exceeds the available context size ({} tokens) and the model's maximum context length ({}).",
            prompt_ids.len(),
            avail_ctx,
            state.ctx_size
        );
        let err_json = if is_ollama {
            format!("{{\"error\":\"{}\"}}", json_escape(&msg))
        } else {
            format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}}}",
                json_escape(&msg)
            )
        };
        write_http_json(stream, "400 Bad Request", &err_json);
        return;
    }

    // Automatic Prefix KV-Cache Reuse (for pure Attention AND Hybrid GatedDeltaNet via EngineStateSnapshot!)
    let t_req = Instant::now();
    let mut lcp = 0usize;
    let is_recurrent = state.engine.has_recurrent_layers();
    if is_recurrent {
        let matched_snap = state
            .last_snapshot
            .as_ref()
            .filter(|s| !s.tokens.is_empty() && prompt_ids.len() >= s.tokens.len() && prompt_ids.starts_with(&s.tokens))
            .or_else(|| {
                state
                    .sys_snapshot
                    .as_ref()
                    .filter(|s| !s.tokens.is_empty() && prompt_ids.len() >= s.tokens.len() && prompt_ids.starts_with(&s.tokens))
            })
            .cloned();
        if let Some(snap) = matched_snap {
            if state.engine.restore_snapshot(&snap).is_ok() {
                lcp = snap.tokens.len();
            } else {
                state.engine.reset_state();
                state.sys_snapshot = None;
                state.last_snapshot = None;
                lcp = 0;
            }
        } else {
            state.engine.reset_state();
            lcp = 0;
        }
    } else {
        if !state.cached_tokens.is_empty() {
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
    }

    // For streaming OpenAI chat/completions, send SSE headers BEFORE prefill so Pi / OpenCode / curl
    // never hit HTTP header/read timeouts during long system-prompt prefills, and abort immediately if client closes!
    let sse_early_sent = is_stream && !is_ollama && validated_tool_specs.is_none();
    if sse_early_sent {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() || stream.flush().is_err() {
            state.engine.reset_state();
            state.cached_tokens.clear();
            return;
        }
    }

    let t_pf = Instant::now();
    // On hybrid recurrent models, capture a reusable `sys_snapshot` right after the first turn-end token
    // (system prompt + tools) when starting fresh so subsequent turns/retries restore in <1 ms!
    let sys_cut = if is_recurrent && lcp == 0 && prompt_ids.len() >= 96 {
        let end_turn_id = ["<|im_end|>", "<|eot_id|>", "<end_of_turn>", "</s>"]
            .iter()
            .find_map(|s| state.tok.token_id_exact(s));
        end_turn_id
            .and_then(|eid| {
                prompt_ids
                    .iter()
                    .enumerate()
                    .skip(32)
                    .find(|&(i, &t)| t == eid && i + 4 < prompt_ids.len())
                    .map(|(i, _)| i + 1)
            })
            .filter(|&cut| cut >= 48 && cut + 4 < prompt_ids.len())
    } else {
        None
    };

    let pf_res = if let Some(cut) = sys_cut {
        let r1 = state.engine.prefill_with_progress(&prompt_ids[..cut], |done, _| {
            if sse_early_sent {
                let ka = format!(": prefill {}/{}\n\n", done, prompt_ids.len());
                stream.write_all(ka.as_bytes()).is_ok() && stream.flush().is_ok()
            } else {
                true
            }
        });
        match r1 {
            Ok(()) => {
                state.sys_snapshot = Some(state.engine.capture_snapshot(&prompt_ids[..cut]));
                state.engine.prefill_with_progress(&prompt_ids[cut..], |done, _| {
                    if sse_early_sent {
                        let ka = format!(": prefill {}/{}\n\n", cut + done, prompt_ids.len());
                        stream.write_all(ka.as_bytes()).is_ok() && stream.flush().is_ok()
                    } else {
                        true
                    }
                })
            }
            Err(e) => Err(e),
        }
    } else {
        let to_prefill = &prompt_ids[lcp..];
        let tot_rem = to_prefill.len();
        state.engine.prefill_with_progress(to_prefill, |done, _| {
            if sse_early_sent {
                let ka = format!(": prefill {}/{}\n\n", done, tot_rem);
                stream.write_all(ka.as_bytes()).is_ok() && stream.flush().is_ok()
            } else {
                true
            }
        })
    };

    if let Err(e) = pf_res {
        eprintln!("[semvm-serve] prefill aborted/failed: {}", e);
        state.engine.reset_state();
        state.cached_tokens.clear();
        if !sse_early_sent {
            write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
        }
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
        let vm = match ToolCallVM::with_policy(specs.clone(), &policy, open_tag, close_tag) {
            Ok(vm) => vm,
            Err(pe) => {
                state.engine.reset_state();
                state.cached_tokens.clear();
                write_http_json(
                    stream,
                    "403 Forbidden",
                    &format!("{{\"error\":\"{}\"}}", json_escape(&pe)),
                );
                return;
            }
        };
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
                let canonical_call = format!("{}|{}|{}", policy.granted.0, fn_name, fn_args);
                let verify_rec = state.def_cache.verify_or_insert(&canonical_call, || {
                    validate_tool_call_with_policy(&specs, &policy, &fn_name, &fn_args)
                });
                if !verify_rec.passed {
                    let ve = verify_rec.detail.unwrap_or_else(|| "tool call failed policy/invariant verification".into());
                    state.engine.reset_state();
                    state.cached_tokens.clear();
                    write_http_json(
                        stream,
                        "422 Unprocessable Entity",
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

    if is_stream && !sse_early_sent {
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
    let auto_tools_enabled = !is_ollama && is_chat && effective_tools_arr.map(|a| !a.is_empty()).unwrap_or(false);
    let mut in_tool_call_tag = false;
    let mut streamed_text_len = 0usize;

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

    let spec_enabled = std::env::var_os("SEMVM_NO_SPEC").is_none();
    let mut spec_proposed = 0usize;
    let mut spec_accepted = 0usize;
    let mut stop_loop = false;
    while gen_ids.len() < max_gen && !stop_loop {
        let batch_emitted: Vec<u32> = if gen_ids.is_empty() {
            match state.engine.sample_current(&mut sampler, &history) {
                Ok(id) => vec![id],
                Err(e) => {
                    decode_err = Some(e);
                    break;
                }
            }
        } else {
            let prev = *gen_ids.last().unwrap();
            let rem_budget = max_gen.saturating_sub(gen_ids.len());
            // Fill the hardware BM=8 simdgroup_half8x8 tile (1 prev + up to 7 draft tokens);
            // require >= 3 draft tokens so expected accepted tokens comfortably beat the ~2.5x batch cost.
            let draft = if spec_enabled && rem_budget >= 4 {
                propose_prompt_lookup(&history, (rem_budget - 1).min(7), |id| {
                    state.tok.is_eos(id) || state.tok.is_special(id)
                })
            } else {
                Vec::new()
            };
            if draft.len() >= 3 && state.engine.can_speculative_verify(1 + draft.len()) {
                spec_proposed += draft.len();
                match state.engine.verify_draft_batch(prev, &draft, &mut sampler, &history) {
                    Ok((emitted, accepted)) => {
                        spec_accepted += accepted;
                        committed_tokens.push(prev);
                        committed_tokens.extend_from_slice(&draft[..accepted]);
                        emitted
                    }
                    Err(e) => {
                        decode_err = Some(e);
                        break;
                    }
                }
            } else {
                match state.engine.step_sample(prev, &mut sampler, &history) {
                    Ok(id) => {
                        // Only `prev` was actually fed through the GPU backbone into KV cache (KV-03)!
                        committed_tokens.push(prev);
                        vec![id]
                    }
                    Err(e) => {
                        decode_err = Some(e);
                        break;
                    }
                }
            }
        };

        for tok_id in batch_emitted {
            if gen_ids.len() >= max_gen {
                break;
            }
            if state.tok.is_eos(tok_id) {
                finish_reason = "stop";
                stop_loop = true;
                break;
            }
            gen_ids.push(tok_id);
            history.push(tok_id);
            // Preserve `<tool_call>` / `</tool_call>` special tokens when tools are active (e.g. Qwen3.5 / Qwen4 / Ornith)!
            let piece_bytes = state.tok.token_bytes(tok_id);
            let keep_special_tag = auto_tools_enabled
                && (piece_bytes == b"<tool_call>" || piece_bytes == b"</tool_call>");
            let raw_bytes = if state.tok.is_special(tok_id) && !keep_special_tag {
                &[]
            } else {
                piece_bytes
            };
            let (piece, hit_stop) = emitter.push_bytes(raw_bytes);
            if !piece.is_empty() {
                full_text.push_str(&piece);
                if auto_tools_enabled {
                    if !in_tool_call_tag {
                        if let Some(tc_pos) = full_text[streamed_text_len..].find("<tool_call>") {
                            let abs_pos = streamed_text_len + tc_pos;
                            if abs_pos > streamed_text_len {
                                if !emit_chunk(stream, &full_text[streamed_text_len..abs_pos]) {
                                    stop_loop = true;
                                    break;
                                }
                                streamed_text_len = abs_pos;
                            }
                            in_tool_call_tag = true;
                        } else if full_text.len() > streamed_text_len + 10 {
                            let mut safe_end = full_text.len() - 10;
                            while safe_end > streamed_text_len && !full_text.is_char_boundary(safe_end) {
                                safe_end -= 1;
                            }
                            if safe_end > streamed_text_len {
                                if !emit_chunk(stream, &full_text[streamed_text_len..safe_end]) {
                                    stop_loop = true;
                                    break;
                                }
                                streamed_text_len = safe_end;
                            }
                        }
                    }
                } else if !emit_chunk(stream, &piece) {
                    stop_loop = true;
                    break;
                }
            }
            if hit_stop {
                finish_reason = "stop";
                stop_loop = true;
                break;
            }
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
        if !auto_tools_enabled {
            let _ = emit_chunk(stream, &rem);
        }
    }

    let (clean_text, parsed_tool_calls) = if auto_tools_enabled {
        let (ct, raw_calls) = extract_all_tool_calls(&full_text, effective_tools_arr);
        // Enforce Blood capability policy & refinements on auto tool calls too (defense-in-depth)!
        let auto_specs = effective_tools_arr.and_then(|a| parse_tool_specs(a, None).ok());
        let calls: Vec<(String, String)> = if let Some(ref specs) = auto_specs {
            raw_calls
                .into_iter()
                .filter(|(fn_name, fn_args)| {
                    let key = format!("{}|{}|{}", policy.granted.0, fn_name, fn_args);
                    let rec = state.def_cache.verify_or_insert(&key, || {
                        validate_tool_call_with_policy(specs, &policy, fn_name, fn_args)
                    });
                    if !rec.passed {
                        eprintln!(
                            "[semvm-serve policy] blocked auto tool call '{}': {}",
                            fn_name,
                            rec.detail.as_deref().unwrap_or("policy violation")
                        );
                    }
                    rec.passed
                })
                .collect()
        } else {
            raw_calls
        };
        if calls.is_empty() && !in_tool_call_tag && full_text.len() > streamed_text_len {
            let _ = emit_chunk(stream, &full_text[streamed_text_len..]);
        }
        if !calls.is_empty() {
            finish_reason = "tool_calls";
        }
        (ct, calls)
    } else {
        (full_text.clone(), Vec::new())
    };

    let dec_s = t_dec.elapsed().as_secs_f64();
    let total_ns = t_req.elapsed().as_nanos() as u64;
    // Store ONLY tokens actually committed to the KV cache (`committed_tokens.len() == engine.kv_len`)!
    if is_recurrent {
        state.last_snapshot = Some(state.engine.capture_snapshot(&committed_tokens));
    }
    state.cached_tokens = committed_tokens;
    state.total_requests += 1;
    state.total_gen_tokens += gen_ids.len() as u64;

    let tps = gen_ids.len() as f64 / dec_s.max(1e-6);
    let metal_mb = state.engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0);
    eprintln!(
        "[semvm-serve] {} | prompt={} (reused={}) prefill={:.1}ms | gen={} tok ({:.2} t/s) | spec={}/{} | tools={} | metal={:.1}MB",
        path, prompt_ids.len(), lcp, prefill_ms, gen_ids.len(), tps, spec_accepted, spec_proposed, parsed_tool_calls.len(), metal_mb
    );

    if is_stream {
        if !is_ollama && !parsed_tool_calls.is_empty() {
            for (idx, (fn_name, fn_args)) in parsed_tool_calls.iter().enumerate() {
                let call_id = format!("call_semvm_{}_{}", state.total_requests, idx);
                let tc_chunk = format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                    req_id, created, json_escape(&model_name), idx, call_id, json_escape(fn_name), json_escape(fn_args)
                );
                let _ = stream.write_all(tc_chunk.as_bytes());
            }
        }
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
            if !parsed_tool_calls.is_empty() {
                let tc_items: Vec<String> = parsed_tool_calls
                    .iter()
                    .enumerate()
                    .map(|(idx, (fn_name, fn_args))| {
                        let call_id = format!("call_semvm_{}_{}", state.total_requests, idx);
                        format!(
                            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                            call_id, json_escape(fn_name), json_escape(fn_args)
                        )
                    })
                    .collect();
                let content_json = if clean_text.is_empty() {
                    "null".to_string()
                } else {
                    format!("\"{}\"", json_escape(&clean_text))
                };
                format!(
                    "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"tool_calls\":[{}]}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"prefix_reused_tokens\":{},\"prefill_ms\":{:.2},\"tokens_per_second\":{:.2}}}}}",
                    req_id, created, json_escape(&model_name), content_json, tc_items.join(","),
                    prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len(), lcp, prefill_ms, tps
                )
            } else {
                format!(
                    "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"prefix_reused_tokens\":{},\"prefill_ms\":{:.2},\"tokens_per_second\":{:.2}}}}}",
                    req_id, created, json_escape(&model_name), json_escape(&full_text), finish_reason,
                    prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len(), lcp, prefill_ms, tps
                )
            }
        } else {
            format!(
                "{{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                req_id, created, json_escape(&model_name), json_escape(&full_text), finish_reason,
                prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len()
            )
        };
        write_http_json(stream, "200 OK", &resp_body);
    }

    // Auto-checkpoint persistent session AFTER flushing client response (0 ms client latency!)
    if let Some(ref sdir) = state.session_dir {
        if !state.cached_tokens.is_empty() {
            if let Err(e) = state.engine.save_session(sdir, &state.cached_tokens) {
                eprintln!("[semvm-serve] warning: failed to save session {:?}: {}", sdir, e);
            }
        }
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
    let mut engine = UniversalEngine::load(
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

    let mut resumed_tokens = Vec::new();
    let mut initial_last_snap = None;
    if let Some(ref sdir) = cfg.session_dir {
        if sdir.join("manifest.json").exists() {
            let tr = Instant::now();
            resumed_tokens = engine.load_session(sdir)?;
            if engine.has_recurrent_layers() {
                initial_last_snap = Some(engine.capture_snapshot(&resumed_tokens));
            }
            println!(
                "  Cold Resume  : {} tokens restored from {} in {:.1} ms",
                resumed_tokens.len(),
                sdir.display(),
                tr.elapsed().as_secs_f64() * 1000.0
            );
        }
    }

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let metal_mb = engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0);
    println!("=== semvm-native HTTP Server Ready (OpenAI + Ollama API + SemVM Tool-Calling) ===");
    println!("  Listening    : http://{}", addr);
    println!("  Model        : {} ({})", model_name, model_type);
    println!("  Profile      : {} | KV={}", engine.active_profile, engine.active_kv_mode.name());
    println!("  Chat Template: {}", if tok.chat_template.is_some() { "Native Jinja2 AST" } else { "Family fallback" });
    println!("  Context Win  : {} tokens (Prefix Reuse: {})", cfg.ctx_size, if engine.has_recurrent_layers() { "Recurrent Snapshot ON" } else { "KV Rewind ON" });
    if let Some(ref sdir) = cfg.session_dir {
        println!("  Session Dir  : {} (auto-checkpoint ON)", sdir.display());
    }
    println!("  Metal RAM    : {:.1} MB", metal_mb);
    println!("  Capabilities : [{}]", cfg.capabilities.to_names().join(", "));
    println!("  Endpoints    : /v1/chat/completions (incl. tools), /v1/completions, /v1/models, /api/chat, /api/generate, /api/tags, /health");

    let mut state = ServerState {
        model_name,
        model_type,
        ctx_size: cfg.ctx_size,
        capabilities: cfg.capabilities,
        def_cache: DefCache::new(2048),
        tok,
        trie: None,
        engine,
        cached_tokens: resumed_tokens,
        sys_snapshot: None,
        last_snapshot: initial_last_snap,
        session_dir: cfg.session_dir,
        total_requests: 0,
        total_gen_tokens: 0,
    };

    for conn in listener.incoming() {
        let mut stream = match conn {
            Ok(s) => s,
            Err(_) => continue,
        };
        let (method, path, body, cap_header) = match read_http_request(&mut stream) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if method == "OPTIONS" {
            write_http_json(&mut stream, "204 No Content", "");
            continue;
        }
        match (method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                let dcs = state.def_cache.stats();
                let b = format!(
                    "{{\"status\":\"ok\",\"model\":\"{}\",\"model_type\":\"{}\",\"ctx_size\":{},\"kv_used\":{},\"metal_mb\":{:.1},\"rss_mb\":{:.1},\"capabilities\":{:?},\"def_cache_hits\":{},\"def_cache_misses\":{},\"requests\":{},\"tokens_generated\":{}}}",
                    json_escape(&state.model_name),
                    json_escape(&state.model_type),
                    state.ctx_size,
                    state.engine.kv_len,
                    state.engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
                    process_rss_bytes() as f64 / (1024.0 * 1024.0),
                    state.capabilities.to_names(),
                    dcs.hits,
                    dcs.misses,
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
                handle_generate_request(&mut state, &mut stream, &path, &body, cap_header.as_deref());
            }
            _ => {
                write_http_json(&mut stream, "404 Not Found", "{\"error\":\"endpoint not found\"}");
            }
        }
    }
    Ok(())
}
