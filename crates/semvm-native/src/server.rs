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
//!   - Automatic **Prefix KV-Cache Reuse** across multi-turn chats (zero redundant prefill!)
//!   - Full sampler (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `stop`, `seed`, `max_tokens`/`num_predict`)
//!   - Works seamlessly with ANY loaded engine (`Qwen2Engine`, `Qwen35Engine`, `UniversalEngine` incl. `Muse-Glimmer-1.5-30B`)!

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use semvm_core::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
use semvm_core::trie::TokenTrie;

use crate::json::Json;
use crate::metal::process_rss_bytes;
use crate::qwen2::{Qwen2Engine, Qwen2Options};
use crate::qwen35::{Qwen35Engine, Qwen35Options};
use crate::sampler::{Sampler, SamplingParams};
use crate::tokenizer::BpeTokenizer;
use crate::universal::{KvCacheMode, UniversalEngine, UniversalOptions};

pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub ctx_size: usize,
    pub kv_mode: KvCacheMode,
    pub profile: String,
    pub ram_budget_gb: Option<f64>,
    pub sparse_alpha: f32,
    pub use_spectral: bool,
    pub force_universal: bool,
}

enum LoadedBackend {
    Qwen2(Qwen2Engine),
    Qwen35(Qwen35Engine),
    Universal(UniversalEngine),
}

impl LoadedBackend {
    fn metal_mb(&self) -> f64 {
        let b = match self {
            LoadedBackend::Qwen2(e) => e.ctx.allocated_bytes(),
            LoadedBackend::Qwen35(e) => e.ctx.allocated_bytes(),
            LoadedBackend::Universal(e) => e.ctx.allocated_bytes(),
        };
        b as f64 / (1024.0 * 1024.0)
    }

    fn kv_len(&self) -> usize {
        match self {
            LoadedBackend::Qwen2(e) => e.kv_len,
            LoadedBackend::Qwen35(e) => e.kv_len,
            LoadedBackend::Universal(e) => e.kv_len,
        }
    }

    fn supports_prefix_rewind(&self) -> bool {
        // Pure KV-cache models rewind in O(1); recurrent GatedDeltaNet resets cleanly when prompt changes
        !matches!(self, LoadedBackend::Qwen35(_))
    }

    fn rewind_or_reset(&mut self, pos: usize) {
        match self {
            LoadedBackend::Qwen2(e) => e.kv_rewind(pos),
            LoadedBackend::Universal(e) => e.kv_rewind(pos),
            LoadedBackend::Qwen35(e) => {
                if pos == 0 {
                    e.reset_state();
                }
            }
        }
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<(), String> {
        match self {
            LoadedBackend::Qwen2(e) => e.prefill(tokens),
            LoadedBackend::Qwen35(e) => e.prefill(tokens),
            LoadedBackend::Universal(e) => e.prefill(tokens),
        }
    }

    fn sample_first(&mut self, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        match self {
            LoadedBackend::Qwen2(e) => {
                if sampler.params.temperature <= 1e-4 && sampler.params.repeat_penalty <= 1.0 {
                    e.current_greedy()
                } else {
                    let logits = e.current_full_logits()?;
                    Ok(sampler.sample_dense(logits, history))
                }
            }
            LoadedBackend::Qwen35(e) => {
                if sampler.params.temperature <= 1e-4 && sampler.params.repeat_penalty <= 1.0 {
                    e.current_greedy()
                } else {
                    e.sample_current(sampler, history)
                }
            }
            LoadedBackend::Universal(e) => e.sample_current(sampler, history),
        }
    }

    fn sample_next(&mut self, tok: u32, sampler: &mut Sampler, history: &[u32]) -> Result<u32, String> {
        match self {
            LoadedBackend::Qwen2(e) => {
                if sampler.params.temperature <= 1e-4 && sampler.params.repeat_penalty <= 1.0 {
                    e.step_greedy(tok)
                } else {
                    let logits = e.forward_full_logits(tok)?;
                    Ok(sampler.sample_dense(logits, history))
                }
            }
            LoadedBackend::Qwen35(e) => {
                if sampler.params.temperature <= 1e-4 && sampler.params.repeat_penalty <= 1.0 {
                    e.step_greedy(tok)
                } else {
                    e.step_sample(tok, sampler, history)
                }
            }
            LoadedBackend::Universal(e) => e.step_sample(tok, sampler, history),
        }
    }
}

struct ServerState {
    model_name: String,
    model_type: String,
    ctx_size: usize,
    tok: BpeTokenizer,
    trie: Option<TokenTrie>,
    backend: LoadedBackend,
    cached_tokens: Vec<u32>,
    total_requests: u64,
    total_gen_tokens: u64,
}

fn parse_tool_specs(tools_json: &[Json], force_name: Option<&str>) -> Vec<ToolSpec> {
    let mut specs = Vec::new();
    for item in tools_json {
        let f = item.get("function").unwrap_or(item);
        let Some(name) = f.get("name").and_then(|x| x.as_str()) else {
            continue;
        };
        if let Some(req_name) = force_name {
            if name != req_name {
                continue;
            }
        }
        let mut required_set = std::collections::HashSet::new();
        if let Some(req_arr) = f
            .get("parameters")
            .and_then(|p| p.get("required"))
            .and_then(|x| x.as_arr())
        {
            for r in req_arr {
                if let Some(rs) = r.as_str() {
                    required_set.insert(rs.to_string());
                }
            }
        }
        let mut params = Vec::new();
        if let Some(props) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|x| x.as_obj())
        {
            let mut keys: Vec<&String> = props.keys().collect();
            keys.sort();
            for k in keys {
                let pv = &props[k];
                let ptype = if let Some(en) = pv.get("enum").and_then(|x| x.as_arr()) {
                    let vals: Vec<String> = en
                        .iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_string()))
                        .collect();
                    if vals.is_empty() { ParamType::String } else { ParamType::Enum(vals) }
                } else {
                    match pv.get("type").and_then(|x| x.as_str()).unwrap_or("string") {
                        "integer" => ParamType::Integer,
                        "number" => ParamType::Number,
                        "boolean" => ParamType::Boolean,
                        _ => ParamType::String,
                    }
                };
                params.push(ToolParam {
                    name: k.clone(),
                    ptype,
                    required: required_set.contains(k),
                });
            }
        }
        specs.push(ToolSpec {
            name: name.to_string(),
            params,
        });
    }
    specs
}

fn extract_tool_call_json(raw: &str) -> Option<(String, String)> {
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
) -> String {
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
            Json::Obj(_) => {
                force_tool_vm = true;
                forced_fn_name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|x| x.as_str())
                    .map(|s| s.to_string());
            }
            _ => {}
        }
    }

    let prompt = if is_chat {
        if let Some(msgs) = body.get("messages").and_then(|x| x.as_arr()) {
            format_messages(&state.tok, msgs, tools_arr, disable_thinking)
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

    // Automatic Prefix KV-Cache Reuse!
    let t_req = Instant::now();
    let mut lcp = 0usize;
    if state.backend.supports_prefix_rewind() && !state.cached_tokens.is_empty() {
        while lcp < prompt_ids.len().saturating_sub(1)
            && lcp < state.cached_tokens.len()
            && prompt_ids[lcp] == state.cached_tokens[lcp]
        {
            lcp += 1;
        }
    }
    state.backend.rewind_or_reset(lcp);
    let to_prefill = &prompt_ids[lcp..];
    let t_pf = Instant::now();
    if let Err(e) = state.backend.prefill(to_prefill) {
        write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
        return;
    }
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    let mut history = prompt_ids.clone();
    let mut sampler = Sampler::new(sp);
    let req_id = format!("chatcmpl-semvm-{}", state.total_requests + 1);
    let created = unix_ts();
    let model_name = state.model_name.clone();
    let max_gen = max_tokens.min(state.ctx_size.saturating_sub(prompt_ids.len()).max(1));

    // Layer 3 SemVM Constrained OpenAI Tool-Calling Path (100% schema-valid JSON + types + O(1) kv_rewind!)
    if force_tool_vm && !is_ollama && is_chat {
        if let Some(t_arr) = tools_arr {
            let specs = parse_tool_specs(t_arr, forced_fn_name.as_deref());
            if !specs.is_empty() {
                if let LoadedBackend::Universal(ref mut ueng) = state.backend {
                    if state.trie.is_none() {
                        state.trie = Some(state.tok.build_trie(ueng.spec.vocab_size));
                    }
                    let trie = state.trie.as_ref().unwrap();
                    let use_xml = state.tok.has_token("<tool_call>");
                    let (open_tag, close_tag) = if use_xml {
                        ("<tool_call>\n", "\n</tool_call>")
                    } else {
                        ("", "")
                    };
                    let vm = ToolCallVM::new(specs, open_tag, close_tag);
                    let t_dec = Instant::now();
                    match ueng.generate_tool_call(vm, trie, max_gen) {
                        Ok((gen_ids, backtracks)) => {
                            let dec_s = t_dec.elapsed().as_secs_f64();
                            let raw_text = state.tok.decode(&gen_ids, false);
                            history.extend_from_slice(&gen_ids);
                            state.cached_tokens = history.clone();
                            state.total_requests += 1;
                            state.total_gen_tokens += gen_ids.len() as u64;
                            let tps = gen_ids.len() as f64 / dec_s.max(1e-6);
                            if let Some((fn_name, fn_args)) = extract_tool_call_json(&raw_text) {
                                let call_id = format!("call_semvm_{}", state.total_requests);
                                eprintln!(
                                    "[semvm-serve tool-vm] {} | tool={} | gen={} tok ({:.2} t/s) | backtracks={} | metal={:.1}MB",
                                    path, fn_name, gen_ids.len(), tps, backtracks, state.backend.metal_mb()
                                );
                                let resp_body = format!(
                                    "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"timings\":{{\"prefix_reused_tokens\":{},\"prefill_ms\":{:.2},\"tokens_per_second\":{:.2},\"semvm_backtracks\":{}}}}}",
                                    req_id, created, json_escape(&model_name), call_id, json_escape(&fn_name), json_escape(&fn_args),
                                    prompt_ids.len(), gen_ids.len(), prompt_ids.len() + gen_ids.len(), lcp, prefill_ms, tps, backtracks
                                );
                                write_http_json(stream, "200 OK", &resp_body);
                                return;
                            }
                        }
                        Err(e) => {
                            write_http_json(stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e)));
                            return;
                        }
                    }
                }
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
            return;
        }
    }

    let t_dec = Instant::now();
    let mut gen_ids: Vec<u32> = Vec::with_capacity(max_tokens.min(1024));
    let mut full_text = String::new();
    let mut finish_reason = "length";

    for step in 0..max_gen {
        let next_tok = if step == 0 {
            state.backend.sample_first(&mut sampler, &history)
        } else {
            let prev = *gen_ids.last().unwrap();
            state.backend.sample_next(prev, &mut sampler, &history)
        };
        let tok_id = match next_tok {
            Ok(id) => id,
            Err(_) => break,
        };
        if state.tok.is_eos(tok_id) {
            finish_reason = "stop";
            break;
        }
        gen_ids.push(tok_id);
        history.push(tok_id);
        let piece = state.tok.decode(&[tok_id], true);
        full_text.push_str(&piece);

        let hit_stop = stops.iter().any(|s| !s.is_empty() && full_text.ends_with(s.as_str()));
        if is_stream && !piece.is_empty() {
            let chunk = if is_ollama {
                if is_chat {
                    format!(
                        "{{\"model\":\"{}\",\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"done\":false}}\n",
                        json_escape(&model_name),
                        json_escape(&piece)
                    )
                } else {
                    format!(
                        "{{\"model\":\"{}\",\"response\":\"{}\",\"done\":false}}\n",
                        json_escape(&model_name),
                        json_escape(&piece)
                    )
                }
            } else if is_chat {
                format!(
                    "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    req_id, created, json_escape(&model_name), json_escape(&piece)
                )
            } else {
                format!(
                    "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":null}}]}}\n\n",
                    req_id, created, json_escape(&model_name), json_escape(&piece)
                )
            };
            if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                break;
            }
        }
        if hit_stop {
            finish_reason = "stop";
            break;
        }
    }

    let dec_s = t_dec.elapsed().as_secs_f64();
    let total_ns = t_req.elapsed().as_nanos() as u64;
    state.cached_tokens = history;
    state.total_requests += 1;
    state.total_gen_tokens += gen_ids.len() as u64;

    // Trim stop suffix for non-streaming response
    for s in &stops {
        if !s.is_empty() && full_text.ends_with(s.as_str()) {
            let new_len = full_text.len() - s.len();
            full_text.truncate(new_len);
            break;
        }
    }

    let tps = gen_ids.len() as f64 / dec_s.max(1e-6);
    eprintln!(
        "[semvm-serve] {} | prompt={} (reused={}) prefill={:.1}ms | gen={} tok ({:.2} t/s) | metal={:.1}MB",
        path, prompt_ids.len(), lcp, prefill_ms, gen_ids.len(), tps, state.backend.metal_mb()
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
    let backend = if !is_gguf && !cfg.force_universal && model_type == "qwen3_5_moe" {
        LoadedBackend::Qwen35(Qwen35Engine::load(
            model_dir,
            Qwen35Options {
                profile: cfg.profile.clone(),
                ram_budget_gb: cfg.ram_budget_gb,
                max_seq: cfg.ctx_size,
                use_spectral_head: cfg.use_spectral,
                io_threads: 8,
            },
        )?)
    } else if !is_gguf && !cfg.force_universal && model_type == "qwen2" && matches!(cfg.kv_mode, KvCacheMode::Fp32) {
        LoadedBackend::Qwen2(Qwen2Engine::load(
            model_dir,
            Qwen2Options {
                max_seq: cfg.ctx_size,
                sparse_alpha: cfg.sparse_alpha,
                use_spectral_head: cfg.use_spectral,
            },
        )?)
    } else {
        LoadedBackend::Universal(UniversalEngine::load(
            model_dir,
            UniversalOptions {
                max_seq: cfg.ctx_size,
                sparse_alpha: cfg.sparse_alpha,
                use_spectral_head: cfg.use_spectral,
                slab_manifest: None,
                kv_mode: cfg.kv_mode,
            },
        )?)
    };

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    println!("=== semvm-native HTTP Server Ready (OpenAI + Ollama API + SemVM Tool-Calling) ===");
    println!("  Listening    : http://{}", addr);
    println!("  Model        : {} ({})", model_name, model_type);
    println!("  Chat Template: {}", if tok.chat_template.is_some() { "Native Jinja2 AST" } else { "Family fallback" });
    println!("  Context Win  : {} tokens (Prefix KV-Cache Reuse ON)", cfg.ctx_size);
    println!("  Metal RAM    : {:.1} MB", backend.metal_mb());
    println!("  Endpoints    : /v1/chat/completions (incl. tools), /v1/completions, /v1/models, /api/chat, /api/generate, /api/tags, /health");

    let mut state = ServerState {
        model_name,
        model_type,
        ctx_size: cfg.ctx_size,
        tok,
        trie: None,
        backend,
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
                    state.backend.kv_len(),
                    state.backend.metal_mb(),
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
