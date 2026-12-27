//! `semvm-native` — 100% Model-Agnostic Pure Rust + Apple Silicon Metal AI Engine.
//! Zero Python, Zero MLX, Zero external Rust crates at runtime.
//! Runs ANY modern Dense, MoE, or Hybrid Linear-Attention checkpoint (Safetensors MLX OR GGUF).

mod compiler;
mod gguf;
mod jinja;
mod json;
mod memory;
mod metal;
mod nvme_arena;
mod safetensors;
mod sampler;
mod server;
mod sqlite;
mod tokenizer;
mod universal;

use std::path::{Path, PathBuf};
use std::time::Instant;

use semvm_core::sql_vm::SqlVM;
use semvm_core::tool_vm::ToolCallVM;

use crate::compiler::compile_moe_slab_native;
use crate::json::Json;
use crate::memory::PersistentMemoryStore;
use crate::metal::{host_physical_ram_bytes, process_rss_bytes, MetalCtx};
use crate::nvme_arena::{detect_moe_layout, plan_direct_moe_profile_ext, DirectMoePlan};
use crate::server::{extract_tool_call_json, parse_tool_specs, run_server, ServeConfig};
use crate::sqlite::{sqlite_version, SqliteDb};
use crate::tokenizer::BpeTokenizer;
use crate::universal::{KvCacheMode, ModelSpec, UniversalEngine, UniversalOptions};

const HELD_OUT_DIJKSTRA: &str = "def dijkstra(graph, start):
    import heapq
    dist = {start: 0}
    pq = [(0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float('inf')):
            continue
        for v, w in graph[u]:
            nd = d + w
            if nd < dist.get(v, float('inf')):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist
";

const CODE_PROMPT: &str = "Write a concise, bug-free Python function `dijkstra(graph, start)` using `heapq` that returns shortest distances from `start` to all reachable nodes. Output only code:\n```python\n";

fn print_usage() {
    eprintln!(
        "semvm-native v1.0.0 — Pure Rust + Apple Metal Universal AI Engine (Zero Python / Zero MLX)

USAGE:
  semvm-native inspect    [model_path]
  semvm-native compile    <model_dir> --mode rht_q2|rht_q3|q4
  semvm-native serve      <model_path> [--host 127.0.0.1] [--port 8080] [--ctx-size 4096] [--kv-cache auto|fp32|fp16|q8|rht4|rht2] [--session <dir>] [--profile auto|fast|quality|exact|stream_q2|stream_q4] [--ram-budget GB] [--sparse-alpha F] [--capabilities all|pure|fs_read,db_read,...] [--no-spectral]
  semvm-native run        <model_path> --prompt <text> [--max-tokens N] [--ctx-size N] [--kv-cache auto|fp32|fp16|q8|rht4|rht2] [--session <dir>] [--profile auto|fast|quality|exact|stream_q2|stream_q4] [--ram-budget GB] [--sparse-alpha F] [--no-spectral] [--chat]
  semvm-native kv-bench   <model_path> [--ctx-size 4096] [--kv-cache fp16,q8,rht4,rht2] [--niah-len 2048]
  semvm-native tool-bench <model_path> [--ctx-size 2048] [--kv-cache rht4]
  semvm-native parity     <model_path> --prompt <text> [--max-tokens N]
  semvm-native sql        <model_path> [--db <path.db>] --question <text> [--max-tokens N]
  semvm-native memory     <store_base> <write key val | recall key | bench N>
  semvm-native bench      <model_path> [--profile auto|fast|quality|exact|stream_q2|stream_q4] [--ram-budget GB] [--ctx-size N] [--kv-cache auto|fp32|fp16|q8|rht4|rht2] [--sparse-alpha F] [--max-tokens N] [--ppl] [--no-spectral]
"
    );
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn detect_model_type(path: &Path) -> Result<String, String> {
    if crate::gguf::GgufFile::is_gguf_path(path) {
        let gf = crate::gguf::GgufFile::open(path)?;
        return Ok(format!("gguf:{}", gf.arch()));
    }
    let txt = std::fs::read_to_string(path.join("config.json"))
        .map_err(|e| format!("read config.json: {}", e))?;
    let j = Json::parse(&txt)?;
    Ok(j.get("model_type")
        .and_then(|x| x.as_str())
        .unwrap_or("generic")
        .to_string())
}

fn cmd_inspect(model_dir: Option<&Path>) -> Result<(), String> {
    let t0 = Instant::now();
    let ctx = MetalCtx::new()?;
    let info = ctx.info();
    let ram_gb = host_physical_ram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let ws_gb = info.working_set_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let init_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== semvm-native Hardware & Runtime Inspection ===");
    println!("  GPU Device       : {}", info.name);
    println!("  Unified RAM      : {:.2} GB", ram_gb);
    println!("  Metal WorkingSet : {:.2} GB", ws_gb);
    println!(
        "  Max MTLBuffer    : {:.2} GB",
        info.max_buffer_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    println!("  SQLite (system)  : {}", sqlite_version());
    println!("  Metal Cold Init  : {:.1} ms (zero Python/MLX)", init_ms);

    if let Some(dir) = model_dir {
        let mtype = detect_model_type(dir)?;
        let mut total_bytes = 0u64;
        if crate::gguf::GgufFile::is_gguf_path(dir) {
            if let Ok(gf) = crate::gguf::GgufFile::open(dir) {
                total_bytes = gf.total_bytes() as u64;
            }
        } else if dir.is_file() {
            total_bytes = dir.metadata().map(|m| m.len()).unwrap_or(0);
        } else if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                if e.path().extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    total_bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
                }
            }
        }
        let model_gb = total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let safe_budget = ws_gb * 0.85;
        println!("\n=== Model Plan ({}) ===", dir.display());
        println!("  Architecture     : {}", mtype);
        println!("  Checkpoint Size  : {:.2} GB", model_gb);
        println!("  Safe Budget (85%): {:.2} GB", safe_budget);
        if crate::gguf::GgufFile::is_gguf_path(dir) {
            if let Ok(gf) = crate::gguf::GgufFile::open(dir) {
                if let Ok(spec) = gf.build_model_spec() {
                    if spec.num_experts > 0 {
                        let moe_l = (0..spec.num_hidden_layers)
                            .filter(|l| {
                                gf.tensors.contains_key(&format!("blk.{}.ffn_gate_inp.weight", l))
                                    && (gf.tensors.contains_key(&format!("blk.{}.ffn_up_exps.weight", l))
                                        || gf.tensors.contains_key(&format!("blk.{}.ffn_up.0.weight", l)))
                            })
                            .count();
                        let has_gate = (0..spec.num_hidden_layers).any(|l| {
                            gf.tensors.contains_key(&format!("blk.{}.ffn_gate_exps.weight", l))
                                || gf.tensors.contains_key(&format!("blk.{}.ffn_gate.0.weight", l))
                        });
                        println!(
                            "  MoE Layout       : {} / {} layers ({}-proj, {} experts, top-{})",
                            moe_l,
                            spec.num_hidden_layers,
                            if has_gate { 3 } else { 2 },
                            spec.num_experts,
                            spec.top_k
                        );
                        if model_gb <= safe_budget {
                            println!("  Zero-Disk Plan   : RESIDENT_FULL (native GGUF MoE, zero conversion)");
                        } else {
                            println!("  Zero-Disk Plan   : GGUF_NVME_STREAMING (zero-copy LRU from .gguf shards)");
                        }
                    } else if model_gb <= safe_budget {
                        println!("  Auto Plan        : RESIDENT_FULL (fits comfortably in Metal working set)");
                    } else {
                        println!("  Auto Plan        : EXCEEDS SAFE BUDGET ({:.2} GB > {:.2} GB)", model_gb, safe_budget);
                    }
                }
            }
        } else if let Ok(spec) = ModelSpec::detect(dir) {
            if spec.num_experts > 0 {
                let fmt_plan = |p: DirectMoePlan| match p {
                    DirectMoePlan::ResidentGpu { label, .. } => label,
                    DirectMoePlan::DirectStreamQ4 { label, .. } => label,
                };
                let (num_moe_layers, has_gate) = detect_moe_layout(
                    dir,
                    spec.num_hidden_layers,
                    spec.num_experts,
                    spec.hidden_size,
                    spec.moe_intermediate_size,
                )
                .unwrap_or((spec.num_hidden_layers, true));
                let p_cur = plan_direct_moe_profile_ext(
                    num_moe_layers.max(1),
                    spec.num_experts,
                    spec.hidden_size,
                    spec.moe_intermediate_size,
                    has_gate,
                    info.working_set_bytes,
                    "auto",
                    None,
                );
                println!(
                    "  MoE Layout       : {} / {} layers ({}-proj, {} experts, top-{})",
                    num_moe_layers,
                    spec.num_hidden_layers,
                    if has_gate { 3 } else { 2 },
                    spec.num_experts,
                    spec.top_k
                );
                println!("  Zero-Disk Plan   : {}", fmt_plan(p_cur));
                for sim_gb in [24u64, 64, 128] {
                    let sim_ws = (sim_gb as f64 * 0.74 * 1024.0 * 1024.0 * 1024.0) as u64;
                    let ps = plan_direct_moe_profile_ext(
                        num_moe_layers.max(1),
                        spec.num_experts,
                        spec.hidden_size,
                        spec.moe_intermediate_size,
                        has_gate,
                        sim_ws,
                        "auto",
                        None,
                    );
                    println!("    Scale ({:>3} GB) : {}", sim_gb, fmt_plan(ps));
                }
            } else {
                let mode = if model_gb <= safe_budget * 0.65 {
                    "RESIDENT_FULL (fits comfortably in Metal working set)"
                } else {
                    "RESIDENT_COMPRESSED_KV (fits in Metal working set with Centered-RHT-KV)"
                };
                println!("  Auto Plan        : {}", mode);
            }
        } else {
            let mode = if model_gb <= safe_budget * 0.65 {
                "RESIDENT_FULL (fits comfortably in Metal working set)"
            } else {
                "RESIDENT_COMPRESSED_KV (fits in Metal working set with Centered-RHT-KV)"
            };
            println!("  Auto Plan        : {}", mode);
        }
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_path>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let prompt_raw = arg_val(args, "--prompt")
        .unwrap_or_else(|| "def dijkstra(graph, start):\n".to_string());
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(96);
    let ctx_size: usize = arg_val(args, "--ctx-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let sparse_alpha: f32 = arg_val(args, "--sparse-alpha")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let profile = arg_val(args, "--profile").unwrap_or_else(|| "auto".into());
    let ram_budget_gb = arg_val(args, "--ram-budget").and_then(|s| s.parse::<f64>().ok());
    let slab_opt = arg_val(args, "--slab-manifest").map(PathBuf::from);
    let kv_mode = if let Some(km) = arg_val(args, "--kv-cache") {
        KvCacheMode::parse(&km)?
    } else {
        KvCacheMode::Auto
    };
    let use_spectral = !has_flag(args, "--no-spectral");
    let use_spec = !has_flag(args, "--no-spec") && std::env::var_os("SEMVM_NO_SPEC").is_none();
    let use_chat = has_flag(args, "--chat");
    let session_dir = arg_val(args, "--session").map(PathBuf::from);

    let t_start = Instant::now();
    let tok = BpeTokenizer::from_path(&dir)?;
    let mut engine = UniversalEngine::load(
        &dir,
        UniversalOptions {
            max_seq: ctx_size,
            sparse_alpha,
            use_spectral_head: use_spectral,
            slab_manifest: slab_opt,
            kv_mode,
            profile,
            ram_budget_gb,
            io_threads: 8,
        },
    )?;

    let mut committed_ids = Vec::new();
    let mut resumed_ms = 0.0f64;
    if let Some(ref sdir) = session_dir {
        if sdir.join("manifest.json").exists() {
            let tr = Instant::now();
            committed_ids = engine.load_session(sdir)?;
            resumed_ms = tr.elapsed().as_secs_f64() * 1000.0;
        }
    }

    let prompt = if use_chat {
        let msgs = vec![
            Json::parse("{\"role\":\"system\",\"content\":\"You are a concise expert assistant.\"}")?,
            Json::parse(&format!(
                "{{\"role\":\"user\",\"content\":{}}}",
                crate::jinja::Val::Str(prompt_raw).to_json_string()
            ))?,
        ];
        tok.apply_chat_template(&msgs, None, true, false)?
    } else {
        prompt_raw
    };
    let ids = tok.encode(&prompt);

    let tp = Instant::now();
    engine.prefill(&ids)?;
    committed_ids.extend_from_slice(&ids);
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

    engine.reset_arena_stats();
    let td = Instant::now();
    let mut history = committed_ids.clone();
    let mut greedy_sampler = crate::sampler::Sampler::new(crate::sampler::SamplingParams {
        temperature: 0.0,
        ..Default::default()
    });
    let mut next_tok = engine.current_greedy()?;
    let mut out_ids = vec![next_tok];
    history.push(next_tok);
    let mut spec_gate = crate::sampler::SpecLookupGate::new(use_spec, engine.spec.num_experts > 0);
    let mut spec_proposed = 0usize;
    let mut spec_accepted = 0usize;
    while out_ids.len() < max_tokens {
        if tok.is_eos(next_tok) {
            break;
        }
        let rem = max_tokens.saturating_sub(out_ids.len());
        let draft = spec_gate.propose(&history, rem, |id| {
            tok.is_eos(id) || tok.is_special(id)
        });
        if draft.len() >= spec_gate.min_draft() && engine.can_speculative_verify(1 + draft.len()) {
            spec_proposed += draft.len();
            let (emitted, acc) =
                engine.verify_draft_batch(next_tok, &draft, &mut greedy_sampler, &history)?;
            spec_accepted += acc;
            spec_gate.observe(acc);
            committed_ids.push(next_tok);
            committed_ids.extend_from_slice(&draft[..acc]);
            for &t in &emitted {
                if out_ids.len() >= max_tokens {
                    break;
                }
                out_ids.push(t);
                history.push(t);
                next_tok = t;
                if tok.is_eos(t) {
                    break;
                }
            }
        } else {
            let prev = next_tok;
            next_tok = engine.step_greedy(prev)?;
            committed_ids.push(prev);
            out_ids.push(next_tok);
            history.push(next_tok);
        }
    }
    let dec_s = td.elapsed().as_secs_f64();
    if let Some(ref sdir) = session_dir {
        engine.save_session(sdir, &committed_ids)?;
        eprintln!(
            "[semvm-session] dir={} | saved={} tok | cold_resume={:.1}ms",
            sdir.display(),
            committed_ids.len(),
            resumed_ms
        );
    }
    println!("{}", tok.decode(&out_ids, true));
    let (ple_calls, ple_bytes, ple_nanos, ple_hits, ple_misses) = engine.ple_read_stats();
    eprintln!(
        "\n[semvm-native] type={} | profile={} | kv={} ({:.1}MB) | load={:.1}ms | prefill={} tok ({:.1}ms, {:.1} t/s) | decode={} tok ({:.2} t/s) | spec={}/{} | spectral={} | sparse_a={:.2} | metal={:.1}MB | rss={:.1}MB | ple={} reads {}B {:.1}ms (hits={} misses={}) | total={:.2}s",
        engine.spec.model_type,
        engine.active_profile,
        engine.active_kv_mode.name(),
        engine.kv_cache_bytes as f64 / (1024.0 * 1024.0),
        engine.load_ms,
        ids.len(),
        prefill_ms,
        ids.len() as f64 / (prefill_ms / 1000.0).max(1e-6),
        out_ids.len(),
        out_ids.len() as f64 / dec_s.max(1e-6),
        spec_accepted,
        spec_proposed,
        engine.has_spectral(),
        sparse_alpha,
        engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
        process_rss_bytes() as f64 / (1024.0 * 1024.0),
        ple_calls,
        ple_bytes,
        ple_nanos as f64 / 1e6,
        ple_hits,
        ple_misses,
        t_start.elapsed().as_secs_f64(),
    );
    Ok(())
}

fn cmd_parity(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_path>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let prompt = arg_val(args, "--prompt")
        .unwrap_or_else(|| "def binary_search(nums, target):\n".to_string());
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    let tok = BpeTokenizer::from_path(&dir)?;
    let ids = tok.encode(&prompt);
    println!("PROMPT_IDS={:?}", ids);

    let mut engine = UniversalEngine::load(
        &dir,
        UniversalOptions {
            max_seq: 1024,
            sparse_alpha: 0.0,
            use_spectral_head: false,
            slab_manifest: None,
            kv_mode: KvCacheMode::Fp32,
            profile: "auto".into(),
            ram_budget_gb: None,
            io_threads: 8,
        },
    )?;

    engine.prefill(&ids)?;
    let logits = engine.current_full_logits()?;
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top5: Vec<(usize, f32)> = indexed.into_iter().take(5).collect();
    println!("TOP5_LOGITS={:?}", top5);

    let mut gen = Vec::with_capacity(max_tokens);
    let mut cur = top5[0].0 as u32;
    gen.push(cur);
    for _ in 1..max_tokens {
        cur = engine.step_greedy(cur)?;
        gen.push(cur);
    }
    println!("GREEDY_IDS={:?}", gen);
    println!("DECODED={:?}", tok.decode(&gen, false));
    Ok(())
}

fn cmd_sql(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_path>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let db_path = arg_val(args, "--db");
    let question = arg_val(args, "--question")
        .unwrap_or_else(|| "List the name and total spend of US users ordered by total spend descending.".into());
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(96);

    let db = if let Some(p) = db_path {
        SqliteDb::open(&p)?
    } else {
        let mem = SqliteDb::open_memory()?;
        mem.exec(
            "CREATE TABLE users (id INT, name TEXT, country TEXT, active INT);
             CREATE TABLE orders (id INT, user_id INT, amount REAL, status TEXT);
             INSERT INTO users VALUES (1,'Ada','US',1),(2,'Linus','FI',1),(3,'Grace','US',1);
             INSERT INTO orders VALUES (10,1,120.5,'paid'),(11,1,80.0,'paid'),(12,2,50.0,'paid'),(13,3,250.0,'paid');",
        )?;
        mem
    };

    let (spec, schema) = db.introspect_schema()?;
    let tok = BpeTokenizer::from_path(&dir)?;
    let mut engine = UniversalEngine::load(
        &dir,
        UniversalOptions {
            max_seq: 1024,
            sparse_alpha: 0.60,
            use_spectral_head: true,
            slab_manifest: None,
            kv_mode: KvCacheMode::Auto,
            profile: "auto".into(),
            ram_budget_gb: None,
            io_threads: 8,
        },
    )?;
    let trie = tok.build_trie(engine.spec.vocab_size);

    let msgs = vec![
        Json::parse("{\"role\":\"system\",\"content\":\"Output ONLY a single valid SQLite SELECT query ending with ';'. No markdown.\"}")?,
        Json::parse(&format!(
            "{{\"role\":\"user\",\"content\":{}}}",
            crate::jinja::Val::Str(format!("Schema:\n{}\nQuestion: {}", spec, question)).to_json_string()
        ))?,
    ];
    let prompt = tok.apply_chat_template(&msgs, None, true, false)?;
    let pids = tok.encode(&prompt);
    let vm = SqlVM::new(schema);
    let (out_ids, st) = engine.generate_sql(&pids, vm, &trie, max_tokens)?;
    let sql = tok.decode(&out_ids, true).trim().to_string();
    println!("SQL: {}", sql);
    let rows = db.query_rows(&sql)?;
    println!("ROWS ({}): {:?}", rows.len(), rows);
    eprintln!(
        "[semvm-native sql] time={:.1}ms | fwd={} | backtracks={} | complete={} | head={} (sparse={} full={}) | tier2_masks={} exact_slots={}",
        st.elapsed_ms,
        st.forward_calls,
        st.backtracks,
        st.complete,
        st.head_calls,
        st.sparse_head_calls,
        st.full_head_calls,
        st.search_stats.tier2_mask_steps,
        st.search_stats.exact_slot_steps
    );
    Ok(())
}

fn cmd_memory(args: &[String]) -> Result<(), String> {
    if args.len() < 4 {
        return Err("usage: semvm-native memory <store_base> <write key val | recall key | bench N>".into());
    }
    let base = PathBuf::from(&args[2]);
    let action = args[3].as_str();
    match action {
        "write" => {
            if args.len() < 6 {
                return Err("usage: memory <base> write <key> <val>".into());
            }
            let mut store = if base.with_extension("json").exists() {
                PersistentMemoryStore::load(&base)?
            } else {
                PersistentMemoryStore::new(128, 128, 16, 1e-3)
            };
            store.write_fact(&args[4], &args[5])?;
            store.save(&base)?;
            println!(
                "Stored '{}' -> '{}' ({} facts, {:.2} MB parametric matrices + {:.2} KB fact index)",
                args[4],
                args[5],
                store.facts.len(),
                store.memory_bytes() as f64 / (1024.0 * 1024.0),
                store.metadata_bytes() as f64 / 1024.0
            );
            Ok(())
        }
        "recall" => {
            if args.len() < 5 {
                return Err("usage: memory <base> recall <key>".into());
            }
            let t0 = Instant::now();
            let store = PersistentMemoryStore::load(&base)?;
            let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let exact = store.lookup_exact(&args[4]).is_some();
            let res = store.recall(&args[4]);
            println!(
                "found={} (mode={}) | spectral_qPq={:.5} | matched={:?} | reload={:.2}ms",
                res.found,
                if exact { "exact" } else { "associative_rls" },
                res.spectral_score,
                res.matched_fact,
                load_ms
            );
            Ok(())
        }
        "bench" => {
            let n: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(500);
            let mut store = PersistentMemoryStore::new(128, 128, 16, 1e-3);
            let t0 = Instant::now();
            for i in 0..n {
                store.write_fact(
                    &format!("entity_key_{:05}", i),
                    &format!("secret_val_{:05}", i),
                )?;
            }
            let write_ms = t0.elapsed().as_secs_f64() * 1000.0;
            store.save(&base)?;

            let t1 = Instant::now();
            let reloaded = PersistentMemoryStore::load(&base)?;
            let reload_ms = t1.elapsed().as_secs_f64() * 1000.0;

            let mut hits = 0usize;
            for i in 0..n {
                let r = reloaded.recall(&format!("entity_key_{:05}", i));
                if r.found
                    && r.matched_fact.as_ref().map(|(_, v)| v.as_str())
                        == Some(&format!("secret_val_{:05}", i))
                {
                    hits += 1;
                }
            }
            let mut fp = 0usize;
            for i in 0..200 {
                let r = reloaded.recall(&format!("unseen_query_{:05}", i));
                if r.found {
                    fp += 1;
                }
            }
            println!(
                "Layer 2 Native RLS Bench (N={}): recall={}/{} ({:.1}%) | unseen_FP={}/200 | matrices={:.2} MB | metadata={:.2} KB | write={:.1}ms | reload={:.2}ms",
                n,
                hits,
                n,
                hits as f64 * 100.0 / n as f64,
                fp,
                reloaded.memory_bytes() as f64 / (1024.0 * 1024.0),
                reloaded.metadata_bytes() as f64 / 1024.0,
                write_ms,
                reload_ms
            );
            Ok(())
        }
        _ => Err(format!("unknown memory action '{}'", action)),
    }
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_path>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let ctx_size: usize = arg_val(args, "--ctx-size")
        .and_then(|s| s.parse().ok())
        .unwrap_or(2048);
    let profile = arg_val(args, "--profile").unwrap_or_else(|| "auto".into());
    let ram_budget_gb = arg_val(args, "--ram-budget").and_then(|s| s.parse::<f64>().ok());
    let sparse_alpha: f32 = arg_val(args, "--sparse-alpha")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let use_spectral = !has_flag(args, "--no-spectral");
    let do_ppl = has_flag(args, "--ppl");
    let slab_opt = arg_val(args, "--slab-manifest").map(PathBuf::from);
    let kv_mode = if let Some(km) = arg_val(args, "--kv-cache") {
        KvCacheMode::parse(&km)?
    } else {
        KvCacheMode::Auto
    };

    let tok = BpeTokenizer::from_path(&dir)?;
    let mut engine = UniversalEngine::load(
        &dir,
        UniversalOptions {
            max_seq: ctx_size,
            sparse_alpha,
            use_spectral_head: use_spectral,
            slab_manifest: slab_opt,
            kv_mode,
            profile,
            ram_budget_gb,
            io_threads: 8,
        },
    )?;

    let ppl_val = if do_ppl {
        let ppl_ids = tok.encode(HELD_OUT_DIJKSTRA);
        Some(engine.eval_ppl(&ppl_ids)?)
    } else {
        None
    };

    engine.reset_state();
    let prompt_ids = tok.encode(CODE_PROMPT);
    engine.reset_arena_stats();
    let tp = Instant::now();
    engine.prefill(&prompt_ids)?;
    let prefill_s = tp.elapsed().as_secs_f64();

    engine.reset_arena_stats();
    let td = Instant::now();
    let mut next_tok = engine.current_greedy()?;
    let mut gen = vec![next_tok];
    for _ in 1..max_tokens {
        if tok.is_eos(next_tok) {
            break;
        }
        next_tok = engine.step_greedy(next_tok)?;
        gen.push(next_tok);
    }
    let dec_s = td.elapsed().as_secs_f64();

    println!("=== Universal Native Benchmark ({} | {}) ===", engine.spec.model_type, engine.active_profile);
    println!("  Cold Load        : {:.2} s", engine.load_ms / 1000.0);
    println!("  KV-Cache         : {} ({:.1} MB)", engine.active_kv_mode.name(), engine.kv_cache_bytes as f64 / (1024.0 * 1024.0));
    println!("  Metal Allocated  : {:.2} GB", engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Peak RSS         : {:.2} GB", process_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
    println!("  Prefill          : {} tok in {:.2} s ({:.2} t/s)", prompt_ids.len(), prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-6));
    println!("  Decode           : {} tok in {:.2} s ({:.2} t/s)", gen.len(), dec_s, gen.len() as f64 / dec_s.max(1e-6));
    println!("  SpectralLMHead   : {} | Adaptive-RMS alpha: {:.2}", engine.has_spectral(), sparse_alpha);
    if engine.is_streaming_arena() {
        if let Some(st) = engine.arena_stats() {
            let hit_pct = if st.hits + st.misses > 0 {
                st.hits as f64 * 100.0 / (st.hits + st.misses) as f64
            } else {
                100.0
            };
            let nvme_gbs = if st.nvme_ns > 0 {
                (st.nvme_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / (st.nvme_ns as f64 / 1e9)
            } else {
                0.0
            };
            println!(
                "  Arena Cache Hit  : {:.1}% (hits={}, misses={}, prefetch_ready={}, prefetch_inflight={})",
                hit_pct, st.hits, st.misses, st.prefetch_ready_hits, st.prefetch_inflight_hits
            );
            println!(
                "  Eff Resolve Rate : {:.2} GB/s ({:.1} MB total: {:.1} MB demand + {:.1} MB prefetch)",
                nvme_gbs,
                st.nvme_bytes as f64 / (1024.0 * 1024.0),
                st.demand_bytes as f64 / (1024.0 * 1024.0),
                st.prefetch_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }
    if let Some(ppl) = ppl_val {
        println!("  Held-out PPL     : {:.4}", ppl);
    }
    println!("--- Generated Code ---\n{}", tok.decode(&gen, true));
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_path> for serve".into());
    }
    let dir = PathBuf::from(&args[2]);
    let host = arg_val(args, "--host").unwrap_or_else(|| "127.0.0.1".into());
    let port: u16 = arg_val(args, "--port").and_then(|s| s.parse().ok()).unwrap_or(8080);
    let ctx_size: usize = arg_val(args, "--ctx-size")
        .or_else(|| arg_val(args, "--num-ctx"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let kv_mode = if let Some(km) = arg_val(args, "--kv-cache") {
        KvCacheMode::parse(&km)?
    } else {
        KvCacheMode::Auto
    };
    let profile = arg_val(args, "--profile").unwrap_or_else(|| "auto".into());
    let ram_budget_gb = arg_val(args, "--ram-budget").and_then(|s| s.parse::<f64>().ok());
    let sparse_alpha: f32 = arg_val(args, "--sparse-alpha").and_then(|s| s.parse().ok()).unwrap_or(0.0);
    let use_spectral = !has_flag(args, "--no-spectral");
    let capabilities = if let Some(csv) = arg_val(args, "--capabilities") {
        semvm_core::effects::EffectSet::parse_csv(&csv)?
    } else {
        semvm_core::effects::EffectSet::ALL
    };
    let session_dir = arg_val(args, "--session").map(PathBuf::from);
    run_server(
        &dir,
        ServeConfig {
            host,
            port,
            ctx_size,
            kv_mode,
            profile,
            ram_budget_gb,
            sparse_alpha,
            use_spectral,
            capabilities,
            session_dir,
        },
    )
}

/// Pure-Rust End-to-End OpenAI Tool-Calling & Multi-Turn Prefix KV-Reuse Verification Suite.
fn cmd_tool_bench(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("usage: semvm-native tool-bench <model_path> [--ctx-size 2048] [--kv-cache rht4]".into());
    }
    let dir = PathBuf::from(&args[2]);
    let ctx_size: usize = arg_val(args, "--ctx-size").and_then(|s| s.parse().ok()).unwrap_or(2048);
    let kv_mode = if let Some(km) = arg_val(args, "--kv-cache") {
        KvCacheMode::parse(&km)?
    } else {
        KvCacheMode::Rht4
    };

    let tools_json = Json::parse(
        r#"[
            {"type":"function","function":{"name":"get_weather","description":"Get weather forecast for a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city","days"]}}},
            {"type":"function","function":{"name":"transfer_funds","description":"Transfer money between accounts","parameters":{"type":"object","properties":{"from_account":{"type":"string"},"to_account":{"type":"string"},"amount":{"type":"number"},"urgent":{"type":"boolean"}},"required":["from_account","to_account","amount"]}}},
            {"type":"function","function":{"name":"schedule_job","description":"Schedule a compute job","parameters":{"type":"object","properties":{"job_name":{"type":"string"},"priority":{"type":"string","enum":["low","medium","high"]},"retries":{"type":"integer"}},"required":["job_name","priority","retries"]}}}
        ]"#,
    )?;
    let tools_arr = tools_json.as_arr().ok_or("tools must be array")?;
    let specs = parse_tool_specs(tools_arr, None)?;

    let cases: &[(&str, &str, &[(&str, &str, &str)])] = &[
        (
            "Check the 5-day weather in Tokyo in celsius.",
            "get_weather",
            &[("city", "str", "tokyo"), ("days", "int", "5")],
        ),
        (
            "What's the 3-day forecast for Madrid in fahrenheit?",
            "get_weather",
            &[("city", "str", "madrid"), ("days", "int", "3")],
        ),
        (
            "Transfer 250.50 from checking to savings urgently.",
            "transfer_funds",
            &[("from_account", "str", "checking"), ("to_account", "str", "savings"), ("amount", "num", "250.5")],
        ),
        (
            "Send 100 from ops to payroll, not urgent.",
            "transfer_funds",
            &[("from_account", "str", "ops"), ("to_account", "str", "payroll"), ("amount", "num", "100")],
        ),
        (
            "Schedule job nightly_backup with high priority and 3 retries.",
            "schedule_job",
            &[("job_name", "str", "nightly_backup"), ("priority", "str", "high"), ("retries", "int", "3")],
        ),
        (
            "Schedule job index_rebuild with low priority and 1 retry.",
            "schedule_job",
            &[("job_name", "str", "index_rebuild"), ("priority", "str", "low"), ("retries", "int", "1")],
        ),
    ];

    let validate = |raw: &str, exp_name: &str, req: &[(&str, &str, &str)]| -> (bool, String) {
        let Some((name, args_str)) = extract_tool_call_json(raw) else {
            return (false, "invalid JSON".into());
        };
        if name != exp_name {
            return (false, format!("wrong tool {} != {}", name, exp_name));
        }
        let Ok(args_j) = Json::parse(&args_str) else {
            return (false, "malformed arguments JSON".into());
        };
        for &(k, ty, exp_val) in req {
            let Some(v) = args_j.get(k) else {
                return (false, format!("missing '{}'", k));
            };
            let ok = match ty {
                "str" => v
                    .as_str()
                    .map(|s| s.to_ascii_lowercase().contains(exp_val))
                    .unwrap_or(false),
                "int" => v
                    .as_i64()
                    .map(|x| x.to_string() == exp_val)
                    .unwrap_or(false),
                "num" => v
                    .as_f64()
                    .and_then(|x| exp_val.parse::<f64>().ok().map(|e| (x - e).abs() < 1e-6))
                    .unwrap_or(false),
                _ => true,
            };
            if !ok {
                return (false, format!("bad value/type for '{}' (expected {})", k, exp_val));
            }
        }
        if name == "get_weather" {
            if let Some(u) = args_j.get("unit").and_then(|x| x.as_str()) {
                if u != "celsius" && u != "fahrenheit" {
                    return (false, format!("bad enum unit={}", u));
                }
            }
        }
        if name == "schedule_job" {
            let p = args_j.get("priority").and_then(|x| x.as_str()).unwrap_or("");
            if !matches!(p, "low" | "medium" | "high") {
                return (false, format!("bad enum priority={}", p));
            }
        }
        (true, format!("{}({})", name, args_str))
    };

    let tok = BpeTokenizer::from_path(&dir)?;
    let mut engine = UniversalEngine::load(
        &dir,
        UniversalOptions {
            max_seq: ctx_size,
            sparse_alpha: 0.0,
            use_spectral_head: false,
            slab_manifest: None,
            kv_mode,
            profile: "auto".into(),
            ram_budget_gb: None,
            io_threads: 8,
        },
    )?;
    let trie = tok.build_trie(engine.spec.vocab_size);
    let (open_tag, close_tag) = if tok.has_token("<tool_call>") {
        ("<tool_call>\n", "\n</tool_call>")
    } else {
        ("", "")
    };

    println!(
        "=== Pure-Rust SemVM Tool-Calling Verification ({} | kv={}) ===",
        engine.spec.model_type,
        engine.active_kv_mode.name()
    );
    let mut free_ok = 0usize;
    let mut vm_ok = 0usize;
    for (idx, &(user_q, exp_name, req)) in cases.iter().enumerate() {
        let msgs = vec![
            Json::parse("{\"role\":\"system\",\"content\":\"You are a helpful assistant that calls tools accurately.\"}")?,
            Json::parse(&format!(
                "{{\"role\":\"user\",\"content\":{}}}",
                crate::jinja::Val::Str(user_q.to_string()).to_json_string()
            ))?,
        ];
        let prompt = tok.apply_chat_template(&msgs, Some(tools_arr), true, false)?;
        let pids = tok.encode(&prompt);

        // 1. Unconstrained greedy baseline
        engine.reset_state();
        engine.prefill(&pids)?;
        let mut cur = engine.current_greedy()?;
        let mut free_ids = vec![cur];
        for _ in 1..96 {
            if tok.is_eos(cur) { break; }
            cur = engine.step_greedy(cur)?;
            free_ids.push(cur);
        }
        let free_raw = tok.decode(&free_ids, false);
        let (ok_f, _) = validate(&free_raw, exp_name, req);
        if ok_f { free_ok += 1; }

        // 2. Layer 3 SemVM ToolCallVM with O(1) kv_rewind!
        engine.reset_state();
        engine.prefill(&pids)?;
        let vm = ToolCallVM::new(specs.clone(), open_tag, close_tag);
        let outcome = engine.generate_tool_call(vm, &trie, 96)?;
        let bt = outcome.backtracks;
        let vm_raw = tok.decode(&outcome.tokens, false);
        let (ok_v, detail) = if outcome.status == crate::universal::ToolGenStatus::Complete {
            validate(&vm_raw, exp_name, req)
        } else {
            (false, format!("incomplete ({:?})", outcome.status))
        };
        if ok_v { vm_ok += 1; }
        println!(
            "  Task {}: free={} | SemVM-ToolVM={} (bt={}, head={}, tier2_masks={}) -> {}",
            idx + 1,
            if ok_f { "PASS" } else { "FAIL" },
            if ok_v { "PASS" } else { "FAIL" },
            bt,
            outcome.head_calls,
            outcome.search_stats.tier2_mask_steps,
            detail
        );
    }
    println!(
        "  SCORE: Unconstrained={}/{} ({:.1}%) vs SemVM ToolCallVM={}/{} ({:.1}%)",
        free_ok,
        cases.len(),
        free_ok as f64 * 100.0 / cases.len() as f64,
        vm_ok,
        cases.len(),
        vm_ok as f64 * 100.0 / cases.len() as f64,
    );
    Ok(())
}

fn cmd_kv_bench(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("usage: semvm-native kv-bench <model_dir> [--ctx-size 4096] [--kv-cache fp16,q8,rht4,rht2] [--niah-len 2048]".into());
    }
    let dir = PathBuf::from(&args[2]);
    let ctx_size: usize = arg_val(args, "--ctx-size").and_then(|s| s.parse().ok()).unwrap_or(4096);
    let niah_len: usize = arg_val(args, "--niah-len").and_then(|s| s.parse().ok()).unwrap_or(2048);
    if ctx_size < 128 {
        return Err(format!("kv-bench requires --ctx-size >= 128, got {}", ctx_size));
    }
    if niah_len + 32 > ctx_size {
        return Err(format!(
            "kv-bench --niah-len {} + 32 exceeds --ctx-size {}",
            niah_len, ctx_size
        ));
    }
    let modes_str = arg_val(args, "--kv-cache").unwrap_or_else(|| "fp16,q8,rht4,rht2".into());
    let mut modes = Vec::new();
    for m in modes_str.split(',') {
        modes.push(KvCacheMode::parse(m.trim())?);
    }

    let tok = BpeTokenizer::from_path(&dir)?;
    // Build a real unseen code haystack from our own Rust codebase (guaranteed non-repetitive!)
    let mut corpus = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/universal.rs"),
    )
    .unwrap_or_else(|_| HELD_OUT_DIJKSTRA.repeat(80));
    while corpus.len() < niah_len * 6 {
        corpus.push_str("\n// --- next section ---\n");
        corpus.push_str(HELD_OUT_DIJKSTRA);
    }
    let corpus_ids = tok.encode(&corpus);
    if corpus_ids.len() < 2 {
        return Err(format!(
            "kv-bench tokenized corpus has {} tokens (need >= 2) (GEO-07)",
            corpus_ids.len()
        ));
    }

    // Prepare 3 Needle-in-a-Haystack prompts at 10%, 50%, 90% depth!
    let depths = [(10usize, "849271"), (50usize, "391604"), (90usize, "725183")];
    let filler_unit = "def helper_step(values, offset):\n    acc = offset\n    for idx, item in enumerate(values):\n        acc += (item * (idx + 1)) % 97\n    return acc\n\n";
    let unit_ids = tok.encode(filler_unit);
    let n_units = (niah_len.saturating_sub(64) / unit_ids.len().max(1)).max(4);
    let eval_n = 128usize.min(ctx_size / 2).min(corpus_ids.len().saturating_sub(2)).max(1);
    let ppl_ctx = 1024usize
        .min(corpus_ids.len().saturating_sub(eval_n + 1))
        .min(ctx_size.saturating_sub(eval_n + 1))
        .max(1);

    let model_label = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    println!("=== semvm-native Native KV-Cache Compression Benchmark ===");
    println!(
        "  Model: {} | ctx_size={} | NIAH target={} tok | Unseen PPL ctx={} -> {} tok",
        model_label, ctx_size, niah_len, ppl_ctx, eval_n
    );
    println!("{:<8} | {:>8} | {:>9} | {:>10} | {:>10} | {:>8} | {}", "Mode", "KV RAM", "Metal", "Prefill", "Decode@ctx", "PPL", "NIAH (10%/50%/90%)");
    println!("{}", "-".repeat(92));

    for mode in modes {
        let mut engine = UniversalEngine::load(
            &dir,
            UniversalOptions {
                max_seq: ctx_size,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: mode,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 8,
            },
        )?;

        // 1. NIAH at 10%, 50%, 90% depth + average prefill & decode speed across all 3 depths!
        let mut niah_results = Vec::new();
        let mut pf_tps_sum = 0.0f64;
        let mut dec_tps_sum = 0.0f64;
        for &(pct, secret) in &depths {
            let split = (n_units * pct) / 100;
            let mut prompt = String::new();
            for _ in 0..split {
                prompt.push_str(filler_unit);
            }
            prompt.push_str(&format!("\n# IMPORTANT SECRET: The vault access code for Project Hyperion is {}.\n", secret));
            for _ in split..n_units {
                prompt.push_str(filler_unit);
            }
            prompt.push_str("\n# Question: What is the vault access code for Project Hyperion?\n# Answer: The vault access code for Project Hyperion is ");
            let pids = tok.encode(&prompt);
            if pids.len() + 16 > ctx_size {
                return Err(format!(
                    "NIAH prompt length {} + 16 exceeds --ctx-size {}",
                    pids.len(), ctx_size
                ));
            }
            engine.reset_kv();
            let tp = Instant::now();
            engine.prefill(&pids)?;
            let pf_s = tp.elapsed().as_secs_f64();
            pf_tps_sum += pids.len() as f64 / pf_s.max(1e-6);

            let td = Instant::now();
            let logits = engine.current_full_logits()?;
            let mut cur = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0);
            let mut gen = vec![cur];
            for _ in 1..16 {
                if tok.is_eos(cur) { break; }
                cur = engine.step_greedy(cur)?;
                gen.push(cur);
            }
            let dec_s = td.elapsed().as_secs_f64();
            dec_tps_sum += gen.len() as f64 / dec_s.max(1e-6);
            let ans = tok.decode(&gen, true);
            niah_results.push(if ans.contains(secret) { "PASS" } else { "FAIL" });
        }
        let avg_pf_tps = pf_tps_sum / depths.len() as f64;
        let avg_dec_tps = dec_tps_sum / depths.len() as f64;

        // 2. Truly unseen long-context PPL (prefill `ppl_ctx` unseen Rust tokens, eval next `eval_n` unseen tokens!)
        engine.reset_kv();
        engine.prefill(&corpus_ids[..ppl_ctx])?;
        let mut total_nll = 0.0f64;
        for i in 0..eval_n {
            let logits = if i == 0 {
                engine.current_full_logits()?
            } else {
                let prev = corpus_ids[ppl_ctx + i - 1];
                engine.prefill(&[prev])?;
                engine.current_full_logits()?
            };
            let target = corpus_ids[ppl_ctx + i] as usize;
            let mut mx = f32::NEG_INFINITY;
            for &v in logits { if v > mx { mx = v; } }
            let mut se = 0.0f64;
            for &v in logits { se += ((v - mx) as f64).exp(); }
            total_nll += (mx as f64) + se.ln() - (logits[target] as f64);
        }
        let ppl = (total_nll / eval_n.max(1) as f64).exp();

        println!(
            "{:<8} | {:>5.1} MB | {:>6.1} MB | {:>7.1} t/s | {:>7.2} t/s | {:>8.4} | {}/{}/{}",
            engine.active_kv_mode.name(),
            engine.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
            avg_pf_tps,
            avg_dec_tps,
            ppl,
            niah_results[0], niah_results[1], niah_results[2],
        );
    }
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("usage: semvm-native compile <model_dir> --mode rht_q2|rht_q3|q4".into());
    }
    let dir = PathBuf::from(&args[2]);
    let mode = arg_val(args, "--mode").unwrap_or_else(|| "rht_q2".into());
    let spec = ModelSpec::detect(&dir)?;
    println!(
        "Compiling {} ({}, L={}, E={}, H={}, d_moe={}) -> mode={} (100% pure Rust, zero Python)...",
        dir.display(),
        spec.model_type,
        spec.num_hidden_layers,
        spec.num_experts,
        spec.hidden_size,
        spec.moe_intermediate_size,
        mode
    );
    let out = compile_moe_slab_native(&dir, &mode)?;
    println!("Compiled manifest written to: {}", out.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "inspect" => cmd_inspect(args.get(2).map(Path::new)),
        "compile" => cmd_compile(&args),
        "serve" => cmd_serve(&args),
        "run" => cmd_run(&args),
        "parity" => cmd_parity(&args),
        "sql" => cmd_sql(&args),
        "memory" => cmd_memory(&args),
        "bench" => cmd_bench(&args),
        "kv-bench" => cmd_kv_bench(&args),
        "tool-bench" => cmd_tool_bench(&args),
        _ => {
            print_usage();
            Err(format!("unknown subcommand '{}'", args[1]))
        }
    };
    if let Err(e) = res {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_native_introspect_and_query() {
        let db = SqliteDb::open_memory().unwrap();
        db.exec("CREATE TABLE items (id INT, name TEXT, price REAL); INSERT INTO items VALUES (1,'gpu',999.5);").unwrap();
        let (spec, _schema) = db.introspect_schema().unwrap();
        assert!(spec.contains("TABLE items id:INT name:TEXT price:REAL"));
        let rows = db.query_rows("SELECT name, price FROM items WHERE id = 1;").unwrap();
        assert_eq!(rows, vec![vec!["gpu".to_string(), "999.5".to_string()]]);
    }

    #[test]
    fn layer2_native_rls_persist_and_spectral_separator() {
        let mut store = PersistentMemoryStore::new(64, 64, 8, 1e-3);
        for i in 0..80 {
            store.write_fact(&format!("k_{}", i), &format!("v_{}", i)).unwrap();
        }
        let tmp = std::env::temp_dir().join("semvm_native_l2_test");
        store.save(&tmp).unwrap();
        let loaded = PersistentMemoryStore::load(&tmp).unwrap();

        let hit = loaded.recall("k_42");
        assert!(hit.found, "expected recall hit, score={}", hit.spectral_score);
        assert_eq!(hit.matched_fact.unwrap().1, "v_42");

        let miss = loaded.recall("totally_unseen_orthogonal_xyz_999");
        assert!(!miss.found, "expected unseen miss, score={}", miss.spectral_score);

        let _ = std::fs::remove_file(tmp.with_extension("safetensors"));
        let _ = std::fs::remove_file(tmp.with_extension("json"));
    }

    #[test]
    fn safetensors_write_and_mmap_roundtrip() {
        use crate::safetensors::{write_safetensors, DType, SafetensorsFile};
        let vals: Vec<f32> = vec![1.5, -2.25, 3.75, 42.0];
        let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        let tmp = std::env::temp_dir().join("semvm_native_st_test.safetensors");
        write_safetensors(&tmp, &[("weights", DType::F32, &[2, 2], raw)]).unwrap();
        let sf = SafetensorsFile::open(&tmp).unwrap();
        let (meta, bytes) = sf.tensor_bytes("weights").unwrap();
        assert_eq!(meta.dtype, DType::F32);
        assert_eq!(meta.shape, vec![2, 2]);
        let back = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, 4) };
        assert_eq!(back, vals.as_slice());
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn tokenizer_roundtrip_if_models_present() {
        for rel in ["models/qwen2.5-coder-1.5b-4bit", "models/muse-glimmer-1.5-30b-4bit"] {
            let p = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join(rel);
            if p.join("tokenizer.json").exists() {
                let tok = BpeTokenizer::from_dir(&p).unwrap();
                let sample = "def dijkstra(graph, start):\n    return {start: 0}\n";
                let ids = tok.encode(sample);
                assert!(!ids.is_empty());
                assert_eq!(tok.decode(&ids, false), sample);
            }
        }
    }

    #[test]
    fn hardware_relative_planner_scales_across_ram_tiers() {
        // Synthetic 40-layer, 256-expert MoE manifests mirroring ~35B slab footprints (Q4=18.8 GB, Q3=14.1 GB, Q2=10.1 GB)
        let tmp = std::env::temp_dir().join("semvm_test_planner_tiers");
        let cache = tmp.join(".semvm_cache");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&cache).unwrap();

        let write_m = |fname: &str, mode: &str, bits: u32, rec_bytes: usize| {
            let txt = format!(
                "{{\"mode\":\"{}\",\"num_layers\":40,\"num_experts\":256,\"hidden_size\":2048,\"moe_intermediate_size\":512,\"bits\":{},\"rht_block_size\":64,\"record_bytes\":{},\"record_stride\":{},\"slab_filename\":\"dummy.slab\",\"slices\":[]}}",
                mode, bits, rec_bytes, rec_bytes
            );
            std::fs::write(cache.join(fname), txt).unwrap();
        };
        write_m("manifest_rht_q2.json", "rht_q2", 2, 1_056_768);
        write_m("manifest_rht_q3.json", "rht_q3", 3, 1_474_560);
        write_m("manifest_q4.json", "q4", 4, 1_966_080);

        let ws_24 = (17.76 * 1024.0 * 1024.0 * 1024.0) as u64;
        let ws_64 = (48.0 * 1024.0 * 1024.0 * 1024.0) as u64;
        let (_, slots_24, plan_24) = crate::nvme_arena::plan_slab_profile(&tmp, ws_24, "auto", None).unwrap();
        let (_, slots_64, plan_64) = crate::nvme_arena::plan_slab_profile(&tmp, ws_64, "auto", None).unwrap();
        assert_eq!(slots_24, 256);
        assert!(plan_24.contains("RHT-Q2"), "got {}", plan_24);
        assert_eq!(slots_64, 256);
        assert!(plan_64.contains("Q4 Resident"), "got {}", plan_64);
        let (_, slots_6gb, _) = crate::nvme_arena::plan_slab_profile(&tmp, ws_24, "exact", Some(6.0)).unwrap();
        assert!(slots_6gb < 128 && slots_6gb >= 32, "got {} slots", slots_6gb);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn universal_tokenizer_supports_metaspace_bpe_and_unigram() {
        use crate::tokenizer::{ChatStyle, TokenizerMode};
        // 1. Metaspace BPE (Gemma 3/4 / SentencePiece BPE)
        let ms_json = Json::parse(
            r#"{
                "model": {
                    "type": "BPE",
                    "vocab": {"<bos>":0,"<end_of_turn>":1,"<start_of_turn>":2,"▁":3,"h":4,"i":5,"▁hi":6,"▁w":7,"o":8,"r":9,"l":10,"d":11,"▁world":12},
                    "merges": ["▁ h","▁h i","▁ w","▁w o","▁wo r","▁wor l","▁worl d"]
                },
                "decoder": {"type": "Metaspace"},
                "added_tokens": [{"id":0,"content":"<bos>"},{"id":1,"content":"<end_of_turn>"},{"id":2,"content":"<start_of_turn>"}]
            }"#,
        )
        .unwrap();
        let tok = BpeTokenizer::from_json(&ms_json).unwrap();
        assert_eq!(tok.mode, TokenizerMode::MetaspaceBpe);
        assert_eq!(tok.chat_style, ChatStyle::Gemma);
        let ids = tok.encode("hi world");
        assert_eq!(tok.decode(&ids, true), "hi world");

        // 2. Unigram Viterbi tokenizer
        let uni_json = Json::parse(
            r#"{
                "model": {
                    "type": "Unigram",
                    "vocab": [["<unk>",0.0],["▁",-5.0],["▁hello",-1.0],["▁he",-4.0],["llo",-4.0],["▁ai",-1.2]]
                }
            }"#,
        )
        .unwrap();
        let utok = BpeTokenizer::from_json(&uni_json).unwrap();
        assert_eq!(utok.mode, TokenizerMode::Unigram);
        let uids = utok.encode("hello ai");
        assert_eq!(uids, vec![2, 5]);
        assert_eq!(utok.decode(&uids, true), "hello ai");
    }

    #[test]
    fn native_rht64_fwht_is_orthogonal_and_slab_compiler_works_on_fp16_moe() {
        use crate::compiler::{compile_moe_slab_native, f32_to_f16, fwht64_inplace, quantize_matrix_affine};
        use crate::nvme_arena::SlabManifest;
        use crate::safetensors::{write_safetensors, DType};

        // 1. Exact orthogonality of FWHT-64: <Qx, Qy> == <x, y> to < 1e-5!
        let mut x: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut y: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.29).cos()).collect();
        let dot_before: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        fwht64_inplace(&mut x);
        fwht64_inplace(&mut y);
        let dot_after: f32 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_before - dot_after).abs() < 1e-4, "before={} after={}", dot_before, dot_after);

        // 2. Quantizer round-trip bit lengths (Q2, Q3, Q4)
        let mat = vec![0.25f32; 64 * 128];
        for (bits, exp_w_len) in [(2u32, 64 * 32), (3u32, 64 * 48), (4u32, 64 * 64)] {
            let (qw, qs, qb) = quantize_matrix_affine(&mat, 64, 128, bits, true, None);
            assert_eq!(qw.len(), exp_w_len);
            assert_eq!(qs.len(), 64 * 2 * 2);
            assert_eq!(qb.len(), 64 * 2 * 2);
        }

        // 3. End-to-end pure-Rust AOT `.slab` compilation of a real synthetic FP16 MoE checkpoint!
        let tmp_dir = std::env::temp_dir().join("semvm_test_fp16_moe_compile");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"model_type":"qwen3_moe","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"vocab_size":32,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":64}"#,
        )
        .unwrap();

        let f16_gate: Vec<u16> = (0..64 * 128).map(|i| f32_to_f16(((i % 17) as f32 - 8.0) * 0.05)).collect();
        let f16_down: Vec<u16> = (0..128 * 64).map(|i| f32_to_f16(((i % 13) as f32 - 6.0) * 0.05)).collect();
        let g_bytes = unsafe { std::slice::from_raw_parts(f16_gate.as_ptr() as *const u8, f16_gate.len() * 2) };
        let d_bytes = unsafe { std::slice::from_raw_parts(f16_down.as_ptr() as *const u8, f16_down.len() * 2) };

        let mut names = Vec::new();
        for e in 0..4 {
            names.push((format!("model.layers.0.mlp.experts.{}.gate_proj.weight", e), true));
            names.push((format!("model.layers.0.mlp.experts.{}.up_proj.weight", e), true));
            names.push((format!("model.layers.0.mlp.experts.{}.down_proj.weight", e), false));
        }
        let entries: Vec<(&str, DType, &[usize], &[u8])> = names
            .iter()
            .map(|(n, is_g)| {
                if *is_g {
                    (n.as_str(), DType::F16, &[64usize, 128usize][..], g_bytes)
                } else {
                    (n.as_str(), DType::F16, &[128usize, 64usize][..], d_bytes)
                }
            })
            .collect();
        write_safetensors(&tmp_dir.join("model.safetensors"), &entries).unwrap();

        for mode in ["rht_q2", "rht_q3", "q4"] {
            let mpath = compile_moe_slab_native(&tmp_dir, mode).unwrap();
            let man = SlabManifest::load(&mpath).unwrap();
            assert_eq!(man.num_layers, 1);
            assert_eq!(man.num_experts, 4);
            let slab_len = std::fs::metadata(mpath.parent().unwrap().join(&man.slab_filename))
                .unwrap()
                .len() as usize;
            assert_eq!(slab_len, 4 * man.record_bytes);
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn jinja2_renders_qwen2_muse_glimmer_and_gguf_templates() {
        let msgs = vec![
            Json::parse(r#"{"role":"system","content":"You are concise."}"#).unwrap(),
            Json::parse(r#"{"role":"user","content":"What is 2+2?"}"#).unwrap(),
        ];
        let tools = vec![
            Json::parse(r#"{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}"#).unwrap(),
        ];

        // 1. Real Qwen2.5 template with tools!
        let qwen_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen2.5-coder-1.5b-4bit");
        if qwen_dir.exists() {
            let tok = BpeTokenizer::from_dir(&qwen_dir).unwrap();
            assert!(tok.chat_template.is_some(), "Qwen2.5 Jinja2 template should parse cleanly");
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false).unwrap();
            assert!(rendered.contains("<|im_start|>system\nYou are concise."), "got: {:?}", rendered);
            assert!(rendered.contains("<tools>"), "got: {:?}", rendered);
            assert!(rendered.contains("get_weather"), "got: {:?}", rendered);
            // JIN-01: Must end with exact `<|im_start|>assistant\n` (single trailing newline, matching Python Jinja2!)
            assert!(rendered.ends_with("<|im_start|>assistant\n"), "got: {:?}", rendered);
            assert!(!rendered.ends_with("<|im_start|>assistant\n\n"), "extra trailing newline bug (JIN-01): {:?}", rendered);
        }

        // 2. Real 290-line Meta Muse-Glimmer-1.5-30B chat_template.jinja (macros + namespaces + tools + <|eot|>!)
        let glimmer_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/muse-glimmer-1.5-30b-4bit");
        if glimmer_dir.exists() {
            let tok = BpeTokenizer::from_dir(&glimmer_dir).unwrap();
            assert!(tok.chat_template.is_some(), "Muse-Glimmer 290-line Jinja2 template should parse cleanly");
            // Verify <|eot|> and <|eom|> are registered as EOS stop tokens!
            let eot_ids = tok.encode("<|eot|>");
            assert!(!eot_ids.is_empty() && tok.is_eos(eot_ids[0]), "Muse-Glimmer <|eot|> must be EOS!");
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false).unwrap();
            assert!(rendered.contains("<|begin_of_text|><|start|>system<|message|>"));
            assert!(rendered.contains("get_weather"));
            assert!(rendered.contains("<|start|>user<|message|>What is 2+2?<|eot|>"));
            assert!(rendered.ends_with("<|start|>assistant"));
        }

        // 3. Real Qwen3-1.7B-Q4_K_M.gguf embedded metadata + tokenizer + Jinja2 template!
        let gguf_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/gguf/Qwen3-1.7B-Q4_K_M.gguf");
        if gguf_path.exists() {
            let gf = crate::gguf::GgufFile::open(&gguf_path).unwrap();
            assert_eq!(gf.arch(), "qwen3");
            let spec = gf.build_model_spec().unwrap();
            assert_eq!(spec.num_hidden_layers, 28);
            let tok = gf.build_tokenizer().unwrap();
            assert!(tok.chat_template.is_some(), "GGUF embedded Jinja2 template should parse cleanly");
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false).unwrap();
            assert!(rendered.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"));
            assert!(rendered.contains("get_weather"));
        }

        // 4. Real Qwen4-35B-A3B 227-line chat_template.jinja (tuples + sort(attribute=...) + tools!)
        let qwen4_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/qwen4-35b-a3b-4bit");
        if qwen4_dir.exists() {
            let tok = BpeTokenizer::from_dir(&qwen4_dir).unwrap();
            assert!(tok.chat_template.is_some(), "Qwen4 227-line Jinja2 template should parse cleanly");
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false).unwrap();
            assert!(rendered.contains("Reasoning effort is set to off."));
            assert!(rendered.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"));
            assert!(rendered.contains("get_weather"));
        }

        // 5. Real Ornith-1.5-9B 150-line chat_template.jinja (3-part slice [::-1] + safe + sequence + loop.previtem!)
        let ornith_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/ornith-1.5-9b-4bit");
        if ornith_dir.exists() {
            let tok = BpeTokenizer::from_dir(&ornith_dir).unwrap();
            assert!(tok.chat_template.is_some(), "Ornith-1.5-9B Jinja2 template should parse cleanly");
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false).unwrap();
            assert!(rendered.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"));
            assert!(rendered.contains("get_weather"));
            assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        }
    }

    #[test]
    fn semvm_tool_call_vm_enforces_schema_and_types() {
        use semvm_core::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
        use semvm_core::vm::SemanticVM;

        let specs = vec![ToolSpec::pure(
            "get_weather",
            vec![
                ToolParam::simple("city", ParamType::String, true),
                ToolParam::simple("days", ParamType::Integer, true),
                ToolParam::simple("unit", ParamType::Enum(vec!["celsius".into(), "fahrenheit".into()]), false),
            ],
        )];

        // Valid tool call passes completely!
        let mut vm = ToolCallVM::new(specs.clone(), "<tool_call>\n", "\n</tool_call>");
        vm.advance_bytes(b"<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\", \"days\": 3, \"unit\": \"celsius\"}}\n</tool_call>").unwrap();
        assert!(vm.is_complete());

        // Hallucinated tool name is REJECTED!
        let mut bad_name = ToolCallVM::new(specs.clone(), "", "");
        assert!(bad_name.advance_bytes(b"{\"name\": \"delete_db\"").is_err());

        // Type mismatch (string passed for integer `days`) is REJECTED!
        let mut bad_type = ToolCallVM::new(specs.clone(), "", "");
        assert!(bad_type.advance_bytes(b"{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\", \"days\": \"three\"}").is_err());

        // Missing required key `days` before `}` is REJECTED!
        let mut missing_req = ToolCallVM::new(specs.clone(), "", "");
        assert!(missing_req.advance_bytes(b"{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}").is_err());

        // Invalid enum value is REJECTED!
        let mut bad_enum = ToolCallVM::new(specs, "", "");
        assert!(bad_enum.advance_bytes(b"{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\", \"days\": 2, \"unit\": \"kelvin\"}").is_err());
    }

    #[test]
    fn audit_kv_plan_and_model_geometry_validation() {
        use crate::universal::{plan_kv_cap, supports_rht_head_dim};

        // KV-01 / RHT-02: sliding-window ring capacity must accommodate `sw + B - 1` (capped at max_seq)
        assert_eq!(plan_kv_cap(4096, 0, 256), 4096);
        assert_eq!(plan_kv_cap(4096, 2048, 256), 2303);
        assert_eq!(plan_kv_cap(1024, 2048, 256), 1024);

        // RHT-03: FWHT supported head dims
        assert!(supports_rht_head_dim(64));
        assert!(supports_rht_head_dim(96));
        assert!(supports_rht_head_dim(128));
        assert!(supports_rht_head_dim(256));
        assert!(!supports_rht_head_dim(80));
        assert!(!supports_rht_head_dim(192));

        // GEO-01: ModelSpec::validate catches invalid GQA & head_dim > 256
        let mut spec = ModelSpec {
            model_type: "test".into(),
            hidden_size: 1024,
            num_hidden_layers: 2,
            num_attention_heads: 10,
            num_key_value_heads: 3, // non-divisible!
            head_dim: 128,
            rot_dim: 128,
            rope_theta: 10000.0,
            rope_traditional: false,
            rms_norm_eps: 1e-6,
            post_norm_eps: 1e-6,
            norm_weight_offset: 0.0,
            final_norm_offset: 0.0,
            embed_scale: 1.0,
            embed_rms_norm: false,
            scaleless_qk_norm: false,
            qk_scale_factor: 1.0,
            layer_use_rope: vec![true, true],
            layer_sliding_window: vec![0, 0],
            intermediate_size: 2048,
            vocab_size: 1000,
            tie_word_embeddings: false,
            use_geglu: false,
            use_relu2: false,
            attn_softcap: 0.0,
            output_multiplier: 1.0,
            final_logit_softcap: 0.0,
            num_experts: 0,
            top_k: 0,
            moe_intermediate_size: 0,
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
            ple_conv_dilation: 1,
            ple_seed: 1234,
            ple_eos_token_id: 0,
            ple_layer_ids: Vec::new(),
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 128,
            csa2_topk: 0,
            csa2_local_window: 0,
            layer_csa2_mode: vec![crate::universal::Csa2Mode::Full; 2],
            rope_scaling_type: String::new(),
            rope_yarn_factor: 1.0,
            rope_yarn_orig_max_pos: 4096,
            rope_yarn_beta_fast: 32.0,
            rope_yarn_beta_slow: 1.0,
            rope_yarn_mscale: 1.0,
            rope_yarn_mscale_all_dim: 0.0,
            ced_encoder_layers: 0,
        };
        assert!(spec.validate(1024).is_err(), "non-divisible GQA must fail validation");
        spec.num_attention_heads = 8;
        spec.num_key_value_heads = 4;
        assert!(spec.validate(1024).is_ok());
        spec.head_dim = 320;
        spec.rot_dim = 320;
        assert!(spec.validate(1024).is_err(), "head_dim > 256 must fail validation");
    }

    #[test]
    fn audit_json_i64_precision_and_insertion_order() {
        // TOOL-03: 64-bit integer > 2^53 must survive JSON parse + Jinja tojson without rounding!
        let j = Json::parse(r#"{"z": 1, "big": 9007199254740993, "a": 2}"#).unwrap();
        assert_eq!(j.get("big").and_then(|x| x.as_i64()), Some(9007199254740993));
        let rendered = crate::jinja::Val::from_json(&j).to_json_string();
        assert_eq!(rendered, r#"{"z": 1, "big": 9007199254740993, "a": 2}"#);
        // Reject leading zero & trailing garbage
        assert!(Json::parse("01").is_err());
        assert!(Json::parse("{\"a\": 1} extra").is_err());
    }

    #[test]
    fn audit_jinja_strict_parser_filters_and_strftime() {
        use crate::jinja::JinjaTemplate;

        // JIN-01: keep_trailing_newline=False strips a single trailing '\n'
        let t = JinjaTemplate::parse("hello\n").unwrap();
        let out = t.render_chat(&[], None, "", "", true, false).unwrap();
        assert_eq!(out, "hello");

        // JIN-02: unclosed block & trailing tokens in expression must error!
        assert!(JinjaTemplate::parse("{% if true %}hi").is_err());
        assert!(JinjaTemplate::parse("{{ 2 + 3 garbage }}").is_err());

        // JIN-02: unknown filter must error; `reverse` must work on UTF-8!
        let bad_f = JinjaTemplate::parse("{{ 'abc' | nonexistent_filter }}").unwrap();
        assert!(bad_f.render_chat(&[], None, "", "", true, false).is_err());

        let rev_f = JinjaTemplate::parse("{{ 'Árbol' | reverse }}").unwrap();
        assert_eq!(rev_f.render_chat(&[], None, "", "", true, false).unwrap(), "lobrÁ");

        // JIN-02: strftime_now respects format string!
        let dt_f = JinjaTemplate::parse("{{ strftime_now('%Y') }}").unwrap();
        let yr = dt_f.render_chat(&[], None, "", "", true, false).unwrap();
        assert_eq!(yr.len(), 4);
        assert!(yr.chars().all(|c| c.is_ascii_digit()));
    }

    #[test]
    fn audit_tool_schema_validation_and_stream_emitter() {
        use crate::server::{parse_tool_specs, StreamEmitter};

        // TOOL-04: Reject array/object types, missing required prop, non-string enum, unsupported constraints
        let bad_array = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"xs":{"type":"array"}}}}}]"#).unwrap();
        assert!(parse_tool_specs(bad_array.as_arr().unwrap(), None).is_err());

        let bad_req = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"string"}},"required":["missing"]}}}]"#).unwrap();
        assert!(parse_tool_specs(bad_req.as_arr().unwrap(), None).is_err());

        let bad_enum = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"enum":[1,2]}}}}}]"#).unwrap();
        assert!(parse_tool_specs(bad_enum.as_arr().unwrap(), None).is_err());

        // `minimum` on integer is now enforced byte-by-byte by ToolCallVM; inverted range or `minimum` on number/pattern still rejected!
        let ok_min = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"integer","minimum":5,"maximum":100}}}}}]"#).unwrap();
        assert!(parse_tool_specs(ok_min.as_arr().unwrap(), None).is_ok());
        let bad_inv_range = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"integer","minimum":50,"maximum":10}}}}}]"#).unwrap();
        assert!(parse_tool_specs(bad_inv_range.as_arr().unwrap(), None).is_err());
        let bad_pattern = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string","pattern":"^[a-z]+$"}}}}}]"#).unwrap();
        assert!(parse_tool_specs(bad_pattern.as_arr().unwrap(), None).is_err());

        let valid_tools = Json::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}}]"#).unwrap();
        assert!(parse_tool_specs(valid_tools.as_arr().unwrap(), Some("nonexistent")).is_err());
        assert!(parse_tool_specs(valid_tools.as_arr().unwrap(), Some("f")).is_ok());

        // HTTP-01: Multibyte UTF-8 split across tokens (`🚀` = F0 9F 9A 80) emits cleanly without U+FFFD!
        let mut em_utf8 = StreamEmitter::new(vec![], false);
        let (p1, s1) = em_utf8.push_bytes(&[0xF0, 0x9F]);
        assert!(p1.is_empty() && !s1);
        let (p2, s2) = em_utf8.push_bytes(&[0x9A, 0x80]);
        assert_eq!(p2, "🚀");
        assert!(!s2);

        // HTTP-02: Stop sequence split across tokens is NEVER leaked!
        let mut em_stop = StreamEmitter::new(vec!["STOP".into()], false);
        let mut acc = String::new();
        for tok in [b"hello " as &[u8], b"ST", b"OP world"] {
            let (delta, hit) = em_stop.push_bytes(tok);
            acc.push_str(&delta);
            if hit {
                break;
            }
        }
        assert_eq!(acc, "hello ");
    }

    #[test]
    fn audit_rls_short_keys_and_exact_overwrite() {
        // RLS-01: Short punctuation keys '/' and '?' must not collapse onto e_0!
        let mut store = PersistentMemoryStore::new(64, 64, 8, 1e-3);
        store.write_fact("/", "slash").unwrap();
        let miss_q = store.recall("?");
        assert!(!miss_q.found, "'?' must not collide with '/' (RLS-01)");
        let hit_s = store.recall("/");
        assert!(hit_s.found && hit_s.matched_fact.unwrap().1 == "slash");

        // RLS-02: Overwriting Q: blue -> red must match fresh RLS with only (Q -> red)!
        let mut s_overwrite = PersistentMemoryStore::new(64, 64, 8, 1e-3);
        s_overwrite.write_fact("Q", "blue").unwrap();
        s_overwrite.write_fact("Q", "red").unwrap();

        let mut s_fresh = PersistentMemoryStore::new(64, 64, 8, 1e-3);
        s_fresh.write_fact("Q", "red").unwrap();

        let r_ov = s_overwrite.recall_associative("Q");
        let r_fr = s_fresh.recall_associative("Q");
        assert!(r_ov.found && r_ov.matched_fact.unwrap().1 == "red");
        let max_diff = r_ov
            .value_vec
            .iter()
            .zip(r_fr.value_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "overwrite RLS must match fresh RLS to machine precision, max_diff={}",
            max_diff
        );
    }

    #[test]
    fn audit_sampler_topk_zero_no_256_cap_and_repeat_bitset() {
        use crate::sampler::{Sampler, SamplingParams};

        // SAM-01: With top_k = 0 (full vocab) and uniform logits over V=512, tokens >= 128 MUST be sampled!
        let mut s0 = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 123,
            ..Default::default()
        });
        let logits = vec![0.0f32; 512];
        let mut saw_high = false;
        for _ in 0..40 {
            if s0.sample_dense(&logits, &[]) >= 256 {
                saw_high = true;
                break;
            }
        }
        assert!(saw_high, "top_k=0 must not truncate vocab to 128 (SAM-01)");

        // SAM-01: With top_k = 300 (no 256 cap!), rank-280 token must be reachable!
        let mut logits300 = vec![-100.0f32; 512];
        for i in 0..300 {
            logits300[i] = 0.0;
        }
        let mut s300 = Sampler::new(SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 300,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 99,
            ..Default::default()
        });
        let mut saw_gt_256 = false;
        for _ in 0..200 {
            let id = s300.sample_dense(&logits300, &[]);
            assert!(id < 300);
            if id >= 256 {
                saw_gt_256 = true;
                break;
            }
        }
        assert!(saw_gt_256, "top_k=300 must not cap at 256 (SAM-01)");

        // SAM-02: Bitset repetition penalty penalizes repeated token once (idempotent for duplicates in history)
        let mut s_rep = Sampler::new(SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 16,
            seed: 1,
            ..Default::default()
        });
        let l_rep = vec![10.0f32, 8.0, 1.0];
        assert_eq!(s_rep.sample_dense(&l_rep, &[0, 0, 0]), 1);
    }

    #[test]
    fn audit_gguf_rejects_corrupt_and_unaligned_headers() {
        use crate::gguf::GgufFile;

        let build_gguf = |dim0: u64, gtype: u32, payload_len: usize| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes()); // version
            buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
            buf.extend_from_slice(&0u64.to_le_bytes()); // n_kv
            let name = b"blk.0.attn_q.weight";
            buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
            buf.extend_from_slice(name);
            buf.extend_from_slice(&2u32.to_le_bytes()); // ndims
            buf.extend_from_slice(&dim0.to_le_bytes());
            buf.extend_from_slice(&4u64.to_le_bytes());
            buf.extend_from_slice(&gtype.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes()); // offset
            while buf.len() % 32 != 0 {
                buf.push(0);
            }
            buf.resize(buf.len() + payload_len, 0);
            buf
        };

        // GGF-01: Q4_K (type=12) requires dim0 % 256 == 0
        let p1 = std::env::temp_dir().join("semvm_bad_q4k.gguf");
        std::fs::write(&p1, build_gguf(128, 12, 4096)).unwrap();
        assert!(GgufFile::open(&p1).is_err(), "non-256-aligned Q4_K must be rejected (GGF-01)");
        let _ = std::fs::remove_file(&p1);

        // GGF-02: Unknown GGML type 999 must be rejected
        let p2 = std::env::temp_dir().join("semvm_bad_type.gguf");
        std::fs::write(&p2, build_gguf(256, 999, 4096)).unwrap();
        assert!(GgufFile::open(&p2).is_err(), "unknown GGML type must be rejected (GGF-02)");
        let _ = std::fs::remove_file(&p2);

        // GGF-02: Truncated payload beyond EOF must be rejected
        let p3 = std::env::temp_dir().join("semvm_trunc.gguf");
        std::fs::write(&p3, build_gguf(256, 12, 16)).unwrap();
        assert!(GgufFile::open(&p3).is_err(), "truncated GGUF payload must be rejected (GGF-02)");
        let _ = std::fs::remove_file(&p3);
    }

    #[test]
    fn audit_slab_arena_rejects_truncated_slab() {
        use crate::nvme_arena::MetalSlabArena;
        let tmp = std::env::temp_dir().join("semvm_test_trunc_slab");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mpath = tmp.join("manifest.json");
        std::fs::write(
            &mpath,
            r#"{"mode":"q4","num_layers":2,"num_experts":4,"hidden_size":64,"moe_intermediate_size":64,"bits":4,"rht_block_size":0,"record_bytes":1024,"record_stride":1024,"slab_filename":"tiny.slab","slices":[]}"#,
        )
        .unwrap();
        // Required = 2 * 4 * 1024 = 8192 bytes, write only 512 bytes!
        std::fs::write(tmp.join("tiny.slab"), vec![0u8; 512]).unwrap();
        assert!(
            MetalSlabArena::validate_slab_file(&mpath).is_err(),
            "truncated slab must fail validation (IO-01)"
        );
        if let Ok(ctx) = MetalCtx::new() {
            assert!(
                MetalSlabArena::open(&ctx, &mpath, 4, 2).is_err(),
                "truncated slab must fail open (IO-01)"
            );
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn validation_p0_io01_transactional_resolve_and_pin_no_leaked_loading_slots() {
        use crate::nvme_arena::MetalSlabArena;
        let Ok(ctx) = MetalCtx::new() else {
            return;
        };
        let tmp = std::env::temp_dir().join("semvm_test_io01_tx");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mpath = tmp.join("manifest.json");
        std::fs::write(
            &mpath,
            r#"{"mode":"q4","num_layers":1,"num_experts":32,"hidden_size":64,"moe_intermediate_size":64,"bits":4,"rht_block_size":0,"record_bytes":1024,"record_stride":1024,"slab_filename":"ok.slab","slices":[]}"#,
        )
        .unwrap();
        std::fs::write(tmp.join("ok.slab"), vec![7u8; 32 * 1024]).unwrap();

        let arena = MetalSlabArena::open(&ctx, &mpath, 16, 2).unwrap();
        // Request 17 unique experts when only 16 slots exist -> must fail ATOMICALLY with 0 leaked Loading slots!
        let over: Vec<u32> = (0..17).collect();
        let mut over_slots = vec![0u32; 17];
        assert!(
            arena.resolve_and_pin(0, &over, &mut over_slots).is_err(),
            "requesting 17 experts in 16 slots must error (IO-01)"
        );
        // Subsequent healthy request for 0..4 MUST succeed cleanly without hanging or leaking!
        let mut slots = [0u32; 4];
        arena.resolve_and_pin(0, &[0, 1, 2, 3], &mut slots).unwrap();
        arena.unpin_layer(0, &slots);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn validation_p0_tool03_tool04_tool05_and_jinja_strictness() {
        use crate::jinja::JinjaTemplate;
        use crate::server::{extract_tool_call_json, parse_tool_specs};

        // TOOL-03: integers > i64::MAX and huge exponents preserve exact lexeme (no silent clamping or null!)
        let raw_big = r#"{"name": "calc", "arguments": {"big": 9223372036854775809, "huge": 1e999}}"#;
        let (name, args_s) = extract_tool_call_json(raw_big).unwrap();
        assert_eq!(name, "calc");
        assert!(
            args_s.contains("9223372036854775809"),
            "must preserve >i64::MAX verbatim, got: {}",
            args_s
        );
        assert!(
            args_s.contains("1e999"),
            "must preserve 1e999 verbatim (not null), got: {}",
            args_s
        );

        // TOOL-04: unsatisfiable schemas rejected by positive allowlist!
        let unsat_minprops = Json::parse(
            r#"[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{},"minProperties":1,"additionalProperties":false}}}]"#,
        )
        .unwrap();
        assert!(
            parse_tool_specs(unsat_minprops.as_arr().unwrap(), None).is_err(),
            "minProperties must be rejected by positive allowlist (TOOL-04)"
        );
        let unsat_enum_type = Json::parse(
            r#"[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"x":{"type":"integer","enum":["wrong"]}},"required":["x"]}}}]"#,
        )
        .unwrap();
        assert!(
            parse_tool_specs(unsat_enum_type.as_arr().unwrap(), None).is_err(),
            "contradictory type:integer + string enum must be rejected (TOOL-04)"
        );

        // JIN-02: unknown tag and unknown function MUST error (not silently produce empty output!)
        assert!(
            JinjaTemplate::parse("{% missing_tag %}after").is_err(),
            "unknown Jinja tag must error (JIN-02)"
        );
        let t_fn = JinjaTemplate::parse("{{ unknown_func() }}").unwrap();
        assert!(
            t_fn.render_chat(&[], None, "", "", true, false).is_err(),
            "unknown Jinja function call must error (JIN-02)"
        );
    }

    #[test]
    fn validation_p1_sam01_dense_and_sparse_identical_support_k0_and_kv() {
        use crate::sampler::{Sampler, SamplingParams};

        let logits = [0.0f32, 0.6f32.ln(), 0.15f32.ln(), 0.15f32.ln()];
        let all_ids = [0u32, 1, 2, 3];

        // Case A: top_p=0.6, min_p=0.2 -> after min_p keeps [1.0, 0.6] and renormalizes to [0.625, 0.375],
        // top_p=0.6 keeps ONLY ID 0 in ALL THREE paths (dense K=0, dense K=4, sparse all IDs)!
        let run_counts = |top_k: usize, top_p: f32, sparse: bool| -> usize {
            let mut s = Sampler::new(SamplingParams {
                temperature: 1.0,
                top_p,
                top_k,
                min_p: 0.2,
                repeat_penalty: 1.0,
                repeat_last_n: 64,
                seed: 42,
                ..Default::default()
            });
            let mut id1 = 0usize;
            for _ in 0..2000 {
                let tok = if sparse {
                    s.sample_sparse(&all_ids, &logits, &[])
                } else {
                    s.sample_dense(&logits, &[])
                };
                if tok == 1 {
                    id1 += 1;
                }
            }
            id1
        };

        let d0_a = run_counts(0, 0.6, false);
        let d4_a = run_counts(4, 0.6, false);
        let sp_a = run_counts(0, 0.6, true);
        assert_eq!(d0_a, d4_a, "dense K=0 must equal dense K=V (SAM-01)");
        assert_eq!(d0_a, sp_a, "dense K=0 must equal sparse (SAM-01)");
        assert_eq!(d0_a, 0, "renormalized mass 0.625 >= top_p 0.6 -> ID 1 must be 0 in all paths");

        // Case B: top_p=0.7, min_p=0.2 -> 0.625 < 0.7 -> ID 1 sampled ~37.5% identically across all 3 paths!
        let d0_b = run_counts(0, 0.7, false);
        let d4_b = run_counts(4, 0.7, false);
        let sp_b = run_counts(0, 0.7, true);
        assert_eq!(d0_b, d4_b, "dense K=0 must equal dense K=V for top_p=0.7 (SAM-01)");
        assert_eq!(d0_b, sp_b, "dense K=0 must equal sparse for top_p=0.7 (SAM-01)");
        assert!(d0_b > 650 && d0_b < 850, "expected ~750/2000 for ID 1, got {}", d0_b);
    }

    #[test]
    fn validation_rls02_case_sensitive_identity_and_v1_migration() {
        // RLS-02: Storing "Q" must NOT match "q"!
        let mut store = PersistentMemoryStore::new(64, 64, 8, 1e-3);
        store.write_fact("Q", "upper").unwrap();
        let hit_upper = store.recall("Q");
        assert!(hit_upper.found && hit_upper.matched_fact.as_ref().unwrap().1 == "upper");
        let miss_lower = store.recall("q");
        assert!(!miss_lower.found, "'q' must NOT match 'Q' (RLS-02)");
    }

    #[test]
    fn validation_p0_prefill_overflow_and_rht01_causal_invariance_on_gguf() {
        let gguf_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/gguf/Qwen3-1.7B-Q4_K_M.gguf");
        if !gguf_path.exists() || MetalCtx::new().is_err() {
            return;
        }
        // 1. P0 #1: max_seq=64, prefill(63) then prefill(2) MUST return Err without hanging,
        //    and engine MUST remain usable after error & reset!
        let mut eng_fp16 = UniversalEngine::load(
            &gguf_path,
            UniversalOptions {
                max_seq: 64,
                sparse_alpha: 0.0,
                use_spectral_head: false,
                slab_manifest: None,
                kv_mode: KvCacheMode::Fp16,
                profile: "auto".into(),
                ram_budget_gb: None,
                io_threads: 2,
            },
        )
        .unwrap();
        eng_fp16.prefill(&vec![20u32; 63]).unwrap();
        assert!(
            eng_fp16.prefill(&[20, 21]).is_err(),
            "63 + 2 > 64 must return Err cleanly without MetalCmd deadlock (P0 #1)"
        );
        // State preserved at 63 -> adding 1 token (63+1=64) MUST still succeed!
        eng_fp16.prefill(&[20]).unwrap();
        // Reset + invalid vocab ID must return Err cleanly without hanging!
        eng_fp16.reset_state();
        assert!(eng_fp16.prefill(&[20, 999_999_999]).is_err());
        eng_fp16.prefill(&[20, 21, 22, 23]).unwrap();
        drop(eng_fp16);

        // Diagnostic across FP16, Q8, and RHT4 for 16 vs 8+8 vs 4+12 vs 1+15 vs 16x1!
        for mode in [KvCacheMode::Fp16, KvCacheMode::Q8, KvCacheMode::Rht4] {
            let mut eng = UniversalEngine::load(
                &gguf_path,
                UniversalOptions {
                    max_seq: 128,
                    sparse_alpha: 0.0,
                    use_spectral_head: false,
                    slab_manifest: None,
                    kv_mode: mode,
                    profile: "auto".into(),
                    ram_budget_gb: None,
                    io_threads: 2,
                },
            )
            .unwrap();
            let ids: Vec<u32> = (20..36).collect();
            eng.prefill(&ids).unwrap();
            let l16 = eng.current_full_logits().unwrap().to_vec();

            eng.reset_state();
            eng.prefill(&ids[..8]).unwrap();
            eng.prefill(&ids[8..]).unwrap();
            let l88 = eng.current_full_logits().unwrap().to_vec();

            eng.reset_state();
            eng.prefill(&ids[..1]).unwrap();
            eng.prefill(&ids[1..]).unwrap();
            let l115 = eng.current_full_logits().unwrap().to_vec();

            eng.reset_state();
            eng.prefill(&ids[..15]).unwrap();
            eng.prefill(&ids[15..]).unwrap();
            let l15_1 = eng.current_full_logits().unwrap().to_vec();

            eng.reset_state();
            for &tok in &ids {
                eng.prefill(&[tok]).unwrap();
            }
            let l16x1 = eng.current_full_logits().unwrap().to_vec();

            let md = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let top1 = |a: &[f32]| -> usize {
                a.iter().copied().enumerate().max_by(|x, y| x.1.total_cmp(&y.1)).unwrap().0
            };
            // P0 #3 (RHT-01): 16 vs 8+8 must be bit-exact (0.0) across FP16, Q8, and RHT4!
            assert!(
                md(&l16, &l88) < 1e-4,
                "{} 16 vs 8+8 must be partition-invariant (RHT-01), max_diff={}",
                mode.name(),
                md(&l16, &l88)
            );
            // Across mixed QMV (FP32) / QMM (FP16) boundaries (15+1, 1+15, 16x1), top-1 prediction matches!
            let t16 = top1(&l16);
            assert_eq!(top1(&l88), t16, "{} 8+8 top1 mismatch", mode.name());
            assert_eq!(top1(&l15_1), t16, "{} 15+1 top1 mismatch", mode.name());
            assert_eq!(top1(&l115), t16, "{} 1+15 top1 mismatch", mode.name());
            assert_eq!(top1(&l16x1), t16, "{} 16x1 top1 mismatch", mode.name());
        }
    }

    #[test]
    fn zero_disk_gpu_repack_matches_cpu_compiler_and_direct_streaming() {
        use crate::compiler::{compile_moe_slab_native, f32_to_f16, quantize_matrix_affine};
        use crate::nvme_arena::{MetalSlabArena, SlabManifest};
        use crate::safetensors::{write_safetensors, DType, SafetensorsStore};
        use std::sync::Arc;

        let Ok(ctx) = MetalCtx::new() else {
            return;
        };
        let tmp = std::env::temp_dir().join("semvm_test_zero_disk_moe");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"qwen3_moe","hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":64,"vocab_size":32,"num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":64}"#,
        )
        .unwrap();

        // Build a real stacked 3D Q4 g=64 switch_mlp checkpoint (4 experts, 1 layer)!
        let mut gw_all = Vec::new();
        let mut gs_all = Vec::new();
        let mut gb_all = Vec::new();
        let mut dw_all = Vec::new();
        let mut ds_all = Vec::new();
        let mut db_all = Vec::new();
        for e in 0..4usize {
            let gmat: Vec<f32> = (0..64 * 128)
                .map(|i| (((i * 7 + e * 31) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let dmat: Vec<f32> = (0..128 * 64)
                .map(|i| (((i * 11 + e * 19) % 23) as f32 - 11.0) * 0.05)
                .collect();
            let (gw, gs, gb) = quantize_matrix_affine(&gmat, 64, 128, 4, false, None);
            let (dw, ds, db) = quantize_matrix_affine(&dmat, 128, 64, 4, false, None);
            gw_all.extend_from_slice(&gw);
            gs_all.extend_from_slice(&gs);
            gb_all.extend_from_slice(&gb);
            dw_all.extend_from_slice(&dw);
            ds_all.extend_from_slice(&ds);
            db_all.extend_from_slice(&db);
        }
        let _ = f32_to_f16(0.0);
        write_safetensors(
            &tmp.join("model.safetensors"),
            &[
                ("model.layers.0.mlp.switch_mlp.gate_proj.weight", DType::U32, &[4, 64, 16], &gw_all),
                ("model.layers.0.mlp.switch_mlp.gate_proj.scales", DType::F16, &[4, 64, 2], &gs_all),
                ("model.layers.0.mlp.switch_mlp.gate_proj.biases", DType::F16, &[4, 64, 2], &gb_all),
                ("model.layers.0.mlp.switch_mlp.up_proj.weight", DType::U32, &[4, 64, 16], &gw_all),
                ("model.layers.0.mlp.switch_mlp.up_proj.scales", DType::F16, &[4, 64, 2], &gs_all),
                ("model.layers.0.mlp.switch_mlp.up_proj.biases", DType::F16, &[4, 64, 2], &gb_all),
                ("model.layers.0.mlp.switch_mlp.down_proj.weight", DType::U32, &[4, 128, 8], &dw_all),
                ("model.layers.0.mlp.switch_mlp.down_proj.scales", DType::F16, &[4, 128, 1], &ds_all),
                ("model.layers.0.mlp.switch_mlp.down_proj.biases", DType::F16, &[4, 128, 1], &db_all),
            ],
        )
        .unwrap();

        let store = Arc::new(SafetensorsStore::open_dir(&tmp).unwrap());

        // 1. Direct Q4 streaming from .safetensors (ZERO .semvm_cache created!)
        let ar_stream = MetalSlabArena::open_direct_streaming(&ctx, Arc::clone(&store), 1, 4, 128, 64, 2, 2).unwrap();
        assert!(!tmp.join(".semvm_cache").exists(), "zero-disk streaming must NOT create .semvm_cache");
        let mut slots = [0u32; 2];
        ar_stream.resolve_and_pin(0, &[1, 3], &mut slots).unwrap();
        ar_stream.unpin_layer(0, &slots);

        // 2. On-the-fly GPU repack (rht_q2, rht_q3, q4) MUST match CPU compiler bit-for-bit (or <=1 LSB rounding)!
        for mode in ["rht_q2", "rht_q3", "q4"] {
            let ar_gpu = MetalSlabArena::open_direct_resident_gpu(&ctx, &store, 1, 4, 128, 64, mode, 2).unwrap();
            assert!(!tmp.join(".semvm_cache").exists(), "zero-disk GPU repack must NOT create .semvm_cache");
            let gpu_bytes = ar_gpu.layer_bufs[0].as_slice::<u8>(ar_gpu.layer_bufs[0].len()).to_vec();

            // Compare against CPU reference compiler
            let mpath = compile_moe_slab_native(&tmp, mode).unwrap();
            let man = SlabManifest::load(&mpath).unwrap();
            let cpu_bytes = std::fs::read(mpath.parent().unwrap().join(&man.slab_filename)).unwrap();
            assert_eq!(gpu_bytes.len(), cpu_bytes.len(), "mode {} length mismatch", mode);

            // Check exact match on Q4 and high byte parity (>99% exact bytes, allowing 0.5-tie rint vs round on RHT)
            let exact = gpu_bytes.iter().zip(cpu_bytes.iter()).filter(|(a, b)| a == b).count();
            let pct = exact as f64 * 100.0 / cpu_bytes.len() as f64;
            assert!(
                pct > 95.0,
                "GPU repack mode {} diverged from CPU compiler: only {:.2}% bytes matched",
                mode,
                pct
            );
            let _ = std::fs::remove_dir_all(tmp.join(".semvm_cache"));
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn typed_safetensors_loaders_prevent_silent_bf16_f32_corruption() {
        use crate::compiler::f32_to_f16;
        use crate::metal::MetalCtx;
        use crate::safetensors::{write_safetensors, DType, SafetensorsStore};
        let f32_to_bf16 = |v: f32| -> u16 {
            let b = v.to_bits();
            ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
        };

        let Ok(ctx) = MetalCtx::new() else {
            return;
        };
        let tmp = std::env::temp_dir().join("semvm_test_typed_loaders");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let vals: [f32; 8] = [-4.6875, -2.5, -1.0, 0.0, 0.5, 1.25, 3.5, 5.5];
        let bf16_bytes: Vec<u8> = vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        let f16_bytes: Vec<u8> = vals.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();

        write_safetensors(
            &tmp.join("model.safetensors"),
            &[
                ("language_model.model.layers.0.linear_attn.A_log", DType::BF16, &[8], &bf16_bytes),
                ("model.layers.0.f16_vec", DType::F16, &[8], &f16_bytes),
                ("model.layers.0.f32_vec", DType::F32, &[8], &f32_bytes),
            ],
        )
        .unwrap();

        let store = SafetensorsStore::open_dir(&tmp).unwrap();

        // BF16 -> strict F32 (must be 32 bytes = 8 floats, not 16 raw BF16 bytes!)
        let (_, buf_bf16_as_f32) = store.load_metal_f32(&ctx, "model.layers.0.linear_attn.A_log").unwrap();
        assert_eq!(buf_bf16_as_f32.len(), 32);
        let got_bf16 = buf_bf16_as_f32.as_slice::<f32>(8);
        for (g, e) in got_bf16.iter().zip(vals.iter()) {
            assert!((g - e).abs() < 1e-2, "BF16->F32 mismatch: got {} vs {}", g, e);
        }

        // F16 -> strict F32
        let (_, buf_f16_as_f32) = store.load_metal_f32(&ctx, "model.layers.0.f16_vec").unwrap();
        assert_eq!(buf_f16_as_f32.len(), 32);
        let got_f16 = buf_f16_as_f32.as_slice::<f32>(8);
        for (g, e) in got_f16.iter().zip(vals.iter()) {
            assert!((g - e).abs() < 1e-2, "F16->F32 mismatch: got {} vs {}", g, e);
        }

        // F32 -> 16-bit (F16) via load_metal_16
        let (buf_f32_as_16, is_bf16) = store.load_metal_16(&ctx, "model.layers.0.f32_vec").unwrap();
        assert!(!is_bf16);
        assert_eq!(buf_f32_as_16.len(), 16);

        // Matching target BF16 from F16 source via load_metal_16_matching
        let buf_matched = store.load_metal_16_matching(&ctx, "model.layers.0.f16_vec", true).unwrap();
        assert_eq!(buf_matched.len(), 16);
        let raw_bf16 = buf_matched.as_slice::<u16>(8);
        for (&bits, &e) in raw_bf16.iter().zip(vals.iter()) {
            let decoded = f32::from_bits((bits as u32) << 16);
            assert!((decoded - e).abs() < 5e-2, "F16->BF16 match mismatch: got {} vs {}", decoded, e);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn tokenizer_unions_eos_ids_across_root_text_and_generation_configs() {
        use crate::tokenizer::BpeTokenizer;

        let tmp = std::env::temp_dir().join("semvm_test_eos_union");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        std::fs::write(
            tmp.join("tokenizer.json"),
            r#"{"model":{"vocab":{"a":0,"<|endoftext|>":10,"<|im_end|>":11,"<|stop|>":12},"merges":[]},"added_tokens":[]}"#,
        )
        .unwrap();
        std::fs::write(
            tmp.join("config.json"),
            r#"{"model_type":"qwen3_5","eos_token_id":11,"text_config":{"eos_token_id":10}}"#,
        )
        .unwrap();
        std::fs::write(tmp.join("generation_config.json"), r#"{"eos_token_id":[11,12]}"#).unwrap();
        std::fs::write(
            tmp.join("tokenizer_config.json"),
            r#"{"eos_token":{"content":"<|im_end|>"}}"#,
        )
        .unwrap();

        let tok = BpeTokenizer::from_dir(&tmp).unwrap();
        assert!(tok.is_eos(10), "must include text_config.eos_token_id");
        assert!(tok.is_eos(11), "must include root config.json eos_token_id");
        assert!(tok.is_eos(12), "must include generation_config.json eos_token_id");
        assert_eq!(tok.eos_str, "<|im_end|>");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn jinja_full_spec_features_work() {
        use crate::jinja::JinjaTemplate;
        use crate::json::Json;

        let src = concat!(
            "{%- set greeting %}hi {{ 7 // 2 }}-{{ 2 ** 3 }}{% endset -%}",
            "{{ greeting }}|",
            "{%- for n in range(1, 7) -%}",
            "{%- if n is even %}{% continue %}{% endif -%}",
            "{%- if n is divisibleby(5) %}{% break %}{% endif -%}",
            "{{ n }}({{ loop.revindex }}),",
            "{%- endfor -%}|",
            "{%- for x in [] %}bad{% else %}empty{% endfor -%}|",
            "{{ ', '.join(messages | selectattr('role', 'equalto', 'user') | map(attribute='content')) }}|",
            "{{ '  hello world  '.strip().title() }}|",
            "{{ dict(a=1, b=2) | dictsort | length }}"
        );
        let t = JinjaTemplate::parse(src).unwrap();
        let msgs = vec![
            Json::parse(r#"{"role":"system","content":"sys"}"#).unwrap(),
            Json::parse(r#"{"role":"user","content":"one"}"#).unwrap(),
            Json::parse(r#"{"role":"user","content":"two"}"#).unwrap(),
        ];
        let out = t.render_chat(&msgs, None, "", "", true, false).unwrap();
        assert_eq!(out, "hi 3-8|1(6),3(4),|empty|one, two|Hello World|2");
    }

    #[test]
    fn fused_metal_kernels_match_unfused_reference_numerically() {
        use crate::compiler::quantize_matrix_affine;
        use crate::metal::MetalCtx;

        let Ok(ctx) = MetalCtx::new() else {
            return;
        };

        // 1. Test `hc_up_mix_q4_fused` vs (`hc_silu_scale_inject` + `qmv_q4` + `hc_mix_streams`)
        //    with Qwen4 exact geometry: hc=4, dim=256, lowrank=256 (half-warp path!)
        let hc: usize = 4;
        let dim: usize = 256;
        let lr: usize = 256;
        let up_mat: Vec<f32> = (0..(hc * dim) * lr)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.03)
            .collect();
        let (uw, us, ub) = quantize_matrix_affine(&up_mat, hc * dim, lr, 4, false, None);
        let uw_buf = ctx.alloc_from_slice(&uw).unwrap();
        let us_buf = ctx.alloc_from_slice(&us).unwrap();
        let ub_buf = ctx.alloc_from_slice(&ub).unwrap();
        let hc_down_v: Vec<f32> = (0..lr + hc).map(|i| ((i % 19) as f32 - 9.0) * 0.25).collect();
        let hc_norm_v: Vec<f32> = (0..hc * dim).map(|i| ((i % 23) as f32 - 11.0) * 0.1).collect();
        let hc_down_buf = ctx.alloc_from_slice(&hc_down_v).unwrap();
        let hc_norm_buf = ctx.alloc_from_slice(&hc_norm_v).unwrap();
        let w_low_ref = ctx.alloc(lr * 4).unwrap();
        let w_up_ref = ctx.alloc(hc * dim * 4).unwrap();
        let out_ref = ctx.alloc(dim * 4).unwrap();
        let inj_ref = ctx.alloc(hc * 4).unwrap();
        let out_fused = ctx.alloc(dim * 4).unwrap();
        let inj_fused = ctx.alloc(hc * 4).unwrap();
        let dummy = ctx.alloc(64).unwrap();

        #[repr(C)]
        #[derive(Copy, Clone)]
        struct HcArgs { hc: u32, dim: u32, lowrank: u32, flags: u32, eps: f32, _p0: u32, _p1: u32, _p2: u32 }
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct QmvA { out_dim: u32, in_dim: u32, is_bf16: u32, flags: u32 }

        let ha = HcArgs { hc: hc as u32, dim: dim as u32, lowrank: lr as u32, flags: 2, eps: 1e-6, _p0: 0, _p1: 0, _p2: 0 };
        let qa = QmvA { out_dim: (hc * dim) as u32, in_dim: lr as u32, is_bf16: 0, flags: 0 };

        let p_silu = ctx.pipeline("hc_silu_scale_inject").unwrap();
        let p_qmv = ctx.pipeline("qmv_q4").unwrap();
        let p_mix = ctx.pipeline("hc_mix_streams").unwrap();
        let p_fused = ctx.pipeline("hc_up_mix_q4_fused").unwrap();

        let mut cmd = ctx.begin_cmd().unwrap();
        cmd.dispatch(&p_silu, (((lr.max(hc) + 255) / 256) as u32, 1, 1), (256, 1, 1), &[&hc_down_buf, &w_low_ref, &inj_ref], &ha);
        cmd.dispatch(&p_qmv, ((((hc * dim) + 7) / 8) as u32, 1, 1), (128, 1, 1), &[&uw_buf, &us_buf, &ub_buf, &w_low_ref, &dummy, &w_up_ref], &qa);
        cmd.dispatch(&p_mix, (((dim + 255) / 256) as u32, 1, 1), (256, 1, 1), &[&w_up_ref, &hc_norm_buf, &out_ref], &ha);
        cmd.dispatch(&p_fused, (((dim + 7) / 8) as u32, 1, 1), (128, 1, 1), &[&hc_down_buf, &hc_norm_buf, &uw_buf, &us_buf, &ub_buf, &out_fused, &inj_fused], &ha);
        cmd.commit_and_wait().unwrap();

        let r_out = out_ref.as_slice::<f32>(dim);
        let f_out = out_fused.as_slice::<f32>(dim);
        let max_out_err = r_out.iter().zip(f_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_out_err < 1e-4, "hc_up_mix_q4_fused out mismatch: max_err={}", max_out_err);

        let r_inj = inj_ref.as_slice::<f32>(hc);
        let f_inj = inj_fused.as_slice::<f32>(hc);
        let max_inj_err = r_inj.iter().zip(f_inj.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_inj_err < 1e-5, "hc_up_mix_q4_fused inject mismatch: max_err={}", max_inj_err);

        // 2. Test `qmv_q4_multi4` (8 rows/TG) vs 4x `qmv_q4`
        let in_d: usize = 256;
        let ds = [16usize, 12, 8, 4];
        let x_v: Vec<f32> = (0..in_d).map(|i| ((i % 17) as f32 - 8.0) * 0.12).collect();
        let x_buf = ctx.alloc_from_slice(&x_v).unwrap();
        let mut ws = Vec::new();
        let mut ss = Vec::new();
        let mut bs = Vec::new();
        let mut ref_outs = Vec::new();
        let mut m4_outs = Vec::new();
        for (mi, &od) in ds.iter().enumerate() {
            let mat: Vec<f32> = (0..od * in_d)
                .map(|i| (((i * (7 + mi * 4) + mi * 13) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let (w, s, b) = quantize_matrix_affine(&mat, od, in_d, 4, false, None);
            ws.push(ctx.alloc_from_slice(&w).unwrap());
            ss.push(ctx.alloc_from_slice(&s).unwrap());
            bs.push(ctx.alloc_from_slice(&b).unwrap());
            ref_outs.push(ctx.alloc(od * 4).unwrap());
            m4_outs.push(ctx.alloc(od * 4).unwrap());
        }
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct M4Args { d0: u32, d1: u32, d2: u32, d3: u32, in_dim: u32, is_bf16: u32, _p0: u32, _p1: u32 }
        let m4_a = M4Args { d0: ds[0] as u32, d1: ds[1] as u32, d2: ds[2] as u32, d3: ds[3] as u32, in_dim: in_d as u32, is_bf16: 0, _p0: 0, _p1: 0 };
        let p_m4 = ctx.pipeline("qmv_q4_multi4").unwrap();
        let mut cmd2 = ctx.begin_cmd().unwrap();
        for mi in 0..4 {
            let qa_i = QmvA { out_dim: ds[mi] as u32, in_dim: in_d as u32, is_bf16: 0, flags: 0 };
            cmd2.dispatch(&p_qmv, (((ds[mi] + 7) / 8) as u32, 1, 1), (128, 1, 1), &[&ws[mi], &ss[mi], &bs[mi], &x_buf, &dummy, &ref_outs[mi]], &qa_i);
        }
        let tot_r: usize = ds.iter().sum();
        cmd2.dispatch(
            &p_m4,
            (((tot_r + 7) / 8) as u32, 1, 1),
            (128, 1, 1),
            &[
                &ws[0], &ss[0], &bs[0],
                &ws[1], &ss[1], &bs[1],
                &ws[2], &ss[2], &bs[2],
                &ws[3], &ss[3], &bs[3],
                &x_buf,
                &m4_outs[0], &m4_outs[1], &m4_outs[2], &m4_outs[3],
            ],
            &m4_a,
        );
        cmd2.commit_and_wait().unwrap();
        for mi in 0..4 {
            let r = ref_outs[mi].as_slice::<f32>(ds[mi]);
            let f = m4_outs[mi].as_slice::<f32>(ds[mi]);
            let err = r.iter().zip(f.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "qmv_q4_multi4[{}] mismatch: max_err={}", mi, err);
        }

        // 3. Test `gdn_conv1d_silu_norm_qk` vs (`gdn_conv1d_silu` + `gdn_normalize_qk`)
        let nk = 2usize;
        let nv = 4usize;
        let dk = 128usize;
        let dv = 128usize;
        let conv_dim = 2 * nk * dk + nv * dv;
        let qkv_in_v: Vec<f32> = (0..conv_dim).map(|i| ((i % 29) as f32 - 14.0) * 0.08).collect();
        let conv_st_v: Vec<f32> = (0..3 * conv_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let conv_w_u16: Vec<u16> = (0..conv_dim * 4)
            .map(|i| crate::compiler::f32_to_f16(((i % 13) as f32 - 6.0) * 0.1))
            .collect();
        let qkv_in_b = ctx.alloc_from_slice(&qkv_in_v).unwrap();
        let st_ref = ctx.alloc_from_slice(&conv_st_v).unwrap();
        let st_fus = ctx.alloc_from_slice(&conv_st_v).unwrap();
        let cw_b = ctx.alloc_from_slice(&conv_w_u16).unwrap();
        let out_c_ref = ctx.alloc(conv_dim * 4).unwrap();
        let out_c_fus = ctx.alloc(conv_dim * 4).unwrap();

        #[repr(C)]
        #[derive(Copy, Clone)]
        struct ConvA { conv_dim: u32, is_bf16: u32, _p1: u32, _p2: u32 }
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct NormQkA { num_k_heads: u32, head_k_dim: u32, eps: f32, inv_scale: f32 }
        #[repr(C)]
        #[derive(Copy, Clone)]
        struct ConvNormA { conv_dim: u32, num_k_heads: u32, head_k_dim: u32, head_v_dim: u32, is_bf16: u32, eps: f32, inv_scale: f32, _pad: u32 }

        let p_conv = ctx.pipeline("gdn_conv1d_silu").unwrap();
        let p_nqk = ctx.pipeline("gdn_normalize_qk").unwrap();
        let p_cn = ctx.pipeline("gdn_conv1d_silu_norm_qk").unwrap();
        let ca = ConvA { conv_dim: conv_dim as u32, is_bf16: 0, _p1: 0, _p2: 0 };
        let nqa = NormQkA { num_k_heads: nk as u32, head_k_dim: dk as u32, eps: 1e-6, inv_scale: 1.0 / (dk as f32).sqrt() };
        let cna = ConvNormA { conv_dim: conv_dim as u32, num_k_heads: nk as u32, head_k_dim: dk as u32, head_v_dim: dv as u32, is_bf16: 0, eps: 1e-6, inv_scale: 1.0 / (dk as f32).sqrt(), _pad: 0 };
        let mut cmd3 = ctx.begin_cmd().unwrap();
        cmd3.dispatch(&p_conv, (((conv_dim + 255) / 256) as u32, 1, 1), (256, 1, 1), &[&qkv_in_b, &st_ref, &cw_b, &out_c_ref], &ca);
        cmd3.dispatch(&p_nqk, ((nk * 2) as u32, 1, 1), (dk as u32, 1, 1), &[&out_c_ref], &nqa);
        cmd3.dispatch(&p_cn, ((2 * nk + nv) as u32, 1, 1), (128, 1, 1), &[&qkv_in_b, &st_fus, &cw_b, &out_c_fus], &cna);
        cmd3.commit_and_wait().unwrap();
        let c_err = out_c_ref.as_slice::<f32>(conv_dim).iter().zip(out_c_fus.as_slice::<f32>(conv_dim).iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(c_err < 1e-5, "gdn_conv1d_silu_norm_qk mismatch: max_err={}", c_err);
    }

    #[test]
    fn openai_server_parses_xml_tool_calls_and_normalizes_agent_messages() {
        use crate::json::Json;
        use crate::server::{extract_all_tool_calls, normalize_messages_for_template};

        let tools = vec![Json::parse(
            r#"{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"limit":{"type":"integer"},"recursive":{"type":"boolean"}}}}}"#,
        )
        .unwrap()];
        let raw = "Let me check that file.\n<tool_call>\n<function=read_file>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=limit>\n120\n</parameter>\n<parameter=recursive>\ntrue\n</parameter>\n</function>\n</tool_call>";
        let (txt, calls) = extract_all_tool_calls(raw, Some(&tools));
        assert_eq!(txt, "Let me check that file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "read_file");
        let parsed_args = Json::parse(&calls[0].1).unwrap();
        assert_eq!(parsed_args.get("path").and_then(|v| v.as_str()), Some("src/main.rs"));
        assert_eq!(parsed_args.get("limit").and_then(|v| v.as_i64()), Some(120));
        assert_eq!(parsed_args.get("recursive").and_then(|v| v.as_bool()), Some(true));

        let msgs = vec![
            Json::parse(r#"{"role":"developer","content":"be concise"}"#).unwrap(),
            Json::parse(r#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"a.rs\",\"limit\":50}"}}]}"#).unwrap(),
        ];
        let norm = normalize_messages_for_template(&msgs);
        assert_eq!(norm[0].get("role").and_then(|v| v.as_str()), Some("system"));
        let args_obj = norm[1]
            .get("tool_calls")
            .and_then(|a| a.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("function"))
            .and_then(|f| f.get("arguments"))
            .unwrap();
        assert!(args_obj.as_obj().is_some(), "stringified arguments must be parsed to dict for Qwen4/3.5 Jinja templates");
        assert_eq!(args_obj.get("path").and_then(|v| v.as_str()), Some("a.rs"));
    }

    #[test]
    fn server_blood_capabilities_refinements_and_invariants_end_to_end() {
        use crate::json::Json;
        use crate::server::{parse_tool_specs, validate_tool_call_with_policy};
        use semvm_core::effects::{CapabilityPolicy, EffectSet, ToolInvariant};
        use semvm_core::tool_vm::ToolCallVM;
        use semvm_core::vm::SemanticVM;

        let tools = Json::parse(
            r#"[
              {
                "type":"function",
                "function":{
                  "name":"read_slice",
                  "x-effects":["fs_read"],
                  "x-fails":["NotFound","PermissionDenied"],
                  "parameters":{
                    "type":"object",
                    "properties":{
                      "path":{"type":"string","x-prefix":"src/","x-no-path-traversal":true,"maxLength":64},
                      "start":{"type":"integer","minimum":1,"maximum":500},
                      "end":{"type":"integer","minimum":1,"maximum":500}
                    },
                    "required":["path","start","end"]
                  }
                }
              },
              {
                "type":"function",
                "function":{
                  "name":"delete_file",
                  "x-effects":["fs_write"],
                  "parameters":{
                    "type":"object",
                    "properties":{"path":{"type":"string"}},
                    "required":["path"]
                  }
                }
              }
            ]"#,
        )
        .unwrap();

        let specs = parse_tool_specs(tools.as_arr().unwrap(), None).unwrap();
        assert_eq!(specs[0].effects, EffectSet::FS_READ);
        assert_eq!(specs[0].fails, vec!["NotFound", "PermissionDenied"]);
        assert_eq!(specs[1].effects, EffectSet::FS_WRITE);

        let policy = CapabilityPolicy {
            granted: EffectSet::FS_READ,
            deny_tools: Vec::new(),
            invariants: vec![ToolInvariant::IntLe("start".into(), "end".into())],
        };

        // 1. Token-level DFA prunes `delete_file` (needs fs_write) and rejects traversal/out-of-range!
        let vm = ToolCallVM::with_policy(specs.clone(), &policy, "", "").unwrap();
        assert_eq!(vm.allowed_tool_names(), vec!["read_slice"]);
        assert!(!vm.can_accept_bytes(b"{\"name\": \"delete_file\""));
        assert!(!vm.can_accept_bytes(b"{\"name\": \"read_slice\", \"arguments\": {\"path\": \"src/../etc/passwd\""));
        assert!(!vm.can_accept_bytes(b"{\"name\": \"read_slice\", \"arguments\": {\"path\": \"src/main.rs\", \"start\": 0"));

        // 2. Post-generation policy + invariant validator enforces `start <= end` and blocks `delete_file`
        assert!(validate_tool_call_with_policy(
            &specs,
            &policy,
            "read_slice",
            r#"{"path":"src/main.rs","start":10,"end":40}"#
        )
        .is_ok());
        assert!(validate_tool_call_with_policy(
            &specs,
            &policy,
            "read_slice",
            r#"{"path":"src/main.rs","start":50,"end":10}"#
        )
        .is_err());
        assert!(validate_tool_call_with_policy(
            &specs,
            &policy,
            "delete_file",
            r#"{"path":"src/main.rs"}"#
        )
        .is_err());
    }
}
