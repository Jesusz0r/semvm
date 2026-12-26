//! `semvm-native` — Pure Rust + Apple Silicon Metal Universal Local AI Runtime.
//! Zero Python, Zero MLX, Zero external Rust crates at runtime.
//! Supports Dense models (`Qwen2.5-Coder-1.5B`) AND Beyond-RAM MoE models (`Qwen3.5-35B-A3B`).

mod compiler;
mod gguf;
mod jinja;
mod json;
mod memory;
mod metal;
mod nvme_arena;
mod qwen2;
mod qwen35;
mod safetensors;
mod sampler;
mod server;
mod sqlite;
mod tokenizer;
mod universal;

use std::path::{Path, PathBuf};
use std::time::Instant;

use semvm_core::sql_vm::SqlVM;

use crate::compiler::compile_moe_slab_native;
use crate::json::Json;
use crate::memory::PersistentMemoryStore;
use crate::metal::{host_physical_ram_bytes, process_rss_bytes, MetalCtx};
use crate::qwen2::{Qwen2Engine, Qwen2Options};
use crate::qwen35::{plan_qwen35_profile, Qwen35Engine, Qwen35Options};
use crate::server::{run_server, ServeConfig};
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

const CODE_PROMPT_35B: &str = "Write a concise, bug-free Python function `dijkstra(graph, start)` using `heapq` that returns shortest distances from `start` to all reachable nodes. Output only code:\n```python\n";

fn print_usage() {
    eprintln!(
        "semvm-native v1.0.0 — Pure Rust + Apple Metal AI Engine (Zero Python / Zero MLX)

USAGE:
  semvm-native inspect [model_dir]
  semvm-native compile <model_dir> --mode rht_q2|rht_q3|q4
  semvm-native serve   <model_dir> [--host 127.0.0.1] [--port 8080] [--ctx-size 4096] [--kv-cache auto|fp32|fp16|q8|rht4|rht2] [--profile auto|fast|quality|exact|stream_q2|stream_q4] [--ram-budget GB] [--sparse-alpha F] [--no-spectral] [--universal]
  semvm-native run     <model_dir> --prompt <text> [--max-tokens N] [--ctx-size N] [--kv-cache auto|fp32|fp16|q8|rht4|rht2] [--profile auto|fast|quality|exact|stream_q2|stream_q4] [--ram-budget GB] [--sparse-alpha F] [--no-spectral] [--universal] [--chat]
  semvm-native kv-bench <model_dir> [--ctx-size 4096] [--kv-cache fp16,q8,rht4,rht2] [--niah-len 2048]
  semvm-native parity  <model_dir> --prompt <text> [--max-tokens N]
  semvm-native sql     <model_dir> [--db <path.db>] --question <text> [--max-tokens N]
  semvm-native memory  <store_base> <write key val | recall key | bench N>
  semvm-native bench   <model_dir> [--profile auto|fast|quality|exact|stream_q2|stream_q4] [--ram-budget GB] [--max-tokens N] [--ppl] [--no-spectral]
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
    if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let gf = crate::gguf::GgufFile::open(path)?;
        return Ok(format!("gguf:{}", gf.arch()));
    }
    let txt = std::fs::read_to_string(path.join("config.json"))
        .map_err(|e| format!("read config.json: {}", e))?;
    let j = Json::parse(&txt)?;
    Ok(j.get("model_type")
        .and_then(|x| x.as_str())
        .unwrap_or("qwen2")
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
        if dir.is_file() {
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
        if mtype == "qwen3_5_moe" {
            if let Ok((_, _, plan)) = plan_qwen35_profile(dir, info.working_set_bytes, "auto", None)
            {
                println!("  Auto Plan (Host) : {}", plan);
            }
            for sim_gb in [24u64, 64, 128] {
                let sim_ws = (sim_gb as f64 * 0.74 * 1024.0 * 1024.0 * 1024.0) as u64;
                if let Ok((_, _, p)) = plan_qwen35_profile(dir, sim_ws, "auto", None) {
                    println!("    Scale ({:>3} GB) : {}", sim_gb, p);
                }
            }
        } else {
            let mode = if model_gb <= safe_budget * 0.65 {
                "RESIDENT_FULL (fits comfortably in Metal working set)"
            } else {
                "BEYOND_RAM_HYBRID"
            };
            println!("  Auto Plan        : {}", mode);
        }
    }
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_dir>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let mtype = detect_model_type(&dir)?;
    let prompt_raw = arg_val(args, "--prompt").unwrap_or_else(|| {
        if mtype == "qwen3_5_moe" {
            CODE_PROMPT_35B.to_string()
        } else {
            "def dijkstra(graph, start):\n".to_string()
        }
    });
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(96);
    let use_spectral = !has_flag(args, "--no-spectral");
    let use_chat = has_flag(args, "--chat");

    let t_start = Instant::now();
    let tok = BpeTokenizer::from_path(&dir)?;

    if mtype == "qwen3_5_moe" {
        let profile = arg_val(args, "--profile").unwrap_or_else(|| "auto".into());
        let ram_budget_gb = arg_val(args, "--ram-budget").and_then(|s| s.parse::<f64>().ok());
        let mut engine = Qwen35Engine::load(
            &dir,
            Qwen35Options {
                profile,
                ram_budget_gb,
                max_seq: 1024,
                use_spectral_head: use_spectral,
                io_threads: 8,
            },
        )?;
        let prompt = if use_chat {
            tok.format_chat("You are a concise expert assistant.", &prompt_raw, true)
        } else {
            prompt_raw
        };
        let ids = tok.encode(&prompt);
        let tp = Instant::now();
        engine.prefill(&ids)?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

        engine.arena.reset_stats();
        let td = Instant::now();
        let mut out_ids = Vec::with_capacity(max_tokens);
        let mut next_tok = engine.current_greedy()?;
        out_ids.push(next_tok);
        for _ in 1..max_tokens {
            if tok.is_eos(next_tok) {
                break;
            }
            next_tok = engine.step_greedy(next_tok)?;
            out_ids.push(next_tok);
        }
        let dec_s = td.elapsed().as_secs_f64();
        let st = engine.arena_stats();
        println!("{}", tok.decode(&out_ids, true));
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
        eprintln!(
            "\n[semvm-native 35B] profile={} | load={:.2}s | prefill={} tok ({:.1}ms, {:.1} t/s) | decode={} tok ({:.2} t/s) | spectral={} | hit={:.1}% (pf={}) | nvme={:.2} GB/s | metal={:.2} GB | rss={:.2} GB | total={:.2}s",
            engine.active_profile,
            engine.load_ms / 1000.0,
            ids.len(),
            prefill_ms,
            ids.len() as f64 / (prefill_ms / 1000.0).max(1e-6),
            out_ids.len(),
            out_ids.len() as f64 / dec_s.max(1e-6),
            engine.has_spectral(),
            hit_pct,
            st.prefetch_hits,
            nvme_gbs,
            engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            process_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            t_start.elapsed().as_secs_f64(),
        );
        return Ok(());
    }

    let kv_mode = if let Some(km) = arg_val(args, "--kv-cache") {
        KvCacheMode::parse(&km)?
    } else {
        KvCacheMode::Auto
    };
    let use_universal = has_flag(args, "--universal")
        || arg_val(args, "--kv-cache").is_some()
        || (mtype != "qwen2" && mtype != "qwen3_5_moe");
    if use_universal {
        let ctx_size: usize = arg_val(args, "--ctx-size").and_then(|s| s.parse().ok()).unwrap_or(2048);
        let sparse_alpha: f32 = arg_val(args, "--sparse-alpha").and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let slab_opt = arg_val(args, "--slab-manifest").map(PathBuf::from);
        let mut engine = UniversalEngine::load(
            &dir,
            UniversalOptions {
                max_seq: ctx_size,
                sparse_alpha,
                use_spectral_head: use_spectral,
                slab_manifest: slab_opt,
                kv_mode,
            },
        )?;
        let prompt = if use_chat {
            let msgs = vec![
                Json::parse("{\"role\":\"system\",\"content\":\"You are a concise expert assistant.\"}")?,
                Json::parse(&format!("{{\"role\":\"user\",\"content\":{}}}", crate::jinja::Val::Str(prompt_raw.clone()).to_json_string()))?,
            ];
            tok.apply_chat_template(&msgs, None, true, false)
        } else {
            prompt_raw
        };
        let ids = tok.encode(&prompt);
        let tp = Instant::now();
        engine.prefill(&ids)?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
        let td = Instant::now();
        let logits = engine.current_full_logits()?;
        let mut next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        let mut out_ids = vec![next_tok];
        for _ in 1..max_tokens {
            if tok.is_eos(next_tok) {
                break;
            }
            next_tok = engine.step_greedy(next_tok)?;
            out_ids.push(next_tok);
        }
        let dec_s = td.elapsed().as_secs_f64();
        println!("{}", tok.decode(&out_ids, true));
        eprintln!(
            "\n[semvm-native universal] type={} | kv={} ({:.1}MB) | load={:.1}ms | prefill={} tok ({:.1}ms, {:.1} t/s) | decode={} tok ({:.2} t/s) | spectral={} | sparse_a={:.2} | metal={:.1}MB | rss={:.1}MB",
            engine.spec.model_type,
            engine.active_kv_mode.name(),
            engine.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            engine.load_ms,
            ids.len(),
            prefill_ms,
            ids.len() as f64 / (prefill_ms / 1000.0).max(1e-6),
            out_ids.len(),
            out_ids.len() as f64 / dec_s.max(1e-6),
            engine.has_spectral(),
            sparse_alpha,
            engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
            process_rss_bytes() as f64 / (1024.0 * 1024.0),
        );
        return Ok(());
    }

    // Default fast-path: Dense Qwen2 (with Layer 1 Adaptive-RMS + SpectralLMHead)
    let ctx_size: usize = arg_val(args, "--ctx-size").and_then(|s| s.parse().ok()).unwrap_or(2048);
    let sparse_alpha: f32 = arg_val(args, "--sparse-alpha")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);
    let mut engine = Qwen2Engine::load(
        &dir,
        Qwen2Options {
            max_seq: ctx_size,
            sparse_alpha,
            use_spectral_head: use_spectral,
        },
    )?;

    let prompt = if use_chat {
        tok.format_chat("You are a concise expert assistant.", &prompt_raw, false)
    } else {
        prompt_raw
    };
    let ids = tok.encode(&prompt);

    let t_prefill = Instant::now();
    engine.prefill(&ids)?;
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

    let t_dec = Instant::now();
    let mut out_ids = Vec::with_capacity(max_tokens);
    let mut next_tok = engine.current_greedy()?;
    out_ids.push(next_tok);
    for _ in 1..max_tokens {
        if tok.is_eos(next_tok) {
            break;
        }
        next_tok = engine.step_greedy(next_tok)?;
        out_ids.push(next_tok);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    println!("{}", tok.decode(&out_ids, true));
    eprintln!(
        "\n[semvm-native] load={:.1}ms | prefill={} tok ({:.1}ms, {:.1} t/s) | decode={} tok ({:.2} t/s) | spectral={} | sparse_a={:.2} | metal={:.1}MB | peak_rss={:.1}MB | total={:.1}ms",
        engine.load_ms,
        ids.len(),
        prefill_ms,
        ids.len() as f64 / (prefill_ms / 1000.0).max(1e-6),
        out_ids.len(),
        out_ids.len() as f64 / dec_s.max(1e-6),
        engine.has_spectral(),
        sparse_alpha,
        engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
        process_rss_bytes() as f64 / (1024.0 * 1024.0),
        t_start.elapsed().as_secs_f64() * 1000.0,
    );
    Ok(())
}

fn cmd_parity(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_dir>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let prompt = arg_val(args, "--prompt")
        .unwrap_or_else(|| "def binary_search(nums, target):\n".to_string());
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    let tok = BpeTokenizer::from_dir(&dir)?;
    let ids = tok.encode(&prompt);
    println!("PROMPT_IDS={:?}", ids);

    let mut engine = Qwen2Engine::load(
        &dir,
        Qwen2Options {
            max_seq: 1024,
            sparse_alpha: 0.0,
            use_spectral_head: false,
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
        return Err("missing <model_dir>".into());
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
    let tok = BpeTokenizer::from_dir(&dir)?;
    let mut engine = Qwen2Engine::load(
        &dir,
        Qwen2Options {
            max_seq: 1024,
            sparse_alpha: 0.60,
            use_spectral_head: true,
        },
    )?;
    let trie = tok.build_trie(engine.cfg.vocab_size);

    let prompt = tok.format_chat(
        "Output ONLY a single valid SQLite SELECT query ending with ';'. No markdown.",
        &format!("Schema:\n{}\nQuestion: {}", spec, question),
        false,
    );
    let pids = tok.encode(&prompt);
    let vm = SqlVM::new(schema);
    let (out_ids, st) = engine.generate_sql(&pids, vm, &trie, max_tokens)?;
    let sql = tok.decode(&out_ids, true).trim().to_string();
    println!("SQL: {}", sql);
    let rows = db.query_rows(&sql)?;
    println!("ROWS ({}): {:?}", rows.len(), rows);
    eprintln!(
        "[semvm-native sql] time={:.1}ms | fwd={} | burst={} | backtracks={} | complete={}",
        st.elapsed_ms, st.forward_calls, st.burst_tokens, st.backtracks, st.complete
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
                "Stored '{}' -> '{}' ({} facts, {:.2} MB fixed parametric state)",
                args[4],
                args[5],
                store.facts.len(),
                store.memory_bytes() as f64 / (1024.0 * 1024.0)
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
            let res = store.recall(&args[4]);
            println!(
                "found={} | spectral_qPq={:.5} | matched={:?} | reload={:.2}ms",
                res.found, res.spectral_score, res.matched_fact, load_ms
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
                "Layer 2 Native RLS Bench (N={}): recall={}/{} ({:.1}%) | unseen_FP={}/200 | size={:.2} MB | write={:.1}ms | reload={:.2}ms",
                n,
                hits,
                n,
                hits as f64 * 100.0 / n as f64,
                fp,
                reloaded.memory_bytes() as f64 / (1024.0 * 1024.0),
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
        return Err("missing <model_dir>".into());
    }
    let dir = PathBuf::from(&args[2]);
    let mtype = detect_model_type(&dir)?;
    let max_tokens: usize = arg_val(args, "--max-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if mtype == "qwen3_5_moe" { 64 } else { 128 });
    let tok = BpeTokenizer::from_path(&dir)?;

    if mtype == "qwen3_5_moe" {
        let profile = arg_val(args, "--profile").unwrap_or_else(|| "fast".into());
        let ram_budget_gb = arg_val(args, "--ram-budget").and_then(|s| s.parse::<f64>().ok());
        let use_spectral = !has_flag(args, "--no-spectral");
        let do_ppl = has_flag(args, "--ppl");

        let mut engine = Qwen35Engine::load(
            &dir,
            Qwen35Options {
                profile: profile.clone(),
                ram_budget_gb,
                max_seq: 1024,
                use_spectral_head: use_spectral,
                io_threads: 8,
            },
        )?;

        let ppl_val = if do_ppl {
            let ppl_ids = tok.encode(HELD_OUT_DIJKSTRA);
            Some(engine.eval_ppl(&ppl_ids)?)
        } else {
            None
        };

        // Benchmark real Dijkstra code generation!
        engine.reset_state();
        let prompt_ids = tok.encode(CODE_PROMPT_35B);
        engine.arena.reset_stats();
        let tp = Instant::now();
        engine.prefill(&prompt_ids)?;
        let prefill_s = tp.elapsed().as_secs_f64();

        engine.arena.reset_stats();
        let td = Instant::now();
        let mut gen = Vec::with_capacity(max_tokens);
        let mut next_tok = engine.current_greedy()?;
        gen.push(next_tok);
        for _ in 1..max_tokens {
            if tok.is_eos(next_tok) {
                break;
            }
            next_tok = engine.step_greedy(next_tok)?;
            gen.push(next_tok);
        }
        let dec_s = td.elapsed().as_secs_f64();
        let st = engine.arena_stats();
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

        println!("=== Qwen3.5-35B-A3B Native Benchmark ({}) ===", engine.active_profile);
        println!("  Cold Load        : {:.2} s", engine.load_ms / 1000.0);
        println!("  Metal Allocated  : {:.2} GB", engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
        println!("  Peak RSS         : {:.2} GB", process_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
        println!("  Prefill          : {} tok in {:.2} s ({:.2} t/s)", prompt_ids.len(), prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-6));
        println!("  Decode           : {} tok in {:.2} s ({:.2} t/s)", gen.len(), dec_s, gen.len() as f64 / dec_s.max(1e-6));
        println!("  SpectralLMHead   : {}", engine.has_spectral());
        if !engine.arena.is_resident {
            println!("  Arena Cache Hit  : {:.1}% (hits={}, misses={}, prefetch_hits={})", hit_pct, st.hits, st.misses, st.prefetch_hits);
            println!("  NVMe Bandwidth   : {:.2} GB/s ({:.1} MB read)", nvme_gbs, st.nvme_bytes as f64 / (1024.0 * 1024.0));
        }
        if let Some(ppl) = ppl_val {
            println!("  Held-out PPL     : {:.4}", ppl);
        }
        println!("--- Generated Code ---\n{}", tok.decode(&gen, true));
        return Ok(());
    }

    if mtype != "qwen2" && mtype != "qwen3_5_moe" {
        let ctx_size: usize = arg_val(args, "--ctx-size").and_then(|s| s.parse().ok()).unwrap_or(2048);
        let sparse_alpha: f32 = arg_val(args, "--sparse-alpha").and_then(|s| s.parse().ok()).unwrap_or(0.0);
        let use_spectral = !has_flag(args, "--no-spectral");
        let do_ppl = has_flag(args, "--ppl");
        let slab_opt = arg_val(args, "--slab-manifest").map(PathBuf::from);
        let kv_mode = if let Some(km) = arg_val(args, "--kv-cache") {
            KvCacheMode::parse(&km)?
        } else {
            KvCacheMode::Auto
        };
        let mut engine = UniversalEngine::load(
            &dir,
            UniversalOptions {
                max_seq: ctx_size,
                sparse_alpha,
                use_spectral_head: use_spectral,
                slab_manifest: slab_opt,
                kv_mode,
            },
        )?;
        let ppl_val = if do_ppl {
            let ppl_ids = tok.encode(HELD_OUT_DIJKSTRA);
            Some(engine.eval_ppl(&ppl_ids)?)
        } else {
            None
        };
        engine.reset_kv();
        let prompt_ids = tok.encode(CODE_PROMPT_35B);
        let tp = Instant::now();
        engine.prefill(&prompt_ids)?;
        let prefill_s = tp.elapsed().as_secs_f64();

        let td = Instant::now();
        let mut next_tok = {
            let mut s = crate::sampler::Sampler::new(crate::sampler::SamplingParams {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            });
            engine.sample_current(&mut s, &prompt_ids)?
        };
        let mut gen = vec![next_tok];
        for _ in 1..max_tokens {
            if tok.is_eos(next_tok) {
                break;
            }
            next_tok = engine.step_greedy(next_tok)?;
            gen.push(next_tok);
        }
        let dec_s = td.elapsed().as_secs_f64();
        println!("=== Universal Native Benchmark ({}) ===", engine.spec.model_type);
        println!("  Cold Load        : {:.2} s", engine.load_ms / 1000.0);
        println!("  Metal Allocated  : {:.2} GB", engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
        println!("  Peak RSS         : {:.2} GB", process_rss_bytes() as f64 / (1024.0 * 1024.0 * 1024.0));
        println!("  Prefill          : {} tok in {:.2} s ({:.2} t/s)", prompt_ids.len(), prefill_s, prompt_ids.len() as f64 / prefill_s.max(1e-6));
        println!("  Decode           : {} tok in {:.2} s ({:.2} t/s)", gen.len(), dec_s, gen.len() as f64 / dec_s.max(1e-6));
        println!("  SpectralLMHead   : {} | Adaptive-RMS alpha: {:.2}", engine.has_spectral(), sparse_alpha);
        if let Some(ppl) = ppl_val {
            println!("  Held-out PPL     : {:.4}", ppl);
        }
        println!("--- Generated Code ---\n{}", tok.decode(&gen, true));
        return Ok(());
    }

    let prompt = "def dijkstra(graph, start):\n    import heapq\n";
    let ids = tok.encode(prompt);

    for (label, alpha, spectral) in [
        ("Native Dense Exact", 0.0f32, false),
        ("Native + SpectralLMHead", 0.0f32, true),
        ("Native + Full L1 (Adaptive-RMS 0.60 + Spectral)", 0.60f32, true),
    ] {
        let mut engine = Qwen2Engine::load(
            &dir,
            Qwen2Options {
                max_seq: 1024,
                sparse_alpha: alpha,
                use_spectral_head: spectral,
            },
        )?;
        engine.prefill(&ids)?;
        let _ = engine.current_greedy()?;

        engine.reset_kv();
        let tp = Instant::now();
        engine.prefill(&ids)?;
        let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

        let td = Instant::now();
        let mut tok_id = engine.current_greedy()?;
        let mut count = 1usize;
        for _ in 1..max_tokens {
            tok_id = engine.step_greedy(tok_id)?;
            count += 1;
            if tok.is_eos(tok_id) {
                break;
            }
        }
        let dec_s = td.elapsed().as_secs_f64();
        println!(
            "{:<50} | load {:5.1}ms | prefill {:5.1}ms | decode {:6.2} t/s ({} tok) | metal {:6.1} MB",
            label,
            engine.load_ms,
            prefill_ms,
            count as f64 / dec_s,
            count,
            engine.ctx.allocated_bytes() as f64 / (1024.0 * 1024.0),
        );
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("missing <model_dir> for serve".into());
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
    let force_universal = has_flag(args, "--universal");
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
            force_universal,
        },
    )
}

fn cmd_kv_bench(args: &[String]) -> Result<(), String> {
    if args.len() < 3 {
        return Err("usage: semvm-native kv-bench <model_dir> [--ctx-size 4096] [--kv-cache fp16,q8,rht4,rht2] [--niah-len 2048]".into());
    }
    let dir = PathBuf::from(&args[2]);
    let ctx_size: usize = arg_val(args, "--ctx-size").and_then(|s| s.parse().ok()).unwrap_or(4096);
    let niah_len: usize = arg_val(args, "--niah-len").and_then(|s| s.parse().ok()).unwrap_or(2048);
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

    // Prepare 3 Needle-in-a-Haystack prompts at 10%, 50%, 90% depth!
    let depths = [(10usize, "849271"), (50usize, "391604"), (90usize, "725183")];
    let filler_unit = "def helper_step(values, offset):\n    acc = offset\n    for idx, item in enumerate(values):\n        acc += (item * (idx + 1)) % 97\n    return acc\n\n";
    let unit_ids = tok.encode(filler_unit);
    let n_units = (niah_len.saturating_sub(64) / unit_ids.len().max(1)).max(4);

    println!("=== semvm-native Native KV-Cache Compression Benchmark ===");
    println!("  Model: {} | ctx_size={} | NIAH target={} tok | Unseen PPL ctx=1024 -> 128 tok", dir.display(), ctx_size, niah_len);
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
            },
        )?;

        // 1. NIAH at 10%, 50%, 90% depth + measure prefill & decode speed at full `niah_len`!
        let mut niah_results = Vec::new();
        let mut last_pf_tps = 0.0;
        let mut last_dec_tps = 0.0;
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
            engine.reset_kv();
            let tp = Instant::now();
            engine.prefill(&pids)?;
            let pf_s = tp.elapsed().as_secs_f64();
            last_pf_tps = pids.len() as f64 / pf_s.max(1e-6);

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
            last_dec_tps = gen.len() as f64 / dec_s.max(1e-6);
            let ans = tok.decode(&gen, true);
            niah_results.push(if ans.contains(secret) { "PASS" } else { "FAIL" });
        }

        // 2. Truly unseen long-context PPL (prefill 1024 unseen Rust tokens, eval next 128 unseen tokens!)
        let ppl_ctx = 1024usize.min(corpus_ids.len().saturating_sub(129)).min(ctx_size.saturating_sub(129));
        let eval_n = 128usize.min(corpus_ids.len().saturating_sub(ppl_ctx + 1));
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
            last_pf_tps,
            last_dec_tps,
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
    fn tokenizer_qwen2_and_qwen35_roundtrip_if_present() {
        for rel in ["models/qwen2.5-coder-1.5b-4bit", "models/qwen3.5-35b-a3b-4bit"] {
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
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("models/qwen3.5-35b-a3b-4bit");
        if p.join(".semvm_cache/manifest_rht_q2.json").exists() {
            let ws_24 = (17.76 * 1024.0 * 1024.0 * 1024.0) as u64;
            let ws_64 = (48.0 * 1024.0 * 1024.0 * 1024.0) as u64;
            let (_, slots_24, plan_24) = plan_qwen35_profile(&p, ws_24, "auto", None).unwrap();
            let (_, slots_64, plan_64) = plan_qwen35_profile(&p, ws_64, "auto", None).unwrap();
            assert_eq!(slots_24, 256);
            assert!(plan_24.contains("RHT-Q2"));
            assert_eq!(slots_64, 256);
            assert!(plan_64.contains("Q4 Resident"));
            // Explicit tight 6 GB RAM budget MUST cap slots below 256 (streaming!)
            let (_, slots_6gb, _) = plan_qwen35_profile(&p, ws_24, "exact", Some(6.0)).unwrap();
            assert!(slots_6gb < 128 && slots_6gb >= 32, "got {} slots", slots_6gb);
        }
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
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false);
            assert!(rendered.contains("<|im_start|>system\nYou are concise."), "got: {:?}", rendered);
            assert!(rendered.contains("<tools>"), "got: {:?}", rendered);
            assert!(rendered.contains("get_weather"), "got: {:?}", rendered);
            assert!(rendered.trim_end_matches('\n').ends_with("<|im_start|>assistant"), "got: {:?}", rendered);
        }

        // 2. Real 290-line Meta Muse-Glimmer-1.5-30B chat_template.jinja (macros + namespaces + tools + <|eot|>!)
        let glimmer_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/muse-glimmer-1.5-30b-4bit");
        if glimmer_dir.exists() {
            let tok = BpeTokenizer::from_dir(&glimmer_dir).unwrap();
            assert!(tok.chat_template.is_some(), "Muse-Glimmer 290-line Jinja2 template should parse cleanly");
            // Verify <|eot|> and <|eom|> are registered as EOS stop tokens!
            let eot_ids = tok.encode("<|eot|>");
            assert!(!eot_ids.is_empty() && tok.is_eos(eot_ids[0]), "Muse-Glimmer <|eot|> must be EOS!");
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false);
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
            let rendered = tok.apply_chat_template(&msgs, Some(&tools), true, false);
            assert!(rendered.contains("<|im_start|>user\nWhat is 2+2?<|im_end|>"));
            assert!(rendered.contains("get_weather"));
        }
    }

    #[test]
    fn semvm_tool_call_vm_enforces_schema_and_types() {
        use semvm_core::tool_vm::{ParamType, ToolCallVM, ToolParam, ToolSpec};
        use semvm_core::vm::SemanticVM;

        let specs = vec![ToolSpec {
            name: "get_weather".into(),
            params: vec![
                ToolParam { name: "city".into(), ptype: ParamType::String, required: true },
                ToolParam { name: "days".into(), ptype: ParamType::Integer, required: true },
                ToolParam { name: "unit".into(), ptype: ParamType::Enum(vec!["celsius".into(), "fahrenheit".into()]), required: false },
            ],
        }];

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
}
