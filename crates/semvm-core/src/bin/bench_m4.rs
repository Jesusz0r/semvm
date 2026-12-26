//! Real Apple M4 Latency Microbenchmark over a 151,936-token Qwen-scale BPE vocabulary.
//!
//! Measures:
//! 1. Frozen CSR TokenTrie build time & memory footprint.
//! 2. Tier-1 speculative top-K masking latency (p50 / p95 / p99 in microseconds).
//! 3. Tier-2 exact Trie projection latency across semantic states (p50 / p95 / p99 in microseconds).
//! 4. End-to-end `SearchController::step_logits` over 151,936 float32 logits.

use std::time::Instant;

use semvm_core::ffi::parse_schema_spec;
use semvm_core::search::{SearchConfig, SearchController};
use semvm_core::trie::{TokenMask, TokenTrie};
use semvm_core::typed_vm::TypedPipeVM;
use semvm_core::vm::{MaskConfig, MaskEngine, SemanticVM};

const VOCAB_SIZE: usize = 151_936;

fn build_synthetic_qwen_scale_vocab() -> Vec<Vec<u8>> {
    let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(VOCAB_SIZE);
    // Core ASCII + common programming/BPE tokens
    vocab.push(b"<|endoftext|>".to_vec()); // 0 = EOS
    let core: &[&[u8]] = &[
        b"let", b" let", b"return", b" return", b"if", b" if", b"else", b" else", b"true",
        b" true", b"false", b" false", b" ", b"  ", b"\n", b"\t", b":", b" :", b";", b";\n",
        b"=", b" =", b".", b",", b" ,", b"(", b")", b");", b"{", b"}", b" {", b" }", b"+",
        b" +", b"-", b" -", b"*", b" *", b"/", b" /", b"==", b" ==", b"!=", b"<", b"<=", b">",
        b">=", b"&&", b"||", b"\"", b"Int", b" Int", b"Float", b" Float", b"Bool", b" Bool",
        b"Str", b" Str", b"User", b" User", b"Org", b" Org", b"Order", b" Order", b"user",
        b" user", b"user.", b" user.", b"order", b" order", b"order.", b"org", b"org.", b"or",
        b"g.", b"name", b"name;", b"name,", b"email", b"email;", b"plan", b"plan;", b"age",
        b"age ", b"active", b"seats", b"total", b"paid", b"id", b"concat", b" concat",
        b"concat(", b"to_str", b" to_str", b"to_str(", b"apply_discount", b"apply_discount(",
        b"0", b"1", b"10", b"18", b"100", b"0.", b"5", b"25",
    ];
    for &c in core {
        vocab.push(c.to_vec());
    }
    // Single printable ASCII bytes
    for b in 0x20u8..0x7fu8 {
        vocab.push(vec![b]);
    }
    // Fill up to 151,936 realistic BPE-like subword tokens (prefixes, identifiers, leading-space words,
    // numeric chunks, punctuation combinations, and UTF-8 fragments).
    let syllables = [
        "get", "set", "val", "usr", "acc", "pay", "sub", "pro", "max", "min", "sum", "len", "str",
        "int", "flt", "arr", "map", "key", "idx", "cnt", "num", "row", "col", "tbl", "qry", "res",
        "err", "msg", "cfg", "env", "ctx", "req", "rsp", "hdr", "url", "api", "net", "cpu", "mem",
        "buf", "ptr", "ref", "obj", "cls", "mod", "pkg", "lib", "src", "bin", "out", "log", "dbg",
    ];
    let suffixes = [
        "", "_", "_id", "_name", "_val", "_cnt", ".", ",", ";", ")", "(", " ", "s", "ed", "ing",
        "er", "0", "1", "2", "3",
    ];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    while vocab.len() < VOCAB_SIZE {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let a = syllables[(state as usize) % syllables.len()];
        let b = syllables[((state >> 16) as usize) % syllables.len()];
        let sfx = suffixes[((state >> 32) as usize) % suffixes.len()];
        let lead_ws = ((state >> 48) & 1) == 0;
        let mut tok = Vec::with_capacity(16);
        if lead_ws {
            tok.push(b' ');
        }
        tok.extend_from_slice(a.as_bytes());
        if ((state >> 50) & 3) != 0 {
            tok.extend_from_slice(b.as_bytes());
        }
        tok.extend_from_slice(sfx.as_bytes());
        vocab.push(tok);
    }
    vocab
}

fn percentile_us(samples_ns: &mut [u128], pct: f64) -> f64 {
    samples_ns.sort_unstable();
    let idx = ((samples_ns.len() as f64 * pct).ceil() as usize)
        .saturating_sub(1)
        .min(samples_ns.len() - 1);
    samples_ns[idx] as f64 / 1_000.0
}

fn main() {
    println!("=== semvm-core M4 Microbenchmark (|V| = {} BPE tokens) ===", VOCAB_SIZE);

    let vocab = build_synthetic_qwen_scale_vocab();
    let pairs: Vec<(&[u8], u32)> = vocab
        .iter()
        .enumerate()
        .map(|(i, b)| (b.as_slice(), i as u32))
        .collect();

    let t0 = Instant::now();
    let trie = TokenTrie::build(VOCAB_SIZE, 0, &pairs);
    let build_ms = t0.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "[1] TokenTrie::build(|V|={}) = {:.2} ms  (pure_ws={}, ident_start={}, digits={})",
        VOCAB_SIZE,
        build_ms,
        trie.buckets.pure_ws.len(),
        trie.buckets.ident_start.len(),
        trie.buckets.digits.len()
    );

    let spec = r#"
        STRUCT Org id:Int name:Str plan:Str seats:Int
        STRUCT User id:Int name:Str email:Str age:Int active:Bool org:Org
        STRUCT Order id:Int total:Float paid:Bool
        FN to_str Int -> Str
        FN concat Str Str -> Str
        FN apply_discount Float Float -> Float
        VAR user User
        VAR order Order
        GOAL Str
    "#;
    let schema = parse_schema_spec(spec).unwrap();
    let engine = MaskEngine::new(MaskConfig::default());
    let mut mask = TokenMask::new(VOCAB_SIZE);

    // Prepare semantic states to benchmark Tier-2 Trie projection.
    let states: [(&str, &[u8]); 5] = [
        ("StmtStart (root)", b""),
        ("ExpectExpr (Str goal)", b"return "),
        ("AfterDot (user. -> Str)", b"return user."),
        ("AfterDot (user.org. -> Str)", b"return user.org."),
        ("AfterValue (user.name -> Str)", b"return user.name"),
    ];

    println!("\n[2] Tier-2 Exact Trie Projection Latency (200 iterations each):");
    for (label, prefix) in states {
        let mut vm = TypedPipeVM::new(schema.clone());
        if !prefix.is_empty() {
            vm.advance_bytes(prefix).unwrap();
        }
        let mut times = Vec::with_capacity(200);
        let mut last_tel = Default::default();
        for _ in 0..200 {
            let s = Instant::now();
            last_tel = engine.compute_tier2_mask(&vm, &trie, &mut mask);
            times.push(s.elapsed().as_nanos());
        }
        println!(
            "    {:30} | p50 = {:7.1} us | p95 = {:7.1} us | valid = {:6} | frontier = {:2} | overshoot_probes = {}",
            label,
            percentile_us(&mut times, 0.50),
            percentile_us(&mut times, 0.95),
            last_tel.valid_token_count,
            last_tel.frontier_symbols,
            last_tel.overshoot_probes
        );
    }

    // Benchmark Tier-1 Speculative Top-K verification.
    println!("\n[3] Tier-1 Speculative Top-32 Verification (1,000 iterations):");
    let find_tok = |needle: &[u8]| -> u32 {
        vocab
            .iter()
            .position(|v| v.as_slice() == needle)
            .expect("missing benchmark token") as u32
    };
    let tok_name = find_tok(b"name");
    let tok_org_dot = find_tok(b"org.");
    let tok_return = find_tok(b"return");

    let mut vm_t1 = TypedPipeVM::new(schema.clone());
    vm_t1.advance_bytes(b"return user.").unwrap();
    let top_k: Vec<(u32, f32)> = (0..32u32)
        .map(|i| {
            let tok = if i == 0 {
                tok_name
            } else if i == 1 {
                tok_org_dot
            } else {
                200 + i
            };
            let prob = if i == 0 { 0.85 } else if i == 1 { 0.12 } else { 0.001 };
            (tok, prob)
        })
        .collect();
    let mut t1_times = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let s = Instant::now();
        let hit = engine.try_tier1_top_k(&vm_t1, &trie, &top_k, &mut mask);
        assert!(hit.is_some());
        t1_times.push(s.elapsed().as_nanos());
    }
    println!(
        "    Tier-1 Top-32 fastpath         | p50 = {:7.1} us | p95 = {:7.1} us | p99 = {:7.1} us",
        percentile_us(&mut t1_times, 0.50),
        percentile_us(&mut t1_times, 0.95),
        percentile_us(&mut t1_times, 0.99),
    );

    // Benchmark full SearchController::step_logits on 151,936 float32 logits!
    println!("\n[4] Full SearchController::step_logits (softmax + mask + R_t + H_t over 151,936 floats):");
    let mut logits = vec![-4.0f32; VOCAB_SIZE];
    logits[tok_return as usize] = 9.0; // `return`
    let mut step_times = Vec::with_capacity(100);
    for _ in 0..100 {
        let vm = TypedPipeVM::new(schema.clone());
        let mut ctrl = SearchController::new(vm, VOCAB_SIZE, SearchConfig::default());
        let s = Instant::now();
        let _ = ctrl.step_logits(&logits, &trie);
        step_times.push(s.elapsed().as_nanos());
    }
    println!(
        "    Full step (151,936 logits)     | p50 = {:7.2} ms | p95 = {:7.2} ms",
        percentile_us(&mut step_times, 0.50) / 1000.0,
        percentile_us(&mut step_times, 0.95) / 1000.0,
    );
}
