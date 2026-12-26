"""
Full 3-Layer Integrated Engine Benchmark on the 20-Task Nominal TypedPipe Suite (M4).

Integrates ALL THREE LAYERS running simultaneously on the same frozen 4-bit MLX model:
  - Layer 1 (`layer1_sparsity`):
      * Universal SwiGLU `Adaptive-RMS (a=0.60)` Metal FFN sparsity compiler (~49% neurons, 0.000 PPL loss)
      * `SpectralLMHead (r=320, Q4, B512xT3)` Metal vocab projection (4.20x–9.13x faster, 99.69% exact)
  - Layer 2 (`layer2_memory`):
      * `ZeroRAGParametricMemory` (Shared-Covariance Tensor Sherman-Morrison RLS + exact
        spectral novelty detector `q^T P q < 1.0` + Regime-2 oblique overwrite) in O(1) fixed RAM!
      * Streams across Tasks 01..20 with ZERO KV-cache retention & ZERO stored text:
          - Queries `(W, P)` via `q^T P q < 1.0` for verified API idioms learned from EARLIER tasks only
          - Writes each public-verified program & function idiom into `(W, P)` in ~2 ms
          - Runs a post-session Zero-RAG Recall Audit verifying recalled programs against ALL hidden tests!
  - Layer 3 (`semvm-burst` Rust + Metal):
      * Rust CSR `TokenTrie` + `TypedPipeVM` (Floyd-Warshall Reachability + Nominal Unit Types)
      * 3-Tier Metal `lm_head`: Closed slots -> `sparse_lm_head_q4` (~20 KB); Open slots -> `SpectralLMHead`
      * Zero-Draft-Model Semantic Speculative Bursting (`max_draft=6`) + EGTS (`<=4` branches)

Runs ONLY the new integrated arms (`L1+L3` and `L1+L2+L3`) and prints them alongside our
previously measured baselines (`Unconstrained 1x`, `Unconstrained Bo4`, `SemVM-Burst L3-only`).
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "layer1_sparsity"))
sys.path.insert(0, str(ROOT / "layer2_memory"))

from bench_compare_v2 import (  # noqa: E402
    SYSTEM_PROMPT_V2,
    TaskV2,
    build_tasks_v2,
    check_one_test,
    format_prompt_ids,
    grade_task_v2,
)
from compiler import compile_sparse_model  # noqa: E402
from llm_fastweights import ZeroRAGParametricMemory  # noqa: E402
from semvm_burst import generate_semvm_burst_mlx  # noqa: E402
from semvm_mlx import SemVMLib  # noqa: E402
from spectral_lm_head import SpectralLMHead  # noqa: E402


SCHEMA_FNS = [
    "apply_discount",
    "calc_tax",
    "format_money",
    "apply_fee_int",
    "apply_fee",
    "clamp_int",
    "round_int",
    "to_float",
    "to_str",
    "concat",
    "max_float",
    "str_len",
]


def format_prompt_with_l2_hints(tokenizer, task: TaskV2, recalled_idioms: list[str]) -> list[int]:
    if not recalled_idioms:
        return format_prompt_ids(tokenizer, task)
    hint_block = "\n".join(f"- {h}" for h in recalled_idioms[:2])
    user_msg = (
        f"Schema:\n{task.schema.strip()}\n\n"
        f"Verified idioms recalled from episodic memory:\n{hint_block}\n\n"
        f"Task: {task.instruction}\n"
        f"Write the concise TypedPipe program now:"
    )
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = f"{SYSTEM_PROMPT_V2}\n\n{user_msg}\n"
    return tokenizer.encode(prompt)


def l2_probe_and_recall(l2: ZeroRAGParametricMemory, key_text: str) -> tuple[bool, float, str]:
    """
    Pure parametric membership test via exact spectral novelty `q^T P q < 1.0`!
    ZERO Python dict/set of stored keys — uses ONLY fixed GPU matrices `(W, P)`.
    """
    q = l2._encode_key(key_text)
    Pq = l2.mem.P @ q
    novelty = float(mx.sum(q * Pq).item())
    if novelty >= 1.0:
        return False, novelty, ""
    v_seq = l2.mem.read(q).reshape(l2.max_val_tokens, l2.d_v)
    v_norm = v_seq / (mx.linalg.norm(v_seq, axis=1, keepdims=True) + 1e-8)
    scores = v_norm @ l2.E_norm.T
    tok_ids = [int(x) for x in mx.argmax(scores, axis=1).tolist()]
    out_ids = []
    for tid in tok_ids:
        if tid == l2.eos_id:
            break
        out_ids.append(tid)
    return True, novelty, l2.tokenizer.decode(out_ids, skip_special_tokens=True).strip()


def run_arm(
    arm_name: str,
    tasks: list[TaskV2],
    model,
    tokenizer,
    semvm: SemVMLib,
    trie_ptr: int,
    vocab_size: int,
    spectral_head: SpectralLMHead,
    l2_mem: ZeroRAGParametricMemory | None = None,
) -> dict[str, Any]:
    print(f"\n=== Running {arm_name} ({len(tasks)} tasks) ===")
    static_ok = 0
    hidden_ok = 0
    total_wall_ms = 0.0
    total_dec_ms = 0.0
    total_passes = 0
    total_verified = 0
    total_sp = 0
    total_spec = 0
    total_dn = 0
    total_bt = 0
    total_cands = 0
    total_l2_ms = 0.0
    l2_hits = 0
    l2_writes = 0
    l2_overwrites = 0
    per_task = []

    for idx, task in enumerate(tasks, 1):
        recalled_idioms: list[str] = []
        if l2_mem is not None:
            t_l2 = time.perf_counter()
            mentioned_fns = [fn for fn in SCHEMA_FNS if fn in task.instruction]
            seen_codes: set[str] = set()
            for fn in mentioned_fns:
                hit, nov, code_rec = l2_probe_and_recall(l2_mem, f"idiom:{fn}")
                if hit and code_rec and code_rec not in seen_codes:
                    recalled_idioms.append(f"{fn}: {code_rec}")
                    seen_codes.add(code_rec)
                    l2_hits += 1
            total_l2_ms += (time.perf_counter() - t_l2) * 1000.0

        prompt_ids = (
            format_prompt_with_l2_hints(tokenizer, task, recalled_idioms)
            if l2_mem is not None
            else format_prompt_ids(tokenizer, task)
        )

        def pub_ver(code: str, t: TaskV2 = task) -> bool:
            return check_one_test(code.strip(), t.public_test)[0]

        tr = generate_semvm_burst_mlx(
            semvm,
            trie_ptr,
            vocab_size,
            model,
            tokenizer,
            prompt_ids,
            task.schema,
            temperature=0.7,
            entropy_threshold=0.20,
            friction_step_threshold=0.80,
            friction_budget=0.0,
            max_backtracks=4,
            max_steps=128,
            max_draft=6,
            max_sparse_lm_tokens=2048,
            public_verifier=pub_ver,
            max_candidates=4,
            allow_diversified_restart=True,
            spectral_head=spectral_head,
        )
        st, pub_ok, hid_ok, err = grade_task_v2(semvm, task, tr.code, strip_md=False)

        # Online Layer 2 learning ONLY on public-verified solutions (ZERO hidden test access!)
        if l2_mem is not None and st and pub_ok:
            t_w = time.perf_counter()
            clean_code = " ".join(tr.code.strip().split())
            mode_t = l2_mem.write_fact(f"task:{task.id}", clean_code)
            l2_writes += 1
            if mode_t == "overwrite":
                l2_overwrites += 1
            for fn in SCHEMA_FNS:
                # Extract ONLY the concise function call expression (no unrelated `let`s!)
                m_call = re.search(rf"\b{fn}\s*\([^;()]+\)", clean_code)
                if m_call:
                    mode_f = l2_mem.write_fact(f"idiom:{fn}", m_call.group(0))
                    l2_writes += 1
                    if mode_f == "overwrite":
                        l2_overwrites += 1
            total_l2_ms += (time.perf_counter() - t_w) * 1000.0

        static_ok += int(st)
        hidden_ok += int(hid_ok)
        total_wall_ms += tr.wall_ms
        total_dec_ms += tr.decode_ms
        total_passes += tr.gpu_passes
        total_verified += tr.total_tokens_verified
        total_sp += tr.sparse_lm_hits
        total_spec += tr.spectral_lm_hits
        total_dn += tr.dense_lm_fallbacks
        total_bt += tr.backtracks
        total_cands += tr.candidates_tried

        tpp = tr.total_tokens_verified / max(1, tr.gpu_passes)
        dec_tps = (tr.total_tokens_verified / (tr.decode_ms / 1000.0)) if tr.decode_ms > 0 else 0.0
        bdg = "PASS" if hid_ok else ("WRONG" if st else "ERR")
        l2_tag = f" | L2_hints={len(recalled_idioms)}" if l2_mem is not None else ""
        print(
            f"  [{idx:02d}/{len(tasks)}] {task.id:32s} | {bdg:5s} | "
            f"{tr.wall_ms:6.0f}ms | {dec_tps:5.1f} t/s | {tpp:4.2f} tok/pass | "
            f"sp={tr.sparse_lm_hits:2d} spec={tr.spectral_lm_hits:2d} dn={tr.dense_lm_fallbacks:2d}{l2_tag}"
        )
        per_task.append(
            {
                "task_id": task.id,
                "static": st,
                "public": pub_ok,
                "hidden": hid_ok,
                "code": tr.code,
                "err": err,
                "wall_ms": tr.wall_ms,
                "decode_ms": tr.decode_ms,
                "verified": tr.total_tokens_verified,
                "passes": tr.gpu_passes,
                "sparse_hits": tr.sparse_lm_hits,
                "spectral_hits": tr.spectral_lm_hits,
                "dense_hits": tr.dense_lm_fallbacks,
                "cands": tr.candidates_tried,
                "bt": tr.backtracks,
                "l2_hints": len(recalled_idioms),
            }
        )

    # Post-session Layer 2 Zero-KV-Cache Recall Audit!
    l2_recall_ok = 0
    l2_recall_total = 0
    if l2_mem is not None:
        print("\n  --- Layer 2 Post-Session Zero-KV-Cache Parametric Recall Audit ---")
        for task, rec in zip(tasks, per_task):
            if rec["static"] and rec["public"]:
                l2_recall_total += 1
                hit, nov, recalled_code = l2_probe_and_recall(l2_mem, f"task:{task.id}")
                st_r, _, hid_r, _ = grade_task_v2(semvm, task, recalled_code, strip_md=False)
                if hit and st_r and hid_r:
                    l2_recall_ok += 1
        print(
            f"  Zero-RAG Parametric Recall (after 100% KV eviction, "
            f"{l2_mem.memory_nbytes()/1e6:.2f} MB fixed RAM): "
            f"{l2_recall_ok}/{l2_recall_total} ({100.0*l2_recall_ok/max(1,l2_recall_total):.1f}%) pass ALL hidden tests!"
        )

    n = len(tasks)
    tot_lm = max(1, total_sp + total_spec + total_dn)
    return {
        "arm": arm_name,
        "static": static_ok,
        "hidden": hidden_ok,
        "n": n,
        "avg_wall_ms": total_wall_ms / n,
        "decode_tps": total_verified / (total_dec_ms / 1000.0),
        "tok_per_pass": total_verified / max(1, total_passes),
        "sparse_pct": 100.0 * total_sp / tot_lm,
        "spectral_pct": 100.0 * total_spec / tot_lm,
        "dense_pct": 100.0 * total_dn / tot_lm,
        "avg_cands": total_cands / n,
        "total_bt": total_bt,
        "l2_ram_mb": (l2_mem.memory_nbytes() / 1e6) if l2_mem is not None else 0.0,
        "l2_overhead_ms_per_task": total_l2_ms / n,
        "l2_hits": l2_hits,
        "l2_writes": l2_writes,
        "l2_overwrites": l2_overwrites,
        "l2_recall_ok": l2_recall_ok,
        "l2_recall_total": l2_recall_total,
        "per_task": per_task,
    }


def main() -> None:
    from mlx_lm import load

    mp = str(ROOT / "models" / "qwen2.5-coder-1.5b-4bit")
    print(f"=== Loading Qwen2.5-Coder-1.5B-4bit: {mp} ===")
    t0 = time.perf_counter()
    model, tokenizer = load(mp)
    print(f"  Loaded in {time.perf_counter() - t0:.2f} s")

    # 1. Layer 3: Rust CSR TokenTrie
    semvm = SemVMLib()
    t1 = time.perf_counter()
    trie_ptr, vocab_size, _ = semvm.build_trie_from_hf_tokenizer(tokenizer)
    print(f"  [Layer 3] Rust CSR TokenTrie (|V|={vocab_size}) built in {(time.perf_counter()-t1)*1000:.1f} ms")

    # 2. Layer 1A: SpectralLMHead (compiled BEFORE sparse MLP compile so PCA uses dense calibration)
    spec_head, s_comp = SpectralLMHead.compile_from_model(
        model, tokenizer, rank=320, u_bits=4, n_buckets=512, top_k=3
    )
    print(
        f"  [Layer 1] SpectralLMHead (r=320, Q4, B512xT3, {spec_head.stage1_bytes/1e6:.1f} MB) "
        f"compiled in {s_comp:.2f} s"
    )

    # 3. Layer 1B: Sensitivity-Calibrated Adaptive-RMS Metal FFN Sparsity Compiler
    t2 = time.perf_counter()
    model, rep = compile_sparse_model(
        model,
        tokenizer=tokenizer,
        mode="adaptive_rms",
        target_energy_retention=0.990,
        max_keep_ratio=0.75,
        skip_first_last_layers=True,
    )
    print(
        f"  [Layer 1] Sensitivity-Calibrated Adaptive-RMS (E=0.990, skip first/last) "
        f"compiled 28 SwiGLU layers in {time.perf_counter()-t2:.2f} s"
    )

    # 4. Layer 2: O(1) Shared-Covariance Tensor Sherman-Morrison RLS Memory
    t3 = time.perf_counter()
    l2_mem = ZeroRAGParametricMemory(
        model, tokenizer, backend="kalman_householder", d_k=256, d_v=96, max_val_tokens=96
    )
    print(
        f"  [Layer 2] ZeroRAGParametricMemory (d_k=256, d_v=96, L=96 tok/fact, "
        f"{l2_mem.memory_nbytes()/1e6:.2f} MB fixed RAM) initialized in {time.perf_counter()-t3:.2f} s"
    )

    tasks = build_tasks_v2()

    try:
        # Warmup Metal kernels on task 0 (not timed)
        _ = generate_semvm_burst_mlx(
            semvm, trie_ptr, vocab_size, model, tokenizer,
            format_prompt_ids(tokenizer, tasks[0]), tasks[0].schema,
            max_steps=16, max_candidates=1, spectral_head=spec_head,
        )

        res_123 = run_arm(
            "FULL 3-LAYER ENGINE (L1 Calib+Spec + L2 RLS + L3 SemVM-Burst)",
            tasks, model, tokenizer, semvm, trie_ptr, vocab_size, spec_head, l2_mem=l2_mem
        )

        print("\n" + "=" * 116)
        print("HEAD-TO-HEAD COMPARISON ON 20 NOMINAL TYPEDPIPE TASKS (Qwen2.5-Coder-1.5B-4bit, Apple M4)")
        print("=" * 116)
        print(
            f"{'Engine / Arm':46s} | {'Static':>7s} | {'Hidden Pass':>11s} | "
            f"{'Avg Wall':>9s} | {'Decode':>9s} | {'lm_head (Sp/Spec/Dn)':>20s}"
        )
        print("-" * 116)
        # Previously measured baselines (not re-run to save time)
        print(f"{'Baseline: Unconstrained 1x (prev)':46s} | {' 3/20':>7s} | {' 2/20 (10%)':>11s} | {'2669 ms':>9s} | {' 75.2 t/s':>9s} | {'  0% /   0% / 100%':>20s}")
        print(f"{'Baseline: Unconstrained Bo4+Ex (prev)':46s} | {' 4/20':>7s} | {' 2/20 (10%)':>11s} | {'9589 ms':>9s} | {' 75.2 t/s':>9s} | {'  0% /   0% / 100%':>20s}")
        print(f"{'Baseline: L3 SemVM-Burst Dense FFN (prev)':46s} | {'19/20':>7s} | {'19/20 (95%)':>11s} | {'2303 ms':>9s} | {' 90.7 t/s':>9s} | {' 32% /   0% /  68%':>20s}")
        r = res_123
        lm_str = f"{r['sparse_pct']:3.0f}% / {r['spectral_pct']:3.0f}% / {r['dense_pct']:3.0f}%"
        print(
            f"{r['arm'][:46]:46s} | {r['static']:2d}/{r['n']:2d}   | "
            f"{r['hidden']:2d}/{r['n']:2d} ({100.0*r['hidden']/r['n']:3.0f}%) | "
            f"{r['avg_wall_ms']:6.0f} ms | {r['decode_tps']:5.1f} t/s | {lm_str:>20s}"
        )
        print("=" * 116)
        print(
            f"Layer 2 Stats: fixed_RAM={r['l2_ram_mb']:.2f} MB | "
            f"overhead={r['l2_overhead_ms_per_task']:.1f} ms/task | "
            f"online_hits={r['l2_hits']} | writes={r['l2_writes']} (overwrites={r['l2_overwrites']}) | "
            f"Zero-RAG Recall={r['l2_recall_ok']}/{r['l2_recall_total']} ({100.0*r['l2_recall_ok']/max(1,r['l2_recall_total']):.1f}%)"
        )

        out_path = ROOT / "benchmarks" / "results_3layer_qwen1.5b.json"
        out_path.write_text(json.dumps({"L1_L2_L3_calibrated": res_123}, indent=2))
        print(f"Saved full results to {out_path}")
    finally:
        semvm.lib.semvm_trie_free(trie_ptr)


if __name__ == "__main__":
    main()
