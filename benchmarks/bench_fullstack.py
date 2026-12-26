"""
Full-Stack Apple M4 Benchmark: Layer 1 (Metal Adaptive-RMS Sparsity) + Layer 3 (Rust SemVM + EGTS).

Runs the EXACT SAME 20 hidden-test tasks (`bench_compare_v2.py`) across 4 stacks on
`Qwen2.5-Coder-1.5B-Instruct-4bit`:
  0) Dense MLX + Unconstrained (raw 1.5B baseline)
  1) Dense MLX + Layer 3 (SemVM + Nominal + EGTS)
  2) FULL STACK Lossless: Layer 1 (Adaptive-RMS a=0.60, ~49% FFN) + Layer 3 (SemVM + EGTS)
  3) FULL STACK Turbo:    Layer 1 (Adaptive-RMS a=0.72, ~40% FFN) + Layer 3 (SemVM + EGTS)

Measures Hidden-Test Pass@1, Static Validity, Wall Time, Effective Decode tok/s, and
tests whether Layer 3 semantic guardrails absorb aggressive Layer 1 sparsity!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "layer1_sparsity"))

from bench_compare_v2 import (  # noqa: E402
    build_tasks_v2,
    check_one_test,
    format_prompt_ids,
    grade_task_v2,
)
from compiler import (  # noqa: E402
    SparseSwiGLUMLP,
    compile_sparse_model,
    locate_transformer_layers,
)
from semvm_mlx import (  # noqa: E402
    SemVMLib,
    generate_unconstrained_mlx,
    generate_with_semvm_mlx,
)


def set_rms_alpha(model, alpha: float) -> None:
    for layer in locate_transformer_layers(model):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        if isinstance(mlp, SparseSwiGLUMLP):
            mlp.set_rms_alpha(alpha)


def run_stack_eval(
    label: str,
    model,
    tokenizer,
    semvm: SemVMLib,
    trie_ptr: int,
    vocab_size: int,
    eos_ids: set[int],
    tasks,
    use_semvm: bool,
    max_steps: int = 128,
    max_candidates: int = 4,
):
    static_ok = 0
    hidden_ok = 0
    total_wall_ms = 0.0
    total_semvm_ms = 0.0
    total_steps = 0
    total_cands = 0
    total_bt = 0
    per_task = []

    for idx, task in enumerate(tasks, 1):
        prompt_ids = format_prompt_ids(tokenizer, task)
        if not use_semvm:
            tr = generate_unconstrained_mlx(model, tokenizer, prompt_ids, eos_ids, max_steps=max_steps)
            st, _, ex, err = grade_task_v2(semvm, task, tr.code, strip_md=True)
        else:
            def pub_ver(code: str, t=task) -> bool:
                return check_one_test(code.strip(), t.public_test)[0]

            tr = generate_with_semvm_mlx(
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
                max_steps=max_steps,
                public_verifier=pub_ver,
                max_candidates=max_candidates,
            )
            st, _, ex, err = grade_task_v2(semvm, task, tr.code, strip_md=False)

        static_ok += int(st)
        hidden_ok += int(ex)
        total_wall_ms += tr.wall_ms
        total_semvm_ms += tr.semvm_ms
        total_steps += tr.steps
        total_cands += tr.candidates_tried
        total_bt += tr.backtracks
        per_task.append(
            {
                "task_id": task.id,
                "static": st,
                "exec": ex,
                "ms": tr.wall_ms,
                "steps": tr.steps,
                "cands": tr.candidates_tried,
                "bt": tr.backtracks,
                "err": err,
            }
        )
        badge = "PASS" if ex else ("WRONG" if st else "ERR")
        print(
            f"  [{label:22s}] {idx:02d}/{len(tasks)} {task.id:32s} -> {badge:5s} "
            f"({tr.wall_ms:6.0f}ms, steps={tr.steps:3d}, c={tr.candidates_tried}, bt={tr.backtracks})"
        )

    n = len(tasks)
    eff_tps = total_steps / (total_wall_ms / 1000.0) if total_wall_ms > 0 else 0.0
    return {
        "label": label,
        "static": static_ok,
        "hidden": hidden_ok,
        "n": n,
        "avg_wall_ms": total_wall_ms / n,
        "avg_semvm_ms": total_semvm_ms / n,
        "eff_tps": eff_tps,
        "avg_cands": total_cands / n,
        "total_bt": total_bt,
        "per_task": per_task,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Full-Stack Layer 1 + Layer 3 Benchmark on M4")
    parser.add_argument(
        "--model",
        default=str(ROOT / "models" / "qwen2.5-coder-1.5b-4bit"),
    )
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument(
        "--save-json", default=str(ROOT / "benchmarks" / "results_fullstack_qwen1.5b.json")
    )
    args = parser.parse_args()

    from mlx_lm import load

    print(f"=== Loading MLX model: {args.model} ===")
    t0 = time.perf_counter()
    model, tokenizer = load(args.model)
    print(f"Loaded in {time.perf_counter() - t0:.2f} s")

    semvm = SemVMLib()
    trie_ptr, vocab_size, eos_id = semvm.build_trie_from_hf_tokenizer(tokenizer)
    eos_ids = {eos_id}
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    tasks = build_tasks_v2()
    summaries = []

    try:
        # Warmup GPU clocks
        _ = generate_unconstrained_mlx(
            model, tokenizer, format_prompt_ids(tokenizer, tasks[0]), eos_ids, max_steps=16
        )

        print("\n--- Stack 0: Dense MLX + Unconstrained ---")
        summaries.append(
            run_stack_eval(
                "0) Dense Unconstrained",
                model,
                tokenizer,
                semvm,
                trie_ptr,
                vocab_size,
                eos_ids,
                tasks,
                use_semvm=False,
                max_steps=args.max_steps,
            )
        )

        print("\n--- Stack 1: Dense MLX + Layer 3 (SemVM + Nominal + EGTS) ---")
        summaries.append(
            run_stack_eval(
                "1) Dense + L3 SemVM",
                model,
                tokenizer,
                semvm,
                trie_ptr,
                vocab_size,
                eos_ids,
                tasks,
                use_semvm=True,
                max_steps=args.max_steps,
            )
        )

        print("\n--- Compiling Layer 1 Universal Adaptive-RMS Metal Sparsity (0.10 s) ---")
        model, rep = compile_sparse_model(
            model, mode="adaptive_rms", rms_alpha=0.60, max_keep_ratio=0.65
        )
        print(f"Compiled {rep.num_layers} layers in {rep.compile_seconds:.2f} s")

        print("\n--- Stack 2: FULL STACK Lossless (L1 Adaptive-RMS a=0.60 + L3 SemVM) ---")
        summaries.append(
            run_stack_eval(
                "2) L1(a=0.60) + L3",
                model,
                tokenizer,
                semvm,
                trie_ptr,
                vocab_size,
                eos_ids,
                tasks,
                use_semvm=True,
                max_steps=args.max_steps,
            )
        )

        print("\n--- Stack 3: FULL STACK Turbo (L1 Adaptive-RMS a=0.72 + L3 SemVM) ---")
        set_rms_alpha(model, 0.72)
        summaries.append(
            run_stack_eval(
                "3) L1(a=0.72) + L3",
                model,
                tokenizer,
                semvm,
                trie_ptr,
                vocab_size,
                eos_ids,
                tasks,
                use_semvm=True,
                max_steps=args.max_steps,
            )
        )

        print("\n" + "=" * 102)
        print("FULL-STACK APPLE M4 BENCHMARK: LAYER 1 (METAL SPARSITY) + LAYER 3 (RUST SEMVM + EGTS)")
        print("=" * 102)
        print(
            f"{'Stack':24s} | {'Static Valid':>12s} | {'Hidden Pass':>12s} | "
            f"{'Avg Wall':>10s} | {'Eff tok/s':>9s} | {'Cands':>5s} | {'BT':>4s}"
        )
        print("-" * 102)
        base_tps = summaries[1]["eff_tps"]
        for s in summaries:
            n = s["n"]
            print(
                f"{s['label']:24s} | {s['static']:2d}/{n} ({100*s['static']/n:5.1f}%) | "
                f"{s['hidden']:2d}/{n} ({100*s['hidden']/n:5.1f}%) | "
                f"{s['avg_wall_ms']:7.1f} ms | {s['eff_tps']:6.1f} t/s | "
                f"{s['avg_cands']:5.2f} | {s['total_bt']:4d}"
            )
        print("=" * 102)
        print(
            f"Layer 1 decode throughput gain inside SemVM: "
            f"L1(a=0.60)+L3 = {summaries[2]['eff_tps']/base_tps:.2f}x, "
            f"L1(a=0.72)+L3 = {summaries[3]['eff_tps']/base_tps:.2f}x vs Dense+L3"
        )

        out_path = pathlib.Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"model": args.model, "summaries": summaries}, indent=2))
        print(f"Saved detailed results to {out_path}")
    finally:
        semvm.lib.semvm_trie_free(trie_ptr)


if __name__ == "__main__":
    main()
