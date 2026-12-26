"""
Layer 1 · Step 4: End-to-End Apple M4 Benchmark (Dense vs Gate-Triggered Sparse vs Predictive Sparse).

Measures on a REAL local MLX model (`Qwen2.5-Coder-1.5B-Instruct-4bit`, or ANY MLX SwiGLU model):
  1. Real end-to-end batch-1 generation speed (`tokens/sec` over 128 generated tokens with KV cache).
  2. Held-out token-by-token Perplexity (on unseen code & prose, evaluated in decode mode so
     the exact sparse kernel path is measured!).
  3. Top-1 token agreement with the dense model + sample generated output inspection.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compiler import SparseSwiGLUMLP, compile_sparse_model, locate_transformer_layers  # noqa: E402


HELD_OUT_TEXT = """def merge_sort(items):
    if len(items) <= 1:
        return items
    mid = len(items) // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])
    out = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            out.append(left[i])
            i += 1
        else:
            out.append(right[j])
            j += 1
    out.extend(left[i:])
    out.extend(right[j:])
    return out
"""

GEN_PROMPT = "Write a concise Python function `is_prime(n: int) -> bool` with O(sqrt(n)) complexity:\n```python\n"


def measure_decode_speed_and_sample(model, tokenizer, prompt: str, gen_tokens: int = 128) -> tuple[float, str]:
    prompt_ids = tokenizer.encode(prompt)
    # Warmup short run
    cache_w = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids]), cache=cache_w)[:, -1, :]
    mx.eval(logits)
    for _ in range(10):
        tok = int(mx.argmax(logits[0]).item())
        logits = model(mx.array([[tok]]), cache=cache_w)[:, -1, :]
        mx.eval(logits)

    # Timed run (prefill outside decode timer so we measure pure batch-1 decode tok/s!)
    cache = make_prompt_cache(model)
    logits = model(mx.array([prompt_ids]), cache=cache)[:, -1, :]
    mx.eval(logits)

    emitted = []
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        tok = int(mx.argmax(logits[0]).item())
        emitted.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[:, -1, :]
        mx.eval(logits)
    dt = time.perf_counter() - t0
    tok_per_s = gen_tokens / dt
    return tok_per_s, tokenizer.decode(emitted, skip_special_tokens=True)


def measure_decode_perplexity(model, tokenizer, text: str) -> tuple[float, list[int]]:
    """
    Evaluate held-out perplexity feeding 1 token at a time with KV cache so the exact
    batch-1 sparse decoding kernels are exercised on every single token!
    """
    ids = tokenizer.encode(text)
    cache = make_prompt_cache(model)
    nll_sum = 0.0
    preds = []
    # Prime first token
    logits = model(mx.array([[ids[0]]]), cache=cache)[:, -1, :]
    mx.eval(logits)

    for i in range(1, len(ids)):
        target = ids[i]
        l_f32 = logits[0].astype(mx.float32)
        lse = mx.logsumexp(l_f32)
        nll = float((lse - l_f32[target]).item())
        nll_sum += nll
        preds.append(int(mx.argmax(l_f32).item()))

        logits = model(mx.array([[target]]), cache=cache)[:, -1, :]
        mx.eval(logits)

    ppl = math.exp(nll_sum / max(1, len(ids) - 1))
    return ppl, preds


def set_model_keep_ratio(model, ratio: float) -> None:
    for layer in locate_transformer_layers(model):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        if isinstance(mlp, SparseSwiGLUMLP):
            mlp.set_keep_ratio(ratio)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-End Layer 1 Sparsity Compiler Benchmark")
    parser.add_argument(
        "--model",
        default=str(pathlib.Path(__file__).resolve().parent.parent / "models" / "qwen2.5-coder-1.5b-4bit"),
    )
    parser.add_argument("--gen-tokens", type=int, default=128)
    args = parser.parse_args()

    print(f"=== Loading Dense Baseline: {args.model} ===")
    model_dense, tokenizer = load(args.model)

    dense_tps, dense_sample = measure_decode_speed_and_sample(
        model_dense, tokenizer, GEN_PROMPT, args.gen_tokens
    )
    dense_ppl, dense_preds = measure_decode_perplexity(model_dense, tokenizer, HELD_OUT_TEXT)

    rows = [
        ("Dense MLX Q4 (100%)", 1.00, dense_tps, 1.00, dense_ppl, 100.0, dense_sample),
    ]

    # 1. Zero-Training Gate-Triggered Mode
    print("\n=== Compiling Mode 1: gate_triggered (Zero-Training, Transposed W_down_T) ===")
    model_gt, rep_gt = compile_sparse_model(
        model_dense, mode="gate_triggered", keep_ratio=0.50
    )
    print(f"Compiled {rep_gt.num_layers} layers in {rep_gt.compile_seconds:.2f} s")

    for r in [0.50, 0.35, 0.25]:
        set_model_keep_ratio(model_gt, r)
        tps, sample = measure_decode_speed_and_sample(
            model_gt, tokenizer, GEN_PROMPT, args.gen_tokens
        )
        ppl, preds = measure_decode_perplexity(model_gt, tokenizer, HELD_OUT_TEXT)
        agree = 100.0 * sum(a == b for a, b in zip(dense_preds, preds)) / len(dense_preds)
        rows.append((f"Gate-Triggered {int(r*100)}%", r, tps, tps / dense_tps, ppl, agree, sample))

    # Reload clean weights for Mode 2: Predictive Low-Rank Micro-Router
    del model_gt, model_dense
    print("\n=== Compiling Mode 2: predictive (Closed-Form Ridge+SVD Rank-64 Micro-Router) ===")
    model_pred_base, _ = load(args.model)
    model_pred, rep_pred = compile_sparse_model(
        model_pred_base,
        tokenizer=tokenizer,
        mode="predictive",
        keep_ratio=0.50,
        predictor_rank=64,
    )
    print(
        f"Compiled {rep_pred.num_layers} layers in {rep_pred.compile_seconds:.2f} s "
        f"(avg train energy recall@35% = {100.0*(rep_pred.avg_predictor_energy_recall or 0):.1f}%)"
    )

    for r in [0.50, 0.35, 0.25]:
        set_model_keep_ratio(model_pred, r)
        tps, sample = measure_decode_speed_and_sample(
            model_pred, tokenizer, GEN_PROMPT, args.gen_tokens
        )
        ppl, preds = measure_decode_perplexity(model_pred, tokenizer, HELD_OUT_TEXT)
        agree = 100.0 * sum(a == b for a, b in zip(dense_preds, preds)) / len(dense_preds)
        rows.append((f"Predictive-r64 {int(r*100)}%", r, tps, tps / dense_tps, ppl, agree, sample))

    print("\n" + "=" * 94)
    print(f"END-TO-END APPLE M4 BENCHMARK ({pathlib.Path(args.model).name}, {args.gen_tokens} decode tokens)")
    print("=" * 94)
    print(
        f"{'Configuration':24s} | {'Decode tok/s':>12s} | {'Speedup':>8s} | "
        f"{'Held-out PPL':>12s} | {'Top-1 Agree':>11s}"
    )
    print("-" * 94)
    for name, _, tps, spd, ppl, agree, _ in rows:
        print(
            f"{name:24s} | {tps:9.1f} t/s | {spd:7.2f}x | {ppl:12.3f} | {agree:10.1f}%"
        )
    print("=" * 94)

    print("\n=== Sample Generation Check (Dense vs Gate-Triggered 35% vs Predictive 35%) ===")
    for target_name in ("Dense MLX Q4 (100%)", "Gate-Triggered 35%", "Predictive-r64 35%"):
        for name, _, _, _, _, _, sample in rows:
            if name == target_name:
                preview = sample.strip().splitlines()[:6]
                print(f"\n[{name}]:")
                for ln in preview:
                    print("  ", ln)


if __name__ == "__main__":
    main()
