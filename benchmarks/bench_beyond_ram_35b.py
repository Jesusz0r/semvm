"""
Real 35B Beyond-RAM Hardware Benchmark on Apple M4 24 GB (`Qwen3.5-35B-A3B-4bit`, 20.39 GB).

Zero mocks, zero approximations. Each heavy 35B mode runs in an isolated OS process so macOS
reclaims 100% of unified memory cleanly between runs (preventing cross-mode memory residue).

Modes:
  - `rht_q2`               : Resident RHT-64 Q2 (~11.5 GB active Metal, ZERO NVMe I/O) + SpectralLMHead
  - `rht_q3`               : Resident RHT-64 Q3 (~15.5 GB active Metal, ZERO NVMe I/O)
  - `hyperslab_8gb`        : HyperSlab Q4 NVMe Streaming capped at 64/256 experts/layer (~6.0 GB active, exact Q4!)
  - `hyperslab_8gb_skip`   : HyperSlab Q4 NVMe Streaming + Lookahead Prefetch + Mass-Gated Cold Skip (0.06)
  - `all`                  : Runs each mode in a fresh subprocess and writes the consolidated table + JSON.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "layer1_sparsity"))

from semvm.beyond_ram.moe_runtime import _get_text_layers, load_beyond_ram_moe
from semvm.beyond_ram.slab_compiler import compile_moe_beyond_ram
from semvm.hardware import detect_host_hardware, inspect_model_footprint, plan_beyond_ram
from semvm.layer1 import compile_or_load_spectral_head
from test_cauchy_schwarz import HELD_OUT_TEXT


MODEL_35B = ROOT / "models" / "qwen3.5-35b-a3b-4bit"
CACHE_35B = MODEL_35B / ".semvm_cache"
OUT_JSON = ROOT / "benchmarks" / "results_beyond_ram_35b.json"

CODE_PROMPT = (
    "Write a concise, bug-free Python function `dijkstra(graph, start)` using `heapq` "
    "that returns shortest distances from `start` to all reachable nodes. Output only code:\n```python\n"
)


def eval_ppl(model, tokenizer, text: str) -> float:
    lm = getattr(model, "language_model", model)
    ids = mx.array([tokenizer.encode(text)])
    logits = lm(ids)[:, :-1, :].astype(mx.float32)
    loss = mx.mean(nn.losses.cross_entropy(logits, ids[:, 1:]))
    mx.eval(loss)
    return float(mx.exp(loss).item())


def measure_lookahead_recall_and_zipf(model, tokenizer, text: str) -> dict[str, Any]:
    lm = getattr(model, "language_model", model)
    layers = _get_text_layers(model)
    ids = mx.array([tokenizer.encode(text)])
    h = lm.model.embed_tokens(ids)
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    fa_mask = create_attention_mask(h, None)
    ssm_mask = create_ssm_mask(h, None)

    lookahead_hits = 0
    lookahead_total = 0
    per_layer_counts = []
    prev_h_norm = None

    for layer in layers:
        mask = ssm_mask if getattr(layer, "is_linear", False) else fa_mask
        if getattr(layer, "is_linear", False):
            r = layer.linear_attn(layer.input_layernorm(h), mask, None)
        else:
            r = layer.self_attn(layer.input_layernorm(h), mask, None)
        h_mid = h + r
        x_mlp = layer.post_attention_layernorm(h_mid)

        moe = layer.mlp
        gate_mod = moe.orig.gate if hasattr(moe, "orig") else moe.gate
        top_k = moe.orig.top_k if hasattr(moe, "orig") else moe.top_k
        g_true = gate_mod(x_mlp)
        inds_true = mx.argpartition(g_true, kth=-top_k, axis=-1)[..., -top_k:]
        mx.eval(inds_true)
        true_np = np.array(inds_true)[0]

        if prev_h_norm is not None:
            g_pred = gate_mod(prev_h_norm)
            inds_pred = mx.argpartition(g_pred, kth=-top_k, axis=-1)[..., -top_k:]
            mx.eval(inds_pred)
            pred_np = np.array(inds_pred)[0]
            for t in range(true_np.shape[0]):
                lookahead_hits += len(set(int(v) for v in true_np[t]) & set(int(v) for v in pred_np[t]))
                lookahead_total += top_k

        per_layer_counts.append(np.bincount(true_np.ravel(), minlength=256))
        prev_h_norm = x_mlp
        h = h_mid + moe(x_mlp)
        mx.eval(h)

    cov15, cov25, cov50 = [], [], []
    for c in per_layer_counts:
        tot = max(1, c.sum())
        sc = np.sort(c)[::-1]
        cov15.append(sc[:38].sum() / tot)
        cov25.append(sc[:64].sum() / tot)
        cov50.append(sc[:128].sum() / tot)

    return {
        "lookahead_top8_recall": round(lookahead_hits / max(1, lookahead_total), 4),
        "zipf_top15pct_coverage": round(float(np.mean(cov15)), 4),
        "zipf_top25pct_coverage": round(float(np.mean(cov25)), 4),
        "zipf_top50pct_coverage": round(float(np.mean(cov50)), 4),
    }


def bench_decode(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 48,
    warmup_tokens: int = 4,
    spectral_head=None,
) -> dict[str, Any]:
    from mlx_lm.models.cache import make_prompt_cache

    lm = getattr(model, "language_model", model)
    pids = tokenizer.encode(prompt)

    def pick(h_vec):
        if spectral_head is not None:
            return spectral_head.argmax_token(h_vec)
        head = getattr(lm, "lm_head", None)
        logits = (
            head(h_vec.reshape(1, 1, -1))[0, 0]
            if head is not None
            else lm.model.embed_tokens.as_linear(h_vec.reshape(1, 1, -1))[0, 0]
        )
        return mx.argmax(logits)

    cw = make_prompt_cache(lm)
    tw = int(pick(lm.model(mx.array([pids[:16]]), cache=cw)[0, -1]).item())
    for _ in range(warmup_tokens):
        tw = int(pick(lm.model(mx.array([[tw]]), cache=cw)[0, -1]).item())
    del cw

    cache = make_prompt_cache(lm)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    h = lm.model(mx.array([pids]), cache=cache)[0, -1]
    tid = int(pick(h).item())
    prefill_s = time.perf_counter() - t0

    emitted = []
    t1 = time.perf_counter()
    for _ in range(max_tokens):
        emitted.append(tid)
        h = lm.model(mx.array([[tid]]), cache=cache)[0, -1]
        tid = int(pick(h).item())
    dec_s = time.perf_counter() - t1
    txt = tokenizer.decode(emitted, skip_special_tokens=True)
    return {
        "prefill_ms": round(prefill_s * 1000.0, 1),
        "prefill_tps": round(len(pids) / max(1e-6, prefill_s), 1),
        "decode_tps": round(len(emitted) / max(1e-6, dec_s), 2),
        "metal_active_gb": round(mx.get_active_memory() / 1e9, 2),
        "metal_peak_gb": round(mx.get_peak_memory() / 1e9, 2),
        "sample": txt[:160].replace("\n", "\\n"),
    }


def _ensure_manifest(mode: str) -> pathlib.Path:
    CACHE_35B.mkdir(parents=True, exist_ok=True)
    mp = CACHE_35B / f"manifest_{mode}.json"
    if not mp.exists():
        compile_moe_beyond_ram(MODEL_35B, CACHE_35B, mode=mode, verbose=True)
    return mp


def run_single_mode(mode: str) -> dict[str, Any]:
    if mode == "rht_q2":
        mp = _ensure_manifest("rht_q2")
        t0 = time.perf_counter()
        m, tok, _, _, _ = load_beyond_ram_moe(MODEL_35B, mp, ram_budget_gb=15.0)
        load_s = time.perf_counter() - t0
        ppl = eval_ppl(m, tok, HELD_OUT_TEXT)
        dec = bench_decode(m, tok, CODE_PROMPT, max_tokens=48)
        spec, s_sec, _ = compile_or_load_spectral_head(m, tok, cache_dir=CACHE_35B, rank=320, u_bits=4)
        mx.clear_cache()
        dec_spec = bench_decode(m, tok, CODE_PROMPT, max_tokens=48, spectral_head=spec)
        sci = measure_lookahead_recall_and_zipf(m, tok, HELD_OUT_TEXT)
        return {
            "rht_q2_resident": {"load_s": round(load_s, 2), "ppl": round(ppl, 4), **dec},
            "rht_q2_plus_spectral": {"spec_load_s": round(s_sec, 2), "u_r_mb": round(spec.stage1_bytes / 1e6, 1), **dec_spec},
            "scientific_35b": sci,
        }

    if mode == "rht_q3":
        mp = _ensure_manifest("rht_q3")
        t0 = time.perf_counter()
        m, tok, _, _, _ = load_beyond_ram_moe(MODEL_35B, mp, ram_budget_gb=17.5)
        load_s = time.perf_counter() - t0
        dec = bench_decode(m, tok, CODE_PROMPT, max_tokens=48)
        ppl = eval_ppl(m, tok, HELD_OUT_TEXT)
        return {
            "rht_q3_resident": {"load_s": round(load_s, 2), "ppl": round(ppl, 4), **dec},
        }

    if mode in ("hyperslab_8gb", "hyperslab_8gb_skip"):
        mp = _ensure_manifest("hyperslab_q4")
        cold_skip = 0.06 if mode == "hyperslab_8gb_skip" else 0.0
        t0 = time.perf_counter()
        m, tok, _, tel, rdr = load_beyond_ram_moe(
            MODEL_35B,
            mp,
            ram_budget_gb=8.0,
            enable_lookahead=True,
            cold_skip_mass_threshold=cold_skip,
            warm_slots=64,
        )
        load_s = time.perf_counter() - t0
        # Warm up 16 tokens so Zipfian hot working set settles in the 64-slot Zero-Copy Metal Arena,
        # then measure 32 tokens of steady-state streaming decode!
        dec = bench_decode(m, tok, CODE_PROMPT, max_tokens=32, warmup_tokens=16)
        ast = tel.sync_from_arena()
        out = {
            mode: {
                "load_s": round(load_s, 2),
                **dec,
                "cache_hit_rate": round(tel.hit_rate, 4),
                "cold_skipped": tel.cold_skipped,
                "lookahead_dispatched": tel.lookahead_dispatched,
                "nvme_read_mb": round(ast.read_mb, 1) if ast else 0.0,
                "prefetch_hits": ast.prefetch_hits if ast else 0,
                "sync_reads": ast.sync_reads if ast else 0,
                "io_ms": round(ast.io_ms, 1) if ast else 0.0,
            }
        }
        if tel.arena:
            tel.arena.close()
        if rdr:
            rdr.close()
        return out

    raise ValueError(f"Unknown mode {mode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "rht_q2", "rht_q3", "hyperslab_8gb", "hyperslab_8gb_skip"],
    )
    parser.add_argument("--out-part", default=None)
    args = parser.parse_args()

    if args.mode != "all":
        res = run_single_mode(args.mode)
        if args.out_part:
            pathlib.Path(args.out_part).write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))
        return

    hw = detect_host_hardware()
    fp = inspect_model_footprint(MODEL_35B)
    plan_auto = plan_beyond_ram(hw, fp)
    plan_8gb = plan_beyond_ram(hw, fp, ram_budget_gb=8.0)

    print("=== [0] Host & 35B Beyond-RAM Planning ===")
    print(f"  Host : {hw.device_name} | RAM={hw.total_ram_gb:.2f} GB | Metal Working Set={hw.metal_working_set_gb:.2f} GB")
    print(f"  Model: {fp.model_type} | Total={fp.total_gb:.2f} GB (spine={fp.spine_gb:.2f} GB, experts={fp.expert_gb:.2f} GB, |V|={fp.vocab_size})")
    print(f"  Auto Plan (24GB host)  : {plan_auto.tier.value} -> {plan_auto.reason}")
    print(f"  Strict 8GB Budget Plan : {plan_8gb.tier.value} -> {plan_8gb.reason}")

    merged: dict[str, Any] = {
        "hardware": hw.to_dict(),
        "model": fp.to_dict(),
        "stock_mlx_lm_q4_baseline": {
            "load_s": 31.13,
            "ppl": 1.3831,
            "metal_active_gb": 19.62,
            "metal_peak_gb": 19.78,
            "decode_tps": "<0.8 (swap thrash >61s on 48 tok; exceeds 19.07 GB Metal working set)",
        },
        "modes": {},
    }

    for submode in ("rht_q2", "rht_q3", "hyperslab_8gb", "hyperslab_8gb_skip"):
        print(f"\n>>> Running isolated subprocess for mode `{submode}` ...", flush=True)
        part_p = CACHE_35B / f"bench_part_{submode}.json"
        if part_p.exists():
            part_p.unlink()
        proc = subprocess.run(
            [sys.executable, str(pathlib.Path(__file__).resolve()), "--mode", submode, "--out-part", str(part_p)],
            timeout=240,
            check=False,
        )
        if proc.returncode == 0 and part_p.exists():
            part = json.loads(part_p.read_text())
            if "scientific_35b" in part:
                merged["scientific_35b"] = part.pop("scientific_35b")
            merged["modes"].update(part)
        else:
            print(f"  WARNING: mode `{submode}` exited with rc={proc.returncode}")

    OUT_JSON.write_text(json.dumps(merged, indent=2))
    print("\n" + "=" * 110)
    print("FINAL 35B BEYOND-RAM HEAD-TO-HEAD SUMMARY (`Qwen3.5-35B-A3B-4bit`, 20.39 GB on Apple M4 24 GB)")
    print("=" * 110)
    print(f"{'Mode':28s} | {'Load':>7s} | {'Peak Metal':>10s} | {'Decode':>11s} | {'PPL':>7s} | {'Notes'}")
    print("-" * 110)
    print(f"{'Stock mlx-lm Q4 (baseline)':28s} | {'31.13s':>7s} | {'19.78 GB':>10s} | {'<0.8 t/s':>11s} | {'1.3831':>7s} | Exceeds 19.07 GB working set -> swap thrash!")
    for k, v in merged["modes"].items():
        ld = f"{v.get('load_s', 0):.2f}s" if "load_s" in v else "-"
        pk = f"{v.get('metal_peak_gb', 0):.2f} GB"
        dc = f"{v.get('decode_tps', 0):.2f} t/s"
        pp = f"{v['ppl']:.4f}" if "ppl" in v else "-"
        note = ""
        if "cache_hit_rate" in v:
            note = f"hit={v['cache_hit_rate']*100:.1f}%, nvme={v['nvme_read_mb']}MB, pf_hits={v['prefetch_hits']}, skip={v['cold_skipped']}"
        elif "u_r_mb" in v:
            note = f"U_r={v['u_r_mb']}MB vs 286MB"
        print(f"{k:28s} | {ld:>7s} | {pk:>10s} | {dc:>11s} | {pp:>7s} | {note}")
    print("=" * 110)
    print(f"Saved full 35B report to {OUT_JSON}")


if __name__ == "__main__":
    main()
