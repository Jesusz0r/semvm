"""
Spectral Pruning Proof-of-Concept on REAL `Qwen2.5-Coder-1.5B-4bit` Weights & Held-out Tokens:
  Part A: `lm_head` (151,936 x 1,536 = 122 MB) — Sub-Gaussian statistical bound
          `upper_i = <u_i, h_par> + z_sigma * ||e_i|| * ||h_perp|| / sqrt(d - r)`
          measuring exact Top-1 hit rate, Top-64 recall, and total DRAM fraction (`r/d + surv/V`).
  Part B: `W_gate` (8,960 x 1,536 across L00, L07, L14, L21, L27) — Exact Cauchy-Schwarz
          AND Sub-Gaussian statistical pruning against `Adaptive-RMS (a=0.60)` threshold!
"""

from __future__ import annotations

import pathlib
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_cauchy_schwarz import CALIB_TEXTS, HELD_OUT_TEXT  # noqa: E402


def silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def bench_lm_head_subgaussian(w_lm: np.ndarray, h_train: np.ndarray, h_val: np.ndarray) -> None:
    v_size, d = w_lm.shape
    cov = (h_train.T @ h_train) / h_train.shape[0]
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvecs = eigvecs[:, np.argsort(-eigvals)]

    exact_logits = h_val @ w_lm.T  # [N_val, V]
    exact_top1 = np.argmax(exact_logits, axis=1)
    rows = np.arange(len(h_val))

    print(f"\n=== PART A: Sub-Gaussian Spectral Pruning on lm_head ({v_size} x {d}, 122 MB) ===")
    print(
        f"  {'Rank r':>6s} | {'z_sig':>5s} | {'BaseMem':>7s} | {'Survivors':>16s} | "
        f"{'TotalMem':>8s} | {'Top-1 Exact':>11s} | {'Top-10 Hit':>10s}"
    )
    print("  " + "-" * 80)

    w_sq = np.sum(w_lm ** 2, axis=1)
    h_sq = np.sum(h_val ** 2, axis=1)

    for r in [64, 128, 256]:
        vr = eigvecs[:, :r].astype(np.float32)
        ur = w_lm @ vr
        e_norm = np.sqrt(np.maximum(0.0, w_sq - np.sum(ur ** 2, axis=1)))
        h_par = h_val @ vr
        h_perp_norm = np.sqrt(np.maximum(0.0, h_sq - np.sum(h_par ** 2, axis=1)))
        sigma_scale = h_perp_norm / np.sqrt(float(d - r))  # [N_val]

        approx = h_par @ ur.T  # [N_val, V]
        # Certify lower bound tau_1 by evaluating exact logit of top-16 approx candidates
        c16 = np.argpartition(-approx, 15, axis=1)[:, :16]
        tau1 = np.max(exact_logits[rows[:, None], c16], axis=1)

        for z_sig in [3.0, 4.0, 5.0, 6.0]:
            upper = approx + (z_sig * sigma_scale)[:, None] * e_norm[None, :]
            surv_mask = upper >= tau1[:, None]
            surv_cnt = np.mean(np.sum(surv_mask, axis=1))
            # Check exact Top-1 hit rate (either already in c16 OR survived!)
            in_c16 = np.any(c16 == exact_top1[:, None], axis=1)
            survived_top1 = surv_mask[rows, exact_top1] | in_c16
            top1_acc = 100.0 * float(np.mean(survived_top1))

            # Also check if top-10 exact tokens survive
            exact_top10 = np.argpartition(-exact_logits, 9, axis=1)[:, :10]
            top10_hit = 100.0 * float(np.mean(surv_mask[rows[:, None], exact_top10]))

            base_mem = 100.0 * r / d
            total_mem = base_mem + 100.0 * (surv_cnt + 16.0) / v_size
            print(
                f"  {r:6d} | {z_sig:5.1f} | {base_mem:6.1f}% | {surv_cnt:8.1f} ({100*surv_cnt/v_size:5.2f}%) | "
                f"{total_mem:7.2f}% | {top1_acc:10.2f}% | {top10_hit:9.2f}%"
            )


def bench_w_gate_spectral(model, tokenizer) -> None:
    sample_layers = [0, 7, 14, 21, 27]
    cap_tr: dict[int, list[np.ndarray]] = {i: [] for i in sample_layers}
    cap_val: dict[int, list[np.ndarray]] = {i: [] for i in sample_layers}
    mode_flag = ["train"]

    orig_mlps = {}
    for idx in sample_layers:
        layer = model.model.layers[idx]
        orig_mlps[idx] = layer.mlp

        class _InHook(nn.Module):
            def __init__(self, inner, lidx):
                super().__init__()
                self.inner = inner
                self.lidx = lidx

            def __call__(self, x):
                x_np = np.array(x.reshape(-1, x.shape[-1]).astype(mx.float32))
                if mode_flag[0] == "train":
                    cap_tr[self.lidx].append(x_np)
                else:
                    cap_val[self.lidx].append(x_np)
                return self.inner(x)

        layer.mlp = _InHook(layer.mlp, idx)

    for txt in CALIB_TEXTS:
        mx.eval(model(mx.array([tokenizer.encode(txt)])))
    mode_flag[0] = "val"
    mx.eval(model(mx.array([tokenizer.encode(HELD_OUT_TEXT)])))

    # Restore MLPs
    for idx, m in orig_mlps.items():
        model.model.layers[idx].mlp = m

    print("\n=== PART B: Spectral Pruning on W_gate (8,960 x 1,536, target Adaptive-RMS a=0.60) ===")
    print(
        f"  {'Layer':>5s} | {'r':>4s} | {'||x_p||/||x||':>13s} | {'CS Exact Surv':>13s} | "
        f"{'SubG(z=2.0) Surv':>16s} | {'FFN EnergyRec':>13s} | {'SubG(z=3.0) Surv':>16s} | {'EnergyRec':>9s}"
    )
    print("  " + "-" * 106)

    for idx in sample_layers:
        mlp = orig_mlps[idx]
        gp = mlp.gate_proj
        up = mlp.up_proj
        wg = np.array(mx.dequantize(gp.weight, gp.scales, gp.biases, 64, 4).astype(mx.float32))
        wu = np.array(mx.dequantize(up.weight, up.scales, up.biases, 64, 4).astype(mx.float32))
        x_tr = np.concatenate(cap_tr[idx], axis=0)
        x_va = np.concatenate(cap_val[idx], axis=0)
        d_ff, d = wg.shape

        # True FFN hidden activation `h = silu(W_gate x) * (W_up x)` and Adaptive-RMS threshold
        g_true = x_va @ wg.T
        g_silu = silu_np(g_true)
        h_true = g_silu * (x_va @ wu.T)
        h_sq = h_true ** 2
        h_tot = np.sum(h_sq, axis=1) + 1e-12
        rms_g = np.sqrt(np.mean(g_silu ** 2, axis=1, keepdims=True) + 1e-12)
        tau_g = 0.60 * rms_g  # threshold on |silu(g)|; note |silu(g)| < tau_g roughly when g < tau_g (for g>0)

        # Activation-PCA on x_tr
        cov = (x_tr.T @ x_tr) / x_tr.shape[0]
        ev, evec = np.linalg.eigh(cov)
        evec = evec[:, np.argsort(-ev)]

        wg_sq = np.sum(wg ** 2, axis=1)
        x_sq = np.sum(x_va ** 2, axis=1)

        for r in [128, 256]:
            vr = evec[:, :r].astype(np.float32)
            ur = wg @ vr
            e_norm = np.sqrt(np.maximum(0.0, wg_sq - np.sum(ur ** 2, axis=1)))
            x_par = x_va @ vr
            x_perp = np.sqrt(np.maximum(0.0, x_sq - np.sum(x_par ** 2, axis=1)))
            rel_p = 100.0 * float(np.mean(x_perp / (np.sqrt(x_sq) + 1e-12)))

            g_approx = x_par @ ur.T  # [N_val, d_ff]
            # Exact Cauchy-Schwarz upper bound on |silu(g)|:
            # |silu(g)| is bounded by max(|silu(g_approx + margin)|, |silu(g_approx - margin)|)
            margin_cs = x_perp[:, None] * e_norm[None, :]
            ub_cs = np.maximum(np.abs(silu_np(g_approx + margin_cs)), np.abs(silu_np(g_approx - margin_cs)))
            surv_cs = 100.0 * float(np.mean(ub_cs >= tau_g))

            # Sub-Gaussian statistical bounds z = 2.0 and z = 3.0
            sig = (x_perp / np.sqrt(float(d - r)))[:, None] * e_norm[None, :]
            m2 = 2.0 * sig
            mask2 = np.maximum(np.abs(silu_np(g_approx + m2)), np.abs(silu_np(g_approx - m2))) >= tau_g
            surv2 = 100.0 * float(np.mean(mask2))
            rec2 = 100.0 * float(np.mean(np.sum(h_sq * mask2, axis=1) / h_tot))

            m3 = 3.0 * sig
            mask3 = np.maximum(np.abs(silu_np(g_approx + m3)), np.abs(silu_np(g_approx - m3))) >= tau_g
            surv3 = 100.0 * float(np.mean(mask3))
            rec3 = 100.0 * float(np.mean(np.sum(h_sq * mask3, axis=1) / h_tot))

            print(
                f"  L{idx:02d}   | {r:4d} | {rel_p:12.1f}% | {surv_cs:12.1f}% | "
                f"{surv2:15.1f}% | {rec2:12.2f}% | {surv3:15.1f}% | {rec3:8.2f}%"
            )


def main() -> None:
    mp = str(pathlib.Path(__file__).resolve().parent.parent / "models" / "qwen2.5-coder-1.5b-4bit")
    model, tokenizer = load(mp)

    h_tr = np.concatenate(
        [np.array(model.model(mx.array([tokenizer.encode(t)]))[0].astype(mx.float32)) for t in CALIB_TEXTS],
        axis=0,
    )
    h_va = np.array(model.model(mx.array([tokenizer.encode(HELD_OUT_TEXT)]))[0].astype(mx.float32))
    emb = model.model.embed_tokens
    w_lm = np.array(mx.dequantize(emb.weight, emb.scales, emb.biases, 64, 4).astype(mx.float32))

    bench_lm_head_subgaussian(w_lm, h_tr, h_va)
    bench_w_gate_spectral(model, tokenizer)


if __name__ == "__main__":
    main()
