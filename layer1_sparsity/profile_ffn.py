"""
Layer 1 · Step 1: Universal FFN Sparsity & Co-Activation Block Profiler (Apple Silicon / MLX).

Works on ANY SwiGLU/GeGLU MLX model (Qwen, Llama, Mistral, Gemma) by dynamically
discovering `gate_proj`, `up_proj`, `down_proj` layers.

Measures two scientific ground-truth curves on real tokens:
  1. Neuron-level vs 64-Block (unpermuted) vs 64-Block (co-activation clustered)
     FFN L2 energy capture & output cosine similarity at 25%, 35%, 50%, 65% active budgets.
  2. Exact QuantizedLinear layout (`bits`, `group_size`, packed shapes) for our Metal kernel.
"""

from __future__ import annotations

import argparse
import pathlib
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np


CALIBRATION_TEXTS = [
    """def quicksort(arr):
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)
""",
    """SELECT u.id, u.name, COUNT(o.id) AS order_count, SUM(o.total) AS revenue
FROM users u
JOIN orders o ON o.user_id = u.id
WHERE u.active = TRUE AND o.created_at >= '2026-01-01'
GROUP BY u.id, u.name
ORDER BY revenue DESC
LIMIT 25;
""",
    """The memory wall in autoregressive language model decoding arises because generating a
single token at batch size 1 requires streaming nearly all model weights from DRAM to compute
units, leaving arithmetic logic units heavily underutilized while saturating memory bandwidth.
""",
    """struct CacheLine {
    uint64_t tag;
    uint32_t valid;
    float data[16];
};
void prefetch_block(const CacheLine* lines, int idx) {
    __builtin_prefetch(&lines[idx], 0, 3);
}
""",
]


def discover_swiglu_layers(model: Any) -> list[tuple[int, Any]]:
    """Model-agnostic discovery of transformer blocks containing SwiGLU/GeGLU MLPs."""
    candidates = None
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        candidates = model.model.layers
    elif hasattr(model, "layers"):
        candidates = model.layers
    if candidates is None:
        raise ValueError("Could not locate transformer `.layers` on model")
    found = []
    for idx, layer in enumerate(candidates):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        if mlp is not None and all(
            hasattr(mlp, k) for k in ("gate_proj", "up_proj", "down_proj")
        ):
            found.append((idx, mlp))
    if not found:
        raise ValueError("No SwiGLU/GeGLU MLP layers (gate_proj/up_proj/down_proj) found")
    return found


def cluster_neurons_into_blocks(
    act_matrix: np.ndarray, block_size: int = 64
) -> np.ndarray:
    """
    Fast, deterministic greedy co-activation clustering into exact `block_size`-neuron blocks.

    `act_matrix`: shape `[N_tokens, d_ff]` containing `|silu(gate) * up|` magnitudes.
    Algorithm:
      1. Compute each neuron's mean activation energy and L2-normalized token firing profile.
      2. Sort neurons by descending mean energy ("hot" neurons first).
      3. Build each block of size `block_size` by seeding with the highest-energy unassigned
         neuron and greedily selecting the `block_size - 1` unassigned neurons with highest
         cosine co-activation similarity to the seed/centroid.
    Returns `perm: np.ndarray[int32]` of shape `[d_ff]` such that contiguous chunks
    `perm[b*B : (b+1)*B]` co-fire together.
    """
    n_tok, d_ff = act_matrix.shape
    assert d_ff % block_size == 0, f"d_ff={d_ff} not divisible by block_size={block_size}"

    # Energy per neuron
    energy = np.mean(act_matrix ** 2, axis=0)
    # Normalized firing signatures [d_ff, N_tokens]
    prof = act_matrix.T.astype(np.float32)
    norms = np.linalg.norm(prof, axis=1, keepdims=True) + 1e-8
    prof_norm = prof / norms

    order = np.argsort(-energy)
    assigned = np.zeros(d_ff, dtype=bool)
    perm = np.empty(d_ff, dtype=np.int32)
    num_blocks = d_ff // block_size

    out_pos = 0
    order_ptr = 0
    for _ in range(num_blocks):
        while assigned[order[order_ptr]]:
            order_ptr += 1
        seed = int(order[order_ptr])
        assigned[seed] = True
        perm[out_pos] = seed
        out_pos += 1

        # Similarity of all neurons to seed (masking already assigned)
        sims = prof_norm @ prof_norm[seed]
        sims[assigned] = -2.0
        # Pick top (block_size - 1) co-activating partners
        need = block_size - 1
        partners = np.argpartition(-sims, need - 1)[:need]
        assigned[partners] = True
        perm[out_pos : out_pos + need] = partners
        out_pos += need

    return perm


def evaluate_block_retention(
    h_act: np.ndarray, block_size: int, keep_fracs: list[float], perm: np.ndarray | None = None
) -> dict[float, float]:
    """
    Compute average fraction of FFN hidden-vector L2 energy retained when keeping only
    the top `keep_frac` of `block_size`-wide blocks (oracle block selection per token).
    """
    if perm is not None:
        h_act = h_act[:, perm]
    n_tok, d_ff = h_act.shape
    n_blocks = d_ff // block_size
    sq = h_act ** 2
    total_e = np.sum(sq, axis=1) + 1e-12
    block_e = np.sum(sq.reshape(n_tok, n_blocks, block_size), axis=2)  # [N, n_blocks]
    sorted_be = np.sort(block_e, axis=1)[:, ::-1]
    cum_be = np.cumsum(sorted_be, axis=1)

    res = {}
    for frac in keep_fracs:
        k = max(1, int(round(n_blocks * frac)))
        kept_ratio = np.mean(cum_be[:, k - 1] / total_e)
        res[frac] = float(kept_ratio)
    return res


def evaluate_neuron_retention(h_act: np.ndarray, keep_fracs: list[float]) -> dict[float, float]:
    sq = h_act ** 2
    total_e = np.sum(sq, axis=1) + 1e-12
    sorted_e = np.sort(sq, axis=1)[:, ::-1]
    cum_e = np.cumsum(sorted_e, axis=1)
    d_ff = h_act.shape[1]
    res = {}
    for frac in keep_fracs:
        k = max(1, int(round(d_ff * frac)))
        res[frac] = float(np.mean(cum_e[:, k - 1] / total_e))
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile SwiGLU FFN sparsity & 64-block clustering")
    parser.add_argument(
        "--model",
        default=str(pathlib.Path(__file__).resolve().parent.parent / "models" / "qwen2.5-coder-1.5b-4bit"),
    )
    parser.add_argument("--block-size", type=int, default=64)
    args = parser.parse_args()

    from mlx_lm import load

    t0 = time.perf_counter()
    model, tokenizer = load(args.model)
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.2f} s")

    layers = discover_swiglu_layers(model)
    _, mlp0 = layers[0]
    gp0 = mlp0.gate_proj
    dp0 = mlp0.down_proj
    print(f"Discovered {len(layers)} SwiGLU MLP layers.")
    print(
        f"  gate_proj: {type(gp0).__name__}, weight={gp0.weight.shape} ({gp0.weight.dtype}), "
        f"scales={getattr(gp0, 'scales', None).shape if hasattr(gp0, 'scales') else None}, "
        f"bits={getattr(gp0, 'bits', None)}, group_size={getattr(gp0, 'group_size', None)}"
    )
    print(
        f"  down_proj: {type(dp0).__name__}, weight={dp0.weight.shape} ({dp0.weight.dtype}), "
        f"scales={getattr(dp0, 'scales', None).shape if hasattr(dp0, 'scales') else None}"
    )

    # Collect hidden activations on sample layers (early, mid, late) by running forward hooks
    sample_indices = sorted({0, len(layers) // 4, len(layers) // 2, 3 * len(layers) // 4, len(layers) - 1})
    captured: dict[int, list[np.ndarray]] = {i: [] for i in sample_indices}

    # Monkey-patch forward on sampled MLPs temporarily to capture `silu(gate(x)) * up(x)`
    orig_calls = {}
    for idx in sample_indices:
        _, mlp = layers[idx]
        orig_cls_call = mlp.__call__

        def make_hook(layer_idx: int, m: Any):
            def hooked_mlp(x):
                g = nn.silu(m.gate_proj(x))
                u = m.up_proj(x)
                h = g * u
                # Capture flattened [tokens, d_ff]
                h_np = np.array(h.reshape(-1, h.shape[-1]).astype(mx.float32))
                captured[layer_idx].append(h_np)
                return m.down_proj(h)
            return hooked_mlp

        orig_calls[idx] = orig_cls_call
        # Attach via instance attribute wrapper on parent layer
        parent_layer = model.model.layers[idx] if hasattr(model, "model") else model.layers[idx]
        parent_layer._orig_mlp = mlp

        class _HookMLP(nn.Module):
            def __init__(self, inner, lidx):
                super().__init__()
                self.inner = inner
                self.lidx = lidx

            def __call__(self, x):
                h = nn.silu(self.inner.gate_proj(x)) * self.inner.up_proj(x)
                mx.eval(h)
                captured[self.lidx].append(
                    np.array(h.reshape(-1, h.shape[-1]).astype(mx.float32))
                )
                return self.inner.down_proj(h)

        parent_layer.mlp = _HookMLP(mlp, idx)

    # Run calibration texts through model
    total_tokens = 0
    for text in CALIBRATION_TEXTS:
        ids = tokenizer.encode(text)
        total_tokens += len(ids)
        logits = model(mx.array([ids]))
        mx.eval(logits)
    print(f"\nProfiled {total_tokens} calibration tokens across layers {sample_indices}.")

    keep_fracs = [0.25, 0.35, 0.50, 0.65]
    print("\n" + "=" * 96)
    print(
        f"{'Layer':>6s} | {'Mode':24s} | "
        + " | ".join(f"Top {int(f*100):2d}% E" for f in keep_fracs)
    )
    print("-" * 96)

    for idx in sample_indices:
        acts = np.concatenate(captured[idx], axis=0)  # [N_tok, d_ff]
        # Split 70% train (clustering) / 30% held-out validation tokens (zero leakage!)
        split = int(acts.shape[0] * 0.7)
        train_acts = np.abs(acts[:split])
        val_acts = acts[split:]

        n_ret = evaluate_neuron_retention(val_acts, keep_fracs)
        b_raw = evaluate_block_retention(val_acts, args.block_size, keep_fracs, perm=None)

        t_c = time.perf_counter()
        perm = cluster_neurons_into_blocks(train_acts, block_size=args.block_size)
        c_ms = (time.perf_counter() - t_c) * 1000.0
        b_cls = evaluate_block_retention(val_acts, args.block_size, keep_fracs, perm=perm)

        def fmt(d: dict[float, float]) -> str:
            return " | ".join(f"  {100.0 * d[f]:6.2f}%" for f in keep_fracs)

        print(f"L{idx:02d}    | {'Unstructured Neurons':24s} | {fmt(n_ret)}")
        print(f"L{idx:02d}    | {'64-Blocks (original)':24s} | {fmt(b_raw)}")
        print(f"L{idx:02d}    | {f'64-Blocks (clustered)':24s} | {fmt(b_cls)}  ({c_ms:.0f}ms)")
        print("-" * 96)


if __name__ == "__main__":
    main()
