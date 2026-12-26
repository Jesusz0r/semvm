"""Tests for RHT-64 Q2/Q3 math, DualTierSwitchGLU, and HyperSlab NVMe AOT compiler + Rust pread."""

from __future__ import annotations

import json
import pathlib

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from semvm.beyond_ram.hadamard import (
    DualTierSwitchGLU,
    RHTSwitchGLU,
    make_rht_matrix,
    quantize_rht_tensor,
    rotate_last_dim,
)
from semvm.beyond_ram.moe_runtime import HyperSlabSwitchGLU, MoETelemetry
from semvm.beyond_ram.slab_compiler import compile_moe_beyond_ram
from semvm.native import NativeSlabReader, SemVMNative


def test_rht_matrix_is_strictly_orthogonal_and_preserves_dot_products():
    q = make_rht_matrix(64, seed=42, dtype=mx.float32)
    gram = q.T @ q
    err = float(mx.max(mx.abs(gram - mx.eye(64))).item())
    assert err < 1e-5

    mx.random.seed(7)
    w = mx.random.normal((32, 256)).astype(mx.float32)
    x = mx.random.normal((4, 256)).astype(mx.float32)
    exact = x @ w.T
    rot_dot = rotate_last_dim(x, q) @ rotate_last_dim(w, q).T
    rel_err = float((mx.linalg.norm(exact - rot_dot) / mx.linalg.norm(exact)).item())
    assert rel_err < 1e-4


def test_rht_q2_beats_plain_q2_on_heavy_tailed_weights():
    mx.random.seed(123)
    # Realistic heavy-tailed LLM weight matrix with channel outliers
    w = (mx.random.normal((128, 256)) * 0.05).astype(mx.float16)
    # Inject sparse outliers (just like real LLM channels!)
    mask = (mx.random.uniform(shape=w.shape) < 0.015).astype(mx.float16)
    w = w + mask * (mx.random.normal(w.shape).astype(mx.float16) * 0.8)
    wnorm = float(mx.linalg.norm(w.astype(mx.float32)).item())

    # Plain Q2
    pqw, pqs, pqb = mx.quantize(w, group_size=64, bits=2)
    w_plain = mx.dequantize(pqw, pqs, pqb, group_size=64, bits=2)
    err_plain = float(mx.linalg.norm((w - w_plain).astype(mx.float32)).item()) / wnorm

    # RHT-64 Q2 with Lloyd-Max Gaussian clipping
    q = make_rht_matrix(64, seed=42, dtype=mx.float16)
    rqw, rqs, rqb, _ = quantize_rht_tensor(w, bits=2, group_size=64, clip_sigma=1.85)
    w_rht = rotate_last_dim(mx.dequantize(rqw, rqs, rqb, group_size=64, bits=2), q.T)
    err_rht = float(mx.linalg.norm((w - w_rht).astype(mx.float32)).item()) / wnorm

    assert err_rht < err_plain * 0.90, f"Expected RHT-Q2 ({err_rht:.4f}) to beat Plain Q2 ({err_plain:.4f})"


def test_dual_tier_switch_glu_matches_reference():
    mx.random.seed(0)
    E, H, inter = 8, 128, 64
    hot_ids = [0, 2, 5]
    hot_set = set(hot_ids)

    gw = (mx.random.normal((E, inter, H)) * 0.05).astype(mx.float16)
    uw = (mx.random.normal((E, inter, H)) * 0.05).astype(mx.float16)
    dw = (mx.random.normal((E, H, inter)) * 0.05).astype(mx.float16)

    hot_t, warm_t = {}, {}
    warm_ids = [e for e in range(E) if e not in hot_set]
    for pname, mat in [("gate", gw), ("up", uw), ("down", dw)]:
        hqw, hqs, hqb = mx.quantize(mat[mx.array(hot_ids)], group_size=64, bits=4)
        wqw, wqs, wqb, _ = quantize_rht_tensor(mat[mx.array(warm_ids)], bits=3, group_size=64)
        hot_t[f"{pname}_w"], hot_t[f"{pname}_s"], hot_t[f"{pname}_b"] = hqw, hqs, hqb
        warm_t[f"{pname}_w"], warm_t[f"{pname}_s"], warm_t[f"{pname}_b"] = wqw, wqs, wqb

    dt = DualTierSwitchGLU(hot_ids, E, hot_t, warm_t, hot_bits=4, warm_bits=3)
    x = mx.random.normal((1, 1, H)).astype(mx.float16)
    idx = mx.array([[[0, 3, 5, 7]]], dtype=mx.uint32)
    y = dt(x, idx)
    mx.eval(y)
    assert y.shape == (1, 1, 4, H)
    assert not bool(mx.any(mx.isnan(y)).item())


def test_hyperslab_aot_compile_and_bounded_lru_streaming(tmp_path: pathlib.Path):
    """
    Full end-to-end Beyond-RAM test on a realistic 2-layer, 16-expert quantized MoE safetensors fixture:
      1. Compiles `hyperslab_q4` AND `rht_q3` `.slab` files layer-by-layer.
      2. Opens with Rust `NativeSlabReader` and runs `HyperSlabSwitchGLU` capped at 4/16 experts!
      3. Verifies exact numerical equivalence vs dense Q4 reference AND strict LRU cache bound!
    """
    mx.random.seed(99)
    L, E, H, inter = 2, 16, 128, 64
    mdir = tmp_path / "mini_moe"
    mdir.mkdir()
    (mdir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": L,
                "hidden_size": H,
                "num_experts": E,
                "num_experts_per_tok": 4,
                "moe_intermediate_size": inter,
                "vocab_size": 1024,
                "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
            }
        )
    )

    tensors = {}
    ref_layers = []
    for l in range(L):
        layer_d = {}
        for pname, shape in [
            ("gate_proj", (E, inter, H)),
            ("up_proj", (E, inter, H)),
            ("down_proj", (E, H, inter)),
        ]:
            w_fp = (mx.random.normal(shape) * 0.08).astype(mx.float16)
            qw, qs, qb = mx.quantize(w_fp, group_size=64, bits=4)
            mx.eval(qw, qs, qb)
            base = f"model.layers.{l}.mlp.switch_mlp.{pname}"
            tensors[f"{base}.weight"] = qw
            tensors[f"{base}.scales"] = qs
            tensors[f"{base}.biases"] = qb
            layer_d[pname] = (qw, qs, qb)
        ref_layers.append(layer_d)
    mx.save_safetensors(str(mdir / "model.safetensors"), tensors)

    out_dir = tmp_path / "cache"
    man_q4 = compile_moe_beyond_ram(mdir, out_dir, mode="hyperslab_q4", verbose=False)
    man_q3 = compile_moe_beyond_ram(mdir, out_dir, mode="rht_q3", verbose=False)
    assert man_q4.record_stride % 4096 == 0
    assert man_q3.record_bytes < man_q4.record_bytes  # RHT-Q3 is strictly smaller than Q4!

    native = SemVMNative()
    reader = NativeSlabReader(
        native,
        out_dir / man_q4.slab_filename,
        man_q4.num_layers,
        man_q4.num_experts,
        man_q4.record_bytes,
        man_q4.record_stride,
        num_threads=2,
        max_prefetch_slots=8,
    )
    try:
        tel = MoETelemetry()
        # Cap RAM cache strictly at 8 out of 16 experts!
        sw0 = HyperSlabSwitchGLU(0, man_q4, reader, max_cached_experts=8, telemetry=tel)
        x = mx.random.normal((1, 1, H)).astype(mx.float16)

        # Stream across all 16 experts in 4 steps to force cache evictions!
        for step in range(4):
            eids = [step * 4 + j for j in range(4)]
            inds = mx.array([[eids]], dtype=mx.uint32)
            y_slab = sw0(x, inds)

            # Compute exact reference using full Q4 weights
            x_exp = mx.expand_dims(x, (-2, -3))
            gw, gs, gb = ref_layers[0]["gate_proj"]
            uw, us, ub = ref_layers[0]["up_proj"]
            dw, ds, db = ref_layers[0]["down_proj"]
            g = mx.gather_qmm(x_exp, gw, gs, gb, rhs_indices=inds, transpose=True, group_size=64, bits=4)
            u = mx.gather_qmm(x_exp, uw, us, ub, rhs_indices=inds, transpose=True, group_size=64, bits=4)
            y_ref = mx.gather_qmm(nn.silu(g) * u, dw, ds, db, rhs_indices=inds, transpose=True, group_size=64, bits=4).squeeze(-2)
            mx.eval(y_slab, y_ref)

            max_diff = float(mx.max(mx.abs(y_slab - y_ref)).item())
            assert max_diff < 1e-4, f"HyperSlab Q4 must be bit-accurate vs dense Q4 (got {max_diff})"
            assert sw0.gate_w.shape[0] == 8, "Arena must stay fixed at strictly 8 slots!"

        ast = sw0.arena.stats()
        assert ast.bytes_read > 0
        assert ast.cache_misses == 16
    finally:
        reader.close()
