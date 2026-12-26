"""
Layer 1 · Universal Metal Sparsity Compiler & Spectral `lm_head` with AOT Disk Persistence.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np

# Re-export battle-tested Layer 1 kernels & compiler
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent.parent
if str(_REPO_ROOT / "layer1_sparsity") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "layer1_sparsity"))

from compiler import CompileReport, calibrate_layer_alphas, compile_sparse_model  # noqa: E402
from metal_sparse_ffn import run_sparse_lm_head_q4  # noqa: E402
from spectral_lm_head import SpectralLMHead  # noqa: E402


def save_spectral_lm_head(spec: SpectralLMHead, out_dir: str | pathlib.Path) -> pathlib.Path:
    """Persist compiled `SpectralLMHead` (`V_r`, quantized `U_r`) to disk for instant reload (< 50 ms)."""
    odir = pathlib.Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    weights_path = odir / "spectral_lm_head.safetensors"
    meta_path = odir / "spectral_lm_head.json"
    mx.save_safetensors(
        str(weights_path),
        {
            "v_r": spec.v_r,
            "u_r_w": spec.u_r_w,
            "u_r_s": spec.u_r_s,
            "u_r_b": spec.u_r_b,
        },
    )
    meta_path.write_text(
        json.dumps(
            {
                "version": 1,
                "vocab_size": spec.vocab_size,
                "d_model": spec.d_model,
                "rank": spec.rank,
                "u_bits": spec.u_bits,
                "n_buckets": spec.n_buckets,
                "top_k": spec.top_k,
            },
            indent=2,
        )
    )
    return weights_path


def _locate_q4_head(model: Any) -> tuple[mx.array, mx.array, mx.array]:
    # Support Qwen3.5 (`language_model.lm_head` / `language_model.model.embed_tokens`) AND Qwen2/Llama (`lm_head` / `model.embed_tokens`)
    lm = getattr(model, "language_model", model)
    head = getattr(lm, "lm_head", None)
    if head is None:
        head = lm.model.embed_tokens
    if not hasattr(head, "scales"):
        raise ValueError("Model lm_head/embed_tokens is not quantized (missing `.scales`)")
    return head.weight, head.scales, head.biases


def load_spectral_lm_head(model: Any, cache_dir: str | pathlib.Path) -> SpectralLMHead:
    """Reload AOT-compiled `SpectralLMHead` from disk in milliseconds (zero SVD/calibration!)."""
    cdir = pathlib.Path(cache_dir)
    meta = json.loads((cdir / "spectral_lm_head.json").read_text())
    tensors = mx.load(str(cdir / "spectral_lm_head.safetensors"))
    w_lm, s_lm, b_lm = _locate_q4_head(model)
    return SpectralLMHead(
        w_lm=w_lm,
        s_lm=s_lm,
        b_lm=b_lm,
        v_r=tensors["v_r"],
        u_r_w=tensors["u_r_w"],
        u_r_s=tensors["u_r_s"],
        u_r_b=tensors["u_r_b"],
        d_model=int(meta["d_model"]),
        rank=int(meta["rank"]),
        u_bits=int(meta["u_bits"]),
        n_buckets=int(meta["n_buckets"]),
        top_k=int(meta["top_k"]),
    )


def compile_or_load_spectral_head(
    model: Any,
    tokenizer: Any,
    cache_dir: str | pathlib.Path | None = None,
    rank: int = 320,
    u_bits: int = 4,
    n_buckets: int = 512,
    top_k: int = 3,
) -> tuple[SpectralLMHead, float, bool]:
    """
    Universal `SpectralLMHead` loader/compiler supporting both standard (`model.model`)
    and composite (`model.language_model.model`, e.g. Qwen3.5) MLX models!
    Returns `(spec_head, elapsed_s, loaded_from_cache)`.
    """
    t0 = time.perf_counter()
    if cache_dir is not None:
        cdir = pathlib.Path(cache_dir)
        if (cdir / "spectral_lm_head.json").exists() and (cdir / "spectral_lm_head.safetensors").exists():
            spec = load_spectral_lm_head(model, cdir)
            return spec, time.perf_counter() - t0, True

    lm = getattr(model, "language_model", model)
    spec, comp_s = SpectralLMHead.compile_from_model(
        lm, tokenizer, rank=rank, u_bits=u_bits, n_buckets=n_buckets, top_k=top_k
    )
    if cache_dir is not None:
        save_spectral_lm_head(spec, cache_dir)
    return spec, comp_s, False


__all__ = [
    "CompileReport",
    "SpectralLMHead",
    "calibrate_layer_alphas",
    "compile_sparse_model",
    "compile_or_load_spectral_head",
    "load_spectral_lm_head",
    "run_sparse_lm_head_q4",
    "save_spectral_lm_head",
]
