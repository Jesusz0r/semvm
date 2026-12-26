"""
Layer 2 · Persistent O(1) Parametric Fast-Weights Memory (`PersistentMemoryStore`).

Wraps `KalmanHouseholderMemory` (Shared-Covariance Tensor Sherman-Morrison RLS + exact
spectral novelty detector `q^T P q < 1.0` + Regime-2 oblique overwrite) with versioned
safetensors disk persistence so learned facts survive across CLI runs & sessions in O(1) RAM
with ZERO stored raw text and ZERO growing KV-cache!
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent.parent
if str(_REPO_ROOT / "layer2_memory") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "layer2_memory"))

from moe_rls import MoEKalmanMemory  # noqa: E402
from rls_memory import DeltaNetMemory, KalmanHouseholderMemory  # noqa: E402


@dataclass(frozen=True)
class RecallResult:
    found: bool
    novelty: float
    value: str


class PersistentMemoryStore:
    """
    Production O(1) Shared-Covariance Tensor RLS Parametric Memory with disk persistence.
    Works over ANY frozen MLX Transformer (`model.model` or `model.language_model.model`).
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        d_k: int = 256,
        d_v: int = 96,
        max_val_tokens: int = 64,
        reg: float = 1e-3,
        novelty_thresh: float = 1.0,
        seed: int = 1337,
    ):
        self.lm = getattr(model, "language_model", model)
        self.tokenizer = tokenizer
        self.d_k = d_k
        self.d_v = d_v
        self.max_val_tokens = max_val_tokens
        self.reg = reg
        self.novelty_thresh = novelty_thresh
        self.seed = seed
        self.eos_id = int(tokenizer.eos_token_id or 0)

        emb = self.lm.model.embed_tokens
        if hasattr(emb, "scales"):
            e_full = mx.dequantize(
                emb.weight, emb.scales, emb.biases, group_size=emb.group_size, bits=emb.bits
            ).astype(mx.float32)
        else:
            e_full = emb.weight.astype(mx.float32)
        self.d_model = int(e_full.shape[1])

        rng = np.random.default_rng(seed)
        self.proj_k = mx.array(
            rng.standard_normal((self.d_model, d_k)).astype(np.float32) / np.sqrt(d_k)
        )
        self.proj_v = mx.array(
            rng.standard_normal((self.d_model, d_v)).astype(np.float32) / np.sqrt(d_v)
        )
        e_proj = e_full @ self.proj_v
        self.e_norm = e_proj / (mx.linalg.norm(e_proj, axis=1, keepdims=True) + 1e-8)
        mx.eval(self.proj_k, self.proj_v, self.e_norm)

        self.mem = KalmanHouseholderMemory(
            d_k=d_k,
            d_v=max_val_tokens * d_v,
            reg=reg,
            gamma=1.0,
            novelty_thresh=novelty_thresh,
        )
        self._rls_writes = 0
        self._overwrites = 0

    def _encode_key(self, key_text: str) -> mx.array:
        ids = self.tokenizer.encode(key_text)
        h = self.lm.model(mx.array([ids]))[0]
        h_mean = mx.mean(h, axis=0).astype(mx.float32)
        k = h_mean @ self.proj_k
        return k / (mx.linalg.norm(k) + 1e-8)

    def write(self, key_text: str, value_text: str) -> str:
        """Compile `(key -> value)` into fixed `(W, P)` in one O(1) Sherman-Morrison update."""
        k = self._encode_key(key_text)
        val_ids = list(
            self.tokenizer.encode(value_text, add_special_tokens=False)[: self.max_val_tokens - 1]
        )
        while len(val_ids) < self.max_val_tokens:
            val_ids.append(self.eos_id)
        v_seq = self.e_norm[mx.array(val_ids, dtype=mx.uint32)].reshape(-1)
        mode = self.mem.write(k, v_seq)
        if mode == "overwrite":
            self._overwrites += 1
        else:
            self._rls_writes += 1
        mx.eval(self.mem.W, self.mem.P)
        return mode

    def recall(self, key_text: str) -> RecallResult:
        """
        Pure parametric membership check (`q^T P q < novelty_thresh`) + O(1) matvec recall (`W @ q`).
        ZERO stored strings, ZERO vector DB!
        """
        q = self._encode_key(key_text)
        pq = self.mem.P @ q
        novelty = float(mx.sum(q * pq).item())
        if novelty >= self.novelty_thresh:
            return RecallResult(found=False, novelty=novelty, value="")
        v_seq = self.mem.read(q).reshape(self.max_val_tokens, self.d_v)
        v_norm = v_seq / (mx.linalg.norm(v_seq, axis=1, keepdims=True) + 1e-8)
        scores = v_norm @ self.e_norm.T
        tok_ids = [int(x) for x in mx.argmax(scores, axis=1).tolist()]
        out_ids = []
        for tid in tok_ids:
            if tid == self.eos_id:
                break
            out_ids.append(tid)
        return RecallResult(
            found=True,
            novelty=novelty,
            value=self.tokenizer.decode(out_ids, skip_special_tokens=True).strip(),
        )

    def memory_bytes(self) -> int:
        return self.mem.nbytes()

    def stats(self) -> dict[str, Any]:
        return {
            "d_k": self.d_k,
            "d_v": self.d_v,
            "max_val_tokens": self.max_val_tokens,
            "fixed_ram_mb": round(self.memory_bytes() / 1e6, 2),
            "rls_writes": self._rls_writes,
            "oblique_overwrites": self._overwrites,
        }

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """Persist `(W, P)` + metadata to `<path>.safetensors` and `<path>.json`."""
        base = pathlib.Path(path)
        base.parent.mkdir(parents=True, exist_ok=True)
        st_path = base.with_suffix(".safetensors")
        meta_path = base.with_suffix(".json")
        mx.eval(self.mem.W, self.mem.P)
        mx.save_safetensors(str(st_path), {"W": self.mem.W, "P": self.mem.P})
        meta_path.write_text(
            json.dumps(
                {
                    "version": 1,
                    "d_model": self.d_model,
                    "d_k": self.d_k,
                    "d_v": self.d_v,
                    "max_val_tokens": self.max_val_tokens,
                    "reg": self.reg,
                    "novelty_thresh": self.novelty_thresh,
                    "seed": self.seed,
                    "rls_writes": self._rls_writes,
                    "overwrites": self._overwrites,
                },
                indent=2,
            )
        )
        return st_path

    @classmethod
    def load(cls, model: Any, tokenizer: Any, path: str | pathlib.Path) -> "PersistentMemoryStore":
        """Reload persisted `(W, P)` parametric memory in milliseconds."""
        base = pathlib.Path(path)
        meta = json.loads(base.with_suffix(".json").read_text())
        tensors = mx.load(str(base.with_suffix(".safetensors")))
        store = cls(
            model=model,
            tokenizer=tokenizer,
            d_k=int(meta["d_k"]),
            d_v=int(meta["d_v"]),
            max_val_tokens=int(meta["max_val_tokens"]),
            reg=float(meta["reg"]),
            novelty_thresh=float(meta["novelty_thresh"]),
            seed=int(meta["seed"]),
        )
        store.mem.W = tensors["W"].astype(mx.float32)
        store.mem.P = tensors["P"].astype(mx.float32)
        store._rls_writes = int(meta.get("rls_writes", 0))
        store._overwrites = int(meta.get("overwrites", 0))
        mx.eval(store.mem.W, store.mem.P)
        return store


__all__ = [
    "DeltaNetMemory",
    "KalmanHouseholderMemory",
    "MoEKalmanMemory",
    "PersistentMemoryStore",
    "RecallResult",
]
