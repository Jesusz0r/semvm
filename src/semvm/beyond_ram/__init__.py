"""
Hardware-Adaptive Beyond-RAM Execution Engine for Apple Silicon (`semvm.beyond_ram`).

Supports:
  - Fast Randomized Hadamard Transform (`RHT-64`) + Optimal Gaussian Clipping (`ActRHT-Q2` / `RHT-Q3`)
  - Zero-RAM-Spike Layer-by-Layer AOT Compiler (`HyperSlab` 4 KB-aligned `.slab` + Dual-Tier Mixed-Precision)
  - Universal Beyond-RAM MoE Runtime (Spine-Only Loader + Tiered Metal Cache + Rust Async NVMe `pread`
    + Inter-Layer Lookahead Prefetching + Mass-Gated Cold Expert Skip)
"""

from .hadamard import (
    RHTQuantizedLinear,
    RHTSwitchGLU,
    DualTierSwitchGLU,
    make_rht_matrix,
    quantize_rht_tensor,
    rotate_last_dim,
)
from .slab_compiler import SlabManifest, compile_moe_beyond_ram

__all__ = [
    "RHTQuantizedLinear",
    "RHTSwitchGLU",
    "DualTierSwitchGLU",
    "SlabManifest",
    "compile_moe_beyond_ram",
    "make_rht_matrix",
    "quantize_rht_tensor",
    "rotate_last_dim",
]
