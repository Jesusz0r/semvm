"""
`semvm` — Universal Hardware-Adaptive Local AI Engine for Apple Silicon.

Public SDK:
  - `detect_host_hardware()`, `inspect_model_footprint()`, `plan_beyond_ram()`
  - `compile_moe_beyond_ram()`, `load_beyond_ram_moe()`, `load_spine_only_moe()`
  - `compile_sparse_model()`, `compile_or_load_spectral_head()`
  - `PersistentMemoryStore` (Layer 2 O(1) Sherman-Morrison RLS with disk persistence)
  - `SqlAgent` (Layer 3 real schema-aware SQLite agent with SemVM-Burst)
"""

from .beyond_ram.hadamard import (
    DualTierSwitchGLU,
    RHTQuantizedLinear,
    RHTSwitchGLU,
    make_rht_matrix,
    quantize_rht_tensor,
    rotate_last_dim,
)
from .beyond_ram.moe_runtime import (
    HyperSlabSwitchGLU,
    LookaheadSparseMoeWrapper,
    MoETelemetry,
    load_beyond_ram_moe,
    load_spine_only_moe,
)
from .beyond_ram.slab_compiler import SlabManifest, compile_moe_beyond_ram
from .hardware import (
    BeyondRAMPlan,
    ExecutionTier,
    HostHardware,
    ModelFootprint,
    detect_host_hardware,
    inspect_model_footprint,
    plan_beyond_ram,
)
from .layer1 import (
    SpectralLMHead,
    compile_or_load_spectral_head,
    compile_sparse_model,
    load_spectral_lm_head,
    save_spectral_lm_head,
)
from .layer2 import PersistentMemoryStore, RecallResult
from .layer3 import SqlAgent, SqlQueryResult, introspect_sqlite_schema
from .native import NativeSlabReader, SemVMNative, SlabStats

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BeyondRAMPlan",
    "DualTierSwitchGLU",
    "ExecutionTier",
    "HostHardware",
    "HyperSlabSwitchGLU",
    "LookaheadSparseMoeWrapper",
    "MoETelemetry",
    "ModelFootprint",
    "NativeSlabReader",
    "PersistentMemoryStore",
    "RHTQuantizedLinear",
    "RHTSwitchGLU",
    "RecallResult",
    "SemVMNative",
    "SlabManifest",
    "SlabStats",
    "SpectralLMHead",
    "SqlAgent",
    "SqlQueryResult",
    "compile_moe_beyond_ram",
    "compile_or_load_spectral_head",
    "compile_sparse_model",
    "detect_host_hardware",
    "inspect_model_footprint",
    "introspect_sqlite_schema",
    "load_beyond_ram_moe",
    "load_spine_only_moe",
    "load_spectral_lm_head",
    "make_rht_matrix",
    "plan_beyond_ram",
    "quantize_rht_tensor",
    "rotate_last_dim",
    "save_spectral_lm_head",
]
