"""
Typed ctypes FFI bindings for native Rust `libsemvm_core.dylib`.

Covers:
  - Frozen CSR `TokenTrie` (sub-millisecond BPE projection)
  - `TypedPipeVM` (nominal unit types + reachability + EGTS + zero-draft bursting)
  - `SqlVM` (real schema-aware typed SQLite queries)
  - `SlabReader` (multi-threaded async NVMe `pread()` expert streaming)
"""

from __future__ import annotations

import ctypes
import pathlib
from dataclasses import dataclass

import numpy as np


class CStepResult(ctypes.Structure):
    _fields_ = [
        ("action", ctypes.c_uint8),
        ("used_tier1", ctypes.c_uint8),
        ("_pad", ctypes.c_uint16),
        ("token_id", ctypes.c_uint32),
        ("rewind_to_step", ctypes.c_uint32),
        ("valid_tokens", ctypes.c_uint32),
        ("friction_r", ctypes.c_float),
        ("entropy_h", ctypes.c_float),
        ("base_logprob", ctypes.c_float),
    ]


class CSlabStats(ctypes.Structure):
    _fields_ = [
        ("bytes_read", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("sync_reads", ctypes.c_uint64),
        ("total_io_us", ctypes.c_uint64),
    ]


class CArenaStats(ctypes.Structure):
    _fields_ = [
        ("total_requests", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("prefetch_hits", ctypes.c_uint64),
        ("sync_reads", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("total_io_us", ctypes.c_uint64),
    ]


@dataclass(frozen=True)
class ArenaStats:
    total_requests: int
    cache_hits: int
    cache_misses: int
    prefetch_hits: int
    sync_reads: int
    bytes_read: int
    total_io_us: int

    @property
    def hit_rate(self) -> float:
        denom = self.cache_hits + self.cache_misses
        return (self.cache_hits / denom) if denom > 0 else 1.0

    @property
    def read_mb(self) -> float:
        return self.bytes_read / 1e6

    @property
    def io_ms(self) -> float:
        return self.total_io_us / 1000.0


@dataclass(frozen=True)
class SlabStats:
    bytes_read: int
    prefetch_hits: int
    sync_reads: int
    total_io_us: int

    @property
    def read_mb(self) -> float:
        return self.bytes_read / 1e6

    @property
    def io_ms(self) -> float:
        return self.total_io_us / 1000.0


def find_native_library() -> pathlib.Path:
    repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
    candidates = [
        repo_root / "target" / "release" / "libsemvm_core.dylib",
        repo_root / "target" / "release" / "libsemvm_core.so",
        repo_root / "target" / "debug" / "libsemvm_core.dylib",
        repo_root / "target" / "debug" / "libsemvm_core.so",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Native Rust library `libsemvm_core` not found. Build it with:\n"
        f"  cd {repo_root} && cargo build --release"
    )


class SemVMNative:
    """Thread-safe wrapper around `libsemvm_core.dylib`."""

    def __init__(self, lib_path: str | pathlib.Path | None = None):
        path = pathlib.Path(lib_path) if lib_path else find_native_library()
        self.lib_path = path
        self.lib = ctypes.CDLL(str(path))
        self._bind_all()

    def _bind_all(self) -> None:
        lib = self.lib
        # TokenTrie
        lib.semvm_trie_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.semvm_trie_create.restype = ctypes.c_void_p
        lib.semvm_trie_free.argtypes = [ctypes.c_void_p]
        lib.semvm_trie_free.restype = None

        # TypedPipe Schema & Session
        lib.semvm_schema_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.semvm_schema_create.restype = ctypes.c_void_p
        lib.semvm_schema_free.argtypes = [ctypes.c_void_p]
        lib.semvm_schema_free.restype = None
        lib.semvm_session_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.semvm_session_create.restype = ctypes.c_void_p
        lib.semvm_verify_static.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.semvm_verify_static.restype = ctypes.c_int32

        # SQL Schema & Session
        lib.semvm_sql_schema_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.semvm_sql_schema_create.restype = ctypes.c_void_p
        lib.semvm_sql_schema_free.argtypes = [ctypes.c_void_p]
        lib.semvm_sql_schema_free.restype = None
        lib.semvm_sql_session_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.semvm_sql_session_create.restype = ctypes.c_void_p
        lib.semvm_sql_verify_static.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.semvm_sql_verify_static.restype = ctypes.c_int32

        # Shared Session operations (TypedPipe + SQL!)
        lib.semvm_session_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(CStepResult),
        ]
        lib.semvm_session_step.restype = ctypes.c_int32
        lib.semvm_session_step_topk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.POINTER(CStepResult),
        ]
        lib.semvm_session_step_topk.restype = ctypes.c_int32
        lib.semvm_session_get_allowed_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.semvm_session_get_allowed_ids.restype = ctypes.c_size_t
        lib.semvm_session_step_masked.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.POINTER(CStepResult),
        ]
        lib.semvm_session_step_masked.restype = ctypes.c_int32
        lib.semvm_session_prepare_sparse_mask.argtypes = [ctypes.c_void_p]
        lib.semvm_session_prepare_sparse_mask.restype = ctypes.c_size_t
        lib.semvm_session_step_sparse_head.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(CStepResult),
        ]
        lib.semvm_session_step_sparse_head.restype = ctypes.c_int32
        lib.semvm_session_draft_burst.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.semvm_session_draft_burst.restype = ctypes.c_size_t
        lib.semvm_session_reject_candidate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CStepResult),
        ]
        lib.semvm_session_reject_candidate.restype = ctypes.c_int32
        lib.semvm_session_free.argtypes = [ctypes.c_void_p]
        lib.semvm_session_free.restype = None

        # Rust Native NVMe SlabReader
        lib.semvm_slab_open.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint8,
        ]
        lib.semvm_slab_open.restype = ctypes.c_void_p
        lib.semvm_slab_close.argtypes = [ctypes.c_void_p]
        lib.semvm_slab_close.restype = None
        lib.semvm_slab_prefetch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.semvm_slab_prefetch.restype = None
        lib.semvm_slab_read_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.semvm_slab_read_batch.restype = ctypes.c_int32
        lib.semvm_slab_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(CSlabStats)]
        lib.semvm_slab_stats.restype = ctypes.c_int32

        # Rust Native Zero-Copy Unified-Memory Arena (`preadv` -> MTLBuffer!)
        lib.semvm_arena_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.semvm_arena_create.restype = ctypes.c_void_p
        lib.semvm_arena_free.argtypes = [ctypes.c_void_p]
        lib.semvm_arena_free.restype = None
        lib.semvm_arena_register_layer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.semvm_arena_register_layer.restype = ctypes.c_int32
        lib.semvm_arena_prefetch_cold.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.semvm_arena_prefetch_cold.restype = None
        lib.semvm_arena_is_resident.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.semvm_arena_is_resident.restype = ctypes.c_uint8
        lib.semvm_arena_resolve_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.semvm_arena_resolve_batch.restype = ctypes.c_int32
        lib.semvm_arena_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(CArenaStats)]
        lib.semvm_arena_stats.restype = ctypes.c_int32

    def build_trie(self, tokenizer) -> tuple[int, int, int]:
        vocab_size = getattr(tokenizer, "vocab_size", len(tokenizer))
        eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
        im_end = (
            tokenizer.convert_tokens_to_ids("<|im_end|>")
            if hasattr(tokenizer, "convert_tokens_to_ids")
            else None
        )
        if isinstance(im_end, int) and im_end >= 0:
            eos_id = im_end
        vocab_size = max(vocab_size, len(tokenizer), eos_id + 1)

        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
        special_ids.add(eos_id)

        blob_parts: list[bytes] = []
        offsets = (ctypes.c_uint32 * (vocab_size + 1))()
        cur = 0
        for tid in range(vocab_size):
            offsets[tid] = cur
            if tid in special_ids:
                b = b""
            else:
                try:
                    s = tokenizer.decode([tid], skip_special_tokens=False)
                    b = b"" if ("\ufffd" in s or not s.isascii()) else s.encode("ascii")
                except Exception:
                    b = b""
            blob_parts.append(b)
            cur += len(b)
        offsets[vocab_size] = cur
        blob = b"".join(blob_parts)
        trie_ptr = self.lib.semvm_trie_create(vocab_size, eos_id, blob, len(blob), offsets)
        if not trie_ptr:
            raise RuntimeError("semvm_trie_create failed")
        return trie_ptr, vocab_size, eos_id

    def verify_sql_static(self, schema_spec: str, sql: str) -> bool:
        sb = schema_spec.encode("utf-8")
        sp = self.lib.semvm_sql_schema_create(sb, len(sb))
        if not sp:
            raise ValueError("Invalid SQL schema spec")
        try:
            cb = sql.encode("utf-8")
            return self.lib.semvm_sql_verify_static(sp, cb, len(cb)) == 1
        finally:
            self.lib.semvm_sql_schema_free(sp)


class NativeSlabReader:
    """High-level RAII wrapper over Rust `SlabReader` (multi-threaded async NVMe pread)."""

    def __init__(
        self,
        native: SemVMNative,
        slab_path: str | pathlib.Path,
        num_layers: int,
        num_experts: int,
        record_bytes: int,
        record_stride: int,
        num_threads: int = 4,
        max_prefetch_slots: int = 32,
        use_nocache: bool = False,
    ):
        self.native = native
        self.record_bytes = record_bytes
        self.record_stride = record_stride
        pb = str(slab_path).encode("utf-8")
        self._ptr = native.lib.semvm_slab_open(
            pb,
            len(pb),
            num_layers,
            num_experts,
            record_bytes,
            record_stride,
            num_threads,
            max_prefetch_slots,
            1 if use_nocache else 0,
        )
        if not self._ptr:
            raise RuntimeError(f"Failed to open slab file: {slab_path}")

    def prefetch(self, layer: int, expert_ids: list[int] | np.ndarray) -> None:
        if not self._ptr or len(expert_ids) == 0:
            return
        arr = np.ascontiguousarray(expert_ids, dtype=np.uint32)
        self.native.lib.semvm_slab_prefetch(
            self._ptr,
            layer,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(arr),
        )

    def read_batch_into(
        self, layer: int, expert_ids: list[int] | np.ndarray, dst: np.ndarray
    ) -> None:
        if not self._ptr or len(expert_ids) == 0:
            return
        arr = np.ascontiguousarray(expert_ids, dtype=np.uint32)
        rc = self.native.lib.semvm_slab_read_batch(
            self._ptr,
            layer,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            len(arr),
            dst.ctypes.data_as(ctypes.c_void_p),
            dst.nbytes,
        )
        if rc != 0:
            raise RuntimeError(f"semvm_slab_read_batch failed with code {rc}")

    def stats(self) -> SlabStats:
        st = CSlabStats()
        if self._ptr:
            self.native.lib.semvm_slab_stats(self._ptr, ctypes.byref(st))
        return SlabStats(
            bytes_read=int(st.bytes_read),
            prefetch_hits=int(st.prefetch_hits),
            sync_reads=int(st.sync_reads),
            total_io_us=int(st.total_io_us),
        )

    def close(self) -> None:
        if self._ptr:
            self.native.lib.semvm_slab_close(self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        self.close()


class NativeZeroCopyArena:
    """
    RAII wrapper over Rust `ZeroCopyArena` (`preadv` directly into pre-allocated MLX MTLBuffers!).
    Eliminates Python LRU dicts, NumPy copies, and `mx.stack` GPU copies from Beyond-RAM streaming.
    """

    def __init__(
        self,
        slab_reader: NativeSlabReader,
        num_layers: int,
        num_experts: int,
        capacity: int,
    ):
        self.slab_reader = slab_reader
        self.native = slab_reader.native
        self.capacity = capacity
        self._ptr = self.native.lib.semvm_arena_create(
            slab_reader._ptr, num_layers, num_experts, capacity
        )
        if not self._ptr:
            raise RuntimeError("semvm_arena_create failed")

    def register_layer(
        self,
        layer: int,
        base_ptrs: list[int],
        part_bytes: list[int],
        slab_offsets: list[int],
    ) -> None:
        assert len(base_ptrs) == 9 and len(part_bytes) == 9 and len(slab_offsets) == 9
        b_arr = (ctypes.c_size_t * 9)(*base_ptrs)
        l_arr = (ctypes.c_size_t * 9)(*part_bytes)
        o_arr = (ctypes.c_size_t * 9)(*slab_offsets)
        rc = self.native.lib.semvm_arena_register_layer(self._ptr, layer, b_arr, l_arr, o_arr)
        if rc != 0:
            raise RuntimeError(f"semvm_arena_register_layer({layer}) failed: {rc}")

    def prefetch_cold(self, layer: int, pred_ids: np.ndarray) -> None:
        if not self._ptr or pred_ids.size == 0:
            return
        arr = np.ascontiguousarray(pred_ids, dtype=np.uint32)
        self.native.lib.semvm_arena_prefetch_cold(
            self._ptr,
            layer,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            arr.size,
        )

    def is_resident(self, layer: int, eid: int) -> bool:
        return bool(self.native.lib.semvm_arena_is_resident(self._ptr, layer, eid))

    def resolve_batch(
        self, layer: int, expert_ids_u32: np.ndarray, out_slots_u32: np.ndarray
    ) -> None:
        rc = self.native.lib.semvm_arena_resolve_batch(
            self._ptr,
            layer,
            expert_ids_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            expert_ids_u32.size,
            out_slots_u32.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        )
        if rc != 0:
            raise RuntimeError(f"semvm_arena_resolve_batch({layer}) failed: {rc}")

    def stats(self) -> ArenaStats:
        st = CArenaStats()
        if self._ptr:
            self.native.lib.semvm_arena_stats(self._ptr, ctypes.byref(st))
        return ArenaStats(
            total_requests=int(st.total_requests),
            cache_hits=int(st.cache_hits),
            cache_misses=int(st.cache_misses),
            prefetch_hits=int(st.prefetch_hits),
            sync_reads=int(st.sync_reads),
            bytes_read=int(st.bytes_read),
            total_io_us=int(st.total_io_us),
        )

    def close(self) -> None:
        if getattr(self, "_ptr", 0):
            self.native.lib.semvm_arena_free(self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        self.close()
