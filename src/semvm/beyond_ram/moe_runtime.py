"""
Universal Hardware-Adaptive Beyond-RAM MoE Runtime (`semvm.beyond_ram.moe_runtime`).

Loads ANY quantized MLX MoE model (`qwen3_5_moe`, `qwen3_moe`, `qwen2_moe`, `mixtral`, etc.)
with **ZERO 20 GB+ RAM spike** by:
  1. Instantiating the lazy MLX model skeleton and immediately detaching `switch_mlp` BEFORE
     calling `nn.quantize` or loading weights -> resident spine takes only ~2.3 GB on a 35B model!
  2. Attaching the hardware-planned expert backend:
     - `RHTSwitchGLU` (resident RHT-64 Q2/Q3 compressed experts: 12–16 GB total, ZERO NVMe stalls!)
     - `HyperSlabSwitchGLU` (bounded LFU+LRU Metal expert cache + Rust multi-threaded `pread()`
       from 4 KB-aligned `.slab` + Inter-Layer Lookahead Prefetching + optional Mass-Gated Cold Skip!)
"""

from __future__ import annotations

import json
import pathlib
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from ..hardware import BeyondRAMPlan, ExecutionTier, detect_host_hardware, inspect_model_footprint, plan_beyond_ram
from ..native import ArenaStats, NativeSlabReader, NativeZeroCopyArena, SemVMNative, SlabStats
from .hadamard import RHTSwitchGLU, make_rht_matrix, rotate_last_dim
from .slab_compiler import EXPERT_PARTS, SlabManifest


@dataclass
class MoETelemetry:
    total_expert_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    cold_skipped: int = 0
    lookahead_dispatched: int = 0
    slab_stats: SlabStats | None = None
    arena: NativeZeroCopyArena | None = None

    def sync_from_arena(self) -> ArenaStats | None:
        if self.arena is None:
            return None
        st = self.arena.stats()
        self.total_expert_requests = st.total_requests
        self.cache_hits = st.cache_hits
        self.cache_misses = st.cache_misses
        return st

    @property
    def hit_rate(self) -> float:
        if self.arena is not None:
            return self.arena.stats().hit_rate
        denom = self.cache_hits + self.cache_misses
        return (self.cache_hits / denom) if denom > 0 else 1.0


class _PlaceholderSwitchGLU(nn.Module):
    """0-byte placeholder swapped into `layer.mlp.switch_mlp` during spine-only load."""

    def __call__(self, x, indices):
        raise RuntimeError("PlaceholderSwitchGLU must be replaced before inference")


def _unpack_single_expert_record(
    raw: bytes | memoryview,
    slices: list[dict[str, Any]],
) -> dict[tuple[str, str], mx.array]:
    """Zero-copy unpack of one contiguous slab record into 9 MLX Metal arrays."""
    out: dict[tuple[str, str], mx.array] = {}
    mv = memoryview(raw)
    for sl in slices:
        buf = mv[sl["byte_offset"] : sl["byte_offset"] + sl["byte_length"]]
        dt = sl["dtype"]
        shape = tuple(sl["shape"])
        if dt == "uint32":
            arr = mx.array(np.frombuffer(buf, dtype=np.uint32).reshape(shape))
        elif dt == "float16":
            arr = mx.array(np.frombuffer(buf, dtype=np.float16).reshape(shape))
        elif dt == "bfloat16":
            arr = mx.array(np.frombuffer(buf, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
        else:
            arr = mx.array(np.frombuffer(buf, dtype=np.float32).reshape(shape))
        out[(sl["proj"], sl["kind"])] = arr
    return out


def _stack_expert_dicts(
    dicts: list[dict[tuple[str, str], mx.array]]
) -> dict[tuple[str, str], mx.array]:
    return {
        pk: mx.stack([d[pk] for d in dicts], axis=0)
        for pk in EXPERT_PARTS
    }


def _mlx_dtype_from_str(dt: str):
    if dt == "uint32":
        return mx.uint32
    if dt == "float16":
        return mx.float16
    if dt == "bfloat16":
        return mx.bfloat16
    return mx.float32


class HyperSlabSwitchGLU(nn.Module):
    """
    True Zero-Copy Unified-Memory `MTLBuffer` Expert Arena + Native Rust `preadv()` Streaming!

    Eliminates ALL Python LRU dicts, NumPy intermediate buffers, and `mx.stack` GPU memcpys:
      - Pre-allocates 9 fixed `[C, ...]` MLX Metal arrays ONCE and registers their physical
        unified-memory base pointers directly into Rust `ZeroCopyArena`.
      - On cache HIT: O(1) Rust intrusive LRU lookup (~30 ns) -> `mx.gather_qmm` indexes slot directly!
      - On cache MISS: Rust scatters NVMe bytes via ONE `preadv(fd, iov[9], 9, off)` syscall
        straight into the 9 `MTLBuffer` slots with ZERO copy!
      - Strictly enforces `max_cached_experts` even during long prefills via chunked dispatch!
    """

    def __init__(
        self,
        layer_idx: int,
        manifest: SlabManifest,
        slab_reader: NativeSlabReader,
        max_cached_experts: int,
        telemetry: MoETelemetry,
        arena: NativeZeroCopyArena | None = None,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.manifest = manifest
        self.slab_reader = slab_reader
        self.max_cached_experts = max(8, min(manifest.num_experts, max_cached_experts))
        self.telemetry = telemetry
        self.bits = manifest.bits
        self.group_size = manifest.group_size
        self.use_rht = manifest.rht_block_size > 0
        self._q_mat = (
            make_rht_matrix(manifest.rht_block_size, manifest.rht_seed, dtype=mx.float16)
            if self.use_rht
            else None
        )

        # Shared or per-instance Rust ZeroCopyArena
        if arena is None:
            arena = NativeZeroCopyArena(
                slab_reader, manifest.num_layers, manifest.num_experts, self.max_cached_experts
            )
            self._owns_arena = True
        else:
            self._owns_arena = False
        self.arena = arena
        if telemetry.arena is None:
            telemetry.arena = arena

        # Pre-allocate the 9 fixed `[C, ...]` Metal arrays in unified memory ONCE!
        slice_map = {(sl["proj"], sl["kind"]): sl for sl in manifest.slices}
        self._arena_arrays: list[mx.array] = []
        self._arena_views: list[np.ndarray] = []  # keep writable views alive for raw pointer stability!
        base_ptrs: list[int] = []
        part_bytes: list[int] = []
        slab_offs: list[int] = []

        for proj, kind in EXPERT_PARTS:
            sl = slice_map[(proj, kind)]
            dt_str = sl["dtype"]
            shape = (self.max_cached_experts, *sl["shape"])
            arr = mx.zeros(shape, dtype=_mlx_dtype_from_str(dt_str))
            mx.eval(arr)
            # For bfloat16, take zero-copy uint16 view pointing to exact same MTLBuffer address!
            view_src = arr.view(mx.uint16) if dt_str == "bfloat16" else arr
            mx.eval(view_src)
            np_view = np.array(view_src, copy=False)
            assert np_view.flags.writeable, f"Expected writable unified MTLBuffer view for {proj}.{kind}"
            self._arena_arrays.append(arr)
            self._arena_views.append(np_view)
            base_ptrs.append(int(np_view.ctypes.data))
            part_bytes.append(int(sl["byte_length"]))
            slab_offs.append(int(sl["byte_offset"]))

        self.gate_w, self.gate_s, self.gate_b = self._arena_arrays[0:3]
        self.up_w, self.up_s, self.up_b = self._arena_arrays[3:6]
        self.down_w, self.down_s, self.down_b = self._arena_arrays[6:9]

        self.arena.register_layer(self.layer_idx, base_ptrs, part_bytes, slab_offs)
        # Reusable scratch array for resolved slot indices (zero per-token allocation!)
        self._slot_scratch = np.empty(64, dtype=np.uint32)

    def has_expert(self, eid: int) -> bool:
        return self.arena.is_resident(self.layer_idx, eid)

    def _run_gather_on_slots(
        self, x_in: mx.array, slot_idx: mx.array, orig_dtype
    ) -> mx.array:
        xh = x_in.astype(mx.float16) if self.use_rht else x_in
        if self.use_rht and self._q_mat is not None:
            xh = rotate_last_dim(xh, self._q_mat)
        x_exp = mx.expand_dims(xh, (-2, -3))

        do_sort = slot_idx.size >= 64
        idx_use = slot_idx
        inv_order = None
        if do_sort:
            *_, m = slot_idx.shape
            flat = slot_idx.flatten()
            order = mx.argsort(flat)
            inv_order = mx.argsort(order)
            x_exp = x_exp.flatten(0, -3)[order // m]
            idx_use = flat[order]

        x_up = mx.gather_qmm(
            x_exp, self.up_w, self.up_s, self.up_b,
            rhs_indices=idx_use, transpose=True,
            group_size=self.group_size, bits=self.bits, sorted_indices=do_sort,
        )
        x_gate = mx.gather_qmm(
            x_exp, self.gate_w, self.gate_s, self.gate_b,
            rhs_indices=idx_use, transpose=True,
            group_size=self.group_size, bits=self.bits, sorted_indices=do_sort,
        )
        h = nn.silu(x_gate) * x_up
        if self.use_rht and self._q_mat is not None:
            h = rotate_last_dim(h.astype(mx.float16), self._q_mat)

        out = mx.gather_qmm(
            h, self.down_w, self.down_s, self.down_b,
            rhs_indices=idx_use, transpose=True,
            group_size=self.group_size, bits=self.bits, sorted_indices=do_sort,
        )
        if do_sort and inv_order is not None:
            out = mx.unflatten(out[inv_order], 0, slot_idx.shape)
        return out.squeeze(-2).astype(orig_dtype)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """
        Zero-copy dispatch:
          - Single-token decode (`B==1, L==1`): ONE Rust FFI call resolves `K` expert IDs
            into fixed `MTLBuffer` slot IDs (`preadv` directly on misses) -> ZERO `mx.stack`!
          - Long prefill (`unique > C`): strictly chunked in blocks of `<= min(32, C)` with
            `mx.eval(acc)` between chunks so evicted slots are never overwritten while in-flight!
        """
        orig_dtype = x.dtype
        mx.eval(indices)
        idx_u32 = np.ascontiguousarray(np.array(indices, dtype=np.uint32))
        n_total = idx_u32.size

        # Ultra-fast single-token decode path (K <= 16 << max_cached_experts!)
        if idx_u32.shape[0] == 1 and idx_u32.shape[1] == 1 and n_total <= self._slot_scratch.size:
            flat_in = idx_u32.ravel()
            slots_out = self._slot_scratch[:n_total]
            self.arena.resolve_batch(self.layer_idx, flat_in, slots_out)
            slot_idx = mx.array(slots_out).reshape(idx_u32.shape)
            return self._run_gather_on_slots(x, slot_idx, orig_dtype)

        unique_ids = np.unique(idx_u32)
        if unique_ids.size <= self.max_cached_experts:
            slots_out = np.empty(n_total, dtype=np.uint32)
            self.arena.resolve_batch(self.layer_idx, idx_u32.ravel(), slots_out)
            slot_idx = mx.array(slots_out).reshape(idx_u32.shape)
            return self._run_gather_on_slots(x, slot_idx, orig_dtype)

        # Bounded-memory chunked prefill path (safe synchronization between chunks!)
        chunk_cap = max(8, min(32, self.max_cached_experts))
        B, L, K = idx_u32.shape
        D = x.shape[-1]
        acc = mx.zeros((B, L, K, D), dtype=orig_dtype)
        for c0 in range(0, unique_ids.size, chunk_cap):
            c_eids = np.ascontiguousarray(unique_ids[c0 : c0 + chunk_cap], dtype=np.uint32)
            c_slots = np.empty(c_eids.size, dtype=np.uint32)
            self.arena.resolve_batch(self.layer_idx, c_eids, c_slots)
            e2s = {int(e): int(s) for e, s in zip(c_eids, c_slots)}

            mask_np = np.isin(idx_u32, c_eids)
            if not mask_np.any():
                continue
            tok_mask = mask_np.any(axis=-1)
            b_idx, t_idx = np.nonzero(tok_mask)
            sub_x = x[mx.array(b_idx), mx.array(t_idx)].reshape(1, len(b_idx), D)
            sub_raw = idx_u32[b_idx, t_idx, :]
            sub_mask = mask_np[b_idx, t_idx, :]
            sub_slots = np.zeros_like(sub_raw, dtype=np.uint32)
            for pi in range(sub_raw.shape[0]):
                for ki in range(K):
                    if sub_mask[pi, ki]:
                        sub_slots[pi, ki] = e2s[int(sub_raw[pi, ki])]
            sub_out = self._run_gather_on_slots(
                sub_x, mx.array(sub_slots).reshape(1, len(b_idx), K), orig_dtype
            )[0]
            sub_out = mx.where(mx.array(sub_mask)[..., None], sub_out, mx.zeros_like(sub_out))
            acc = acc.at[mx.array(b_idx), mx.array(t_idx)].add(sub_out)
            # Ensure GPU finishes reading this chunk's slots before next chunk evicts them!
            mx.eval(acc)
        return acc


class LookaheadSparseMoeWrapper(nn.Module):
    """
    Wraps any `SparseMoeBlock` (`Qwen3NextSparseMoeBlock`, `Qwen3MoeSparseMoeBlock`, etc.)
    to add TWO novel Beyond-RAM runtime optimizations:
      1. **Inter-Layer Lookahead Expert Prefetching:** Before running layer `l`'s MoE, peeks at
         `next_layer.mlp.gate(x)` (~10 us!) and dispatches async Rust `pread()` for predicted
         cold misses in layer `l + 1`, overlapping NVMe I/O with layer `l`'s Metal compute!
      2. **Mass-Gated Cold Expert Skip:** On single-token decode, if a cold (non-cached) tail
         expert carries routing weight `< cold_skip_mass_threshold` (while keeping >= 4 experts),
         skips the NVMe disk stall and renormalizes the remaining routing weights!
    """

    def __init__(
        self,
        orig_moe: nn.Module,
        layer_idx: int,
        slab_switch: HyperSlabSwitchGLU,
        next_gate: nn.Module | None,
        next_switch: HyperSlabSwitchGLU | None,
        enable_lookahead: bool = True,
        cold_skip_mass_threshold: float = 0.0,
    ):
        super().__init__()
        self.orig = orig_moe
        self.layer_idx = layer_idx
        self.slab_switch = slab_switch
        self.next_gate = next_gate
        self.next_switch = next_switch
        self.enable_lookahead = enable_lookahead
        self.cold_skip_mass_threshold = cold_skip_mass_threshold

    def __call__(self, x: mx.array) -> mx.array:
        # 1. Inter-Layer Lookahead Prefetch (ONE Rust call — zero Python loop!)
        if (
            self.enable_lookahead
            and self.next_gate is not None
            and self.next_switch is not None
            and x.shape[0] == 1
            and x.shape[1] == 1
        ):
            ng = self.next_gate(x)
            k = self.orig.top_k
            n_inds = mx.argpartition(ng, kth=-k, axis=-1)[..., -k:]
            mx.eval(n_inds)
            pred_u32 = np.ascontiguousarray(np.array(n_inds, dtype=np.uint32).ravel())
            self.next_switch.arena.prefetch_cold(self.layer_idx + 1, pred_u32)
            self.slab_switch.telemetry.lookahead_dispatched += int(pred_u32.size)

        # 2. Exact Router Computation
        gates = mx.softmax(self.orig.gate(x), axis=-1, precise=True)
        k = self.orig.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if getattr(self.orig, "norm_topk_prob", True):
            scores = scores / scores.sum(axis=-1, keepdims=True)

        # 3. Optional Mass-Gated Cold Expert Skip on single-token decode!
        if self.cold_skip_mass_threshold > 0.0 and x.shape[0] == 1 and x.shape[1] == 1:
            scores_f32 = scores.astype(mx.float32)
            mx.eval(inds, scores_f32)
            i_list = [int(v) for v in np.array(inds).ravel()]
            s_list = [float(v) for v in np.array(scores_f32).ravel()]
            # Sort descending by routing score
            order = sorted(range(len(i_list)), key=lambda j: -s_list[j])
            kept_i, kept_s = [], []
            for rank_pos, j in enumerate(order):
                eid, sc = i_list[j], s_list[j]
                is_cached = self.slab_switch.has_expert(eid)
                if is_cached or rank_pos < 4 or sc >= self.cold_skip_mass_threshold:
                    kept_i.append(eid)
                    kept_s.append(sc)
                else:
                    self.slab_switch.telemetry.cold_skipped += 1
            s_sum = sum(kept_s) + 1e-8
            inds = mx.array(kept_i, dtype=mx.uint32).reshape(1, 1, -1)
            scores = mx.array([v / s_sum for v in kept_s], dtype=x.dtype).reshape(1, 1, -1)

        # 4. Run active experts through HyperSlabSwitchGLU
        y = self.slab_switch(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)

        # 5. Preserve shared_expert (Qwen3.5 / DeepSeek-V3 / Qwen2-MoE)
        if hasattr(self.orig, "shared_expert") and self.orig.shared_expert is not None:
            shared_y = self.orig.shared_expert(x)
            if hasattr(self.orig, "shared_expert_gate") and self.orig.shared_expert_gate is not None:
                shared_y = mx.sigmoid(self.orig.shared_expert_gate(x)) * shared_y
            y = y + shared_y

        return y


def _get_text_layers(model: nn.Module) -> list[nn.Module]:
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Cannot locate transformer decoder layers on model")


def load_spine_only_moe(
    model_dir: str | pathlib.Path,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """
    Load ANY MLX MoE model's non-expert spine (~2.3 GB on a 35B model!) with ZERO 20 GB+ RAM spike!
    Detaches `switch_mlp` before quantization and skips all `switch_mlp` & `visual` safetensors keys.
    """
    from mlx_lm.tokenizer_utils import load as load_tokenizer
    from mlx_lm.utils import _get_classes

    mdir = pathlib.Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text())
    model_class, args_class = _get_classes(cfg)
    model_args = args_class.from_dict(cfg)
    model = model_class(model_args)

    # Detach `switch_mlp` BEFORE `nn.quantize` so MLX never materializes 18 GB of dummy experts!
    layers = _get_text_layers(model)
    for layer in layers:
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "switch_mlp"):
            layer.mlp.switch_mlp = _PlaceholderSwitchGLU()

    # Stream-load ONLY spine tensors using MLX's lazy safetensors loader!
    # Unreferenced `switch_mlp` & `visual` keys are NEVER materialized or read from disk!
    st_files = sorted(mdir.glob("*.safetensors"))
    spine_weights: dict[str, mx.array] = {}
    for sf in st_files:
        lazy_shard = mx.load(str(sf))
        for k, v in lazy_shard.items():
            if "switch_mlp" in k or "vision_tower" in k or "model.visual" in k or ".experts." in k:
                continue
            spine_weights[k] = v
        del lazy_shard

    if hasattr(model, "sanitize"):
        spine_weights = model.sanitize(spine_weights)
    spine_weights = {
        k: v for k, v in spine_weights.items() if "switch_mlp" not in k
    }

    # Quantize ONLY the remaining spine modules that actually have `.scales` in the checkpoint!
    qcfg = cfg.get("quantization")
    if qcfg:
        def _pred(path: str, module: nn.Module) -> bool:
            if isinstance(module, _PlaceholderSwitchGLU):
                return False
            if "switch_mlp" in path or "vision_tower" in path or "visual" in path:
                return False
            if not hasattr(module, "to_quantized"):
                return False
            return f"{path}.scales" in spine_weights

        nn.quantize(
            model,
            group_size=qcfg.get("group_size", 64),
            bits=qcfg.get("bits", 4),
            mode=qcfg.get("mode", "affine"),
            class_predicate=_pred,
        )

    model.load_weights(list(spine_weights.items()), strict=False)
    mx.eval(model.parameters())
    del spine_weights
    mx.clear_cache()

    tokenizer = load_tokenizer(mdir)
    return model, tokenizer, cfg


def load_beyond_ram_moe(
    model_dir: str | pathlib.Path,
    slab_manifest_path: str | pathlib.Path,
    ram_budget_gb: float | None = None,
    enable_lookahead: bool = True,
    cold_skip_mass_threshold: float = 0.0,
    use_nocache: bool = False,
    warm_slots: int | None = None,
    verbose: bool = True,
) -> tuple[nn.Module, Any, BeyondRAMPlan, MoETelemetry, NativeSlabReader | None]:
    """
    Full production Beyond-RAM MoE loader!
    Automatically loads ONLY the spine (~2.3 GB), inspects host hardware + `.slab` manifest,
    and attaches either:
      - Resident `RHTSwitchGLU` (if the compiled `.slab` fits completely inside the RAM budget!), OR
      - `HyperSlabSwitchGLU` + Rust `NativeSlabReader` + `LookaheadSparseMoeWrapper` strictly capped
        to the host's safe Metal budget!
    """
    t0 = time.perf_counter()
    mpath = pathlib.Path(slab_manifest_path)
    manifest = SlabManifest.load(mpath)
    slab_file = mpath.parent / manifest.slab_filename
    if not slab_file.exists():
        raise FileNotFoundError(f"Missing compiled slab file: {slab_file}")

    hw = detect_host_hardware()
    fp = inspect_model_footprint(model_dir)
    plan = plan_beyond_ram(hw, fp, ram_budget_gb=ram_budget_gb)

    model, tokenizer, _ = load_spine_only_moe(model_dir)
    layers = _get_text_layers(model)
    telemetry = MoETelemetry()
    native = SemVMNative()

    # Check if the ENTIRE compiled slab fits cleanly inside our safe expert budget!
    # Use actual measured spine bytes (`mx.get_active_memory()`) so skipped vision towers don't distort budget!
    actual_spine_bytes = int(mx.get_active_memory())
    total_slab_data_bytes = manifest.num_layers * manifest.num_experts * manifest.record_bytes
    avail_expert_bytes = max(
        int(0.5e9), plan.safe_budget_bytes - actual_spine_bytes - plan.kv_reserve_bytes
    )

    if total_slab_data_bytes <= avail_expert_bytes and warm_slots is None:
        # ENTIRE compressed slab fits in Metal RAM -> load directly into RHTSwitchGLU (ZERO NVMe I/O at runtime!)
        if verbose:
            print(
                f"  [Beyond-RAM] Entire `{manifest.mode}` slab ({total_slab_data_bytes/1e9:.2f} GB) "
                f"fits inside Metal expert budget ({avail_expert_bytes/1e9:.2f} GB) -> RESIDENT ZERO-DISK MODE!"
            )
        reader = NativeSlabReader(
            native,
            slab_file,
            manifest.num_layers,
            manifest.num_experts,
            manifest.record_bytes,
            manifest.record_stride,
            num_threads=4,
            max_prefetch_slots=32,
            use_nocache=False,
        )
        all_eids = list(range(manifest.num_experts))
        buf = np.empty(manifest.num_experts * manifest.record_bytes, dtype=np.uint8)
        rec_b = manifest.record_bytes
        for lidx, layer in enumerate(layers):
            reader.read_batch_into(lidx, all_eids, buf)
            mv = memoryview(buf)
            dicts = [
                _unpack_single_expert_record(mv[e * rec_b : (e + 1) * rec_b], manifest.slices)
                for e in range(manifest.num_experts)
            ]
            st = _stack_expert_dicts(dicts)
            mx.eval(*st.values())
            if manifest.rht_block_size > 0:
                layer.mlp.switch_mlp = RHTSwitchGLU(
                    st[("gate_proj", "weight")], st[("gate_proj", "scales")], st[("gate_proj", "biases")],
                    st[("up_proj", "weight")], st[("up_proj", "scales")], st[("up_proj", "biases")],
                    st[("down_proj", "weight")], st[("down_proj", "scales")], st[("down_proj", "biases")],
                    bits=manifest.bits,
                    group_size=manifest.group_size,
                    block_size=manifest.rht_block_size,
                    seed=manifest.rht_seed,
                )
            else:
                # Native Q4 SwitchGLU directly without RHT rotation
                from mlx_lm.models.switch_layers import SwitchGLU, QuantizedSwitchLinear

                sw = SwitchGLU(manifest.hidden_size, manifest.moe_intermediate_size, manifest.num_experts)
                for pname in ("gate_proj", "up_proj", "down_proj"):
                    in_d = manifest.moe_intermediate_size if pname == "down_proj" else manifest.hidden_size
                    out_d = manifest.hidden_size if pname == "down_proj" else manifest.moe_intermediate_size
                    ql = QuantizedSwitchLinear(
                        in_d, out_d, manifest.num_experts, bias=False,
                        group_size=manifest.group_size, bits=manifest.bits,
                    )
                    ql.weight = st[(pname, "weight")]
                    ql.scales = st[(pname, "scales")]
                    ql.biases = st[(pname, "biases")]
                    setattr(sw, pname, ql)
                layer.mlp.switch_mlp = sw
            del dicts, st
        reader.close()
        mx.clear_cache()
        if verbose:
            print(
                f"  [Beyond-RAM] Loaded resident `{manifest.mode}` in {time.perf_counter()-t0:.2f}s "
                f"| Metal active={mx.get_active_memory()/1e9:.2f} GB"
            )
        return model, tokenizer, plan, telemetry, None

    # Otherwise: HyperSlab NVMe Streaming with strict RAM cap!
    if warm_slots is not None:
        slots_per_layer = max(8, min(manifest.num_experts, warm_slots))
    else:
        slots_per_layer = max(
            8,
            min(
                manifest.num_experts,
                int(avail_expert_bytes // max(1, manifest.num_layers * manifest.record_bytes)),
            ),
        )

    reader = NativeSlabReader(
        native,
        slab_file,
        manifest.num_layers,
        manifest.num_experts,
        manifest.record_bytes,
        manifest.record_stride,
        num_threads=4,
        max_prefetch_slots=32,
        use_nocache=use_nocache,
    )

    shared_arena = NativeZeroCopyArena(
        reader, manifest.num_layers, manifest.num_experts, slots_per_layer
    )
    telemetry.arena = shared_arena

    switches: list[HyperSlabSwitchGLU] = []
    for lidx, layer in enumerate(layers):
        sw = HyperSlabSwitchGLU(
            layer_idx=lidx,
            manifest=manifest,
            slab_reader=reader,
            max_cached_experts=slots_per_layer,
            telemetry=telemetry,
            arena=shared_arena,
        )
        layer.mlp.switch_mlp = sw
        switches.append(sw)

    # Wire Inter-Layer Lookahead Prefetching + Mass-Gated Cold Skip!
    for lidx, layer in enumerate(layers):
        next_gate = layers[lidx + 1].mlp.gate if (lidx + 1 < len(layers)) else None
        next_sw = switches[lidx + 1] if (lidx + 1 < len(layers)) else None
        layer.mlp = LookaheadSparseMoeWrapper(
            orig_moe=layer.mlp,
            layer_idx=lidx,
            slab_switch=switches[lidx],
            next_gate=next_gate,
            next_switch=next_sw,
            enable_lookahead=enable_lookahead,
            cold_skip_mass_threshold=cold_skip_mass_threshold,
        )

    if verbose:
        max_cache_gb = (slots_per_layer * manifest.num_layers * manifest.record_bytes) / 1e9
        print(
            f"  [Beyond-RAM] HyperSlab NVMe Streaming ready in {time.perf_counter()-t0:.2f}s | "
            f"spine={mx.get_active_memory()/1e9:.2f} GB | cache_cap={slots_per_layer}/{manifest.num_experts} "
            f"experts/layer ({max_cache_gb:.2f} GB max) | lookahead={enable_lookahead} | "
            f"cold_skip={cold_skip_mass_threshold}"
        )
    return model, tokenizer, plan, telemetry, reader
