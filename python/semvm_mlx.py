"""
semvm MLX Bridge & Execution-Guided Tree Search (EGTS) Driver for Apple Silicon (M4).

Uses the Zero-Copy GPU Top-64 + `logsumexp` FFI Fast-Path:
  - Transfers only 520 bytes/token GPU->CPU on Tier-1 (~88% of steps, vs 606 KB previously!)
  - On Tier-2 (~12% of steps), gathers ONLY `logits[allowed_ids]` on GPU (never copies 151k floats!)
  - Supports KV-cache prefix rewinding on both mid-generation R_t friction and EGTS
    `reject_candidate`, plus diversified semantic fallback if checkpoints exhaust.
"""

from __future__ import annotations

import ctypes
import pathlib
import time
from dataclasses import dataclass
from typing import Callable


class CStepResult(ctypes.Structure):
    _fields_ = [
        ("action", ctypes.c_uint8),        # 0=Emit, 1=BT_DeadEnd, 2=BT_Friction, 3=Finish, 4=Fail, 5=BT_Contract, 6=NeedTier2
        ("used_tier1", ctypes.c_uint8),
        ("_pad", ctypes.c_uint16),
        ("token_id", ctypes.c_uint32),
        ("rewind_to_step", ctypes.c_uint32),
        ("valid_tokens", ctypes.c_uint32),
        ("friction_r", ctypes.c_float),
        ("entropy_h", ctypes.c_float),
        ("base_logprob", ctypes.c_float),
    ]


class SemVMLib:
    """Thin ctypes wrapper around `libsemvm_core.dylib`."""

    def __init__(self, dylib_path: pathlib.Path | None = None):
        if dylib_path is None:
            root = pathlib.Path(__file__).resolve().parent.parent
            dylib_path = root / "target" / "release" / "libsemvm_core.dylib"
        if not dylib_path.exists():
            raise FileNotFoundError(
                f"{dylib_path} not found. Run `cargo build --release` first."
            )
        self.lib = ctypes.CDLL(str(dylib_path))
        self.lib.semvm_trie_create.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.semvm_trie_create.restype = ctypes.c_void_p
        self.lib.semvm_trie_free.argtypes = [ctypes.c_void_p]

        self.lib.semvm_schema_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        self.lib.semvm_schema_create.restype = ctypes.c_void_p
        self.lib.semvm_schema_free.argtypes = [ctypes.c_void_p]

        self.lib.semvm_session_create.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        self.lib.semvm_session_create.restype = ctypes.c_void_p
        self.lib.semvm_session_step.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(CStepResult),
        ]
        self.lib.semvm_session_step.restype = ctypes.c_int32

        self.lib.semvm_session_step_topk.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.POINTER(CStepResult),
        ]
        self.lib.semvm_session_step_topk.restype = ctypes.c_int32

        self.lib.semvm_session_get_allowed_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self.lib.semvm_session_get_allowed_ids.restype = ctypes.c_size_t

        self.lib.semvm_session_step_masked.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.POINTER(CStepResult),
        ]
        self.lib.semvm_session_step_masked.restype = ctypes.c_int32

        self.lib.semvm_session_reject_candidate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CStepResult),
        ]
        self.lib.semvm_session_reject_candidate.restype = ctypes.c_int32
        self.lib.semvm_session_free.argtypes = [ctypes.c_void_p]

        self.lib.semvm_verify_static.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.lib.semvm_verify_static.restype = ctypes.c_int32

    def verify_static(self, schema_spec: str, code: str) -> bool:
        spec_b = schema_spec.encode("utf-8")
        schema_ptr = self.lib.semvm_schema_create(spec_b, len(spec_b))
        if not schema_ptr:
            raise ValueError("Invalid schema spec")
        try:
            code_b = code.encode("utf-8")
            return self.lib.semvm_verify_static(schema_ptr, code_b, len(code_b)) == 1
        finally:
            self.lib.semvm_schema_free(schema_ptr)

    def build_trie_from_hf_tokenizer(self, tokenizer) -> tuple[int, int, int]:
        """Extract exact ASCII-clean byte pieces for every token ID and build the Rust CSR TokenTrie."""
        vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
        eos_id = int(tokenizer.eos_token_id or 0)
        if hasattr(tokenizer, "eos_token_ids") and tokenizer.eos_token_ids:
            eos_id = int(next(iter(tokenizer.eos_token_ids)))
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
                    if "\ufffd" in s or not s.isascii():
                        b = b""
                    else:
                        b = s.encode("ascii")
                except Exception:
                    b = b""
            blob_parts.append(b)
            cur += len(b)
        offsets[vocab_size] = cur
        blob = b"".join(blob_parts)
        trie_ptr = self.lib.semvm_trie_create(
            vocab_size, eos_id, blob, len(blob), offsets
        )
        if not trie_ptr:
            raise RuntimeError("semvm_trie_create failed")
        return trie_ptr, vocab_size, eos_id


@dataclass
class DecodeTrace:
    code: str
    tokens: list[int]
    backtracks: int
    contract_rejects: int
    candidates_tried: int
    tier1_hits: int
    steps: int
    avg_friction: float
    wall_ms: float
    semvm_ms: float
    finished_cleanly: bool


def trim_mlx_kv_cache(cache, trim_count: int) -> None:
    """Rewind MLX KV cache in-place by `trim_count` tokens for zero-recompute backtracking."""
    if trim_count <= 0:
        return
    for layer_cache in cache:
        if hasattr(layer_cache, "trim"):
            layer_cache.trim(trim_count)
        elif hasattr(layer_cache, "offset"):
            layer_cache.offset = max(0, layer_cache.offset - trim_count)


def generate_unconstrained_mlx(
    model,
    tokenizer,
    prompt_ids: list[int],
    eos_ids: set[int],
    max_steps: int = 128,
    temperature: float = 0.0,
) -> DecodeTrace:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    t_start = time.perf_counter()
    cache = make_prompt_cache(model)
    y = mx.array([prompt_ids])
    logits = model(y, cache=cache)[:, -1, :]
    mx.eval(logits)

    emitted: list[int] = []
    finished = False
    for _ in range(max_steps):
        if temperature <= 0.0:
            tok = int(mx.argmax(logits[0]).item())
        else:
            tok = int(mx.random.categorical(logits[0] / temperature).item())
        if tok in eos_ids:
            finished = True
            break
        emitted.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[:, -1, :]
        mx.eval(logits)

    wall_ms = (time.perf_counter() - t_start) * 1000.0
    return DecodeTrace(
        code=tokenizer.decode(emitted, skip_special_tokens=True),
        tokens=emitted,
        backtracks=0,
        contract_rejects=0,
        candidates_tried=1,
        tier1_hits=0,
        steps=len(emitted),
        avg_friction=0.0,
        wall_ms=wall_ms,
        semvm_ms=0.0,
        finished_cleanly=finished,
    )


def generate_unconstrained_best_of_k_mlx(
    model,
    tokenizer,
    prompt_ids: list[int],
    eos_ids: set[int],
    public_verifier: Callable[[str], bool],
    max_candidates: int = 4,
    max_steps: int = 128,
    sample_temp: float = 0.6,
) -> DecodeTrace:
    total_wall = 0.0
    total_steps = 0
    last_trace: DecodeTrace | None = None
    for k in range(max_candidates):
        temp = 0.0 if k == 0 else sample_temp
        tr = generate_unconstrained_mlx(
            model, tokenizer, prompt_ids, eos_ids, max_steps=max_steps, temperature=temp
        )
        total_wall += tr.wall_ms
        total_steps += tr.steps
        last_trace = tr
        if public_verifier(tr.code):
            return DecodeTrace(
                code=tr.code,
                tokens=tr.tokens,
                backtracks=0,
                contract_rejects=k,
                candidates_tried=k + 1,
                tier1_hits=0,
                steps=total_steps,
                avg_friction=0.0,
                wall_ms=total_wall,
                semvm_ms=0.0,
                finished_cleanly=tr.finished_cleanly,
            )
    assert last_trace is not None
    return DecodeTrace(
        code=last_trace.code,
        tokens=last_trace.tokens,
        backtracks=0,
        contract_rejects=max_candidates,
        candidates_tried=max_candidates,
        tier1_hits=0,
        steps=total_steps,
        avg_friction=0.0,
        wall_ms=total_wall,
        semvm_ms=0.0,
        finished_cleanly=last_trace.finished_cleanly,
    )


def _step_semvm_zero_copy(
    semvm: SemVMLib,
    session_ptr: int,
    logits_row,
    vocab_size: int,
    inv_temp: float,
    res: CStepResult,
    id_scratch,
    gumbel_noise: float = 0.0,
) -> int:
    """
    Zero-Copy GPU Top-64 + Masked Gather FFI step:
      - Computes `l_scaled`, `lse`, and top-64 on GPU -> transfers only 520 bytes to Rust!
      - If Tier-2 needed (`action == 6`), gathers ONLY `l_scaled[allowed_ids]` on GPU!
    Returns Rust+GPU-gather overhead in nanoseconds.
    """
    import mlx.core as mx
    import numpy as np

    t0 = time.perf_counter_ns()
    l_scaled = logits_row[:vocab_size].astype(mx.float32) * inv_temp
    if gumbel_noise > 0.0:
        u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=l_scaled.shape)
        l_scaled = l_scaled - gumbel_noise * mx.log(-mx.log(u))

    k = 64
    lse = mx.logsumexp(l_scaled)
    top_ids_mx = mx.argpartition(-l_scaled, kth=k - 1)[:k].astype(mx.uint32)
    top_vals_mx = l_scaled[top_ids_mx]
    mx.eval(lse, top_ids_mx, top_vals_mx)

    log_z = float(lse.item())
    top_ids_np = np.ascontiguousarray(np.array(top_ids_mx, dtype=np.uint32))
    top_vals_np = np.ascontiguousarray(np.array(top_vals_mx, dtype=np.float32))

    rc = semvm.lib.semvm_session_step_topk(
        session_ptr,
        top_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        top_vals_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        k,
        log_z,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"semvm_session_step_topk error {rc}")

    if res.action == 6:  # Tier-2 fallback: gather ONLY valid token logits on GPU!
        n_valid = int(res.valid_tokens)
        if n_valid == 0:
            rc2 = semvm.lib.semvm_session_step_masked(
                session_ptr, None, 0, log_z, ctypes.byref(res)
            )
            if rc2 != 0:
                raise RuntimeError(f"semvm_session_step_masked error {rc2}")
        else:
            if len(id_scratch) < n_valid:
                id_buf = np.empty(n_valid, dtype=np.uint32)
            else:
                id_buf = id_scratch[:n_valid]
            copied = semvm.lib.semvm_session_get_allowed_ids(
                session_ptr,
                id_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                n_valid,
            )
            allowed_mx = mx.array(id_buf[:copied], dtype=mx.uint32)
            masked_vals_mx = l_scaled[allowed_mx]
            mx.eval(masked_vals_mx)
            masked_vals_np = np.ascontiguousarray(np.array(masked_vals_mx, dtype=np.float32))
            rc2 = semvm.lib.semvm_session_step_masked(
                session_ptr,
                masked_vals_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                copied,
                log_z,
                ctypes.byref(res),
            )
            if rc2 != 0:
                raise RuntimeError(f"semvm_session_step_masked error {rc2}")

    return time.perf_counter_ns() - t0


def generate_with_semvm_mlx(
    semvm: SemVMLib,
    trie_ptr: int,
    vocab_size: int,
    model,
    tokenizer,
    prompt_ids: list[int],
    schema_spec: str,
    temperature: float = 0.7,
    entropy_threshold: float = 0.25,
    friction_step_threshold: float = 0.80,
    friction_budget: float = 3.5,
    max_backtracks: int = 4,
    max_steps: int = 128,
    public_verifier: Callable[[str], bool] | None = None,
    max_candidates: int = 1,
    allow_diversified_restart: bool = True,
) -> DecodeTrace:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache

    spec_bytes = schema_spec.encode("utf-8")
    schema_ptr = semvm.lib.semvm_schema_create(spec_bytes, len(spec_bytes))
    if not schema_ptr:
        raise ValueError("Invalid schema spec")

    inv_temp = (1.0 / temperature) if temperature > 1e-5 else 1.0
    id_scratch = np.empty(min(vocab_size, 65536), dtype=np.uint32)

    def _run_session(cache, init_logits, gumbel_noise: float, c_budget: int, f_budget: float):
        session_ptr = semvm.lib.semvm_session_create(
            schema_ptr,
            trie_ptr,
            temperature,
            entropy_threshold,
            friction_step_threshold,
            f_budget,
            max_backtracks,
            max_steps,
        )
        try:
            logits = init_logits
            emitted: list[int] = []
            backtracks = 0
            contract_rejects = 0
            candidates_tried = 0
            tier1_hits = 0
            steps = 0
            total_budget_steps = max_steps * max(1, c_budget)
            friction_sum = 0.0
            semvm_ns = 0
            passed_pub = False
            best_code = ""
            best_tokens: list[int] = []
            res = CStepResult()

            while steps < total_budget_steps:
                semvm_ns += _step_semvm_zero_copy(
                    semvm,
                    session_ptr,
                    logits[0],
                    vocab_size,
                    inv_temp,
                    res,
                    id_scratch,
                    gumbel_noise=gumbel_noise,
                )
                steps += 1
                friction_sum += float(res.friction_r)

                if res.action == 0:  # Emit
                    tok = int(res.token_id)
                    emitted.append(tok)
                    if res.used_tier1:
                        tier1_hits += 1
                    logits = model(mx.array([[tok]]), cache=cache)[:, -1, :]
                    mx.eval(logits)
                elif res.action in (1, 2):  # Mid-gen backtrack
                    backtracks += 1
                    rewind_to = int(res.rewind_to_step)
                    trim_mlx_kv_cache(cache, len(emitted) - rewind_to)
                    emitted = emitted[:rewind_to]
                    next_tok = int(res.token_id)
                    emitted.append(next_tok)
                    logits = model(mx.array([[next_tok]]), cache=cache)[:, -1, :]
                    mx.eval(logits)
                elif res.action == 3:  # Completed semantically valid candidate!
                    candidates_tried += 1
                    cand_code = tokenizer.decode(emitted, skip_special_tokens=True)
                    if not best_code:
                        best_code = cand_code
                        best_tokens = list(emitted)
                    if public_verifier is None or public_verifier(cand_code):
                        best_code = cand_code
                        best_tokens = list(emitted)
                        passed_pub = True
                        break
                    contract_rejects += 1
                    if candidates_tried >= c_budget:
                        break
                    t_r = time.perf_counter_ns()
                    rc2 = semvm.lib.semvm_session_reject_candidate(
                        session_ptr, ctypes.byref(res)
                    )
                    semvm_ns += time.perf_counter_ns() - t_r
                    if rc2 == 0 and res.action == 5:
                        backtracks += 1
                        rewind_to = int(res.rewind_to_step)
                        trim_mlx_kv_cache(cache, len(emitted) - rewind_to)
                        emitted = emitted[:rewind_to]
                        next_tok = int(res.token_id)
                        emitted.append(next_tok)
                        logits = model(mx.array([[next_tok]]), cache=cache)[:, -1, :]
                        mx.eval(logits)
                    else:
                        break
                else:
                    if public_verifier is not None and candidates_tried + 1 < c_budget:
                        candidates_tried += 1
                        contract_rejects += 1
                        t_r = time.perf_counter_ns()
                        rc2 = semvm.lib.semvm_session_reject_candidate(
                            session_ptr, ctypes.byref(res)
                        )
                        semvm_ns += time.perf_counter_ns() - t_r
                        if rc2 == 0 and res.action == 5:
                            backtracks += 1
                            rewind_to = int(res.rewind_to_step)
                            trim_mlx_kv_cache(cache, len(emitted) - rewind_to)
                            emitted = emitted[:rewind_to]
                            next_tok = int(res.token_id)
                            emitted.append(next_tok)
                            logits = model(mx.array([[next_tok]]), cache=cache)[:, -1, :]
                            mx.eval(logits)
                            continue
                    if not best_code:
                        best_code = tokenizer.decode(emitted, skip_special_tokens=True)
                        best_tokens = list(emitted)
                    break

            return (
                best_code or tokenizer.decode(emitted, skip_special_tokens=True),
                best_tokens or emitted,
                backtracks,
                contract_rejects,
                max(1, candidates_tried),
                tier1_hits,
                steps,
                friction_sum,
                semvm_ns,
                passed_pub,
                len(emitted),
            )
        finally:
            semvm.lib.semvm_session_free(session_ptr)

    try:
        t_start = time.perf_counter()
        cache = make_prompt_cache(model)
        y = mx.array([prompt_ids])
        init_logits = model(y, cache=cache)[:, -1, :]
        mx.eval(init_logits)

        code, toks, bt, crej, ctried, t1, steps, fsum, sns, passed, emitted_len = _run_session(
            cache, init_logits, gumbel_noise=0.0, c_budget=max_candidates, f_budget=friction_budget
        )

        # Diversified Semantic Fallback: if EGTS exhausted checkpoints before using its full
        # `max_candidates` budget (e.g., low entropy at step 0), rewind KV cache straight back
        # to the prompt (ZERO re-prefill!) and run Gumbel-perturbed SemVM passes!
        if (
            allow_diversified_restart
            and public_verifier is not None
            and not passed
            and ctried < max_candidates
        ):
            while ctried < max_candidates and not passed:
                trim_mlx_kv_cache(cache, emitted_len)
                rem = max_candidates - ctried
                (
                    c2,
                    t2,
                    bt2,
                    cr2,
                    ct2,
                    t1_2,
                    st2,
                    fs2,
                    sn2,
                    ok2,
                    emitted_len,
                ) = _run_session(
                    cache,
                    init_logits,
                    gumbel_noise=0.45,
                    c_budget=1,
                    f_budget=3.5,
                )
                bt += bt2
                crej += cr2
                ctried += ct2
                t1 += t1_2
                steps += st2
                fsum += fs2
                sns += sn2
                if ok2:
                    code, toks, passed = c2, t2, True
                    break

        wall_ms = (time.perf_counter() - t_start) * 1000.0
        return DecodeTrace(
            code=code,
            tokens=toks,
            backtracks=bt,
            contract_rejects=crej,
            candidates_tried=ctried,
            tier1_hits=t1,
            steps=steps,
            avg_friction=fsum / max(steps, 1),
            wall_ms=wall_ms,
            semvm_ms=sns / 1e6,
            finished_cleanly=passed,
        )
    finally:
        semvm.lib.semvm_schema_free(schema_ptr)
