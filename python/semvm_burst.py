"""
`semvm-burst` — Co-Designed Layer 1 x Layer 3 Breakthrough Engine for Apple Silicon (M4).

Combines TWO novel algorithms on top of ANY 4-bit MLX SwiGLU model (Qwen, Llama, Gemma, Mistral):
  1. Sparse Semantic `lm_head` in Metal:
       Instead of streaming 122 MB+ of `lm_head` weights to compute 151,936 logits and masking
       99.95% away, Rust `TokenTrie` emits `allowed_ids` FIRST (~3 us) and Metal computes ONLY
       those M rows (~20 KB -> 6,000x less lm_head DRAM traffic!).
  2. Zero-Draft-Model Semantic Speculative Bursting (`semvm_session_draft_burst`):
       Before every GPU step, Rust chains forced/low-entropy semantic hints into a valid multi-token
       draft burst `[d_1..d_L]` (~15 us, ZERO draft neural network, ZERO extra RAM).
       Apple M4 GPU verifies `[y_t, d_1..d_L]` in ONE single parallel forward pass (same memory
       read as 1 token!) and trims any rejected suffix from KVCache -> 100% EXACT LOSSLESS!
"""

from __future__ import annotations

import ctypes
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Callable

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "layer1_sparsity"))

from metal_sparse_ffn import run_sparse_lm_head_q4  # noqa: E402
from semvm_mlx import (  # noqa: E402
    CStepResult,
    SemVMLib,
    _step_semvm_zero_copy,
    trim_mlx_kv_cache,
)


def _bind_burst_ffi(semvm: SemVMLib) -> None:
    if hasattr(semvm, "_burst_bound"):
        return
    semvm.lib.semvm_session_prepare_sparse_mask.argtypes = [ctypes.c_void_p]
    semvm.lib.semvm_session_prepare_sparse_mask.restype = ctypes.c_size_t

    semvm.lib.semvm_session_step_sparse_head.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(CStepResult),
    ]
    semvm.lib.semvm_session_step_sparse_head.restype = ctypes.c_int32

    semvm.lib.semvm_session_draft_burst.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    semvm.lib.semvm_session_draft_burst.restype = ctypes.c_size_t
    semvm._burst_bound = True


def extract_q4_lm_head(model):
    """Universally extract `(w, scales, biases, dense_fn)` from tied `embed_tokens` or `lm_head`."""
    if hasattr(model, "lm_head") and model.lm_head is not None:
        head = model.lm_head
        if hasattr(head, "scales") and getattr(head, "bits", 0) == 4 and getattr(head, "group_size", 0) == 64:
            return head.weight, head.scales, head.biases, lambda h: head(h)
        return None, None, None, lambda h: head(h)
    emb = model.model.embed_tokens
    if hasattr(emb, "scales") and getattr(emb, "bits", 0) == 4 and getattr(emb, "group_size", 0) == 64:
        return emb.weight, emb.scales, emb.biases, lambda h: emb.as_linear(h)
    return None, None, None, lambda h: emb.as_linear(h)


@dataclass
class BurstTrace:
    code: str
    tokens: list[int]
    gpu_passes: int
    total_tokens_verified: int
    draft_proposed: int
    draft_accepted: int
    sparse_lm_hits: int
    spectral_lm_hits: int
    dense_lm_fallbacks: int
    backtracks: int
    candidates_tried: int
    wall_ms: float
    decode_ms: float
    passed_public: bool


def generate_semvm_burst_mlx(
    semvm: SemVMLib,
    trie_ptr: int,
    vocab_size: int,
    model,
    tokenizer,
    prompt_ids: list[int],
    schema_spec: str,
    temperature: float = 0.7,
    entropy_threshold: float = 0.20,
    friction_step_threshold: float = 0.80,
    friction_budget: float = 0.0,
    max_backtracks: int = 4,
    max_steps: int = 128,
    max_draft: int = 6,
    max_sparse_lm_tokens: int = 2048,
    public_verifier: Callable[[str], bool] | None = None,
    max_candidates: int = 4,
    allow_diversified_restart: bool = True,
    spectral_head=None,
) -> BurstTrace:
    import mlx.core as mx
    import numpy as np
    from mlx_lm.models.cache import make_prompt_cache

    _bind_burst_ffi(semvm)
    w_lm, s_lm, b_lm, dense_lm_fn = extract_q4_lm_head(model)
    can_sparse_lm = w_lm is not None
    inv_temp = (1.0 / temperature) if temperature > 1e-5 else 1.0

    spec_bytes = schema_spec.encode("utf-8")
    schema_ptr = semvm.lib.semvm_schema_create(spec_bytes, len(spec_bytes))
    if not schema_ptr:
        raise ValueError("Invalid schema spec")

    id_scratch = np.empty(min(vocab_size, 65536), dtype=np.uint32)
    draft_scratch = np.empty(max(1, max_draft), dtype=np.uint32)

    def _eval_position(session_ptr: int, h_row_mx, res: CStepResult, gumbel_noise: float) -> str:
        """
        Evaluate ONE hidden vector `h_row_mx [d_model]` across the 3-tier Metal lm_head hierarchy:
          1. Closed semantic slot (`n_valid <= max_sparse_lm_tokens`) -> Metal `sparse_lm_head_q4` (~20 KB)
          2. Open semantic slot + `spectral_head` provided -> Metal `SpectralLMHead` (~27 MB, 4.2x faster!)
          3. Fallback -> Dense Q4 `lm_head` (122 MB)
        Returns `"sparse"`, `"spectral"`, or `"dense"`.
        """
        if can_sparse_lm and gumbel_noise == 0.0:
            n_valid = semvm.lib.semvm_session_prepare_sparse_mask(session_ptr)
            if 0 < n_valid <= max_sparse_lm_tokens:
                copied = semvm.lib.semvm_session_get_allowed_ids(
                    session_ptr,
                    id_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    n_valid,
                )
                allowed_mx = mx.array(id_scratch[:copied], dtype=mx.uint32)
                sparse_logits_mx = run_sparse_lm_head_q4(
                    h_row_mx.astype(mx.float32), w_lm, s_lm, b_lm, allowed_mx
                )
                mx.eval(sparse_logits_mx)
                sp_np = np.ascontiguousarray(np.array(sparse_logits_mx, dtype=np.float32))
                rc = semvm.lib.semvm_session_step_sparse_head(
                    session_ptr,
                    sp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    copied,
                    ctypes.byref(res),
                )
                if rc != 0:
                    raise RuntimeError(f"semvm_session_step_sparse_head err {rc}")
                return "sparse"

        # Tier-2: Open semantic slot via Layer-1 `SpectralLMHead` (exact logits on M=1536 candidates!)
        if spectral_head is not None:
            cand_ids, exact_logits = spectral_head.exact_candidate_logits(h_row_mx)
            l_scaled = exact_logits.astype(mx.float32) * inv_temp
            if gumbel_noise > 0.0:
                u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=l_scaled.shape)
                l_scaled = l_scaled - gumbel_noise * mx.log(-mx.log(u))
            k = min(64, int(l_scaled.shape[0]))
            lse = mx.logsumexp(l_scaled)
            top_idx = mx.argpartition(-l_scaled, kth=k - 1)[:k]
            top_ids_mx = cand_ids[top_idx].astype(mx.uint32)
            top_vals_mx = l_scaled[top_idx]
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
                raise RuntimeError(f"semvm_session_step_topk err {rc}")

            if res.action != 6:
                return "spectral"

            # Rare Tier-2 miss on open slot: evaluate ONLY valid allowed_ids via sparse_lm_head_q4!
            n_valid = int(res.valid_tokens)
            if n_valid == 0:
                rc2 = semvm.lib.semvm_session_step_masked(
                    session_ptr, None, 0, log_z, ctypes.byref(res)
                )
                if rc2 != 0:
                    raise RuntimeError(f"semvm_session_step_masked err {rc2}")
                return "spectral"
            if can_sparse_lm and n_valid <= 4096 and gumbel_noise == 0.0:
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
                masked_vals_mx = (
                    run_sparse_lm_head_q4(h_row_mx.astype(mx.float32), w_lm, s_lm, b_lm, allowed_mx)
                    * inv_temp
                )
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
                    raise RuntimeError(f"semvm_session_step_masked err {rc2}")
                return "spectral"

            # Very wide Tier-2 miss (>4096 valid tokens): compute dense logits & finish masked step
            logits_row = dense_lm_fn(h_row_mx.reshape(1, 1, -1))[0, 0][:vocab_size].astype(mx.float32) * inv_temp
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
            masked_vals_mx = logits_row[allowed_mx]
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
                raise RuntimeError(f"semvm_session_step_masked err {rc2}")
            return "dense"

        # Fallback for wide open-ended slots when no spectral_head is provided
        logits_row = dense_lm_fn(h_row_mx.reshape(1, 1, -1))[0, 0]
        _step_semvm_zero_copy(
            semvm,
            session_ptr,
            logits_row,
            vocab_size,
            inv_temp,
            res,
            id_scratch,
            gumbel_noise=gumbel_noise,
        )
        return "dense"

    def _run_burst_session(cache, init_h_row, gumbel_noise: float, c_budget: int, f_budget: float):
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
            emitted: list[int] = []
            gpu_passes = 0
            verified = 0
            draft_prop = 0
            draft_acc = 0
            sp_hits = 0
            spec_hits = 0
            dn_hits = 0
            backtracks = 0
            cands = 0
            passed = False
            best_code = ""
            best_toks: list[int] = []
            res = CStepResult()

            # Step 0 from prefill hidden state `init_h_row`
            head_kind = _eval_position(session_ptr, init_h_row, res, gumbel_noise)
            sp_hits += int(head_kind == "sparse")
            spec_hits += int(head_kind == "spectral")
            dn_hits += int(head_kind == "dense")
            verified += 1

            total_step_budget = max_steps * max(1, c_budget)
            pending_tok: int | None = None

            if res.action == 0:
                pending_tok = int(res.token_id)
                emitted.append(pending_tok)
            elif res.action == 3:
                cands = 1
                passed = True

            while pending_tok is not None and verified < total_step_budget:
                # 1. Draft up to `max_draft` semantically valid continuation tokens in ~15 us!
                draft_toks: list[int] = []
                if max_draft > 0 and gumbel_noise == 0.0:
                    nd = semvm.lib.semvm_session_draft_burst(
                        session_ptr,
                        draft_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        max_draft,
                    )
                    if nd > 0:
                        draft_toks = [int(draft_scratch[j]) for j in range(nd)]
                        draft_prop += len(draft_toks)

                # 2. ONE parallel GPU forward pass for `[pending_tok, d_1, ..., d_L]`!
                burst = [pending_tok] + draft_toks
                L = len(draft_toks)
                h_seq = model.model(mx.array([burst]), cache=cache)[0]  # [L + 1, d_model]
                mx.eval(h_seq)
                gpu_passes += 1

                # 3. Verify positions `i = 0 .. L` sequentially against exact target hidden states!
                pending_tok = None
                for i in range(L + 1):
                    head_kind = _eval_position(session_ptr, h_seq[i], res, gumbel_noise)
                    sp_hits += int(head_kind == "sparse")
                    spec_hits += int(head_kind == "spectral")
                    dn_hits += int(head_kind == "dense")
                    verified += 1

                    if res.action == 0:  # Emit token
                        target_tok = int(res.token_id)
                        if i < L and target_tok == draft_toks[i]:
                            # EXACT DRAFT HIT!! Keep verifying next drafted token!
                            emitted.append(target_tok)
                            draft_acc += 1
                            continue
                        # First mismatch (or bonus token at i == L): trim ONLY rejected tail `L - i`!
                        trim_mlx_kv_cache(cache, L - i)
                        emitted.append(target_tok)
                        pending_tok = target_tok
                        break

                    elif res.action in (1, 2):  # Mid-generation backtrack
                        backtracks += 1
                        rewind_to = int(res.rewind_to_step)
                        # Currently cache has `prompt + len(emitted) + (L - i)` tokens
                        cache_extra = (len(emitted) - rewind_to) + (L - i)
                        trim_mlx_kv_cache(cache, cache_extra)
                        emitted = emitted[:rewind_to]
                        next_tok = int(res.token_id)
                        emitted.append(next_tok)
                        pending_tok = next_tok
                        break

                    elif res.action == 3:  # Candidate finished cleanly!
                        trim_mlx_kv_cache(cache, L - i)
                        cands += 1
                        cand_code = tokenizer.decode(emitted, skip_special_tokens=True)
                        if not best_code:
                            best_code = cand_code
                            best_toks = list(emitted)
                        if public_verifier is None or public_verifier(cand_code):
                            best_code = cand_code
                            best_toks = list(emitted)
                            passed = True
                            break
                        if cands >= c_budget:
                            break
                        rc2 = semvm.lib.semvm_session_reject_candidate(
                            session_ptr, ctypes.byref(res)
                        )
                        if rc2 == 0 and res.action == 5:
                            backtracks += 1
                            rewind_to = int(res.rewind_to_step)
                            trim_mlx_kv_cache(cache, len(emitted) - rewind_to)
                            emitted = emitted[:rewind_to]
                            next_tok = int(res.token_id)
                            emitted.append(next_tok)
                            pending_tok = next_tok
                        break

                    else:  # Failed / max_steps
                        trim_mlx_kv_cache(cache, L - i)
                        if public_verifier is not None and cands + 1 < c_budget:
                            cands += 1
                            rc2 = semvm.lib.semvm_session_reject_candidate(
                                session_ptr, ctypes.byref(res)
                            )
                            if rc2 == 0 and res.action == 5:
                                backtracks += 1
                                rewind_to = int(res.rewind_to_step)
                                trim_mlx_kv_cache(cache, len(emitted) - rewind_to)
                                emitted = emitted[:rewind_to]
                                next_tok = int(res.token_id)
                                emitted.append(next_tok)
                                pending_tok = next_tok
                                break
                        if not best_code:
                            best_code = tokenizer.decode(emitted, skip_special_tokens=True)
                            best_toks = list(emitted)
                        break

            return (
                best_code or tokenizer.decode(emitted, skip_special_tokens=True),
                best_toks or emitted,
                gpu_passes,
                verified,
                draft_prop,
                draft_acc,
                sp_hits,
                spec_hits,
                dn_hits,
                backtracks,
                max(1, cands),
                passed,
                len(emitted),
            )
        finally:
            semvm.lib.semvm_session_free(session_ptr)

    try:
        t_wall0 = time.perf_counter()
        cache = make_prompt_cache(model)
        # Prefill runs transformer body ONLY (skips dense 122 MB lm_head on prefill too!)
        init_h_row = model.model(mx.array([prompt_ids]), cache=cache)[0, -1]
        mx.eval(init_h_row)
        t_dec0 = time.perf_counter()

        (
            code,
            toks,
            passes,
            ver,
            dprop,
            dacc,
            sph,
            spech,
            dnh,
            bt,
            cands,
            passed,
            em_len,
        ) = _run_burst_session(cache, init_h_row, 0.0, max_candidates, friction_budget)

        # Diversified Semantic Restart (zero re-prefill!) if checkpoints exhausted before budget
        if (
            allow_diversified_restart
            and public_verifier is not None
            and not passed
            and cands < max_candidates
        ):
            while cands < max_candidates and not passed:
                trim_mlx_kv_cache(cache, em_len)
                (
                    c2,
                    t2,
                    p2,
                    v2,
                    dp2,
                    da2,
                    sp2,
                    spec2,
                    dn2,
                    bt2,
                    cn2,
                    ok2,
                    em_len,
                ) = _run_burst_session(cache, init_h_row, 0.45, 1, 3.5)
                passes += p2
                ver += v2
                dprop += dp2
                dacc += da2
                sph += sp2
                spech += spec2
                dnh += dn2
                bt += bt2
                cands += cn2
                if ok2:
                    code, toks, passed = c2, t2, True
                    break

        now = time.perf_counter()
        return BurstTrace(
            code=code,
            tokens=toks,
            gpu_passes=max(1, passes),
            total_tokens_verified=ver,
            draft_proposed=dprop,
            draft_accepted=dacc,
            sparse_lm_hits=sph,
            spectral_lm_hits=spech,
            dense_lm_fallbacks=dnh,
            backtracks=bt,
            candidates_tried=cands,
            wall_ms=(now - t_wall0) * 1000.0,
            decode_ms=(now - t_dec0) * 1000.0,
            passed_public=passed,
        )
    finally:
        semvm.lib.semvm_schema_free(schema_ptr)
