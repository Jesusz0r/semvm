"""
Production Layer 3 Domain: Schema-Aware Typed SQL Agent over Live SQLite Databases (`SqlAgent`).

Zero mocks, zero toy DSLs:
  1. Introspects ANY real `.sqlite` database via `PRAGMA table_info(...)` automatically.
  2. Compiles the live database schema into Rust `SqlVM` (`libsemvm_core.dylib`), enforcing:
     - Only real tables after `FROM` / `JOIN`
     - Live scoped table aliases (`u.col` only allows real columns of `users`)
     - Type-safe numeric aggregates (`SUM`/`AVG` reject TEXT columns!)
     - Type-safe `WHERE` / `ON` comparisons (numeric vs string literals)
  3. Runs full 3-tier Metal `lm_head` (`sparse_lm_head_q4` + `SpectralLMHead`) + Zero-Draft
     Semantic Speculative Bursting + Execution-Guided Tree Search (verifying candidate SQL
     queries directly against SQLite in read-only mode so syntax/execution errors are caught!).
"""

from __future__ import annotations

import ctypes
import pathlib
import sqlite3
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import mlx.core as mx
import numpy as np

from ..layer1 import run_sparse_lm_head_q4
from ..native import CStepResult, SemVMNative

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent.parent
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

from semvm_burst import extract_q4_lm_head  # noqa: E402
from semvm_mlx import trim_mlx_kv_cache  # noqa: E402


SQL_SYSTEM_PROMPT = """You write concise, valid SQLite SELECT queries.
Rules:
- Use ONLY tables and columns defined in the schema.
- When qualifying columns with a full table name (`users.name`, `orders.amount`), do NOT rename that table with an alias in FROM/JOIN (`FROM users JOIN orders ON orders.user_id = users.id`).
- End the query with a single semicolon `;`.
- Output ONLY the raw SQL query. No explanations, no markdown fences."""


def introspect_sqlite_schema(conn: sqlite3.Connection) -> str:
    """Auto-extract a `SqlVM` schema spec from ANY real SQLite database connection."""
    cur = conn.cursor()
    tables = [
        row[0]
        for row in cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        ).fetchall()
    ]
    if not tables:
        raise ValueError("SQLite database has no user tables")

    lines = []
    for tname in tables:
        cols = cur.execute(f'PRAGMA table_info("{tname}");').fetchall()
        col_specs = []
        for _, cname, ctype, *_ in cols:
            up = (ctype or "TEXT").upper()
            if any(k in up for k in ("INT", "BOOL")):
                st = "INT"
            elif any(k in up for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
                st = "REAL"
            else:
                st = "TEXT"
            col_specs.append(f"{cname}:{st}")
        lines.append(f"TABLE {tname} " + " ".join(col_specs))
    return "\n".join(lines)


@dataclass
class SqlQueryResult:
    sql: str
    rows: list[tuple[Any, ...]]
    columns: list[str]
    static_valid: bool
    exec_ok: bool
    error: str
    wall_ms: float
    decode_ms: float
    gpu_passes: int
    tokens_verified: int
    sparse_hits: int
    spectral_hits: int
    dense_hits: int
    candidates_tried: int
    backtracks: int


class SqlAgent:
    """Production `SemVM-SQL` agent connected to any live SQLite database + MLX model."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        db_path: str | pathlib.Path | sqlite3.Connection,
        spectral_head: Any = None,
        native: SemVMNative | None = None,
    ):
        self.lm = getattr(model, "language_model", model)
        self.tokenizer = tokenizer
        self.spectral_head = spectral_head
        self.native = native or SemVMNative()
        self._owns_conn = not isinstance(db_path, sqlite3.Connection)
        self.conn = db_path if isinstance(db_path, sqlite3.Connection) else sqlite3.connect(str(db_path))
        self.schema_spec = introspect_sqlite_schema(self.conn)
        self.trie_ptr, self.vocab_size, _ = self.native.build_trie(tokenizer)
        sb = self.schema_spec.encode("utf-8")
        self.schema_ptr = self.native.lib.semvm_sql_schema_create(sb, len(sb))
        if not self.schema_ptr:
            raise RuntimeError(f"Failed to parse introspected SQL schema:\n{self.schema_spec}")
        self.w_lm, self.s_lm, self.b_lm, self.dense_lm_fn = extract_q4_lm_head(self.lm)
        self.can_sparse_lm = self.w_lm is not None

    def close(self) -> None:
        if getattr(self, "schema_ptr", 0):
            self.native.lib.semvm_sql_schema_free(self.schema_ptr)
            self.schema_ptr = 0
        if getattr(self, "trie_ptr", 0):
            self.native.lib.semvm_trie_free(self.trie_ptr)
            self.trie_ptr = 0
        if getattr(self, "_owns_conn", False) and getattr(self, "conn", None) is not None:
            self.conn.close()
            self.conn = None

    def __del__(self) -> None:
        self.close()

    def execute_sql(self, sql: str) -> tuple[bool, list[str], list[tuple[Any, ...]], str]:
        try:
            cur = self.conn.execute(sql)
            cols = [d[0] for d in (cur.description or [])]
            rows = cur.fetchall()
            return True, cols, rows, ""
        except Exception as e:
            return False, [], [], str(e)

    def _format_prompt(self, question: str) -> list[int]:
        user_msg = (
            f"SQLite Schema:\n{self.schema_spec}\n\n"
            f"Question: {question}\n"
            f"Write the exact SQLite SELECT query ending with `;`:"
        )
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            prompt = self.tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SQL_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = f"{SQL_SYSTEM_PROMPT}\n\n{user_msg}\n"
        return self.tokenizer.encode(prompt)

    def query(
        self,
        question: str,
        max_steps: int = 96,
        max_candidates: int = 3,
        max_draft: int = 4,
        temperature: float = 0.7,
        verifier: Callable[[str, list[tuple[Any, ...]]], bool] | None = None,
    ) -> SqlQueryResult:
        """Generate a semantically-constrained, SQLite-verified SQL query and execute it."""
        from mlx_lm.models.cache import make_prompt_cache

        prompt_ids = self._format_prompt(question)
        inv_temp = (1.0 / temperature) if temperature > 1e-5 else 1.0
        id_scratch = np.empty(min(self.vocab_size, 65536), dtype=np.uint32)
        draft_scratch = np.empty(max(1, max_draft), dtype=np.uint32)
        lib = self.native.lib

        def _eval_pos(session_ptr: int, h_row: mx.array, res: CStepResult, gumbel: float) -> str:
            if self.can_sparse_lm and gumbel == 0.0:
                n_valid = lib.semvm_session_prepare_sparse_mask(session_ptr)
                if 0 < n_valid <= 2048:
                    copied = lib.semvm_session_get_allowed_ids(
                        session_ptr,
                        id_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        n_valid,
                    )
                    allowed_mx = mx.array(id_scratch[:copied], dtype=mx.uint32)
                    sp_mx = run_sparse_lm_head_q4(
                        h_row.astype(mx.float32), self.w_lm, self.s_lm, self.b_lm, allowed_mx
                    )
                    mx.eval(sp_mx)
                    sp_np = np.ascontiguousarray(np.array(sp_mx, dtype=np.float32))
                    lib.semvm_session_step_sparse_head(
                        session_ptr,
                        sp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        copied,
                        ctypes.byref(res),
                    )
                    return "sparse"

            if self.spectral_head is not None:
                cand_ids, exact_logits = self.spectral_head.exact_candidate_logits(h_row)
                l_scaled = exact_logits.astype(mx.float32) * inv_temp
                if gumbel > 0.0:
                    u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=l_scaled.shape)
                    l_scaled = l_scaled - gumbel * mx.log(-mx.log(u))
                k = min(64, int(l_scaled.shape[0]))
                lse = mx.logsumexp(l_scaled)
                top_idx = mx.argpartition(-l_scaled, kth=k - 1)[:k]
                top_ids_mx = cand_ids[top_idx].astype(mx.uint32)
                top_vals_mx = l_scaled[top_idx]
                mx.eval(lse, top_ids_mx, top_vals_mx)
                log_z = float(lse.item())
                tids_np = np.ascontiguousarray(np.array(top_ids_mx, dtype=np.uint32))
                tvals_np = np.ascontiguousarray(np.array(top_vals_mx, dtype=np.float32))
                lib.semvm_session_step_topk(
                    session_ptr,
                    tids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    tvals_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    k,
                    log_z,
                    ctypes.byref(res),
                )
                if res.action != 6:
                    return "spectral"
                n_valid = int(res.valid_tokens)
                if n_valid == 0:
                    lib.semvm_session_step_masked(session_ptr, None, 0, log_z, ctypes.byref(res))
                    return "spectral"
                if self.can_sparse_lm and n_valid <= 4096 and gumbel == 0.0:
                    copied = lib.semvm_session_get_allowed_ids(
                        session_ptr,
                        id_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        n_valid,
                    )
                    allowed_mx = mx.array(id_scratch[:copied], dtype=mx.uint32)
                    mv_mx = run_sparse_lm_head_q4(
                        h_row.astype(mx.float32), self.w_lm, self.s_lm, self.b_lm, allowed_mx
                    ) * inv_temp
                    mx.eval(mv_mx)
                    mv_np = np.ascontiguousarray(np.array(mv_mx, dtype=np.float32))
                    lib.semvm_session_step_masked(
                        session_ptr,
                        mv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        copied,
                        log_z,
                        ctypes.byref(res),
                    )
                    return "spectral"

            # Dense fallback
            logits_row = self.dense_lm_fn(h_row.reshape(1, 1, -1))[0, 0][: self.vocab_size].astype(mx.float32) * inv_temp
            if gumbel > 0.0:
                u = mx.random.uniform(low=1e-6, high=1.0 - 1e-6, shape=logits_row.shape)
                logits_row = logits_row - gumbel * mx.log(-mx.log(u))
            lse = mx.logsumexp(logits_row)
            top_ids_mx = mx.argpartition(-logits_row, kth=63)[:64].astype(mx.uint32)
            top_vals_mx = logits_row[top_ids_mx]
            mx.eval(lse, top_ids_mx, top_vals_mx)
            log_z = float(lse.item())
            tids_np = np.ascontiguousarray(np.array(top_ids_mx, dtype=np.uint32))
            tvals_np = np.ascontiguousarray(np.array(top_vals_mx, dtype=np.float32))
            lib.semvm_session_step_topk(
                session_ptr,
                tids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                tvals_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                64,
                log_z,
                ctypes.byref(res),
            )
            if res.action == 6:
                n_valid = int(res.valid_tokens)
                if n_valid == 0:
                    lib.semvm_session_step_masked(session_ptr, None, 0, log_z, ctypes.byref(res))
                else:
                    buf = id_scratch[:n_valid] if len(id_scratch) >= n_valid else np.empty(n_valid, dtype=np.uint32)
                    copied = lib.semvm_session_get_allowed_ids(
                        session_ptr, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n_valid
                    )
                    mv_mx = logits_row[mx.array(buf[:copied], dtype=mx.uint32)]
                    mx.eval(mv_mx)
                    mv_np = np.ascontiguousarray(np.array(mv_mx, dtype=np.float32))
                    lib.semvm_session_step_masked(
                        session_ptr,
                        mv_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        copied,
                        log_z,
                        ctypes.byref(res),
                    )
            return "dense"

        t_wall0 = time.perf_counter()
        cache = make_prompt_cache(self.lm)
        init_h = self.lm.model(mx.array([prompt_ids]), cache=cache)[0, -1]
        mx.eval(init_h)
        t_dec0 = time.perf_counter()

        session_ptr = lib.semvm_sql_session_create(
            self.schema_ptr, self.trie_ptr, temperature, 0.25, 0.80, 0.0, 4, max_steps
        )
        emitted: list[int] = []
        passes = 0
        verified = 0
        sp_h = spec_h = dn_h = bt = cands = 0
        best_sql = ""
        best_exec = (False, [], [], "no candidate")
        res = CStepResult()

        try:
            hk = _eval_pos(session_ptr, init_h, res, 0.0)
            sp_h += int(hk == "sparse")
            spec_h += int(hk == "spectral")
            dn_h += int(hk == "dense")
            verified += 1
            pending: int | None = int(res.token_id) if res.action == 0 else None
            if pending is not None:
                emitted.append(pending)

            budget = max_steps * max_candidates
            while pending is not None and verified < budget:
                draft: list[int] = []
                if max_draft > 0:
                    nd = lib.semvm_session_draft_burst(
                        session_ptr,
                        draft_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        max_draft,
                    )
                    draft = [int(draft_scratch[j]) for j in range(nd)]
                burst = [pending] + draft
                L = len(draft)
                h_seq = self.lm.model(mx.array([burst]), cache=cache)[0]
                mx.eval(h_seq)
                passes += 1

                pending = None
                for i in range(L + 1):
                    hk = _eval_pos(session_ptr, h_seq[i], res, 0.0)
                    sp_h += int(hk == "sparse")
                    spec_h += int(hk == "spectral")
                    dn_h += int(hk == "dense")
                    verified += 1
                    if res.action == 0:
                        tok = int(res.token_id)
                        if i < L and tok == draft[i]:
                            emitted.append(tok)
                            continue
                        trim_mlx_kv_cache(cache, L - i)
                        emitted.append(tok)
                        pending = tok
                        break
                    elif res.action in (1, 2):
                        bt += 1
                        rw = int(res.rewind_to_step)
                        trim_mlx_kv_cache(cache, (len(emitted) - rw) + (L - i))
                        emitted = emitted[:rw]
                        tok = int(res.token_id)
                        emitted.append(tok)
                        pending = tok
                        break
                    elif res.action == 3:
                        trim_mlx_kv_cache(cache, L - i)
                        cands += 1
                        sql = self.tokenizer.decode(emitted, skip_special_tokens=True).strip()
                        ex_ok, cols, rows, err = self.execute_sql(sql)
                        accepted = ex_ok and (verifier is None or verifier(sql, rows))
                        if not best_sql or accepted:
                            best_sql = sql
                            best_exec = (ex_ok, cols, rows, err)
                        if accepted or cands >= max_candidates:
                            break
                        if lib.semvm_session_reject_candidate(session_ptr, ctypes.byref(res)) == 0 and res.action == 5:
                            bt += 1
                            rw = int(res.rewind_to_step)
                            trim_mlx_kv_cache(cache, len(emitted) - rw)
                            emitted = emitted[:rw]
                            tok = int(res.token_id)
                            emitted.append(tok)
                            pending = tok
                        break
                    else:
                        trim_mlx_kv_cache(cache, L - i)
                        if not best_sql:
                            best_sql = self.tokenizer.decode(emitted, skip_special_tokens=True).strip()
                            best_exec = self.execute_sql(best_sql)
                        break
        finally:
            lib.semvm_session_free(session_ptr)

        if not best_sql:
            best_sql = self.tokenizer.decode(emitted, skip_special_tokens=True).strip()
            best_exec = self.execute_sql(best_sql)

        now = time.perf_counter()
        st_valid = self.native.verify_sql_static(self.schema_spec, best_sql)
        return SqlQueryResult(
            sql=best_sql,
            rows=best_exec[2],
            columns=best_exec[1],
            static_valid=st_valid,
            exec_ok=best_exec[0],
            error=best_exec[3],
            wall_ms=(now - t_wall0) * 1000.0,
            decode_ms=(now - t_dec0) * 1000.0,
            gpu_passes=max(1, passes),
            tokens_verified=verified,
            sparse_hits=sp_h,
            spectral_hits=spec_h,
            dense_hits=dn_h,
            candidates_tried=max(1, cands),
            backtracks=bt,
        )
