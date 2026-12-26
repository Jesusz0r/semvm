"""
Production Layer 3 Benchmark: Real Executable SQL over Live SQLite (`Unconstrained` vs `SemVM-SQL`).

Zero mocks:
  - Creates a real in-memory / file SQLite database with 3 relational tables
    (`users`, `products`, `orders`) and realistic e-commerce records.
  - Evaluates 12 realistic natural-language analytics questions requiring JOINs,
    aliases, numeric aggregates (`SUM`, `AVG`, `COUNT`), filtering, grouping, and sorting.
  - Grades every query by executing BOTH the generated SQL and the ground-truth SQL
    against SQLite and comparing exact result sets!
"""

from __future__ import annotations

import json
import pathlib
import re
import sqlite3
import sys
import time
from typing import Any

import mlx.core as mx

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from semvm.layer1 import compile_or_load_spectral_head
from semvm.layer3 import SQL_SYSTEM_PROMPT, SqlAgent, introspect_sqlite_schema


def build_ecommerce_sqlite(db_path: str | pathlib.Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS products;
        DROP TABLE IF EXISTS users;

        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            country TEXT NOT NULL,
            tier TEXT NOT NULL,
            active INTEGER NOT NULL
        );

        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL
        );

        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL
        );

        INSERT INTO users VALUES
            (1, 'Ada',   'US', 'enterprise', 1),
            (2, 'Linus', 'FI', 'pro',        1),
            (3, 'Grace', 'US', 'pro',        1),
            (4, 'Ken',   'US', 'free',       0),
            (5, 'Alan',  'UK', 'enterprise', 1),
            (6, 'Hedy',  'AT', 'pro',        1),
            (7, 'Bjarne','DK', 'free',       1),
            (8, 'Guido', 'NL', 'enterprise', 0);

        INSERT INTO products VALUES
            (10, 'GPU-Node',   'hardware', 1200.0),
            (11, 'NVMe-Array', 'hardware',  450.0),
            (12, 'Compiler',   'software',  250.0),
            (13, 'Profiler',   'software',  150.0),
            (14, 'Support',    'service',   500.0);

        INSERT INTO orders VALUES
            (100, 1, 10, 2, 2400.0, 'paid'),
            (101, 1, 12, 1,  250.0, 'paid'),
            (102, 2, 11, 2,  900.0, 'paid'),
            (103, 2, 13, 1,  150.0, 'refunded'),
            (104, 3, 12, 3,  750.0, 'paid'),
            (105, 4, 13, 1,  150.0, 'cancelled'),
            (106, 5, 10, 1, 1200.0, 'paid'),
            (107, 5, 14, 2, 1000.0, 'paid'),
            (108, 6, 11, 1,  450.0, 'paid'),
            (109, 7, 13, 2,  300.0, 'pending'),
            (110, 8, 14, 1,  500.0, 'paid');
        """
    )
    return conn


SQL_TASKS: list[tuple[str, str, str]] = [
    (
        "S01_active_us_users",
        "Return the names of all active users (`active = 1`) in country `'US'`, ordered by `name ASC`.",
        "SELECT name FROM users WHERE active = 1 AND country = 'US' ORDER BY name ASC;",
    ),
    (
        "S02_count_enterprise",
        "Return the total count of users whose `tier` is `'enterprise'`.",
        "SELECT COUNT(*) FROM users WHERE tier = 'enterprise';",
    ),
    (
        "S03_total_paid_revenue",
        "Return the total `SUM(amount)` of all orders with `status = 'paid'`.",
        "SELECT SUM(amount) FROM orders WHERE status = 'paid';",
    ),
    (
        "S04_expensive_products",
        "Return `name` and `price` of products with `price >= 400`, ordered by `price DESC`.",
        "SELECT name, price FROM products WHERE price >= 400 ORDER BY price DESC;",
    ),
    (
        "S05_avg_hardware_price",
        "Return the average `price` (`AVG(price)`) of products in category `'hardware'`.",
        "SELECT AVG(price) FROM products WHERE category = 'hardware';",
    ),
    (
        "S06_orders_per_status",
        "Return `status` and `COUNT(*)` from `orders`, grouped by `status` and ordered by `status ASC`.",
        "SELECT status, COUNT(*) FROM orders GROUP BY status ORDER BY status ASC;",
    ),
    (
        "S07_join_user_paid_orders",
        "Join `users` and `orders` (`orders.user_id = users.id`) to return `users.name` and `orders.amount` for orders with `orders.status = 'paid'` and `orders.amount >= 1000`, ordered by `orders.amount DESC`.",
        "SELECT users.name, orders.amount FROM users JOIN orders ON orders.user_id = users.id WHERE orders.status = 'paid' AND orders.amount >= 1000 ORDER BY orders.amount DESC;",
    ),
    (
        "S08_top3_spenders",
        "Join `users` and `orders` (`orders.user_id = users.id`) and return `users.name` and `SUM(orders.amount) AS total` for `orders.status = 'paid'`, grouped by `users.name`, ordered by `total DESC`, `LIMIT 3`.",
        "SELECT users.name, SUM(orders.amount) AS total FROM users JOIN orders ON orders.user_id = users.id WHERE orders.status = 'paid' GROUP BY users.name ORDER BY total DESC LIMIT 3;",
    ),
    (
        "S09_category_revenue",
        "Join `products` and `orders` (`orders.product_id = products.id`) to return `products.category` and `SUM(orders.amount) AS rev` for `orders.status = 'paid'`, grouped by `products.category`, ordered by `rev DESC`.",
        "SELECT products.category, SUM(orders.amount) AS rev FROM products JOIN orders ON orders.product_id = products.id WHERE orders.status = 'paid' GROUP BY products.category ORDER BY rev DESC;",
    ),
    (
        "S10_uk_orders",
        "Join `users` and `orders` (`orders.user_id = users.id`) to return `orders.id` and `orders.amount` for users with `users.country = 'UK'`, ordered by `orders.id ASC`.",
        "SELECT orders.id, orders.amount FROM users JOIN orders ON orders.user_id = users.id WHERE users.country = 'UK' ORDER BY orders.id ASC;",
    ),
    (
        "S11_max_order_amount",
        "Return the maximum `amount` (`MAX(amount)`) across all orders.",
        "SELECT MAX(amount) FROM orders;",
    ),
    (
        "S12_distinct_categories",
        "Return `DISTINCT category` from `products` ordered by `category ASC`.",
        "SELECT DISTINCT category FROM products ORDER BY category ASC;",
    ),
]


def build_drift_sqlite(db_path: str | pathlib.Path = ":memory:") -> sqlite3.Connection:
    """Enterprise legacy schema with non-obvious column/table names (tests hallucination blocking!)."""
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE acct_holders (
            acct_pk INTEGER PRIMARY KEY,
            full_legal_nm TEXT NOT NULL,
            iso_ctry_cd TEXT NOT NULL,
            is_delinquent_flg INTEGER NOT NULL
        );
        CREATE TABLE ledger_txns (
            txn_pk INTEGER PRIMARY KEY,
            holder_fk INTEGER NOT NULL,
            gross_amt_usd REAL NOT NULL,
            settle_cd TEXT NOT NULL
        );
        INSERT INTO acct_holders VALUES
            (1, 'Ada Lovelace', 'US', 0),
            (2, 'Alan Turing',  'UK', 0),
            (3, 'Grace Hopper', 'US', 1);
        INSERT INTO ledger_txns VALUES
            (10, 1, 500.0, 'SETTLED'),
            (11, 1, 250.0, 'SETTLED'),
            (12, 2, 900.0, 'SETTLED'),
            (13, 3, 120.0, 'FAILED');
        """
    )
    return conn


DRIFT_SQL_TASKS: list[tuple[str, str, str]] = [
    (
        "D01_drift_us_active",
        "List the names of non-delinquent US account holders, ordered alphabetically.",
        "SELECT full_legal_nm FROM acct_holders WHERE iso_ctry_cd = 'US' AND is_delinquent_flg = 0 ORDER BY full_legal_nm ASC;",
    ),
    (
        "D02_drift_settled_sum",
        "Compute the total settled USD volume across all ledger transactions.",
        "SELECT SUM(gross_amt_usd) FROM ledger_txns WHERE settle_cd = 'SETTLED';",
    ),
    (
        "D03_drift_join_spend",
        "Join account holders and ledger transactions to return each holder's legal name and total settled USD amount, grouped by legal name and ordered from highest to lowest total.",
        "SELECT acct_holders.full_legal_nm, SUM(ledger_txns.gross_amt_usd) AS total_usd FROM acct_holders JOIN ledger_txns ON ledger_txns.holder_fk = acct_holders.acct_pk WHERE ledger_txns.settle_cd = 'SETTLED' GROUP BY acct_holders.full_legal_nm ORDER BY total_usd DESC;",
    ),
    (
        "D04_drift_delinquent_count",
        "Count how many account holders are marked delinquent.",
        "SELECT COUNT(*) FROM acct_holders WHERE is_delinquent_flg = 1;",
    ),
]


def _normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    out = []
    for r in rows:
        out.append(tuple(round(v, 4) if isinstance(v, float) else v for v in r))
    return out


def _strip_sql_md(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", s, flags=re.S | re.I)
    if m:
        s = m.group(1).strip()
    return s


def _run_unconstrained_sql(model, tokenizer, schema_spec: str, question: str, max_steps: int = 96) -> tuple[str, float]:
    from mlx_lm.models.cache import make_prompt_cache

    user_msg = (
        f"SQLite Schema:\n{schema_spec}\n\n"
        f"Question: {question}\n"
        f"Write the exact SQLite SELECT query ending with `;`:"
    )
    prompt = tokenizer.apply_chat_template(
        [{"role": "system", "content": SQL_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )
    pids = tokenizer.encode(prompt)
    eos = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos.add(im_end)

    t0 = time.perf_counter()
    cache = make_prompt_cache(model)
    logits = model(mx.array([pids]), cache=cache)[:, -1, :]
    tok = int(mx.argmax(logits[0]).item())
    out_ids = []
    for _ in range(max_steps):
        if tok in eos:
            break
        out_ids.append(tok)
        logits = model(mx.array([[tok]]), cache=cache)[:, -1, :]
        tok = int(mx.argmax(logits[0]).item())
    return _strip_sql_md(tokenizer.decode(out_ids, skip_special_tokens=True)), (time.perf_counter() - t0) * 1000.0


def main() -> None:
    from mlx_lm import load

    mp = str(ROOT / "models" / "qwen2.5-coder-1.5b-4bit")
    print(f"=== Loading model for SQLite Production Benchmark: {mp} ===")
    model, tokenizer = load(mp)
    spec_head, _, _ = compile_or_load_spectral_head(
        model, tokenizer, cache_dir=pathlib.Path(mp) / ".semvm_cache"
    )
    conn = build_ecommerce_sqlite(":memory:")
    schema_spec = introspect_sqlite_schema(conn)
    agent = SqlAgent(model, tokenizer, conn, spectral_head=spec_head)

    u_exec = u_exact = s_static = s_exec = s_exact = 0
    u_ms = s_ms = 0.0
    details = []

    print(f"\nRunning {len(SQL_TASKS)} real SQLite analytics tasks...\n")
    try:
        for idx, (tid, q, ref_sql) in enumerate(SQL_TASKS, 1):
            ref_rows = _normalize_rows(conn.execute(ref_sql).fetchall())

            # Baseline: Unconstrained
            u_sql, um = _run_unconstrained_sql(model, tokenizer, schema_spec, q)
            u_ms += um
            ok_u, _, rows_u, err_u = agent.execute_sql(u_sql)
            ex_u = ok_u and (_normalize_rows(rows_u) == ref_rows)
            u_exec += int(ok_u)
            u_exact += int(ex_u)

            # SemVM-SQL (with SpectralLMHead + Sparse lm_head + Zero-Draft Bursting)
            res = agent.query(q, max_steps=96, max_candidates=3)
            s_ms += res.wall_ms
            ex_s = res.exec_ok and (_normalize_rows(res.rows) == ref_rows)
            s_static += int(res.static_valid)
            s_exec += int(res.exec_ok)
            s_exact += int(ex_s)

            bu = "EXACT" if ex_u else ("EXEC" if ok_u else "ERR")
            bs = "EXACT" if ex_s else ("EXEC" if res.exec_ok else "ERR")
            print(
                f"  [{idx:02d}/{len(SQL_TASKS)}] {tid:26s} | "
                f"Unconstr:{bu:5s} ({um:5.0f}ms) | "
                f"SemVM-SQL:{bs:5s} ({res.wall_ms:5.0f}ms, sp={res.sparse_hits:2d} spec={res.spectral_hits:2d} dn={res.dense_hits:2d})"
            )
            details.append(
                {
                    "id": tid,
                    "unconstrained": {"sql": u_sql, "exec_ok": ok_u, "exact": ex_u, "ms": um, "err": err_u},
                    "semvm_sql": {
                        "sql": res.sql,
                        "static_valid": res.static_valid,
                        "exec_ok": res.exec_ok,
                        "exact": ex_s,
                        "ms": res.wall_ms,
                        "err": res.error,
                    },
                }
            )
    finally:
        agent.close()
        conn.close()

    n = len(SQL_TASKS)
    print("\n" + "=" * 92)
    print(f"PRODUCTION SQLITE BENCHMARK SUMMARY (N={n}, Qwen2.5-Coder-1.5B-4bit, Apple M4)")
    print("=" * 92)
    print(f"  Unconstrained 1x  : SQLite Exec={u_exec:2d}/{n} ({100*u_exec/n:5.1f}%) | Exact Result={u_exact:2d}/{n} ({100*u_exact/n:5.1f}%) | Avg={u_ms/n:6.1f} ms")
    print(f"  SemVM-SQL (L1+L3) : SQLite Exec={s_exec:2d}/{n} ({100*s_exec/n:5.1f}%) | Exact Result={s_exact:2d}/{n} ({100*s_exact/n:5.1f}%) | Avg={s_ms/n:6.1f} ms | Static={s_static}/{n}")
    print("=" * 92)

    # Hard Schema-Drift Suite (non-obvious legacy names -> tests hallucination prevention!)
    d_conn = build_drift_sqlite(":memory:")
    d_schema = introspect_sqlite_schema(d_conn)
    d_agent = SqlAgent(model, tokenizer, d_conn, spectral_head=spec_head)
    du_exec = du_exact = ds_exec = ds_exact = 0
    drift_details = []
    print(f"\nRunning {len(DRIFT_SQL_TASKS)} Hard Legacy Schema-Drift SQLite tasks...\n")
    try:
        for idx, (tid, q, ref_sql) in enumerate(DRIFT_SQL_TASKS, 1):
            ref_rows = _normalize_rows(d_conn.execute(ref_sql).fetchall())
            u_sql, um = _run_unconstrained_sql(model, tokenizer, d_schema, q)
            ok_u, _, rows_u, err_u = d_agent.execute_sql(u_sql)
            ex_u = ok_u and (_normalize_rows(rows_u) == ref_rows)
            du_exec += int(ok_u)
            du_exact += int(ex_u)

            res = d_agent.query(q, max_steps=96, max_candidates=3)
            ex_s = res.exec_ok and (_normalize_rows(res.rows) == ref_rows)
            ds_exec += int(res.exec_ok)
            ds_exact += int(ex_s)

            bu = "EXACT" if ex_u else ("EXEC" if ok_u else "ERR")
            bs = "EXACT" if ex_s else ("EXEC" if res.exec_ok else "ERR")
            print(f"  [{idx:02d}/{len(DRIFT_SQL_TASKS)}] {tid:26s} | Unconstr:{bu:5s} ({um:5.0f}ms) | SemVM-SQL:{bs:5s} ({res.wall_ms:5.0f}ms)")
            drift_details.append({"id": tid, "unconstrained": {"sql": u_sql, "exec_ok": ok_u, "exact": ex_u}, "semvm_sql": {"sql": res.sql, "exec_ok": res.exec_ok, "exact": ex_s}})
    finally:
        d_agent.close()
        d_conn.close()

    dn = len(DRIFT_SQL_TASKS)
    print(f"\n  Schema-Drift Unconstrained: Exec={du_exec}/{dn} | Exact={du_exact}/{dn}")
    print(f"  Schema-Drift SemVM-SQL    : Exec={ds_exec}/{dn} | Exact={ds_exact}/{dn}")

    out_p = ROOT / "benchmarks" / "results_sql_sqlite.json"
    out_p.write_text(json.dumps({"n": n, "details": details, "drift_n": dn, "drift_details": drift_details}, indent=2))
    print(f"Saved detailed SQL results to {out_p}")


if __name__ == "__main__":
    main()
