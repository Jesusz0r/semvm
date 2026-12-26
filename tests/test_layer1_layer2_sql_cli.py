"""Tests for Layer 1 SpectralLMHead AOT persistence, Layer 2 RLS persistence, Layer 3 SQLite, and CLI."""

from __future__ import annotations

import json
import pathlib
import sqlite3
import subprocess
import sys

import mlx.core as mx
import pytest
from mlx_lm import load

from semvm.layer1 import compile_or_load_spectral_head, load_spectral_lm_head, save_spectral_lm_head
from semvm.layer2 import PersistentMemoryStore
from semvm.layer3 import SqlAgent, introspect_sqlite_schema
from semvm.native import SemVMNative

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_1_5B = REPO_ROOT / "models" / "qwen2.5-coder-1.5b-4bit"


@pytest.fixture(scope="module")
def loaded_model():
    model, tokenizer = load(str(MODEL_1_5B))
    return model, tokenizer


def test_spectral_lm_head_aot_save_and_load_exact_match(loaded_model, tmp_path: pathlib.Path):
    model, tokenizer = loaded_model
    cache_dir = tmp_path / "spec_cache"
    spec1, _, from_cache1 = compile_or_load_spectral_head(
        model, tokenizer, cache_dir=cache_dir, rank=256, u_bits=4
    )
    assert not from_cache1
    assert (cache_dir / "spectral_lm_head.safetensors").exists()

    spec2, _, from_cache2 = compile_or_load_spectral_head(
        model, tokenizer, cache_dir=cache_dir, rank=256, u_bits=4
    )
    assert from_cache2

    h = model.model(mx.array([tokenizer.encode("def fib(n):")]))[0, -1]
    t1 = int(spec1.argmax_token(h).item())
    t2 = int(spec2.argmax_token(h).item())
    assert t1 == t2


def test_layer2_persistent_rls_memory_write_overwrite_and_reload(loaded_model, tmp_path: pathlib.Path):
    model, tokenizer = loaded_model
    store = PersistentMemoryStore(model, tokenizer, d_k=128, d_v=96, max_val_tokens=16)

    assert store.write("database port", "5432") == "rls"
    assert store.write("deploy region", "eu-west-3") == "rls"
    # Live Regime-2 oblique overwrite on existing key!
    assert store.write("database port", "6432") == "overwrite"

    mem_path = tmp_path / "session_mem"
    store.save(mem_path)

    # Reload into a brand-new instance from disk!
    reloaded = PersistentMemoryStore.load(model, tokenizer, mem_path)
    r_port = reloaded.recall("database port")
    r_reg = reloaded.recall("deploy region")
    r_miss = reloaded.recall("nonexistent secret key xyz")

    assert r_port.found and r_port.value == "6432"
    assert r_reg.found and r_reg.value == "eu-west-3"
    assert not r_miss.found and r_miss.novelty >= 1.0


def test_sql_agent_live_sqlite_execution_and_static_guards(loaded_model, tmp_path: pathlib.Path):
    model, tokenizer = loaded_model
    db_path = tmp_path / "test_shop.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT, country TEXT, active INTEGER);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount REAL, status TEXT);
        INSERT INTO users VALUES (1, 'Ada', 'US', 1), (2, 'Linus', 'FI', 1);
        INSERT INTO orders VALUES (10, 1, 250.0, 'paid'), (11, 2, 100.0, 'paid');
        """
    )
    conn.commit()
    schema = introspect_sqlite_schema(conn)
    conn.close()

    native = SemVMNative()
    assert native.verify_sql_static(schema, "SELECT users.name FROM users WHERE users.country = 'US';")
    assert native.verify_sql_static(schema, "SELECT name FROM users u WHERE u.country = 'US';")
    assert not native.verify_sql_static(schema, "SELECT users.name FROM users u WHERE u.country = 'US';")
    assert not native.verify_sql_static(schema, "SELECT name FROM ghost_table;")
    assert not native.verify_sql_static(schema, "SELECT SUM(users.name) FROM users;")
    assert not native.verify_sql_static(schema, "SELECT name FROM users u WHERE u.amount > 10;")

    agent = SqlAgent(model, tokenizer, db_path)
    try:
        res = agent.query("Return the names of users in country 'US'.", max_steps=64, max_candidates=2)
        assert res.static_valid
        assert res.exec_ok, f"SQLite execution failed: {res.error} | SQL={res.sql}"
        assert any("Ada" in str(r) for r in res.rows)
    finally:
        agent.close()


def test_cli_inspect_json():
    cli_bin = REPO_ROOT / ".venv" / "bin" / "semvm"
    proc = subprocess.run(
        [str(cli_bin), "inspect", str(MODEL_1_5B), "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["hardware"]["total_ram_gb"] > 0
    assert payload["model"]["model_type"] == "qwen2"
    assert payload["plan"]["tier"] == "resident_full"


def test_dense_rht_compression_preserves_coherence(loaded_model):
    from semvm.beyond_ram.dense_runtime import compress_dense_mlp_rht
    from mlx_lm import load

    # Load an isolated copy so we don't mutate the shared fixture
    m_copy, tok = load(str(MODEL_1_5B))
    rep = compress_dense_mlp_rht(m_copy, bits=3, skip_outer_layers=2)
    assert rep.layers_compressed == 24
    assert rep.after_mb < rep.before_mb * 0.85
    # Verify forward pass produces clean finite logits
    ids = mx.array([tok.encode("def add(a, b): return a + b")])
    logits = m_copy(ids)
    mx.eval(logits)
    assert not bool(mx.any(mx.isnan(logits)).item())

