"""
Production CLI for `semvm` (`semvm inspect | compile | run | sql | memory | bench`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import mlx.core as mx

from .beyond_ram.moe_runtime import load_beyond_ram_moe
from .beyond_ram.slab_compiler import compile_moe_beyond_ram
from .hardware import (
    ExecutionTier,
    detect_host_hardware,
    inspect_model_footprint,
    plan_beyond_ram,
)
from .layer1 import compile_or_load_spectral_head, compile_sparse_model
from .layer2 import PersistentMemoryStore
from .layer3 import SqlAgent


def _default_cache_dir(model_path: str | pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(model_path).resolve()
    return p / ".semvm_cache"


def _cmd_inspect(args: argparse.Namespace) -> int:
    hw = detect_host_hardware()
    fp = inspect_model_footprint(args.model)
    plan = plan_beyond_ram(
        hw,
        fp,
        ram_budget_gb=args.ram_budget,
        prefer_streaming=args.streaming,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "hardware": hw.to_dict(),
                    "model": fp.to_dict(),
                    "plan": plan.to_dict(),
                },
                indent=2,
            )
        )
        return 0

    print("=== Host Hardware ===")
    print(f"  Device          : {hw.device_name} ({hw.cpu_brand}, {hw.cpu_cores} cores)")
    print(f"  Unified RAM     : {hw.total_ram_gb:.2f} GB")
    print(f"  Metal Work-Set  : {hw.metal_working_set_gb:.2f} GB")
    print("\n=== Model Footprint (zero-RAM inspection) ===")
    print(f"  Path            : {fp.model_path}")
    print(f"  Architecture    : {fp.model_type} ({'MoE' if fp.is_moe else 'Dense'})")
    print(f"  Layers / Hidden : L={fp.num_layers}, H={fp.hidden_size}, |V|={fp.vocab_size}")
    if fp.is_moe:
        print(f"  MoE Experts     : E={fp.num_experts}, top_k={fp.top_k}, inter={fp.moe_intermediate_size}")
    print(f"  Weights Total   : {fp.total_gb:.2f} GB (spine={fp.spine_gb:.2f} GB, experts={fp.expert_gb:.2f} GB)")
    print("\n=== Auto-Selected Beyond-RAM Plan ===")
    print(f"  Execution Tier  : {plan.tier.value}")
    print(f"  Safe RAM Budget : {plan.safe_budget_gb:.2f} GB (est. resident: {plan.estimated_resident_gb:.2f} GB)")
    print(f"  Spectral Head   : {plan.enable_spectral_lm_head}")
    print(f"  Rationale       : {plan.reason}")
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    hw = detect_host_hardware()
    fp = inspect_model_footprint(args.model)
    plan = plan_beyond_ram(hw, fp, ram_budget_gb=args.ram_budget)
    out_dir = pathlib.Path(args.out) if args.out else _default_cache_dir(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    mode = args.mode
    if mode == "auto":
        if not fp.is_moe:
            mode = "spectral"
        elif plan.tier == ExecutionTier.HYPERSLAB_NVME_STREAMING:
            mode = "hyperslab_q4"
        elif plan.tier == ExecutionTier.DUAL_TIER_MIXED_PRECISION:
            mode = f"rht_q{plan.warm_compressed_bits}"
        else:
            mode = "spectral"

    if mode in ("hyperslab_q4", "rht_q3", "rht_q2"):
        print(f"Compiling MoE Beyond-RAM artifact `{mode}` -> {out_dir}")
        manifest = compile_moe_beyond_ram(
            args.model, out_dir, mode=mode, verbose=True
        )
        print(f"Saved manifest: {out_dir / f'manifest_{mode}.json'} ({manifest.compile_seconds:.1f}s)")
    elif mode == "spectral":
        from mlx_lm import load

        print(f"Compiling SpectralLMHead (r={args.rank}, Q4) -> {out_dir}")
        model, tokenizer = load(args.model)
        spec, elapsed, from_cache = compile_or_load_spectral_head(
            model, tokenizer, cache_dir=out_dir, rank=args.rank
        )
        print(
            f"SpectralLMHead ready ({'cache hit' if from_cache else 'compiled'} in {elapsed:.2f}s, "
            f"U_r={spec.stage1_bytes/1e6:.1f} MB)"
        )
    else:
        raise ValueError(f"Unsupported compile mode: {mode}")
    return 0


def _generate_free_text(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int = 128,
    spectral_head=None,
) -> tuple[str, float, float, int]:
    from mlx_lm.models.cache import make_prompt_cache

    lm = getattr(model, "language_model", model)
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        full_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        full_prompt = prompt

    pids = tokenizer.encode(full_prompt)
    eos_ids = {int(tokenizer.eos_token_id)} if tokenizer.eos_token_id is not None else set()
    for tok_name in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_name) if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    cache = make_prompt_cache(lm)

    def _pick_next(h_vec):
        if spectral_head is not None:
            return spectral_head.argmax_token(h_vec)
        head = getattr(lm, "lm_head", None)
        logits = head(h_vec.reshape(1, 1, -1))[0, 0] if head is not None else lm.model.embed_tokens.as_linear(h_vec.reshape(1, 1, -1))[0, 0]
        return mx.argmax(logits)

    t0 = time.perf_counter()
    h = lm.model(mx.array([pids]), cache=cache)[0, -1]
    tid = int(_pick_next(h).item())
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    emitted: list[int] = []
    t_dec = time.perf_counter()
    for _ in range(max_tokens):
        if tid in eos_ids:
            break
        emitted.append(tid)
        h = lm.model(mx.array([[tid]]), cache=cache)[0, -1]
        tid = int(_pick_next(h).item())
    dec_s = max(1e-6, time.perf_counter() - t_dec)
    decode_tps = len(emitted) / dec_s
    return tokenizer.decode(emitted, skip_special_tokens=True), prefill_ms, decode_tps, len(emitted)


def _resolve_slab_for_mode(model_path: str, cache_dir: pathlib.Path, slab_mode: str) -> pathlib.Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    mpath = cache_dir / f"manifest_{slab_mode}.json"
    if not mpath.exists():
        print(f"  [semvm] Cache `{mpath.name}` not found; running one-time AOT compile (`{slab_mode}`)...")
        compile_moe_beyond_ram(model_path, cache_dir, mode=slab_mode, verbose=True)
    return mpath


def _cmd_run(args: argparse.Namespace) -> int:
    hw = detect_host_hardware()
    fp = inspect_model_footprint(args.model)
    plan = plan_beyond_ram(hw, fp, ram_budget_gb=args.ram_budget)
    cache_dir = pathlib.Path(args.cache_dir) if args.cache_dir else _default_cache_dir(args.model)
    reader = None
    telemetry = None

    profile = args.profile
    slab_manifest = pathlib.Path(args.slab_manifest) if args.slab_manifest else None
    use_spectral = bool(args.spectral)
    use_sparse_ffn = bool(args.sparse_ffn)
    ram_budget = args.ram_budget

    # Profile-driven automatic selection (allows choosing fast / quality / exact / auto anytime!)
    if slab_manifest is None and fp.is_moe:
        if profile == "fast":
            slab_manifest = _resolve_slab_for_mode(args.model, cache_dir, "rht_q2")
            use_spectral = True
            if ram_budget is None:
                ram_budget = 15.0
        elif profile == "quality":
            slab_manifest = _resolve_slab_for_mode(args.model, cache_dir, "rht_q3")
            use_spectral = True
            if ram_budget is None:
                ram_budget = 17.5
        elif profile == "exact":
            if plan.tier != ExecutionTier.RESIDENT_FULL:
                slab_manifest = _resolve_slab_for_mode(args.model, cache_dir, "hyperslab_q4")
                if ram_budget is None:
                    ram_budget = min(10.0, plan.safe_budget_gb)
        elif profile == "auto":
            if plan.tier == ExecutionTier.DUAL_TIER_MIXED_PRECISION:
                slab_mode = f"rht_q{plan.warm_compressed_bits}"
                slab_manifest = _resolve_slab_for_mode(args.model, cache_dir, slab_mode)
                use_spectral = use_spectral or plan.enable_spectral_lm_head
                if ram_budget is None:
                    ram_budget = 15.0 if slab_mode == "rht_q2" else 17.5
            elif plan.tier == ExecutionTier.HYPERSLAB_NVME_STREAMING:
                slab_manifest = _resolve_slab_for_mode(args.model, cache_dir, "hyperslab_q4")
    elif not fp.is_moe:
        if profile == "fast":
            use_sparse_ffn = True
            use_spectral = True
        elif profile == "quality":
            use_spectral = True

    mx.reset_peak_memory()
    if slab_manifest is not None:
        model, tokenizer, plan, telemetry, reader = load_beyond_ram_moe(
            args.model,
            slab_manifest,
            ram_budget_gb=ram_budget,
            enable_lookahead=not args.no_lookahead,
            cold_skip_mass_threshold=args.cold_skip,
            warm_slots=args.warm_slots,
            verbose=True,
        )
    else:
        from mlx_lm import load

        model, tokenizer = load(args.model)
        if not fp.is_moe and use_sparse_ffn:
            model, _ = compile_sparse_model(
                model,
                tokenizer=tokenizer,
                mode="adaptive_rms",
                target_energy_retention=0.99,
                skip_first_last_layers=True,
            )

    spec_head = None
    if use_spectral:
        spec_head, _, _ = compile_or_load_spectral_head(model, tokenizer, cache_dir=cache_dir)

    prompt = args.prompt
    if args.memory:
        mpath = pathlib.Path(args.memory)
        if mpath.with_suffix(".json").exists():
            store = PersistentMemoryStore.load(model, tokenizer, mpath)
            if args.memory_key:
                rec = store.recall(args.memory_key)
                if rec.found:
                    prompt = f"Recalled fact ({args.memory_key}): {rec.value}\n\n{prompt}"

    text, prefill_ms, tps, n_tok = _generate_free_text(
        model, tokenizer, prompt, max_tokens=args.max_tokens, spectral_head=spec_head
    )
    peak_gb = mx.get_peak_memory() / 1e9
    active_gb = mx.get_active_memory() / 1e9
    print("\n--- Output ---")
    print(text)
    print("\n--- Telemetry ---")
    print(
        f"tokens={n_tok} | prefill={prefill_ms:.1f}ms | decode={tps:.1f} tok/s | "
        f"metal_active={active_gb:.2f} GB | metal_peak={peak_gb:.2f} GB"
    )
    if telemetry is not None:
        st = reader.stats() if reader is not None else None
        io_str = f" | nvme_read={st.read_mb:.1f}MB (prefetch_hits={st.prefetch_hits}, sync={st.sync_reads})" if st else ""
        print(
            f"moe_hits={telemetry.cache_hits}/{telemetry.cache_hits+telemetry.cache_misses} "
            f"({telemetry.hit_rate*100:.1f}%) | cold_skipped={telemetry.cold_skipped}{io_str}"
        )
    if reader is not None:
        reader.close()
    return 0


def _cmd_sql(args: argparse.Namespace) -> int:
    from mlx_lm import load

    model, tokenizer = load(args.model)
    spec_head = None
    if args.spectral:
        cache_dir = _default_cache_dir(args.model)
        spec_head, _, _ = compile_or_load_spectral_head(model, tokenizer, cache_dir=cache_dir)

    agent = SqlAgent(model, tokenizer, args.db, spectral_head=spec_head)
    try:
        res = agent.query(args.question, max_steps=args.max_steps, max_candidates=args.max_candidates)
        print(f"SQL     : {res.sql}")
        print(f"Static  : {'VALID' if res.static_valid else 'INVALID'} | SQLite: {'OK' if res.exec_ok else res.error}")
        if res.exec_ok:
            print(f"Columns : {res.columns}")
            for row in res.rows[:20]:
                print(f"  {row}")
            if len(res.rows) > 20:
                print(f"  ... ({len(res.rows)} rows total)")
        dec_tps = (res.tokens_verified / (res.decode_ms / 1000.0)) if res.decode_ms > 0 else 0.0
        print(
            f"Timing  : wall={res.wall_ms:.0f}ms | decode={dec_tps:.1f} tok/s | "
            f"lm_head(sp={res.sparse_hits}, spec={res.spectral_hits}, dn={res.dense_hits})"
        )
        return 0 if res.exec_ok else 1
    finally:
        agent.close()


def _cmd_memory(args: argparse.Namespace) -> int:
    from mlx_lm import load

    mpath = pathlib.Path(args.store)
    if args.action == "info":
        meta_p = mpath.with_suffix(".json")
        if not meta_p.exists():
            print(f"No memory store found at {meta_p}", file=sys.stderr)
            return 1
        print(meta_p.read_text())
        return 0

    model, tokenizer = load(args.model)
    if mpath.with_suffix(".json").exists():
        store = PersistentMemoryStore.load(model, tokenizer, mpath)
    else:
        store = PersistentMemoryStore(model, tokenizer)

    if args.action == "write":
        mode = store.write(args.key, args.value)
        store.save(mpath)
        print(f"Stored ({mode}) in O(1) RAM ({store.stats()['fixed_ram_mb']} MB) -> {mpath.with_suffix('.safetensors')}")
    elif args.action == "recall":
        rec = store.recall(args.key)
        print(
            json.dumps(
                {"found": rec.found, "novelty": round(rec.novelty, 4), "value": rec.value},
                indent=2,
            )
        )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import subprocess

    repo_root = pathlib.Path(__file__).resolve().parent.parent.parent
    py = sys.executable
    suite = args.suite
    if suite in ("sql", "all"):
        subprocess.run([py, str(repo_root / "benchmarks" / "bench_sql_sqlite.py")], check=True)
    if suite in ("3layer", "all"):
        subprocess.run([py, str(repo_root / "benchmarks" / "bench_3layer_20.py")], check=True)
    if suite in ("beyond-ram", "all"):
        b35 = repo_root / "benchmarks" / "bench_beyond_ram_35b.py"
        if (repo_root / "models" / "qwen3.5-35b-a3b-4bit" / "config.json").exists():
            subprocess.run([py, str(b35)], check=True)
        elif suite == "beyond-ram":
            print("35B model not present yet in models/qwen3.5-35b-a3b-4bit", file=sys.stderr)
            return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="semvm",
        description="Hardware-Adaptive Local AI Engine for Apple Silicon (Beyond-RAM + Spectral Metal + O(1) RLS + Rust Semantic VM)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="Inspect host hardware, model footprint, and auto Beyond-RAM plan")
    pi.add_argument("model", help="Path to local MLX model directory")
    pi.add_argument("--ram-budget", type=float, default=None, help="Override safe RAM budget in GB")
    pi.add_argument("--streaming", action="store_true", help="Force HyperSlab NVMe streaming plan")
    pi.add_argument("--json", action="store_true", help="Output JSON")
    pi.set_defaults(func=_cmd_inspect)

    pc = sub.add_parser("compile", help="AOT compile Beyond-RAM slab or SpectralLMHead cache to disk")
    pc.add_argument("model", help="Path to local MLX model directory")
    pc.add_argument("--out", default=None, help="Output artifact directory (default: <model>/.semvm_cache)")
    pc.add_argument("--mode", default="auto", choices=["auto", "hyperslab_q4", "rht_q3", "rht_q2", "spectral"])
    pc.add_argument("--ram-budget", type=float, default=None)
    pc.add_argument("--rank", type=int, default=320)
    pc.set_defaults(func=_cmd_compile)

    pr = sub.add_parser("run", help="Run local generation with Beyond-RAM / Layer 1 / Layer 2")
    pr.add_argument("model", help="Path to local MLX model directory")
    pr.add_argument("--prompt", required=True)
    pr.add_argument(
        "--profile",
        default="auto",
        choices=["auto", "fast", "quality", "exact"],
        help="Execution profile: auto (hardware-relative), fast (RHT-Q2 + Spectral), quality (RHT-Q3 + Spectral), exact (Q4 / HyperSlab NVMe)",
    )
    pr.add_argument("--max-tokens", type=int, default=128)
    pr.add_argument("--slab-manifest", default=None, help="Path to compiled manifest_*.json for Beyond-RAM MoE")
    pr.add_argument("--ram-budget", type=float, default=None, help="Strict Metal RAM budget in GB")
    pr.add_argument("--warm-slots", type=int, default=None, help="Override cached expert slots per layer")
    pr.add_argument("--cold-skip", type=float, default=0.0, help="Mass-gated cold expert skip threshold (e.g. 0.04)")
    pr.add_argument("--no-lookahead", action="store_true")
    pr.add_argument("--sparse-ffn", action="store_true")
    pr.add_argument("--spectral", action="store_true")
    pr.add_argument("--cache-dir", default=None)
    pr.add_argument("--memory", default=None, help="Path to persistent Layer 2 .semvm_mem store")
    pr.add_argument("--memory-key", default=None, help="Optional key to recall from Layer 2 before generation")
    pr.set_defaults(func=_cmd_run)

    ps = sub.add_parser("sql", help="Run SemVM-SQL verified queries against a real SQLite database")
    ps.add_argument("--db", required=True, help="Path to .sqlite database")
    ps.add_argument("--model", required=True, help="Path to local MLX model directory")
    ps.add_argument("--question", required=True, help="Natural language question")
    ps.add_argument("--max-steps", type=int, default=96)
    ps.add_argument("--max-candidates", type=int, default=3)
    ps.add_argument("--spectral", action="store_true")
    ps.set_defaults(func=_cmd_sql)

    pm = sub.add_parser("memory", help="Manage persistent Layer 2 O(1) parametric RLS memory")
    pm.add_argument("store", help="Path to memory store prefix (writes .safetensors + .json)")
    pm.add_argument("action", choices=["write", "recall", "info"])
    pm.add_argument("--model", default=None, help="Path to MLX model (required for write/recall)")
    pm.add_argument("--key", default="")
    pm.add_argument("--value", default="")
    pm.set_defaults(func=_cmd_memory)

    pb = sub.add_parser("bench", help="Run reproducible head-to-head benchmark suites")
    pb.add_argument("suite", choices=["sql", "3layer", "beyond-ram", "all"], default="sql", nargs="?")
    pb.set_defaults(func=_cmd_bench)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
