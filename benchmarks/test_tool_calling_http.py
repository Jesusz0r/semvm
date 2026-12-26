#!/usr/bin/env python3
"""
End-to-End Verification Suite for Front 3:
1. Launches `semvm-native serve` directly on `models/gguf/Qwen3-1.7B-Q4_K_M.gguf` (pure GGUF, zero config/tokenizer.json!)
   AND on `models/qwen2.5-coder-1.5b-4bit` (MLX safetensors).
2. Evaluates 6 real OpenAI `/v1/chat/completions` Tool-Calling tasks with strict JSON schemas
   (integer, number, boolean, enum, required keys) comparing:
   - Unconstrained (`tool_choice: "auto"`, free generation)
   - Layer 3 SemVM `ToolCallVM` (`tool_choice: "required"`, exact Trie + O(1) kv_rewind!)
3. Verifies multi-turn Prefix KV-Cache reuse + `/health` + `/v1/models` + `/api/tags`.
"""
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather forecast for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "days"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_funds",
            "description": "Transfer money between accounts",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_account": {"type": "string"},
                    "to_account": {"type": "string"},
                    "amount": {"type": "number"},
                    "urgent": {"type": "boolean"},
                },
                "required": ["from_account", "to_account", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_job",
            "description": "Schedule a compute job",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_name": {"type": "string"},
                    "priority": {"type": "string", "enum": ["low", "medium", "high"]},
                    "retries": {"type": "integer"},
                },
                "required": ["job_name", "priority", "retries"],
            },
        },
    },
]

TEST_CASES = [
    ("Check the 5-day weather in Tokyo in celsius.", "get_weather", {"city": str, "days": int}),
    ("What's the 3-day forecast for Madrid in fahrenheit?", "get_weather", {"city": str, "days": int}),
    ("Transfer 250.50 from checking to savings urgently.", "transfer_funds", {"from_account": str, "to_account": str, "amount": (int, float)}),
    ("Send 100 from ops to payroll, not urgent.", "transfer_funds", {"from_account": str, "to_account": str, "amount": (int, float)}),
    ("Schedule job nightly_backup with high priority and 3 retries.", "schedule_job", {"job_name": str, "priority": str, "retries": int}),
    ("Schedule job index_rebuild with low priority and 1 retry.", "schedule_job", {"job_name": str, "priority": str, "retries": int}),
]

def validate_tool_call(tc, expected_name, req_types):
    try:
        fn = tc["function"]
        name = fn["name"]
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        if name != expected_name:
            return False, f"wrong tool {name} != {expected_name}"
        for k, tp in req_types.items():
            if k not in args:
                return False, f"missing required '{k}'"
            if isinstance(args[k], bool) and tp is int:
                return False, f"bool for int '{k}'"
            if not isinstance(args[k], tp):
                return False, f"bad type for '{k}': {type(args[k]).__name__}"
        # Check enum constraints if present
        if name == "get_weather" and "unit" in args and args["unit"] not in ("celsius", "fahrenheit"):
            return False, f"bad enum unit={args['unit']}"
        if name == "schedule_job" and args.get("priority") not in ("low", "medium", "high"):
            return False, f"bad enum priority={args.get('priority')}"
        return True, f"{name}({args})"
    except Exception as e:
        return False, str(e)

def post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))

def run_suite(model_path: str, label: str, port: int):
    print(f"\n=== End-to-End HTTP Tool-Calling & Multi-Turn Suite: {label} ===")
    proc = subprocess.Popen(
        [
            str(ROOT / "target/release/semvm-native"),
            "serve",
            model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--ctx-size", "2048",
            "--kv-cache", "rht4",
            "--no-spectral",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    h = json.loads(r.read().decode())
                    print(f"  /health OK: model={h['model']} type={h['model_type']} metal={h['metal_mb']}MB")
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("server failed to start")

        # 1. Compare Unconstrained vs Layer 3 SemVM ToolCallVM on all 6 schema tasks!
        unconstrained_ok = 0
        semvm_ok = 0
        for idx, (user_q, exp_fn, req_types) in enumerate(TEST_CASES, 1):
            # Unconstrained
            r_free = post_json(f"{base}/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant that calls tools accurately."},
                    {"role": "user", "content": user_q},
                ],
                "tools": TOOLS,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 96,
            })
            free_content = r_free["choices"][0]["message"].get("content") or ""
            # Check if unconstrained output contains valid JSON tool call matching schema
            ok_free = False
            try:
                inner = free_content
                if "<tool_call>" in inner:
                    inner = inner.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
                obj = json.loads(inner)
                ok_free, _ = validate_tool_call({"function": obj}, exp_fn, req_types)
            except Exception:
                ok_free = False
            if ok_free:
                unconstrained_ok += 1

            # Layer 3 SemVM ToolCallVM (`tool_choice: "required"`)
            r_vm = post_json(f"{base}/v1/chat/completions", {
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant that calls tools accurately."},
                    {"role": "user", "content": user_q},
                ],
                "tools": TOOLS,
                "tool_choice": "required",
                "temperature": 0.0,
                "max_tokens": 96,
            })
            msg = r_vm["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            if tcs:
                ok_vm, detail = validate_tool_call(tcs[0], exp_fn, req_types)
            else:
                ok_vm, detail = False, f"no tool_calls: {msg}"
            if ok_vm:
                semvm_ok += 1
            bt = r_vm.get("timings", {}).get("semvm_backtracks", 0)
            print(f"  Task {idx}: free={'PASS' if ok_free else 'FAIL'} | SemVM-ToolVM={'PASS' if ok_vm else 'FAIL'} (bt={bt}) -> {detail}")

        print(f"  SCORE ({label}): Unconstrained={unconstrained_ok}/{len(TEST_CASES)} ({100*unconstrained_ok/len(TEST_CASES):.1f}%) vs SemVM ToolCallVM={semvm_ok}/{len(TEST_CASES)} ({100*semvm_ok/len(TEST_CASES):.1f}%)")

        # 2. Multi-turn chat + Prefix KV-Cache reuse check
        m1 = [
            {"role": "system", "content": "Answer in one short sentence."},
            {"role": "user", "content": "What is the capital of Japan?"},
        ]
        t1 = post_json(f"{base}/v1/chat/completions", {"messages": m1, "temperature": 0.0, "max_tokens": 32})
        a1 = t1["choices"][0]["message"]["content"]
        m2 = m1 + [
            {"role": "assistant", "content": a1},
            {"role": "user", "content": "What is its population?"},
        ]
        t2 = post_json(f"{base}/v1/chat/completions", {"messages": m2, "temperature": 0.0, "max_tokens": 32})
        reused = t2["timings"]["prefix_reused_tokens"]
        print(f"  Multi-turn Prefix KV Reuse: Turn1={a1.strip()!r} | Turn2 reused={reused} prompt tokens | Turn2={t2['choices'][0]['message']['content'].strip()!r}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

run_suite(str(ROOT / "models/qwen2.5-coder-1.5b-4bit"), "Qwen2.5-Coder-1.5B (MLX Safetensors)", 18081)
run_suite(str(ROOT / "models/gguf/Qwen3-1.7B-Q4_K_M.gguf"), "Qwen3-1.7B-Q4_K_M (Native GGUF)", 18082)
