"""
Fair 5-Arm Head-to-Head Benchmark v2 on Apple Silicon (M4) — Layer 3 Next-Level:
  A1) Unconstrained (1x greedy)
  A2) Unconstrained Best-of-4 + 1 Public Example (graded on SEPARATE hidden tests!)
  B)  SemVM + Nominal Unit Types (greedy, max_backtracks=0)
  C)  SemVM + Nominal Unit Types + R_t Backtracking (1x, NO execution oracle!)
  D)  SemVM + Nominal Unit Types + R_t + Execution-Guided Tree Search (EGTS, <=4 branches,
      verified on 1 Public Example, graded on SEPARATE hidden tests!)

Scientific Integrity:
  - Every task has 1 PUBLIC example test + 2 SEPARATE HIDDEN tests (3 total).
  - Neither A2 nor D EVER sees the hidden tests during generation.
  - Passing Exec Pass@1 requires Static Soundness AND passing ALL 3 tests (public + both hidden).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from bench_compare import (  # noqa: E402
    HOST_FNS,
    approx_equal,
    eval_typedpipe,
    make_env,
    strip_markdown_generously,
)
from semvm_mlx import (  # noqa: E402
    SemVMLib,
    generate_unconstrained_best_of_k_mlx,
    generate_unconstrained_mlx,
    generate_with_semvm_mlx,
)


NOMINAL_SCHEMA_BASE = """
NEWTYPE Money Float
NEWTYPE Rate Float
NEWTYPE Cents Int
NEWTYPE Currency Str
STRUCT Billing currency:Currency tax_rate:Rate autopay:Bool credit_limit:Money
STRUCT Org id:Int name:Str plan:Str seats:Int tier_level:Int billing:Billing
STRUCT User id:Int name:Str email:Str age:Int active:Bool score:Int rating:Float org:Org
STRUCT Order id:Int subtotal:Money discount_rate:Rate amount_cents:Cents paid:Bool item_count:Int
FN to_str Int -> Str
FN float_to_str Float -> Str
FN to_float Int -> Float
FN round_int Money -> Int
FN concat Str Str -> Str
FN apply_discount Money Rate -> Money
FN calc_tax Money Rate -> Money
FN clamp_int Int Int Int -> Int
FN max_int Int Int -> Int
FN min_int Int Int -> Int
FN max_float Money Money -> Money
FN format_money Money Currency -> Str
FN apply_fee Money Money -> Money
FN apply_fee_int Cents Cents -> Cents
FN str_len Str -> Int
VAR user User
VAR order Order
"""


@dataclass
class TaskV2:
    id: str
    tier: str
    schema: str
    instruction: str
    public_test: tuple[dict[str, Any], Any]
    hidden_tests: list[tuple[dict[str, Any], Any]]


def build_tasks_v2() -> list[TaskV2]:
    def sc(goal: str) -> str:
        return NOMINAL_SCHEMA_BASE.strip() + f"\nGOAL {goal}\n"

    return [
        # --- Tier A: Deep Struct Traversal & Nominal Units ---
        TaskV2(
            "A1_deep_currency",
            "A:Struct",
            sc("Currency"),
            "Return the currency (`Currency`) from the user's organization's billing settings.",
            (make_env(currency="$"), "$"),
            [(make_env(currency="EUR "), "EUR "), (make_env(currency="GBP "), "GBP ")],
        ),
        TaskV2(
            "A2_deep_tax_amount",
            "A:Struct",
            sc("Money"),
            "Return the tax amount (`Money`) on `order.subtotal` using `calc_tax` and the user's org billing `tax_rate`.",
            (make_env(subtotal=200.0, tax_rate=0.15), 30.0),
            [
                (make_env(subtotal=50.0, tax_rate=0.08), 4.0),
                (make_env(subtotal=120.0, tax_rate=0.25), 30.0),
            ],
        ),
        TaskV2(
            "A3_org_autopay_guard",
            "A:Struct",
            sc("Bool"),
            "Return true iff the user is active AND their organization's billing has autopay enabled AND `order.paid` is true.",
            (make_env(user_active=True, autopay=True, paid=True), True),
            [
                (make_env(user_active=True, autopay=False, paid=True), False),
                (make_env(user_active=False, autopay=True, paid=True), False),
            ],
        ),
        TaskV2(
            "A4_user_org_label",
            "A:Struct",
            sc("Str"),
            "Return the string `user.name + \"@\" + user.org.name` (using the actual variable values, not literal names).",
            (make_env(user_name="Ada", org_name="Acme"), "Ada@Acme"),
            [
                (make_env(user_name="Linus", org_name="Kernel"), "Linus@Kernel"),
                (make_env(user_name="Grace", org_name="Navy"), "Grace@Navy"),
            ],
        ),
        TaskV2(
            "A5_credit_headroom",
            "A:Struct",
            sc("Money"),
            "Return the remaining credit headroom (`Money`): user's org billing `credit_limit` minus `order.subtotal`.",
            (make_env(credit_limit=1000.0, subtotal=250.0), 750.0),
            [
                (make_env(credit_limit=500.0, subtotal=125.5), 374.5),
                (make_env(credit_limit=2000.0, subtotal=1999.0), 1.0),
            ],
        ),
        # --- Tier B: Strict Typing & Nominal Unit Isolation ---
        TaskV2(
            "B1_adult_active_tag",
            "B:Cond",
            sc("Str"),
            "If `user.age >= 18 && user.active`, return `user.org.plan`, otherwise return `\"guest\"`.",
            (make_env(user_age=25, user_active=True, org_plan="pro"), "pro"),
            [
                (make_env(user_age=16, user_active=True, org_plan="pro"), "guest"),
                (make_env(user_age=30, user_active=False, org_plan="enterprise"), "guest"),
            ],
        ),
        TaskV2(
            "B2_int_float_conversion",
            "B:Cond",
            sc("Float"),
            "Convert `order.item_count` (Int) to Float with `to_float`, then multiply it by `user.rating` (Float) and return the result.",
            (make_env(item_count=4, user_rating=4.5), 18.0),
            [
                (make_env(item_count=3, user_rating=2.0), 6.0),
                (make_env(item_count=5, user_rating=3.5), 17.5),
            ],
        ),
        TaskV2(
            "B3_seat_price_tier",
            "B:Cond",
            sc("Int"),
            "If `user.org.seats > 10`, return `user.org.seats * 8`, else return `user.org.seats * 12`.",
            (make_env(org_seats=20), 160),
            [
                (make_env(org_seats=5), 60),
                (make_env(org_seats=10), 120),
            ],
        ),
        TaskV2(
            "B4_discount_or_full",
            "B:Cond",
            sc("Money"),
            "If `user.org.tier_level >= 2`, return `apply_discount(order.subtotal, order.discount_rate)`, else return `order.subtotal`.",
            (make_env(org_tier=3, subtotal=100.0, discount_rate=0.25), 75.0),
            [
                (make_env(org_tier=1, subtotal=100.0, discount_rate=0.25), 100.0),
                (make_env(org_tier=2, subtotal=80.0, discount_rate=0.10), 72.0),
            ],
        ),
        TaskV2(
            "B5_rounded_discounted_int",
            "B:Cond",
            sc("Int"),
            "Apply `order.discount_rate` (Rate) to `order.subtotal` (Money) using `apply_discount`, then convert the resulting Money to Int using `round_int` and return it.",
            (make_env(subtotal=100.0, discount_rate=0.15), 85),
            [
                (make_env(subtotal=200.0, discount_rate=0.25), 150),
                (make_env(subtotal=80.0, discount_rate=0.10), 72),
            ],
        ),
        # --- Tier C: Multi-Step Pipelines ---
        TaskV2(
            "C1_discounted_plus_tax",
            "C:Pipe",
            sc("Money"),
            "First compute `net: Money = apply_discount(order.subtotal, order.discount_rate);`, then compute `tax: Money = calc_tax(net, user.org.billing.tax_rate);`, then return `net + tax`.",
            (make_env(subtotal=100.0, discount_rate=0.20, tax_rate=0.10), 88.0),
            [
                (make_env(subtotal=200.0, discount_rate=0.50, tax_rate=0.20), 120.0),
                (make_env(subtotal=50.0, discount_rate=0.0, tax_rate=0.10), 55.0),
            ],
        ),
        TaskV2(
            "C2_formatted_final_price",
            "C:Pipe",
            sc("Str"),
            "Compute the discounted subtotal `apply_discount(order.subtotal, order.discount_rate)` and format it using `format_money` with `user.org.billing.currency`.",
            (make_env(subtotal=100.0, discount_rate=0.20, currency="$"), "$80.00"),
            [
                (make_env(subtotal=50.0, discount_rate=0.10, currency="EUR "), "EUR 45.00"),
                (make_env(subtotal=250.0, discount_rate=0.50, currency="$"), "$125.00"),
            ],
        ),
        TaskV2(
            "C3_clamped_bonus_score",
            "C:Pipe",
            sc("Int"),
            "Compute `raw: Int = user.score + user.org.tier_level * 10;` and return `clamp_int(raw, 0, 100)`.",
            (make_env(user_score=85, org_tier=3), 100),
            [
                (make_env(user_score=40, org_tier=2), 60),
                (make_env(user_score=95, org_tier=1), 100),
            ],
        ),
        TaskV2(
            "C4_user_badge_with_age",
            "C:Pipe",
            sc("Str"),
            "Return `concat(user.name, \" (\" + to_str(user.age) + \")\")`.",
            (make_env(user_name="Ada", user_age=29), "Ada (29)"),
            [
                (make_env(user_name="Bob", user_age=42), "Bob (42)"),
                (make_env(user_name="Zoe", user_age=19), "Zoe (19)"),
            ],
        ),
        TaskV2(
            "C5_min_payable_floor",
            "C:Pipe",
            sc("Money"),
            "Compute discounted price `apply_discount(order.subtotal, order.discount_rate)`, then return `max_float(discounted, 10.0)` so the Money amount never drops below 10.0.",
            (make_env(subtotal=100.0, discount_rate=0.20), 80.0),
            [
                (make_env(subtotal=12.0, discount_rate=0.50), 10.0),
                (make_env(subtotal=5.0, discount_rate=0.10), 10.0),
            ],
        ),
        # --- Tier D: Confusable Types & Garden-Path Traps ---
        TaskV2(
            "D1_cents_vs_float_fee",
            "D:Trap",
            sc("Cents"),
            "Add a fixed fee of `250` cents to `order.amount_cents` using `apply_fee_int(order.amount_cents, 250)` and return that Cents result directly.",
            (make_env(amount_cents=1000), 1250),
            [
                (make_env(amount_cents=500), 750),
                (make_env(amount_cents=0), 250),
            ],
        ),
        TaskV2(
            "D2_float_fee_formatted",
            "D:Trap",
            sc("Str"),
            "Add a Money fee of `4.5` to `order.subtotal` using `apply_fee`, then format that Money with `format_money` and `user.org.billing.currency` (do not add tax).",
            (make_env(subtotal=20.0, currency="$"), "$24.50"),
            [
                (make_env(subtotal=10.5, currency="£"), "£15.00"),
                (make_env(subtotal=0.5, currency="$"), "$5.00"),
            ],
        ),
        TaskV2(
            "D3_tier_str_vs_int_check",
            "D:Trap",
            sc("Bool"),
            "Return true iff `user.org.plan == \"enterprise\" || (user.org.tier_level >= 3 && user.rating >= 4.0)`.",
            (make_env(org_plan="enterprise", org_tier=1, user_rating=2.0), True),
            [
                (make_env(org_plan="pro", org_tier=3, user_rating=4.5), True),
                (make_env(org_plan="pro", org_tier=3, user_rating=3.5), False),
            ],
        ),
        TaskV2(
            "D4_name_len_plus_seats",
            "D:Trap",
            sc("Int"),
            "Return `str_len(user.name) + str_len(user.org.name) + user.org.seats`.",
            (make_env(user_name="Ada", org_name="Acme", org_seats=10), 17),
            [
                (make_env(user_name="Grace", org_name="Navy", org_seats=5), 14),
                (make_env(user_name="Li", org_name="AI", org_seats=1), 5),
            ],
        ),
        TaskV2(
            "D5_conditional_formatted_invoice",
            "D:Trap",
            sc("Str"),
            "If `order.paid`, return `concat(\"PAID: \", format_money(order.subtotal, user.org.billing.currency))`, else return `concat(\"DUE: \", format_money(apply_fee(order.subtotal, 5.0), user.org.billing.currency))`.",
            (make_env(paid=True, subtotal=50.0, currency="$"), "PAID: $50.00"),
            [
                (make_env(paid=False, subtotal=50.0, currency="$"), "DUE: $55.00"),
                (make_env(paid=False, subtotal=20.0, currency="EUR "), "DUE: EUR 25.00"),
            ],
        ),
    ]


SYSTEM_PROMPT_V2 = """You write concise programs in `TypedPipe`, a strictly typed language with nominal unit types (`Money`, `Rate`, `Cents`, `Currency`).
Syntax rules:
- Optional short `let <name>: <Type> = <expr>;` bindings (keep concise, <= 4 lets).
- Final statement: `return <expr>;`
- Units are strict (`Money` != `Rate` != `Float`, `Cents` != `Int`); numeric literals like `4.5` or `250` match the expected unit.
- Conditionals: `if <BoolExpr> { <Expr> } else { <Expr> }`
- Output ONLY valid TypedPipe code. No explanations, no markdown fences."""


def format_prompt_ids(tokenizer, task: TaskV2) -> list[int]:
    user_msg = (
        f"Schema:\n{task.schema.strip()}\n\n"
        f"Task: {task.instruction}\n"
        f"Write the concise TypedPipe program now:"
    )
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = f"{SYSTEM_PROMPT_V2}\n\n{user_msg}\n"
    return tokenizer.encode(prompt)


def check_one_test(code: str, test_pair: tuple[dict[str, Any], Any]) -> tuple[bool, str]:
    env_vars, expected = test_pair
    try:
        got = eval_typedpipe(code, env_vars, HOST_FNS)
        if approx_equal(got, expected):
            return True, ""
        return False, f"got {got!r}, expected {expected!r}"
    except Exception as e:
        return False, f"eval err: {e}"


def grade_task_v2(
    semvm: SemVMLib, task: TaskV2, raw_code: str, strip_md: bool
) -> tuple[bool, bool, bool, str]:
    """Returns (static_ok, public_ok, all_hidden_ok, err_msg)."""
    code = strip_markdown_generously(raw_code) if strip_md else raw_code.strip()
    static_ok = semvm.verify_static(task.schema, code)
    pub_ok, pub_err = check_one_test(code, task.public_test)
    hid_ok = True
    hid_err = ""
    for ht in task.hidden_tests:
        ok, err = check_one_test(code, ht)
        if not ok:
            hid_ok = False
            hid_err = err
            break
    all_ok = static_ok and pub_ok and hid_ok
    return static_ok, (static_ok and pub_ok), all_ok, (pub_err or hid_err)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Arm SemVM v2 (Nominal + EGTS) Benchmark on M4")
    parser.add_argument(
        "--model",
        default=str(ROOT / "models" / "qwen2.5-coder-1.5b-4bit"),
    )
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--save-json", default=str(ROOT / "benchmarks" / "results_v2_qwen1.5b.json")
    )
    args = parser.parse_args()

    from mlx_lm import load

    print(f"=== Loading MLX model: {args.model} ===")
    t0 = time.perf_counter()
    model, tokenizer = load(args.model)
    print(f"Model loaded in {time.perf_counter() - t0:.2f} s")

    semvm = SemVMLib()
    t1 = time.perf_counter()
    trie_ptr, vocab_size, eos_id = semvm.build_trie_from_hf_tokenizer(tokenizer)
    print(
        f"Built Rust CSR TokenTrie (|V|={vocab_size}, eos={eos_id}) in {(time.perf_counter()-t1)*1000:.1f} ms"
    )

    eos_ids = {eos_id}
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    tasks = build_tasks_v2()[: args.limit]
    arms = [
        ("A1", "A1) Unconstrained 1x"),
        ("A2", "A2) Unconstr. Bo4+Ex"),
        ("B",  "B)  SemVM+Nom Greedy"),
        ("C",  "C)  SemVM+Nom+Rt 1x"),
        ("D",  "D)  SemVM+Nom+EGTS<=4"),
    ]
    agg = {
        k: {
            "static": 0,
            "exec": 0,
            "wall_ms": 0.0,
            "semvm_ms": 0.0,
            "steps": 0,
            "tier1": 0,
            "bt": 0,
            "cands": 0,
        }
        for k, _ in arms
    }
    results = []

    try:
        print(f"\nRunning {len(tasks)} tasks × 5 arms (1 public example, 2 hidden eval tests)...\n")
        for idx, task in enumerate(tasks, 1):
            prompt_ids = format_prompt_ids(tokenizer, task)

            # Public-only verifier (NEVER sees hidden_tests!)
            def pub_ver_unconstrained(raw: str, t: TaskV2 = task) -> bool:
                c = strip_markdown_generously(raw)
                return semvm.verify_static(t.schema, c) and check_one_test(c, t.public_test)[0]

            def pub_ver_semvm(code: str, t: TaskV2 = task) -> bool:
                return check_one_test(code.strip(), t.public_test)[0]

            # A1) Unconstrained 1x
            tr_a1 = generate_unconstrained_mlx(model, tokenizer, prompt_ids, eos_ids, args.max_steps)
            g_a1 = grade_task_v2(semvm, task, tr_a1.code, strip_md=True)

            # A2) Unconstrained Best-of-4 + Public Example Verifier
            tr_a2 = generate_unconstrained_best_of_k_mlx(
                model,
                tokenizer,
                prompt_ids,
                eos_ids,
                public_verifier=pub_ver_unconstrained,
                max_candidates=args.max_candidates,
                max_steps=args.max_steps,
                sample_temp=0.6,
            )
            g_a2 = grade_task_v2(semvm, task, tr_a2.code, strip_md=True)

            # B) SemVM + Nominal Types (greedy, no BT)
            tr_b = generate_with_semvm_mlx(
                semvm,
                trie_ptr,
                vocab_size,
                model,
                tokenizer,
                prompt_ids,
                task.schema,
                temperature=0.7,
                max_backtracks=0,
                max_steps=args.max_steps,
            )
            g_b = grade_task_v2(semvm, task, tr_b.code, strip_md=False)

            # C) SemVM + Nominal Types + R_t Backtracking (1x, NO execution oracle!)
            tr_c = generate_with_semvm_mlx(
                semvm,
                trie_ptr,
                vocab_size,
                model,
                tokenizer,
                prompt_ids,
                task.schema,
                temperature=0.7,
                entropy_threshold=0.25,
                friction_step_threshold=0.80,
                friction_budget=3.5,
                max_backtracks=3,
                max_steps=args.max_steps,
            )
            g_c = grade_task_v2(semvm, task, tr_c.code, strip_md=False)

            # D) SemVM + Nominal Types + Execution-Guided Tree Search (<=4 candidates)
            # Greedy-first Candidate 1 (`friction_budget=0.0`) guarantees monotonicity >= B,
            # then activates best-first KV rewind + R_t escape on any contract rejection!
            tr_d = generate_with_semvm_mlx(
                semvm,
                trie_ptr,
                vocab_size,
                model,
                tokenizer,
                prompt_ids,
                task.schema,
                temperature=0.7,
                entropy_threshold=0.20,
                friction_step_threshold=0.80,
                friction_budget=0.0,
                max_backtracks=4,
                max_steps=args.max_steps,
                public_verifier=pub_ver_semvm,
                max_candidates=args.max_candidates,
            )
            g_d = grade_task_v2(semvm, task, tr_d.code, strip_md=False)

            for key, tr, (st, _, ex, _) in [
                ("A1", tr_a1, g_a1),
                ("A2", tr_a2, g_a2),
                ("B", tr_b, g_b),
                ("C", tr_c, g_c),
                ("D", tr_d, g_d),
            ]:
                a = agg[key]
                a["static"] += int(st)
                a["exec"] += int(ex)
                a["wall_ms"] += tr.wall_ms
                a["semvm_ms"] += tr.semvm_ms
                a["steps"] += tr.steps
                a["tier1"] += tr.tier1_hits
                a["bt"] += tr.backtracks
                a["cands"] += tr.candidates_tried

            def bdg(g: tuple[bool, bool, bool, str]) -> str:
                if g[2]:
                    return "PASS"
                if g[0]:
                    return "WRONG"
                return "ERR"

            print(
                f"[{idx:02d}/{len(tasks)}] {task.id:32s} | "
                f"A1:{bdg(g_a1):5s} | A2:{bdg(g_a2):5s} | "
                f"B:{bdg(g_b):5s} | C:{bdg(g_c):5s} | "
                f"D:{bdg(g_d):5s} (c={tr_d.candidates_tried}, bt={tr_d.backtracks})"
            )

            results.append(
                {
                    "task_id": task.id,
                    "tier": task.tier,
                    "A1": {"static": g_a1[0], "exec": g_a1[2], "code": tr_a1.code, "err": g_a1[3], "ms": tr_a1.wall_ms},
                    "A2": {"static": g_a2[0], "exec": g_a2[2], "code": tr_a2.code, "err": g_a2[3], "ms": tr_a2.wall_ms, "cands": tr_a2.candidates_tried},
                    "B":  {"static": g_b[0],  "exec": g_b[2],  "code": tr_b.code,  "err": g_b[3],  "ms": tr_b.wall_ms},
                    "C":  {"static": g_c[0],  "exec": g_c[2],  "code": tr_c.code,  "err": g_c[3],  "ms": tr_c.wall_ms, "bt": tr_c.backtracks},
                    "D":  {"static": g_d[0],  "exec": g_d[2],  "code": tr_d.code,  "err": g_d[3],  "ms": tr_d.wall_ms, "bt": tr_d.backtracks, "cands": tr_d.candidates_tried, "semvm_ms": tr_d.semvm_ms},
                }
            )

        n = len(tasks)
        print("\n" + "=" * 100)
        print(f"FINAL 5-ARM BENCHMARK SUMMARY v2 (Nominal Units + EGTS, N={n}, Hidden Test Evaluation)")
        print("=" * 100)
        print(
            f"{'Condition':22s} | {'Static Valid':>12s} | {'Hidden Pass':>12s} | "
            f"{'Avg Wall':>10s} | {'SemVM OH':>10s} | {'Cands':>5s} | {'BT':>4s}"
        )
        print("-" * 100)
        for key, label in arms:
            a = agg[key]
            st_pct = 100.0 * a["static"] / n
            ex_pct = 100.0 * a["exec"] / n
            avg_wall = a["wall_ms"] / n
            avg_oh = a["semvm_ms"] / n
            oh_pct = (100.0 * a["semvm_ms"] / a["wall_ms"]) if a["wall_ms"] > 0 else 0.0
            avg_c = a["cands"] / n
            print(
                f"{label:22s} | {a['static']:2d}/{n} ({st_pct:5.1f}%) | "
                f"{a['exec']:2d}/{n} ({ex_pct:5.1f}%) | "
                f"{avg_wall:7.1f} ms | {avg_oh:4.1f}ms({oh_pct:3.1f}%) | "
                f"{avg_c:5.2f} | {a['bt']:4d}"
            )
        print("=" * 100)

        out_path = pathlib.Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2))
        print(f"\nSaved detailed results to {out_path}")
    finally:
        semvm.lib.semvm_trie_free(trie_ptr)


if __name__ == "__main__":
    main()
