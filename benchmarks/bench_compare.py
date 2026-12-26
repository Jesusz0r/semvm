"""
Head-to-Head 3-Way Benchmark on Apple Silicon (M4):
  A) Unconstrained (standard MLX greedy decoding, markdown fences generously stripped)
  B) SemVM Greedy (Bidirectional Type-Reachability VM + CSR TokenTrie, max_backtracks=0)
  C) SemVM + R_t  (Full Rejection-Mass Backtracking + KV-Cache Rewind, max_backtracks=6)

Evaluates 20 TypedPipe program synthesis tasks with hidden execution test cases.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from semvm_mlx import (  # noqa: E402
    SemVMLib,
    generate_unconstrained_mlx,
    generate_with_semvm_mlx,
)


# ---------------------------------------------------------------------------
# Deterministic TypedPipe Evaluator (mirrors crates/semvm-core/src/eval.rs)
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(
    r"""
    \s*(?:
      (?P<STR>"(?:\\["\\nt]|[^"\\])*")
      | (?P<FLOAT>\d+\.\d+)
      | (?P<INT>\d+)
      | (?P<OP2>==|!=|<=|>=|&&|\|\|)
      | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
      | (?P<OP1>[:;,.=<>+\-*/(){}])
    )
    """,
    re.VERBOSE,
)


def tokenize_typedpipe(src: str) -> list[tuple[str, str]]:
    pos = 0
    tokens: list[tuple[str, str]] = []
    n = len(src)
    while pos < n:
        if src[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(src, pos)
        if not m:
            raise ValueError(f"Lex error at pos {pos}: {src[pos:pos+12]!r}")
        kind = m.lastgroup
        assert kind is not None
        val = m.group(kind)
        tokens.append((kind, val))
        pos = m.end()
    return tokens


class TypedPipeEvaluator:
    def __init__(self, tokens: list[tuple[str, str]], env_vars: dict[str, Any], fns: dict[str, Callable]):
        self.toks = tokens
        self.pos = 0
        self.vars = dict(env_vars)
        self.fns = fns

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def next(self) -> tuple[str, str]:
        if self.pos >= len(self.toks):
            raise ValueError("Unexpected EOF")
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def expect_val(self, expected: str) -> None:
        _, v = self.next()
        if v != expected:
            raise ValueError(f"Expected {expected!r}, got {v!r}")

    def run(self) -> Any:
        while self.peek() is not None:
            k, v = self.peek()
            if k == "IDENT" and v == "let":
                self.next()
                nk, name = self.next()
                if nk != "IDENT":
                    raise ValueError(f"Expected ident after let, got {name!r}")
                self.expect_val(":")
                self.skip_type()
                self.expect_val("=")
                val = self.eval_or()
                self.expect_val(";")
                self.vars[name] = val
            elif k == "IDENT" and v == "return":
                self.next()
                val = self.eval_or()
                self.expect_val(";")
                return val
            else:
                raise ValueError(f"Unexpected token {(k, v)} at statement level")
        raise ValueError("Missing return statement")

    def skip_type(self) -> None:
        k, _ = self.next()
        if k != "IDENT":
            raise ValueError("Expected type name")
        if self.peek() == ("OP1", "<"):
            self.next()
            self.skip_type()
            self.expect_val(">")

    def eval_or(self) -> Any:
        lhs = self.eval_and()
        while self.peek() == ("OP2", "||"):
            self.next()
            rhs = self.eval_and()
            if not (isinstance(lhs, bool) and isinstance(rhs, bool)):
                raise TypeError("|| requires Bool")
            lhs = lhs or rhs
        return lhs

    def eval_and(self) -> Any:
        lhs = self.eval_cmp()
        while self.peek() == ("OP2", "&&"):
            self.next()
            rhs = self.eval_cmp()
            if not (isinstance(lhs, bool) and isinstance(rhs, bool)):
                raise TypeError("&& requires Bool")
            lhs = lhs and rhs
        return lhs

    def eval_cmp(self) -> Any:
        lhs = self.eval_add()
        while self.peek() is not None and self.peek()[1] in ("==", "!=", "<", "<=", ">", ">="):
            _, op = self.next()
            rhs = self.eval_add()
            if type(lhs) is not type(rhs):
                raise TypeError(f"Comparison type mismatch: {type(lhs)} vs {type(rhs)}")
            if op == "==":
                lhs = lhs == rhs
            elif op == "!=":
                lhs = lhs != rhs
            elif op == "<":
                lhs = lhs < rhs
            elif op == "<=":
                lhs = lhs <= rhs
            elif op == ">":
                lhs = lhs > rhs
            elif op == ">=":
                lhs = lhs >= rhs
        return lhs

    def eval_add(self) -> Any:
        lhs = self.eval_mul()
        while self.peek() is not None and self.peek()[1] in ("+", "-"):
            _, op = self.next()
            rhs = self.eval_mul()
            if type(lhs) is not type(rhs):
                raise TypeError(f"+/- type mismatch: {type(lhs)} vs {type(rhs)}")
            lhs = (lhs + rhs) if op == "+" else (lhs - rhs)
        return lhs

    def eval_mul(self) -> Any:
        lhs = self.eval_postfix()
        while self.peek() is not None and self.peek()[1] in ("*", "/"):
            _, op = self.next()
            rhs = self.eval_postfix()
            if type(lhs) is not type(rhs):
                raise TypeError(f"*/ type mismatch: {type(lhs)} vs {type(rhs)}")
            if op == "*":
                lhs = lhs * rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError("division by zero")
                lhs = (lhs // rhs) if isinstance(lhs, int) else (lhs / rhs)
        return lhs

    def eval_postfix(self) -> Any:
        val = self.eval_primary()
        while self.peek() == ("OP1", "."):
            self.next()
            fk, field = self.next()
            if fk != "IDENT" or not isinstance(val, dict) or field not in val:
                raise KeyError(f"Invalid field access .{field}")
            val = val[field]
        return val

    def eval_primary(self) -> Any:
        k, v = self.next()
        if k == "INT":
            return int(v)
        if k == "FLOAT":
            return float(v)
        if k == "STR":
            return bytes(v[1:-1], "utf-8").decode("unicode_escape")
        if k == "OP1" and v == "-":
            inner = self.eval_primary()
            if isinstance(inner, bool) or not isinstance(inner, (int, float)):
                raise TypeError("unary minus on non-number")
            return -inner
        if k == "OP1" and v == "(":
            val = self.eval_or()
            self.expect_val(")")
            return val
        if k == "IDENT" and v == "true":
            return True
        if k == "IDENT" and v == "false":
            return False
        if k == "IDENT" and v == "if":
            cond = self.eval_or()
            if not isinstance(cond, bool):
                raise TypeError("if condition must be Bool")
            self.expect_val("{")
            t_val = self.eval_or()
            self.expect_val("}")
            self.expect_val("else")
            self.expect_val("{")
            e_val = self.eval_or()
            self.expect_val("}")
            return t_val if cond else e_val
        if k == "IDENT":
            if self.peek() == ("OP1", "("):
                self.next()
                args = []
                if self.peek() != ("OP1", ")"):
                    while True:
                        args.append(self.eval_or())
                        if self.peek() == ("OP1", ","):
                            self.next()
                        else:
                            break
                self.expect_val(")")
                if v not in self.fns:
                    raise NameError(f"Unknown function {v}")
                return self.fns[v](*args)
            if v not in self.vars:
                raise NameError(f"Undefined var {v}")
            return self.vars[v]
        raise ValueError(f"Unexpected token {(k, v)}")


def eval_typedpipe(code: str, env_vars: dict[str, Any], fns: dict[str, Callable]) -> Any:
    toks = tokenize_typedpipe(code)
    return TypedPipeEvaluator(toks, env_vars, fns).run()


def approx_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-3
    return type(a) is type(b) and a == b


def strip_markdown_generously(raw: str) -> str:
    """Generously extract code from markdown fences for the unconstrained baseline."""
    s = raw.strip()
    m = re.search(r"```[a-zA-Z0-9_-]*\n(.*?)```", s, re.DOTALL)
    if m:
        return m.group(1).strip()
    return s


# ---------------------------------------------------------------------------
# Standard Host Functions & 20-Task Suite
# ---------------------------------------------------------------------------

HOST_FNS: dict[str, Callable] = {
    "to_str": lambda x: str(x),
    "float_to_str": lambda x: f"{x:.2f}",
    "to_float": lambda x: float(x),
    "round_int": lambda x: int(round(x)),
    "concat": lambda a, b: a + b,
    "apply_discount": lambda price, rate: price * (1.0 - rate),
    "calc_tax": lambda amount, rate: amount * rate,
    "clamp_int": lambda v, lo, hi: max(lo, min(hi, v)),
    "max_int": lambda a, b: max(a, b),
    "min_int": lambda a, b: min(a, b),
    "max_float": lambda a, b: max(a, b),
    "format_money": lambda amt, cur: f"{cur}{amt:.2f}",
    "apply_fee": lambda amt, fee: amt + fee,
    "apply_fee_int": lambda cents, fee_cents: cents + fee_cents,
    "str_len": lambda s: len(s),
}


@dataclass
class Task:
    id: str
    tier: str
    schema: str
    instruction: str
    tests: list[tuple[dict[str, Any], Any]]


CORE_SCHEMA_BASE = """
STRUCT Billing currency:Str tax_rate:Float autopay:Bool credit_limit:Float
STRUCT Org id:Int name:Str plan:Str seats:Int tier_level:Int billing:Billing
STRUCT User id:Int name:Str email:Str age:Int active:Bool score:Int rating:Float org:Org
STRUCT Order id:Int subtotal:Float discount_rate:Float amount_cents:Int paid:Bool item_count:Int
FN to_str Int -> Str
FN float_to_str Float -> Str
FN to_float Int -> Float
FN round_int Float -> Int
FN concat Str Str -> Str
FN apply_discount Float Float -> Float
FN calc_tax Float Float -> Float
FN clamp_int Int Int Int -> Int
FN max_int Int Int -> Int
FN min_int Int Int -> Int
FN max_float Float Float -> Float
FN format_money Float Str -> Str
FN apply_fee Float Float -> Float
FN apply_fee_int Int Int -> Int
FN str_len Str -> Int
VAR user User
VAR order Order
"""


def make_env(
    *,
    user_name="Ada",
    user_email="ada@acme.io",
    user_age=29,
    user_active=True,
    user_score=85,
    user_rating=4.5,
    org_name="Acme",
    org_plan="pro",
    org_seats=20,
    org_tier=2,
    currency="$",
    tax_rate=0.10,
    autopay=True,
    credit_limit=5000.0,
    subtotal=100.0,
    discount_rate=0.20,
    amount_cents=10000,
    paid=True,
    item_count=3,
) -> dict[str, Any]:
    return {
        "user": {
            "id": 1,
            "name": user_name,
            "email": user_email,
            "age": user_age,
            "active": user_active,
            "score": user_score,
            "rating": user_rating,
            "org": {
                "id": 10,
                "name": org_name,
                "plan": org_plan,
                "seats": org_seats,
                "tier_level": org_tier,
                "billing": {
                    "currency": currency,
                    "tax_rate": tax_rate,
                    "autopay": autopay,
                    "credit_limit": credit_limit,
                },
            },
        },
        "order": {
            "id": 99,
            "subtotal": subtotal,
            "discount_rate": discount_rate,
            "amount_cents": amount_cents,
            "paid": paid,
            "item_count": item_count,
        },
    }


def build_tasks() -> list[Task]:
    def sc(goal: str) -> str:
        return CORE_SCHEMA_BASE.strip() + f"\nGOAL {goal}\n"

    return [
        # --- Tier A: Deep Struct Traversal & Type Traps ---
        Task(
            "A1_deep_currency",
            "A:Struct",
            sc("Str"),
            "Return the currency string from the user's organization's billing settings.",
            [(make_env(currency="$"), "$"), (make_env(currency="EUR "), "EUR ")],
        ),
        Task(
            "A2_deep_tax_amount",
            "A:Struct",
            sc("Float"),
            "Return the tax amount on `order.subtotal` using `calc_tax` and the user's org billing `tax_rate`.",
            [
                (make_env(subtotal=200.0, tax_rate=0.15), 30.0),
                (make_env(subtotal=50.0, tax_rate=0.08), 4.0),
            ],
        ),
        Task(
            "A3_org_autopay_guard",
            "A:Struct",
            sc("Bool"),
            "Return true iff the user is active AND their organization's billing has autopay enabled AND `order.paid` is true.",
            [
                (make_env(user_active=True, autopay=True, paid=True), True),
                (make_env(user_active=True, autopay=False, paid=True), False),
                (make_env(user_active=False, autopay=True, paid=True), False),
            ],
        ),
        Task(
            "A4_user_org_label",
            "A:Struct",
            sc("Str"),
            "Return a string formed as `user.name + \"@\" + user.org.name`.",
            [
                (make_env(user_name="Ada", org_name="Acme"), "Ada@Acme"),
                (make_env(user_name="Linus", org_name="Kernel"), "Linus@Kernel"),
            ],
        ),
        Task(
            "A5_credit_headroom",
            "A:Struct",
            sc("Float"),
            "Return the remaining credit headroom: user's org billing `credit_limit` minus `order.subtotal`.",
            [
                (make_env(credit_limit=1000.0, subtotal=250.0), 750.0),
                (make_env(credit_limit=500.0, subtotal=125.5), 374.5),
            ],
        ),
        # --- Tier B: Strict Int/Float Typing & Conditionals ---
        Task(
            "B1_adult_active_tag",
            "B:Cond",
            sc("Str"),
            "If `user.age >= 18 && user.active`, return `user.org.plan`, otherwise return `\"guest\"`.",
            [
                (make_env(user_age=25, user_active=True, org_plan="pro"), "pro"),
                (make_env(user_age=16, user_active=True, org_plan="pro"), "guest"),
                (make_env(user_age=30, user_active=False, org_plan="pro"), "guest"),
            ],
        ),
        Task(
            "B2_int_float_conversion",
            "B:Cond",
            sc("Float"),
            "Convert `order.item_count` (Int) to Float with `to_float`, then multiply it by `user.rating` (Float) and return the result.",
            [
                (make_env(item_count=4, user_rating=4.5), 18.0),
                (make_env(item_count=3, user_rating=2.0), 6.0),
            ],
        ),
        Task(
            "B3_seat_price_tier",
            "B:Cond",
            sc("Int"),
            "If `user.org.seats > 10`, return `user.org.seats * 8`, else return `user.org.seats * 12`.",
            [
                (make_env(org_seats=20), 160),
                (make_env(org_seats=5), 60),
            ],
        ),
        Task(
            "B4_discount_or_full",
            "B:Cond",
            sc("Float"),
            "If `user.org.tier_level >= 2`, return `apply_discount(order.subtotal, order.discount_rate)`, else return `order.subtotal`.",
            [
                (make_env(org_tier=3, subtotal=100.0, discount_rate=0.25), 75.0),
                (make_env(org_tier=1, subtotal=100.0, discount_rate=0.25), 100.0),
            ],
        ),
        Task(
            "B5_rounded_discounted_int",
            "B:Cond",
            sc("Int"),
            "Apply `order.discount_rate` to `order.subtotal` using `apply_discount`, then convert the resulting Float to Int using `round_int` and return it.",
            [
                (make_env(subtotal=100.0, discount_rate=0.15), 85),
                (make_env(subtotal=200.0, discount_rate=0.25), 150),
            ],
        ),
        # --- Tier C: Multi-Step let Pipelines & Function Composition ---
        Task(
            "C1_discounted_plus_tax",
            "C:Pipe",
            sc("Float"),
            "First compute `net: Float = apply_discount(order.subtotal, order.discount_rate);`, then compute `tax: Float = calc_tax(net, user.org.billing.tax_rate);`, then return `net + tax`.",
            [
                (make_env(subtotal=100.0, discount_rate=0.20, tax_rate=0.10), 88.0),
                (make_env(subtotal=200.0, discount_rate=0.50, tax_rate=0.20), 120.0),
            ],
        ),
        Task(
            "C2_formatted_final_price",
            "C:Pipe",
            sc("Str"),
            "Compute the discounted subtotal `apply_discount(order.subtotal, order.discount_rate)` and format it using `format_money` with `user.org.billing.currency`.",
            [
                (make_env(subtotal=100.0, discount_rate=0.20, currency="$"), "$80.00"),
                (make_env(subtotal=50.0, discount_rate=0.10, currency="EUR "), "EUR 45.00"),
            ],
        ),
        Task(
            "C3_clamped_bonus_score",
            "C:Pipe",
            sc("Int"),
            "Compute `raw: Int = user.score + user.org.tier_level * 10;` and return `clamp_int(raw, 0, 100)`.",
            [
                (make_env(user_score=85, org_tier=3), 100),
                (make_env(user_score=40, org_tier=2), 60),
            ],
        ),
        Task(
            "C4_user_badge_with_age",
            "C:Pipe",
            sc("Str"),
            "Return `concat(user.name, \" (\" + to_str(user.age) + \")\")`.",
            [
                (make_env(user_name="Ada", user_age=29), "Ada (29)"),
                (make_env(user_name="Bob", user_age=42), "Bob (42)"),
            ],
        ),
        Task(
            "C5_min_payable_floor",
            "C:Pipe",
            sc("Float"),
            "Compute discounted price `apply_discount(order.subtotal, order.discount_rate)`, then return `max_float(discounted, 10.0)` so the price never drops below 10.0.",
            [
                (make_env(subtotal=100.0, discount_rate=0.20), 80.0),
                (make_env(subtotal=12.0, discount_rate=0.50), 10.0),
            ],
        ),
        # --- Tier D: Confusable Types & Garden-Path Traps ---
        Task(
            "D1_cents_vs_float_fee",
            "D:Trap",
            sc("Int"),
            "Add a fixed fee of `250` cents to `order.amount_cents` using the integer fee function (`apply_fee_int`), and return the Int result.",
            [
                (make_env(amount_cents=1000), 1250),
                (make_env(amount_cents=500), 750),
            ],
        ),
        Task(
            "D2_float_fee_formatted",
            "D:Trap",
            sc("Str"),
            "Add a Float fee of `4.5` to `order.subtotal` using `apply_fee`, then format the Float with `format_money` and `user.org.billing.currency`.",
            [
                (make_env(subtotal=20.0, currency="$"), "$24.50"),
                (make_env(subtotal=10.5, currency="£"), "£15.00"),
            ],
        ),
        Task(
            "D3_tier_str_vs_int_check",
            "D:Trap",
            sc("Bool"),
            "Return true iff `user.org.plan == \"enterprise\" || (user.org.tier_level >= 3 && user.rating >= 4.0)`.",
            [
                (make_env(org_plan="enterprise", org_tier=1, user_rating=2.0), True),
                (make_env(org_plan="pro", org_tier=3, user_rating=4.5), True),
                (make_env(org_plan="pro", org_tier=3, user_rating=3.5), False),
            ],
        ),
        Task(
            "D4_name_len_plus_seats",
            "D:Trap",
            sc("Int"),
            "Return `str_len(user.name) + str_len(user.org.name) + user.org.seats`.",
            [
                (make_env(user_name="Ada", org_name="Acme", org_seats=10), 17),
                (make_env(user_name="Grace", org_name="Navy", org_seats=5), 14),
            ],
        ),
        Task(
            "D5_conditional_formatted_invoice",
            "D:Trap",
            sc("Str"),
            "If `order.paid`, return `concat(\"PAID: \", format_money(order.subtotal, user.org.billing.currency))`, else return `concat(\"DUE: \", format_money(apply_fee(order.subtotal, 5.0), user.org.billing.currency))`.",
            [
                (make_env(paid=True, subtotal=50.0, currency="$"), "PAID: $50.00"),
                (make_env(paid=False, subtotal=50.0, currency="$"), "DUE: $55.00"),
            ],
        ),
    ]


SYSTEM_PROMPT = """You write short programs in `TypedPipe`, a strictly typed language.
Syntax rules:
- Zero or more typed bindings: `let <name>: <Type> = <expr>;`
- Final statement: `return <expr>;`
- Types are strict (`Int` vs `Float` never auto-convert; float literals must have a decimal like `10.0`).
- Conditionals: `if <BoolExpr> { <Expr> } else { <Expr> }`
- Output ONLY valid TypedPipe code (`let ...;` and `return ...;`). No explanations, no comments, no markdown fences."""


def format_prompt_ids(tokenizer, task: Task) -> list[int]:
    user_msg = (
        f"Schema:\n{task.schema.strip()}\n\n"
        f"Task: {task.instruction}\n"
        f"Write the TypedPipe program now:"
    )
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt = f"{SYSTEM_PROMPT}\n\n{user_msg}\n"
    return tokenizer.encode(prompt)


def grade_output(semvm: SemVMLib, task: Task, raw_code: str, strip_md: bool) -> tuple[bool, bool, str]:
    code = strip_markdown_generously(raw_code) if strip_md else raw_code.strip()
    static_ok = semvm.verify_static(task.schema, code)
    exec_ok = True
    err_msg = ""
    for env_vars, expected in task.tests:
        try:
            got = eval_typedpipe(code, env_vars, HOST_FNS)
            if not approx_equal(got, expected):
                exec_ok = False
                err_msg = f"wrong value: got {got!r}, expected {expected!r}"
                break
        except Exception as e:
            exec_ok = False
            err_msg = f"eval err: {e}"
            break
    # Note: strictly typed execution requires static soundness too!
    return static_ok, (static_ok and exec_ok), err_msg


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Way SemVM vs Unconstrained Benchmark on M4")
    parser.add_argument(
        "--model",
        default="mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
        help="MLX model repo or local path",
    )
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--limit", type=int, default=20, help="Number of tasks to run")
    parser.add_argument("--save-json", default="", help="Optional path to save detailed JSON results")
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

    tasks = build_tasks()[: args.limit]
    results = []

    arms = [
        ("unconstrained", "A) Unconstrained"),
        ("semvm_greedy", "B) SemVM (greedy)"),
        ("semvm_rt", "C) SemVM + R_t BT"),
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
            "friction_sum": 0.0,
        }
        for k, _ in arms
    }

    try:
        print(f"\nRunning {len(tasks)} tasks across 3 conditions (M4 unified memory)...\n")
        for idx, task in enumerate(tasks, 1):
            prompt_ids = format_prompt_ids(tokenizer, task)

            # A) Unconstrained
            tr_a = generate_unconstrained_mlx(model, tokenizer, prompt_ids, eos_ids, args.max_steps)
            st_a, ex_a, err_a = grade_output(semvm, task, tr_a.code, strip_md=True)

            # B) SemVM Greedy (no backtracking)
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
            st_b, ex_b, err_b = grade_output(semvm, task, tr_b.code, strip_md=False)

            # C) SemVM + R_t Backtracking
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
                friction_step_threshold=0.75,
                friction_budget=3.0,
                max_backtracks=6,
                max_steps=args.max_steps,
            )
            st_c, ex_c, err_c = grade_output(semvm, task, tr_c.code, strip_md=False)

            for key, tr, st, ex in [
                ("unconstrained", tr_a, st_a, ex_a),
                ("semvm_greedy", tr_b, st_b, ex_b),
                ("semvm_rt", tr_c, st_c, ex_c),
            ]:
                a = agg[key]
                a["static"] += int(st)
                a["exec"] += int(ex)
                a["wall_ms"] += tr.wall_ms
                a["semvm_ms"] += tr.semvm_ms
                a["steps"] += tr.steps
                a["tier1"] += tr.tier1_hits
                a["bt"] += tr.backtracks
                a["friction_sum"] += tr.avg_friction

            def badge(st: bool, ex: bool) -> str:
                if ex:
                    return "PASS"
                if st:
                    return "TYPE_OK/WRONG"
                return "TYPE_ERR"

            print(
                f"[{idx:02d}/{len(tasks)}] {task.id:32s} | "
                f"A:{badge(st_a, ex_a):13s} | "
                f"B:{badge(st_b, ex_b):13s} | "
                f"C:{badge(st_c, ex_c):13s} (bt={tr_c.backtracks}, R={tr_c.avg_friction:.2f})"
            )

            results.append(
                {
                    "task_id": task.id,
                    "tier": task.tier,
                    "A": {"static": st_a, "exec": ex_a, "code": tr_a.code, "err": err_a, "ms": tr_a.wall_ms},
                    "B": {"static": st_b, "exec": ex_b, "code": tr_b.code, "err": err_b, "ms": tr_b.wall_ms, "semvm_ms": tr_b.semvm_ms},
                    "C": {"static": st_c, "exec": ex_c, "code": tr_c.code, "err": err_c, "ms": tr_c.wall_ms, "semvm_ms": tr_c.semvm_ms, "bt": tr_c.backtracks, "R": tr_c.avg_friction},
                }
            )

        n = len(tasks)
        print("\n" + "=" * 92)
        print(f"FINAL 3-WAY BENCHMARK SUMMARY ({args.model}, N={n} tasks)")
        print("=" * 92)
        print(
            f"{'Condition':20s} | {'Static Valid':>12s} | {'Exec Pass@1':>12s} | "
            f"{'Avg Wall':>10s} | {'SemVM OH':>10s} | {'Tier1%':>7s} | {'BT':>4s}"
        )
        print("-" * 92)
        for key, label in arms:
            a = agg[key]
            st_pct = 100.0 * a["static"] / n
            ex_pct = 100.0 * a["exec"] / n
            avg_wall = a["wall_ms"] / n
            avg_oh = a["semvm_ms"] / n
            oh_pct = (100.0 * a["semvm_ms"] / a["wall_ms"]) if a["wall_ms"] > 0 else 0.0
            t1_pct = (100.0 * a["tier1"] / max(a["steps"], 1)) if key != "unconstrained" else 0.0
            print(
                f"{label:20s} | {a['static']:2d}/{n} ({st_pct:5.1f}%) | "
                f"{a['exec']:2d}/{n} ({ex_pct:5.1f}%) | "
                f"{avg_wall:7.1f} ms | {avg_oh:4.1f}ms({oh_pct:3.1f}%) | "
                f"{t1_pct:6.1f}% | {a['bt']:4d}"
            )
        print("=" * 92)

        # Print concrete wins/diffs for inspection
        print("\n=== Notable Qualitative Differences (Unconstrained vs SemVM) ===")
        shown = 0
        for r in results:
            if (r["B"]["exec"] or r["C"]["exec"]) and not r["A"]["exec"]:
                print(f"\n* {r['task_id']} — SemVM rescued Unconstrained failure:")
                print(f"  [A Unconstrained] ({r['A']['err'] or 'static_fail'}): {r['A']['code'].strip()!r}")
                print(f"  [B SemVM Greedy ] (pass={r['B']['exec']}): {r['B']['code'].strip()!r}")
                print(f"  [C SemVM + R_t  ] (pass={r['C']['exec']}, bt={r['C']['bt']}): {r['C']['code'].strip()!r}")
                shown += 1
                if shown >= 5:
                    break

        if args.save_json:
            out_path = pathlib.Path(args.save_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({"model": args.model, "results": results}, indent=2))
            print(f"\nSaved detailed results to {out_path}")
    finally:
        semvm.lib.semvm_trie_free(trie_ptr)


if __name__ == "__main__":
    main()
