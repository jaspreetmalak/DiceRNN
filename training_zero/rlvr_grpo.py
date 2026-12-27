"""
Dice-Zero Stage 4: Effort-Calibrated Verifiable RLVR (Clipped GRPO) + Level 2 Self-Play (`Absolute Zero`)!
  - Constant O(1) memory parallel group rollouts via batched `model.step()` (ZERO KV cache blowup!)
  - 4 Verifiable Anchor Reward Families (100% programmatic — ZERO reward model hacking!):
      1. Math & Algebra (`kind="math"`): GSM8K + MATH/OpenR1-Math + algebra exact numeric/rational/symbolic equivalence
      2. Python Coding (`kind="code"`): MBPP + algorithmic unit-test execution in isolated subprocess with timeout
      3. Deductive Logic (`kind="logic"`): Programmatic Knights & Knaves (unique truth-table verified),
         Syllogisms / Conditional Validity, and Sequence Deduction puzzles with exact verifier
      4. Multi-Step Arithmetic & Word Problems (`kind="arith"`): Chained exact arithmetic & word problems
  - Level 2 Self-Play RLVR (`--selfplay-ratio > 0`, `Absolute Zero` Proposer-Solver Loop):
      - Proposer generates novel verifiable puzzles in 3 exact-verifier families:
          (a) `selfplay_code`: AST-sandboxed pure Python function + call executed deterministically by Python
          (b) `selfplay_math`: AST-validated multi-step expression / unique-solution equation solved by Fraction/SymPy
          (c) `selfplay_logic`: formal modular congruence / linear recurrence / integer CSP verified by exact solver
      - Absolute-Zero Learnability Reward: `p == 0` or `p == 1` -> `0.0`; `0 < p < 1` -> `4*p*(1-p)*novelty_mult`
      - Persistent atomic `selfplay_curriculum.jsonl` ring buffer with Jaccard novelty deduplication
      - Anti-collapse anchor: `>= (1 - selfplay_ratio)` immutable human/seed tasks + frozen SFT `ref_model` KL anchor
  - Proper PPO/GRPO Ratio Clipping (`clip(ratio, 1-eps, 1+eps)`) + Exact Schulman k3 Reverse-KL Anchor
  - Effort-Budget Calibration across `low (R=1)` / `medium (R=2)` / `high (R=3)` (correctness-gated so
    the policy can never reward-hack by emitting long wrong thoughts!)
  - Built-in Anti-Doom 4-Gram Loop Penalty (-0.50) + Clean Checkpoint Resume & FP16/BF16 GradScaler!
"""

from __future__ import annotations

import argparse
import ast
import fractions
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer as HFTokenizer

from training_zero.export_dicernn import export_dice_zero_to_dicernn
from training_zero.gendelta_ops import _is_native_bf16
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.sft_reasoning import (
    DICE_ZERO_IDENTITY_DIALOGUES,
    DICE_ZERO_IDENTITY_TURNS,
    EFFORT_TO_LOOPS,
    _strip_orig_mod,
    export_weights_fp16,
    load_init_weights,
    tokenize_and_mask_dialogue,
)


# ---------------------------------------------------------------------------
# 1. Verifiable Answer Extractors & Exact Checkers (All 4 Families)
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str | None:
    """Brace-balanced extractor for the LAST `\\boxed{...}` expression (supports nested `\\frac{a}{b}`)."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def extract_final_answer(text: str) -> str | None:
    """Extract final answer string from `\\boxed{...}`, `#### ...`, `Answer: ...`, or last numeric token."""
    ans_part = text.split("</think>")[-1] if "</think>" in text else text
    boxed = extract_boxed(ans_part)
    if boxed is not None and boxed != "":
        return boxed
    m = re.search(r"####\s*([^\n]+)", ans_part)
    if m:
        return m.group(1).strip()
    m = re.search(r"(?i)(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n.]+)", ans_part)
    if m:
        return m.group(1).strip()
    nums = re.findall(r"[-+]?\d+(?:,\d+)*(?:\.\d+)?(?:/\d+)?", ans_part)
    return nums[-1].strip() if nums else None


def extract_final_number(text: str) -> str | None:
    """Extract final numeric/fractional answer from `\\boxed{...}`, `#### ...`, or last number in answer portion."""
    ans_part = text.split("</think>")[-1] if "</think>" in text else text
    boxed = extract_boxed(ans_part)
    if boxed is not None and boxed != "":
        return boxed.replace(",", "").replace("$", "").strip()
    m = re.search(r"####\s*([-+]?\d+(?:,\d+)*(?:\.\d+)?(?:/\d+)?)", ans_part)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d+(?:,\d+)*(?:\.\d+)?(?:/\d+)?", ans_part)
    return nums[-1].replace(",", "") if nums else None


def _normalize_latex_math(s: str) -> str:
    """Normalize LaTeX math formatting into clean canonical expression string."""
    s = s.strip()
    s = s.replace("$", "").replace(",", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\%", "%")
    s = re.sub(r"\\(?:text|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    # Strip leading variable assignment like "x = 5" -> "5"
    m_eq = re.fullmatch(r"[a-zA-Z]\s*=\s*(.+)", s)
    if m_eq:
        s = m_eq.group(1).strip()
    # Convert \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b} -> (a)/(b)
    for _ in range(4):
        new_s = re.sub(r"\\[dt]?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        if new_s == s:
            break
        s = new_s
    s = s.rstrip(". ")
    return s.strip()


def _parse_exact_numeric(expr: str) -> fractions.Fraction | float | None:
    """Safely parse integer, decimal, percentage, or simple fraction without `eval`."""
    e = _normalize_latex_math(expr)
    if not e:
        return None
    is_pct = e.endswith("%")
    if is_pct:
        e = e[:-1].strip()
    # Strip matching outer parens
    while e.startswith("(") and e.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(e):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(e) - 1:
                    ok = False
                    break
        if ok:
            e = e[1:-1].strip()
        else:
            break
    # Plain fraction with optional leading sign: -a/b, -(a)/(b), (a)/(b)
    m_frac = re.fullmatch(
        r"([-+])?\s*\(?([-+]?\d+(?:\.\d+)?)\)?\s*/\s*\(?([-+]?\d+(?:\.\d+)?)\)?",
        e,
    )
    if m_frac:
        try:
            lead_sign = -1 if m_frac.group(1) == "-" else 1
            num = fractions.Fraction(m_frac.group(2))
            den = fractions.Fraction(m_frac.group(3))
            if den != 0:
                val = lead_sign * (num / den)
                return val / 100 if is_pct else val
        except Exception:
            pass
    # Plain integer or decimal
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", e):
        try:
            val = fractions.Fraction(e)
            return val / 100 if is_pct else val
        except Exception:
            try:
                fv = float(e)
                return fv / 100.0 if is_pct else fv
            except Exception:
                return None
    return None


def check_math_answer(completion: str, gold: str) -> bool:
    """Exact numeric, rational (`\\frac{a}{b}`), and optional symbolic equivalence verifier."""
    pred_raw = extract_final_number(completion)
    if pred_raw is None:
        return False
    gold_boxed = extract_boxed(gold)
    gold_clean = gold_boxed if gold_boxed is not None else gold
    p_norm = _normalize_latex_math(pred_raw)
    g_norm = _normalize_latex_math(gold_clean)
    if not p_norm or not g_norm:
        return False
    if p_norm.lower() == g_norm.lower():
        return True

    p_val = _parse_exact_numeric(p_norm)
    g_val = _parse_exact_numeric(g_norm)
    if p_val is not None and g_val is not None:
        if isinstance(p_val, fractions.Fraction) and isinstance(g_val, fractions.Fraction):
            return p_val == g_val
        try:
            return abs(float(p_val) - float(g_val)) < 1e-4
        except Exception:
            return False

    # Optional sympy symbolic equivalence if installed
    try:
        import sympy as sp

        p_sym = sp.sympify(p_norm.replace("^", "**"))
        g_sym = sp.sympify(g_norm.replace("^", "**"))
        return bool(sp.simplify(p_sym - g_sym) == 0)
    except Exception:
        return False


_UNSAFE_CODE_RE = re.compile(
    r"(?i)\b(import\s+os|import\s+sys|import\s+subprocess|import\s+shutil|import\s+socket|"
    r"import\s+ctypes|import\s+urllib|import\s+requests|from\s+os\b|from\s+subprocess\b|"
    r"from\s+shutil\b|from\s+socket\b|__import__\s*\(|eval\s*\(|exec\s*\(|open\s*\()"
)


def extract_python_code(completion: str) -> str:
    """Extract Python code block from assistant's post-`</think>` response."""
    ans_part = completion.split("</think>")[-1] if "</think>" in completion else completion
    for pat in (r"```(?:python|py)\s*(.*?)```", r"```\s*(.*?)```"):
        matches = re.findall(pat, ans_part, flags=re.DOTALL | re.IGNORECASE)
        if matches:
            return matches[-1].strip()
    m_def = re.search(r"(def\s+\w+\s*\(.*)", ans_part, flags=re.DOTALL)
    if m_def:
        return m_def.group(1).strip()
    return ans_part.strip()


def check_python_code(completion: str, test_code: str, timeout: float = 2.5) -> bool:
    """Execute generated Python code against unit tests in an isolated subprocess with timeout."""
    code = extract_python_code(completion)
    if not code or len(code) > 12000:
        return False
    if _UNSAFE_CODE_RE.search(code):
        return False
    script = f"{code}\n\n{test_code}\n"
    try:
        with tempfile.TemporaryDirectory(prefix="dz_rlvr_") as td:
            r = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                timeout=timeout,
                cwd=td,
            )
            return r.returncode == 0
    except Exception:
        return False


def check_logic_answer(completion: str, gold: str, meta: dict[str, Any] | None = None) -> bool:
    """Exact verifier for Knights & Knaves, Syllogism/Deduction, and Sequence Deduction puzzles."""
    meta = meta or {}
    subkind = meta.get("subkind", "sequence")
    ans_part = completion.split("</think>")[-1] if "</think>" in completion else completion
    boxed = extract_boxed(ans_part)
    target_txt = boxed if boxed is not None else ans_part.strip()

    if subkind == "sequence":
        return check_math_answer(completion, gold)

    if subkind == "syllogism":
        g = gold.strip().lower()
        t = target_txt.strip().lower().rstrip(".")
        aliases = {
            "yes": {"yes", "true", "valid", "follows", "necessarily true"},
            "no": {"no", "false", "invalid", "contradiction", "necessarily false"},
            "cannot be determined": {
                "cannot be determined",
                "can't be determined",
                "undetermined",
                "not enough information",
                "unknown",
                "neither",
                "indeterminate",
            },
        }
        valid_set = aliases.get(g, {g})
        if t in valid_set:
            return True
        # Check last non-empty line if unboxed
        last_line = [ln.strip().lower().rstrip(".") for ln in target_txt.splitlines() if ln.strip()]
        if last_line and last_line[-1] in valid_set:
            return True
        for v in valid_set:
            if re.search(rf"\b{re.escape(v)}\b", t):
                # Reject if conflicting label also appears in boxed/short answer
                other_hit = any(
                    k != g and any(re.search(rf"\b{re.escape(ov)}\b", t) for ov in vs)
                    for k, vs in aliases.items()
                )
                if not other_hit:
                    return True
        return False

    if subkind == "knights_knaves":
        expected: dict[str, str] = meta.get("assignment", {})
        if not expected:
            return target_txt.strip().lower() == gold.strip().lower()
        low_txt = target_txt.lower()
        for name, role in expected.items():
            nm = re.escape(name.lower())
            rl = role.lower()
            opp = "knave" if rl == "knight" else "knight"
            m_ok = re.search(rf"\b{nm}\b(?:\s*(?::|=|is(?:\s+a)?))\s*{rl}\b", low_txt)
            m_bad = re.search(rf"\b{nm}\b(?:\s*(?::|=|is(?:\s+a)?))\s*{opp}\b", low_txt)
            if not m_ok or m_bad:
                return False
        return True

    return target_txt.strip().lower() == gold.strip().lower()


# ---------------------------------------------------------------------------
# 2. Programmatic Verifiable Task Generators (Logic, Coding, Multi-Step Arith)
# ---------------------------------------------------------------------------

_LOGIC_NAMES = [
    "Alice", "Bob", "Carol", "Dave", "Elena", "Frank", "Grace", "Henry",
    "Iris", "Jack", "Kate", "Liam", "Maya", "Noah", "Olivia", "Paul",
]


def _eval_kk_statement(stmt_kind: str, speaker: int, target: int, assign: tuple[bool, ...]) -> bool:
    if stmt_kind == "target_knight":
        return assign[target]
    if stmt_kind == "target_knave":
        return not assign[target]
    if stmt_kind == "same_type":
        return assign[speaker] == assign[target]
    if stmt_kind == "diff_type":
        return assign[speaker] != assign[target]
    if stmt_kind == "both_knights":
        return assign[speaker] and assign[target]
    if stmt_kind == "both_knaves":
        return (not assign[speaker]) and (not assign[target])
    if stmt_kind == "at_least_one_knave":
        return (not assign[speaker]) or (not assign[target])
    if stmt_kind == "self_knave_or_target_knight":
        return (not assign[speaker]) or assign[target]
    if stmt_kind == "exactly_one_knight":
        return sum(1 for x in assign if x) == 1
    if stmt_kind == "all_knights":
        return all(assign)
    if stmt_kind == "all_knaves":
        return not any(assign)
    raise ValueError(f"Unknown statement kind: {stmt_kind}")


def _render_kk_statement(stmt_kind: str, names: list[str], speaker: int, target: int) -> str:
    tgt = names[target]
    if stmt_kind == "target_knight":
        return f"{tgt} is a knight."
    if stmt_kind == "target_knave":
        return f"{tgt} is a knave."
    if stmt_kind == "same_type":
        return f"{tgt} and I are of the same type."
    if stmt_kind == "diff_type":
        return f"{tgt} and I are of different types."
    if stmt_kind == "both_knights":
        return f"Both {tgt} and I are knights."
    if stmt_kind == "both_knaves":
        return f"Both {tgt} and I are knaves."
    if stmt_kind == "at_least_one_knave":
        return f"At least one of {tgt} and me is a knave."
    if stmt_kind == "self_knave_or_target_knight":
        return f"Either I am a knave, or {tgt} is a knight."
    if stmt_kind == "exactly_one_knight":
        return "Exactly one of us is a knight."
    if stmt_kind == "all_knights":
        return "All of us are knights."
    if stmt_kind == "all_knaves":
        return "All of us are knaves."
    raise ValueError(stmt_kind)


def generate_logic_puzzles(n_puzzles: int = 600, seed: int = 42) -> list[dict[str, Any]]:
    """
    Generate `n_puzzles` guaranteed exact-answer deductive logic puzzles across 3 families:
      - Knights & Knaves (2- and 3-islander puzzles solved via exhaustive truth table -> UNIQUE solution!)
      - Syllogisms & Conditional Deduction (`Yes` / `No` / `Cannot be determined`)
      - Numeric Sequence Deduction (quadratic, recurrence, geometric, interleaved)
    """
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    kk_kinds = [
        "target_knight",
        "target_knave",
        "same_type",
        "diff_type",
        "both_knights",
        "both_knaves",
        "at_least_one_knave",
        "self_knave_or_target_knight",
        "exactly_one_knight",
        "all_knights",
        "all_knaves",
    ]
    syll_entities = [
        ("glorbs", "zints", "quarks", "blips"),
        ("ferns", "mosses", "lichens", "reeds"),
        ("ravens", "falcons", "owls", "swifts"),
        ("pilots", "navigators", "engineers", "analysts"),
        ("rubies", "sapphires", "emeralds", "opals"),
        ("cedars", "pines", "oaks", "birches"),
    ]

    for i in range(n_puzzles):
        fam = i % 3
        if fam == 0:
            # Knights & Knaves (mix of 2-person and 3-person uniquely solvable puzzles)
            n_people = 2 if (i % 6 == 0) else 3
            names = rng.sample(_LOGIC_NAMES, n_people)
            found = None
            for _ in range(80):
                stmts = []
                for spk in range(n_people):
                    others = [j for j in range(n_people) if j != spk]
                    tgt = rng.choice(others)
                    sk = rng.choice(kk_kinds)
                    stmts.append((spk, tgt, sk))
                # Exhaustively check all 2^n truth assignments
                sols = []
                for mask in range(1 << n_people):
                    assign = tuple(bool((mask >> b) & 1) for b in range(n_people))
                    if all(assign[spk] == _eval_kk_statement(sk, spk, tgt, assign) for spk, tgt, sk in stmts):
                        sols.append(assign)
                if len(sols) == 1:
                    found = (stmts, sols[0])
                    break
            if found is not None:
                stmts, sol = found
                quotes = " ".join(
                    f'{names[spk]} says: "{_render_kk_statement(sk, names, spk, tgt)}"'
                    for spk, tgt, sk in stmts
                )
                assignment = {names[k]: ("Knight" if sol[k] else "Knave") for k in range(n_people)}
                gold_str = ", ".join(f"{nm}: {rl}" for nm, rl in assignment.items())
                fmt_hint = ", ".join(f"{nm}: Knight/Knave" for nm in names)
                tasks.append({
                    "kind": "logic",
                    "subkind": "knights_knaves",
                    "prompt": (
                        f"On an island where Knights always tell the truth and Knaves always lie: {quotes} "
                        f"Determine each person's type. Put your final answer in \\boxed{{{fmt_hint}}}."
                    ),
                    "gold": gold_str,
                    "meta": {"subkind": "knights_knaves", "assignment": assignment},
                })
                continue
            fam = 2  # fallback if unlucky

        if fam == 1:
            # Syllogisms & Conditional Deduction
            A, B, C, _ = rng.choice(syll_entities)
            indiv = rng.choice(_LOGIC_NAMES)
            pat = rng.randrange(5)
            if pat == 0:
                prompt = (
                    f"Premises: All {A} are {B}. All {B} are {C}. {indiv} is one of the {A}. "
                    f"Question: Must {indiv} be one of the {C}? Answer Yes, No, or Cannot be determined inside \\boxed{{}}."
                )
                gold = "Yes"
            elif pat == 1:
                prompt = (
                    f"Premises: All {A} are {B}. No {B} are {C}. {indiv} is one of the {A}. "
                    f"Question: Can {indiv} be one of the {C}? Answer Yes, No, or Cannot be determined inside \\boxed{{}}."
                )
                gold = "No"
            elif pat == 2:
                # Modus tollens
                prompt = (
                    f"Premises: If an item is in set {A}, then it is in set {B}. "
                    f"If an item is in set {B}, then it is in set {C}. "
                    f"Item X is NOT in set {C}. "
                    f"Question: Is item X in set {A}? Answer Yes, No, or Cannot be determined inside \\boxed{{}}."
                )
                gold = "No"
            elif pat == 3:
                # Affirming the consequent fallacy -> Cannot be determined
                prompt = (
                    f"Premises: All {A} are {B}. All {B} are {C}. {indiv} is one of the {C}. "
                    f"Question: Must {indiv} be one of the {A}? Answer Yes, No, or Cannot be determined inside \\boxed{{}}."
                )
                gold = "Cannot be determined"
            else:
                # Denying the antecedent fallacy -> Cannot be determined
                prompt = (
                    f"Premises: If it belongs to {A}, then it belongs to {B}. "
                    f"Item X does NOT belong to {A}. "
                    f"Question: Does item X belong to {B}? Answer Yes, No, or Cannot be determined inside \\boxed{{}}."
                )
                gold = "Cannot be determined"
            tasks.append({
                "kind": "logic",
                "subkind": "syllogism",
                "prompt": prompt,
                "gold": gold,
                "meta": {"subkind": "syllogism"},
            })
        else:
            # Sequence Deduction
            stype = rng.randrange(4)
            if stype == 0:
                # Quadratic polynomial a*n^2 + b*n + c for n = 1..6 -> predict n=7
                a = rng.randint(1, 5)
                b = rng.randint(-6, 9)
                c = rng.randint(-10, 20)
                seq = [a * (n * n) + b * n + c for n in range(1, 7)]
                nxt = a * 49 + b * 7 + c
            elif stype == 1:
                # Linear recurrence x_n = c1 * x_{n-1} + c2 * x_{n-2}
                x0, x1 = rng.randint(1, 7), rng.randint(2, 9)
                c1, c2 = rng.choice([(1, 1), (2, 1), (1, 2), (2, -1), (3, -1)])
                seq = [x0, x1]
                for _ in range(5):
                    seq.append(c1 * seq[-1] + c2 * seq[-2])
                nxt = seq.pop()
            elif stype == 2:
                # Affine recurrence x_n = k * x_{n-1} + d
                x0 = rng.randint(1, 8)
                k = rng.choice([2, 3])
                d = rng.randint(-5, 9)
                seq = [x0]
                for _ in range(5):
                    seq.append(k * seq[-1] + d)
                nxt = seq.pop()
            else:
                # Interleaved two arithmetic sequences
                a0, da = rng.randint(2, 20), rng.randint(2, 11)
                b0, db = rng.randint(5, 30), rng.randint(-7, 9)
                if db == 0:
                    db = 4
                seq = []
                for k in range(4):
                    seq.append(a0 + k * da)
                    seq.append(b0 + k * db)
                nxt = seq.pop()  # 7 shown, 8th is target (b0 + 3*db)
            seq_str = ", ".join(str(v) for v in seq)
            tasks.append({
                "kind": "logic",
                "subkind": "sequence",
                "prompt": f"Find the next integer in the sequence: {seq_str}, ?. Put your final answer inside \\boxed{{}}.",
                "gold": str(nxt),
                "meta": {"subkind": "sequence"},
            })

    return tasks


def generate_coding_tasks(seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic algorithmic Python unit-test tasks (usable offline & as MBPP supplement)."""
    specs = [
        (
            "Write a Python function `sum_multiples(n, k)` returning the sum of positive integers < n divisible by k (0 if n<=0 or k<=0).",
            "assert sum_multiples(10, 3) == 18\nassert sum_multiples(1, 5) == 0\nassert sum_multiples(100, 7) == 735\nassert sum_multiples(-5, 2) == 0",
        ),
        (
            "Write a Python function `is_prime(n)` that returns True iff integer n is prime.",
            "assert is_prime(2) is True\nassert is_prime(1) is False\nassert is_prime(0) is False\nassert is_prime(-7) is False\nassert is_prime(29) is True\nassert is_prime(91) is False",
        ),
        (
            "Write a Python function `gcd(a, b)` returning the non-negative greatest common divisor of integers a and b.",
            "assert gcd(48, 18) == 6\nassert gcd(0, 9) == 9\nassert gcd(-24, 36) == 12\nassert gcd(17, 13) == 1",
        ),
        (
            "Write a Python function `lcm(a, b)` returning the least common multiple of non-negative integers a and b (return 0 if either is 0).",
            "assert lcm(12, 18) == 36\nassert lcm(0, 5) == 0\nassert lcm(7, 13) == 91\nassert lcm(21, 6) == 42",
        ),
        (
            "Write a Python function `is_balanced(s)` returning True iff (), [], {} brackets in string s are properly balanced (ignore other chars).",
            "assert is_balanced('') is True\nassert is_balanced('a(b[c]{d})') is True\nassert is_balanced('([)]') is False\nassert is_balanced('(((') is False\nassert is_balanced(']') is False",
        ),
        (
            "Write a Python function `binary_search(nums, target)` returning the index of target in sorted list nums, or -1 if absent.",
            "assert binary_search([], 5) == -1\nassert binary_search([1, 3, 5, 7, 9], 7) == 3\nassert binary_search([1, 3, 5, 7, 9], 4) == -1\nassert binary_search([42], 42) == 0",
        ),
        (
            "Write a Python function `run_length_encode(s)` returning a list of (char, count) tuples for consecutive runs in string s.",
            "assert run_length_encode('') == []\nassert run_length_encode('a') == [('a', 1)]\nassert run_length_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]",
        ),
        (
            "Write a Python function `two_sum(nums, target)` returning (i, j) with i < j where nums[i] + nums[j] == target, or None if no pair exists.",
            "assert two_sum([2, 7, 11, 15], 9) == (0, 1)\nassert two_sum([3, 3], 6) == (0, 1)\nassert two_sum([1, 2, 3], 10) is None",
        ),
        (
            "Write a Python function `transpose(matrix)` returning the transpose of a 2D list matrix ([] if empty).",
            "assert transpose([]) == []\nassert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert transpose([[9]]) == [[9]]",
        ),
        (
            "Write a Python function `merge_sorted(a, b)` merging two sorted lists into one sorted list.",
            "assert merge_sorted([], [1, 2]) == [1, 2]\nassert merge_sorted([1, 4, 6], [2, 4, 5]) == [1, 2, 4, 4, 5, 6]\nassert merge_sorted([5], [1, 3]) == [1, 3, 5]",
        ),
        (
            "Write a Python function `fib(n)` returning the n-th Fibonacci number with fib(0)=0, fib(1)=1.",
            "assert fib(0) == 0\nassert fib(1) == 1\nassert fib(6) == 8\nassert fib(15) == 610",
        ),
        (
            "Write a Python function `is_palindrome(s)` returning True iff alphanumeric characters in s (case-insensitive) read the same forwards and backwards.",
            "assert is_palindrome('A man, a plan, a canal: Panama') is True\nassert is_palindrome('race a car') is False\nassert is_palindrome('') is True",
        ),
        (
            "Write a Python function `second_largest(nums)` returning the second largest DISTINCT value in list nums, or None if fewer than 2 distinct values exist.",
            "assert second_largest([5, 5, 5]) is None\nassert second_largest([1]) is None\nassert second_largest([3, 1, 4, 4, 2]) == 3\nassert second_largest([-10, -2, -5]) == -5",
        ),
        (
            "Write a Python function `count_islands(grid)` returning the number of 4-connected components of 1s in a 2D binary grid of 0s and 1s.",
            "assert count_islands([]) == 0\nassert count_islands([[1,1,0],[0,1,0],[0,0,1]]) == 2\nassert count_islands([[1,0,1],[0,1,0],[1,0,1]]) == 5",
        ),
        (
            "Write a Python function `caesar_shift(text, k)` shifting ASCII letters by k positions preserving case and leaving non-letters unchanged.",
            "assert caesar_shift('Abc-Z!', 2) == 'Cde-B!'\nassert caesar_shift('Hello, World!', 26) == 'Hello, World!'\nassert caesar_shift('xyz', -3) == 'uvw'",
        ),
    ]
    rng = random.Random(seed)
    tasks = [
        {
            "kind": "code",
            "prompt": f"{desc} Wrap your final code in ```python ... ```.",
            "tests": tests,
        }
        for desc, tests in specs
    ]
    rng.shuffle(tasks)
    return tasks


def generate_multistep_arith_tasks(n_tasks: int = 1200, seed: int = 42) -> list[dict[str, Any]]:
    """Generate diverse multi-step exact arithmetic & compositional word problems (`kind="arith"`)."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for i in range(n_tasks):
        fam = i % 5
        if fam == 0:
            a, b, c = rng.randint(12, 999), rng.randint(3, 99), rng.randint(10, 500)
            tasks.append({
                "kind": "arith",
                "prompt": f"Calculate ({a} * {b}) + {c}. Give the final answer inside \\boxed{{}}.",
                "gold": str(a * b + c),
            })
        elif fam == 1:
            a, b, c = rng.randint(12, 999), rng.randint(3, 99), rng.randint(10, 500)
            tasks.append({
                "kind": "arith",
                "prompt": f"Calculate ({a} * {b}) - {c}. Give the final answer inside \\boxed{{}}.",
                "gold": str(a * b - c),
            })
        elif fam == 2:
            a, b, c, d = rng.randint(5, 80), rng.randint(4, 60), rng.randint(3, 25), rng.randint(10, 200)
            tasks.append({
                "kind": "arith",
                "prompt": f"A factory makes {a} red widgets and {b} blue widgets every hour. After {c} hours, {d} defective widgets are discarded. How many good widgets remain? Put the final answer inside \\boxed{{}}.",
                "gold": str((a + b) * c - d),
            })
        elif fam == 3:
            boxes, per, add_u, ship_u = rng.randint(8, 60), rng.randint(6, 40), rng.randint(15, 180), rng.randint(10, 200)
            tasks.append({
                "kind": "arith",
                "prompt": f"A warehouse starts with {boxes} boxes containing {per} items each. It receives {add_u} more items and then ships {ship_u} items. How many items remain? Give the final answer inside \\boxed{{}}.",
                "gold": str(boxes * per + add_u - ship_u),
            })
        else:
            # Linear algebra word problem
            a = rng.randint(3, 17)
            c = rng.randint(1, a - 1)
            x_true = rng.randint(-20, 35)
            b = rng.randint(-25, 40)
            d = (a - c) * x_true + b
            b_s = f"+ {b}" if b >= 0 else f"- {-b}"
            d_s = f"+ {d}" if d >= 0 else f"- {-d}"
            tasks.append({
                "kind": "math",
                "prompt": f"Solve for x: {a}x {b_s} = {c}x {d_s}. Give the exact value of x inside \\boxed{{}}.",
                "gold": str(x_true),
            })
    return tasks


# ---------------------------------------------------------------------------
# 3. Anti-Doom 4-Gram Loop Detector & Effort-Calibrated Verifiable Reward
# ---------------------------------------------------------------------------


def has_doom_loop(token_ids: list[int]) -> bool:
    """Detect repetitive 4-gram doom loops both globally and in the trailing generation window."""
    n = len(token_ids)
    if n < 20:
        return False
    grams = [tuple(token_ids[i : i + 4]) for i in range(n - 3)]
    if (len(set(grams)) / max(1, len(grams))) < 0.55:
        return True
    # Catch late-onset loops hidden behind a clean prefix
    if n >= 32:
        tail = token_ids[-32:]
        t_grams = [tuple(tail[i : i + 4]) for i in range(len(tail) - 3)]
        if (len(set(t_grams)) / max(1, len(t_grams))) < 0.50:
            return True
    return False


_HIGH_VERIFY_RE = re.compile(
    r"(?i)\b(check|verify|verified|confirm|double-check|substitute|plug\s+back|contradiction|case\s+\d|method\s+2|edge\s+case|dry-run)\b"
)


def verify_task_completion(text: str, task: dict[str, Any], code_timeout: float = 2.5) -> bool:
    """Dispatch completion to the exact programmatic verifier for its family (anchor + self-play)."""
    kind = task["kind"]
    if kind in ("math", "arith", "selfplay_math", "selfplay_logic"):
        return check_math_answer(text, str(task["gold"]))
    if kind == "code":
        return check_python_code(text, str(task["tests"]), timeout=code_timeout)
    if kind == "selfplay_code":
        return check_python_literal_answer(text, str(task["gold"]))
    if kind == "logic":
        return check_logic_answer(text, str(task["gold"]), task.get("meta"))
    return False


# ---------------------------------------------------------------------------
# 3b. Level 2 Self-Play RLVR (`Absolute Zero` Proposer-Solver Engine)
# ---------------------------------------------------------------------------

SELFPLAY_FAMILIES = ("selfplay_code", "selfplay_math", "selfplay_logic")

_SELFPLAY_ALLOWED_EXPORTS: dict[str, frozenset[str]] = {
    "math": frozenset({
        "gcd", "lcm", "comb", "perm", "factorial", "isqrt", "floor", "ceil",
        "sqrt", "fabs", "fsum", "prod", "dist", "hypot", "log", "log2", "log10",
        "exp", "pow", "sin", "cos", "tan", "pi", "e", "tau", "inf", "isnan",
        "isinf", "isfinite", "copysign", "fmod", "remainder", "trunc", "degrees", "radians",
    }),
    "itertools": frozenset({
        "accumulate", "chain", "combinations", "combinations_with_replacement",
        "compress", "count", "cycle", "dropwhile", "filterfalse", "groupby",
        "islice", "pairwise", "permutations", "product", "repeat", "starmap",
        "takewhile", "zip_longest",
    }),
    "functools": frozenset({"reduce", "lru_cache", "cache", "cmp_to_key", "partial"}),
    "collections": frozenset({"Counter", "deque", "defaultdict", "OrderedDict"}),
    "heapq": frozenset({
        "heappush", "heappop", "heapify", "heapreplace", "heappushpop",
        "nlargest", "nsmallest", "merge",
    }),
    "bisect": frozenset({"bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"}),
    "string": frozenset({
        "ascii_lowercase", "ascii_uppercase", "ascii_letters", "digits",
        "hexdigits", "octdigits", "punctuation", "whitespace",
    }),
    "fractions": frozenset({"Fraction"}),
}

_SELFPLAY_ALLOWED_IMPORTS = frozenset(_SELFPLAY_ALLOWED_EXPORTS.keys())

_SELFPLAY_BANNED_NAMES = frozenset({
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "type",
    "object",
    "super",
    "memoryview",
    "bytearray",
    "help",
    "exit",
    "quit",
    "print",
    "id",
    "hash",
    "format",
    "repr",
    "ascii",
    "classmethod",
    "staticmethod",
    "property",
    "__import__",
    "__builtins__",
    "sys",
    "os",
    "modules",
    "builtins",
    "subprocess",
    "importlib",
    "io",
    "socket",
    "shutil",
    "ctypes",
    "re",
    "Formatter",
    "Template",
})

_SELFPLAY_BANNED_ATTRS = frozenset({
    "format",
    "format_map",
    "sys",
    "os",
    "modules",
    "builtins",
    "subprocess",
    "importlib",
    "io",
    "socket",
    "shutil",
    "ctypes",
    "re",
    "Formatter",
    "Template",
    "gi_frame",
    "gi_code",
    "cr_frame",
    "cr_code",
    "ag_frame",
    "ag_code",
    "f_globals",
    "f_locals",
    "f_builtins",
    "f_back",
    "f_code",
    "tb_frame",
    "tb_next",
    "func_globals",
    "im_func",
    "im_self",
})

_SELFPLAY_BANNED_AST_NODES = (
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.With,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.Raise,
    ast.Try,
    ast.Yield,
    ast.YieldFrom,
)


def _literal_values_equal(a: Any, b: Any) -> bool:
    """Strict Python-literal equality where `True != 1` and `False != 0` and floats allow 1e-6 tol."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and (a is b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(float(a)) or math.isnan(float(b)):
            return False
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return abs(float(a) - float(b)) < 1e-5
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_literal_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) != len(b) or set(a.keys()) != set(b.keys()):
            return False
        return all(_literal_values_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def check_python_literal_answer(completion: str, gold_repr: str) -> bool:
    """Exact deterministic literal verifier for `selfplay_code` execution-deduction puzzles."""
    try:
        gold_val = ast.literal_eval(gold_repr)
    except Exception:
        return False

    ans_part = completion.split("</think>")[-1] if "</think>" in completion else completion
    boxed = extract_boxed(ans_part)
    candidates: list[str] = []
    if boxed is not None and boxed.strip():
        candidates.append(boxed.strip())
    else:
        fa = extract_final_answer(ans_part)
        if fa:
            candidates.append(fa.strip())
        lines = [ln.strip() for ln in ans_part.splitlines() if ln.strip()]
        if lines:
            candidates.append(lines[-1])

    for cand in candidates:
        c = cand.strip().strip("`")
        if c.lower().startswith("python"):
            c = c[6:].strip()
        try:
            pred_val = ast.literal_eval(c)
        except Exception:
            if isinstance(gold_val, (int, float)) and not isinstance(gold_val, bool):
                if check_math_answer(f"\\boxed{{{c}}}", str(gold_val)):
                    return True
            continue
        if _literal_values_equal(pred_val, gold_val):
            return True
    return False


def _is_constant_expr_ast(node: ast.AST) -> bool:
    """Return True if an AST expression contains only literal constants / constant containers."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        return _is_constant_expr_ast(node.operand)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_constant_expr_ast(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is not None and _is_constant_expr_ast(k) and _is_constant_expr_ast(v))
            for k, v in zip(node.keys, node.values)
        )
    return False


def _has_ast_tautology(tree: ast.AST) -> bool:
    """Detect degenerate tautology traps (`x == x`, `x - x`, `x * 0`, `if True:`, `True or ...`)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)):
            if _is_constant_expr_ast(node.test):
                return True
            if isinstance(node.test, ast.Compare) and len(node.test.comparators) == 1:
                if ast.dump(node.test.left) == ast.dump(node.test.comparators[0]):
                    return True
        elif isinstance(node, ast.Compare) and len(node.comparators) == 1:
            if ast.dump(node.left) == ast.dump(node.comparators[0]):
                return True
        elif isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.Or) and any(isinstance(v, ast.Constant) and v.value is True for v in node.values):
                return True
            if isinstance(node.op, ast.And) and any(isinstance(v, ast.Constant) and v.value is False for v in node.values):
                return True
        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Sub, ast.BitXor, ast.FloorDiv, ast.Mod)):
                if ast.dump(node.left) == ast.dump(node.right):
                    return True
            if isinstance(node.op, ast.Mult):
                if (isinstance(node.left, ast.Constant) and node.left.value == 0) or (
                    isinstance(node.right, ast.Constant) and node.right.value == 0
                ):
                    return True
    return False


def _is_bounded_literal(val: Any, depth: int = 0) -> bool:
    """Verify a Python literal value is pure, finite, shallow, and bounded in size."""
    if depth > 4:
        return False
    if val is None or isinstance(val, bool):
        return True
    if isinstance(val, int):
        return abs(val) <= 10**9
    if isinstance(val, float):
        return math.isfinite(val) and abs(val) <= 1e9
    if isinstance(val, str):
        return len(val) <= 128
    if isinstance(val, (list, tuple)):
        return len(val) <= 32 and all(_is_bounded_literal(x, depth + 1) for x in val)
    if isinstance(val, dict):
        return len(val) <= 16 and all(
            isinstance(k, (str, int)) and _is_bounded_literal(k, depth + 1) and _is_bounded_literal(v, depth + 1)
            for k, v in val.items()
        )
    return False


def validate_python_proposal_ast(code: str, call_expr: str) -> tuple[bool, str, str, list[Any]]:
    """
    Strictly AST-sandbox & triviality-filter a proposed Python puzzle `(code, call_expr)`.
    Returns `(ok, reason, fn_name, call_args)`.
    """
    code = code.strip()
    call_expr = call_expr.strip()
    if not code or len(code) > 3000:
        return False, "empty_or_too_long_code", "", []
    if not call_expr or len(call_expr) > 300:
        return False, "empty_or_too_long_call", "", []

    try:
        mod = ast.parse(code, mode="exec")
    except SyntaxError:
        return False, "syntax_error", "", []

    fn_defs: dict[str, ast.FunctionDef] = {}
    for stmt in mod.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name.startswith("_"):
                return False, "private_fn_name", "", []
            fn_defs[stmt.name] = stmt
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if "." in alias.name:
                    return False, f"disallowed_submodule:{alias.name}", "", []
                if alias.name not in _SELFPLAY_ALLOWED_IMPORTS:
                    return False, f"disallowed_import:{alias.name}", "", []
                if alias.asname and (alias.asname.startswith("_") or alias.asname in _SELFPLAY_BANNED_NAMES):
                    return False, f"disallowed_alias:{alias.asname}", "", []
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.level and stmt.level > 0:
                return False, "relative_import", "", []
            mod_name = stmt.module or ""
            if "." in mod_name or mod_name not in _SELFPLAY_ALLOWED_EXPORTS:
                return False, f"disallowed_import:{mod_name}", "", []
            allowed_syms = _SELFPLAY_ALLOWED_EXPORTS[mod_name]
            for alias in stmt.names:
                if alias.name == "*" or alias.name not in allowed_syms:
                    return False, f"disallowed_import_symbol:{mod_name}.{alias.name}", "", []
                if alias.asname and (alias.asname.startswith("_") or alias.asname in _SELFPLAY_BANNED_NAMES):
                    return False, f"disallowed_alias:{alias.asname}", "", []
        else:
            return False, f"disallowed_top_level:{type(stmt).__name__}", "", []

    if not fn_defs:
        return False, "no_function_def", "", []

    # Walk entire module AST for security & DoS hygiene
    for node in ast.walk(mod):
        if isinstance(node, _SELFPLAY_BANNED_AST_NODES):
            return False, f"banned_ast:{type(node).__name__}", "", []
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _SELFPLAY_BANNED_ATTRS:
                return False, f"banned_attr:{node.attr}", "", []
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _SELFPLAY_BANNED_NAMES:
                return False, f"banned_name:{node.id}", "", []
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.LShift)):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 32:
                    return False, "excessive_exponent", "", []

    # Parse call_expr: must be `fn_name(lit1, lit2, ...)`
    try:
        call_ast = ast.parse(call_expr, mode="eval").body
    except SyntaxError:
        return False, "bad_call_syntax", "", []
    if not isinstance(call_ast, ast.Call) or not isinstance(call_ast.func, ast.Name) or call_ast.keywords:
        return False, "call_must_be_simple_positional", "", []
    fn_name = call_ast.func.id
    if fn_name not in fn_defs:
        return False, f"unknown_fn:{fn_name}", "", []
    try:
        call_args = [ast.literal_eval(arg) for arg in call_ast.args]
    except Exception:
        return False, "non_literal_call_args", "", []
    if not call_args or not all(_is_bounded_literal(a) for a in call_args):
        return False, "invalid_or_unbounded_args", "", []

    target_fn = fn_defs[fn_name]
    if target_fn.args.vararg or target_fn.args.kwarg or target_fn.args.kwonlyargs:
        return False, "unsupported_signature", "", []
    n_params = len(target_fn.args.args)
    n_defaults = len(target_fn.args.defaults)
    if n_params < 1 or not (n_params - n_defaults <= len(call_args) <= n_params):
        return False, "arity_mismatch", "", []

    # Triviality & tautology checks on target function body
    body = list(target_fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body or all(isinstance(s, ast.Pass) for s in body):
        return False, "empty_function", "", []

    returns = [n for n in ast.walk(target_fn) if isinstance(n, ast.Return)]
    if not returns or all(r.value is None for r in returns):
        return False, "no_return_value", "", []
    if all(r.value is None or _is_constant_expr_ast(r.value) for r in returns):
        return False, "constant_return_function", "", []

    param_names = {a.arg for a in target_fn.args.args}
    if len(body) == 1 and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Name) and body[0].value.id in param_names:
        return False, "identity_function", "", []

    used_params = {
        n.id for n in ast.walk(target_fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in param_names
    }
    if not used_params:
        return False, "unused_parameters", "", []

    op_types = (
        ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.If, ast.IfExp,
        ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp,
        ast.GeneratorExp, ast.Subscript, ast.AugAssign, ast.Call,
    )
    n_ops = sum(1 for n in ast.walk(target_fn) if isinstance(n, op_types))
    if n_ops < 2:
        return False, "too_trivial_ops", "", []

    if _has_ast_tautology(mod):
        return False, "tautology_detected", "", []

    return True, "ok", fn_name, call_args


_SANDBOX_RUNNER_SCRIPT = r"""
import ast, copy, importlib, json, math, sys, types

ALLOWED_EXPORTS = {
    "math": {
        "gcd", "lcm", "comb", "perm", "factorial", "isqrt", "floor", "ceil",
        "sqrt", "fabs", "fsum", "prod", "dist", "hypot", "log", "log2", "log10",
        "exp", "pow", "sin", "cos", "tan", "pi", "e", "tau", "inf", "isnan",
        "isinf", "isfinite", "copysign", "fmod", "remainder", "trunc", "degrees", "radians",
    },
    "itertools": {
        "accumulate", "chain", "combinations", "combinations_with_replacement",
        "compress", "count", "cycle", "dropwhile", "filterfalse", "groupby",
        "islice", "pairwise", "permutations", "product", "repeat", "starmap",
        "takewhile", "zip_longest",
    },
    "functools": {"reduce", "lru_cache", "cache", "cmp_to_key", "partial"},
    "collections": {"Counter", "deque", "defaultdict", "OrderedDict"},
    "heapq": {
        "heappush", "heappop", "heapify", "heapreplace", "heappushpop",
        "nlargest", "nsmallest", "merge",
    },
    "bisect": {"bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"},
    "string": {
        "ascii_lowercase", "ascii_uppercase", "ascii_letters", "digits",
        "hexdigits", "octdigits", "punctuation", "whitespace",
    },
    "fractions": {"Fraction"},
}

_SAFE_MOD_CACHE = {}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or "." in name or name not in ALLOWED_EXPORTS:
        raise ImportError(f"Blocked import: {name}")
    allowed = ALLOWED_EXPORTS[name]
    if fromlist:
        for sym in fromlist:
            if sym == "*" or sym not in allowed:
                raise ImportError(f"Blocked import symbol: {name}.{sym}")
    if name not in _SAFE_MOD_CACHE:
        real_mod = importlib.import_module(name)
        _SAFE_MOD_CACHE[name] = types.SimpleNamespace(
            **{sym: getattr(real_mod, sym) for sym in allowed if hasattr(real_mod, sym)}
        )
    return _SAFE_MOD_CACHE[name]

SAFE_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "bin": bin, "bool": bool,
    "chr": chr, "dict": dict, "divmod": divmod, "enumerate": enumerate,
    "filter": filter, "float": float, "frozenset": frozenset, "hex": hex,
    "int": int, "isinstance": isinstance, "len": len, "list": list,
    "map": map, "max": max, "min": min, "oct": oct, "ord": ord,
    "pow": pow, "range": range, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip,
    "True": True, "False": False, "None": None,
}

def _valid_out(v, depth=0):
    if depth > 4 or v is None:
        return False
    if isinstance(v, bool):
        return True
    if isinstance(v, int):
        return abs(v) <= 10**12
    if isinstance(v, float):
        return math.isfinite(v) and abs(v) <= 1e12
    if isinstance(v, str):
        return len(v) <= 160
    if isinstance(v, (list, tuple)):
        return len(v) <= 32 and all(_valid_out(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return len(v) <= 16 and all(
            isinstance(k, (str, int)) and _valid_out(v2, depth + 1) for k, v2 in v.items()
        )
    return False

def _perturb_first(a):
    if isinstance(a, bool):
        return [not a]
    if isinstance(a, int):
        return [a + 1, a + 2, a + 5, a - 3, -a - 7]
    if isinstance(a, float):
        return [a + 1.5, a - 2.5, a * 2.0 + 1.0]
    if isinstance(a, str):
        return [a + "a", a + "xyz", a[::-1] + "1", ""]
    if isinstance(a, list):
        return [a + [1], a + [2, 3], list(reversed(a)) + [7], a[1:] if len(a) > 1 else [9, 4]]
    if isinstance(a, tuple):
        return [a + (1,), a + (2, 3), tuple(reversed(a)) + (7,)]
    return []

payload = json.loads(sys.stdin.read())
ns = {"__builtins__": SAFE_BUILTINS}
exec(compile(payload["code"], "<selfplay>", "exec"), ns, ns)
fn = ns[payload["fn_name"]]
args = ast.literal_eval(payload["args_repr"])

res1 = fn(*copy.deepcopy(args))
res2 = fn(*copy.deepcopy(args))
if type(res1) is not type(res2) or res1 != res2:
    raise RuntimeError("nondeterministic")
if not _valid_out(res1):
    raise RuntimeError("invalid_output_type_or_size")
rep = repr(res1)
if len(rep) > 200:
    raise RuntimeError("output_repr_too_long")

# Runtime anti-constant probe: reject functions returning identical values across perturbed inputs
probes = _perturb_first(args[0])
n_ok = 0
n_diff = 0
for p0 in probes:
    p_args = [p0] + copy.deepcopy(args[1:])
    try:
        pr = fn(*p_args)
        n_ok += 1
        if type(pr) is not type(res1) or pr != res1:
            n_diff += 1
    except Exception:
        pass
min_req = 5 if isinstance(res1, bool) else 3
if n_ok >= min_req and n_diff == 0:
    raise RuntimeError("constant_output_across_probes")

sys.stdout.write(json.dumps({"ok": True, "repr": rep}))
"""


def _execute_sandboxed_python_proposal(
    code: str,
    fn_name: str,
    call_args: list[Any],
    timeout: float = 2.0,
) -> tuple[bool, str]:
    """Execute AST-validated Python puzzle in an isolated `-I` subprocess with strict timeout."""
    try:
        payload = json.dumps({"code": code, "fn_name": fn_name, "args_repr": repr(call_args)})
    except Exception:
        return False, "json_encode_failed"
    try:
        with tempfile.TemporaryDirectory(prefix="dz_sp_py_") as td:
            r = subprocess.run(
                [sys.executable, "-I", "-c", _SANDBOX_RUNNER_SCRIPT],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=td,
            )
        if r.returncode != 0 or not r.stdout.strip():
            return False, (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "exec_failed")
        data = json.loads(r.stdout.strip())
        if data.get("ok") and isinstance(data.get("repr"), str):
            return True, data["repr"]
        return False, "bad_runner_output"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception:
        return False, "exec_exception"


def _extract_code_and_call_from_proposal(text: str) -> tuple[str | None, str | None]:
    """Parse Proposer's Python function block + `CALL:` / `INPUTS:` line cleanly."""
    body = text.split("</think>")[-1] if "</think>" in text else text
    code = None
    for pat in (r"```(?:python|py)\s*(.*?)```", r"```\s*(.*?)```"):
        ms = re.findall(pat, body, flags=re.DOTALL | re.IGNORECASE)
        if ms:
            code = ms[0].strip()
            break
    if code is None:
        m_def = re.search(r"(def\s+\w+\s*\(.*?)(?:\n\s*(?:CALL|INPUTS?)\s*:|$)", body, flags=re.DOTALL | re.IGNORECASE)
        if m_def:
            code = m_def.group(1).strip()
    if not code:
        return None, None

    m_call = re.search(r"(?im)^\s*CALL\s*:\s*`?([^\n`]+)`?", body)
    if m_call:
        return code, m_call.group(1).strip()

    m_inp = re.search(r"(?im)^\s*INPUTS?\s*:\s*`?([^\n`]+)`?", body)
    if m_inp:
        m_fn = re.search(r"def\s+(\w+)\s*\(", code)
        if m_fn:
            raw_inp = m_inp.group(1).strip()
            if raw_inp.startswith("(") and raw_inp.endswith(")"):
                return code, f"{m_fn.group(1)}{raw_inp}"
            return code, f"{m_fn.group(1)}({raw_inp})"
    return code, None


def validate_and_build_selfplay_code_task(
    proposal_text: str,
    code_timeout: float = 2.0,
) -> tuple[dict[str, Any] | None, str]:
    """Validate proposed Python puzzle via AST sandbox + deterministic execution -> verified task dict."""
    code, call_expr = _extract_code_and_call_from_proposal(proposal_text)
    if not code or not call_expr:
        return None, "missing_code_or_call"
    ok, reason, fn_name, call_args = validate_python_proposal_ast(code, call_expr)
    if not ok:
        return None, reason
    ex_ok, gold_repr = _execute_sandboxed_python_proposal(code, fn_name, call_args, timeout=code_timeout)
    if not ex_ok:
        return None, gold_repr

    canon_call = f"{fn_name}({', '.join(repr(a) for a in call_args)})"
    canon_code = "\n".join(ln.rstrip() for ln in code.strip().splitlines())
    canonical_spec = f"code:\n{canon_code}\ncall: {canon_call}"
    prompt = (
        "Trace the following Python function and determine its exact return value.\n\n"
        f"```python\n{canon_code}\n```\n\n"
        f"What exact Python value does `{canon_call}` return? Put the exact Python literal inside \\boxed{{}}."
    )
    return {
        "kind": "selfplay_code",
        "subkind": "code_exec",
        "prompt": prompt,
        "gold": gold_repr,
        "canonical_spec": canonical_spec,
        "meta": {"fn_name": fn_name, "call": canon_call},
    }, "ok"


def _normalize_implicit_mul(expr: str) -> str:
    """Convert `5x` -> `5*x`, `2(x+1)` -> `2*(x+1)`, `)x` -> `)*x` safely for symbolic math."""
    s = expr.strip().replace("^", "**")
    s = re.sub(r"(\d)\s*([xX])\b", r"\1*\2", s)
    s = re.sub(r"(\d)\s*\(", r"\1*(", s)
    s = re.sub(r"\)\s*([xX\d(])", r")*\1", s)
    s = s.replace("X", "x")
    return s


def _eval_safe_math_ast(node: ast.AST, env: dict[str, fractions.Fraction] | None = None) -> fractions.Fraction:
    """Strictly evaluate a whitelisted pure-math AST node into an exact `fractions.Fraction`."""
    env = env or {}
    if isinstance(node, ast.Expression):
        return _eval_safe_math_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return fractions.Fraction(str(node.value))
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown symbol: {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_safe_math_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Disallowed unary op")
    if isinstance(node, ast.BinOp):
        l = _eval_safe_math_ast(node.left, env)
        r = _eval_safe_math_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            if r == 0:
                raise ZeroDivisionError("div by zero")
            return l / r
        if isinstance(node.op, ast.FloorDiv):
            if r == 0 or l.denominator != 1 or r.denominator != 1:
                raise ValueError("bad floordiv")
            return fractions.Fraction(l.numerator // r.numerator)
        if isinstance(node.op, ast.Mod):
            if r == 0 or l.denominator != 1 or r.denominator != 1:
                raise ValueError("bad mod")
            return fractions.Fraction(l.numerator % r.numerator)
        if isinstance(node.op, ast.Pow):
            if r.denominator != 1 or abs(r.numerator) > 12:
                raise ValueError("bad exponent")
            if l == 0 and r.numerator < 0:
                raise ZeroDivisionError("0 to neg power")
            return l ** r.numerator
        raise ValueError("Disallowed binop")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = node.func.id
        args = [_eval_safe_math_ast(a, env) for a in node.args]
        if fn == "abs" and len(args) == 1:
            return abs(args[0])
        if fn == "gcd" and len(args) == 2 and all(a.denominator == 1 for a in args):
            return fractions.Fraction(math.gcd(args[0].numerator, args[1].numerator))
        if fn == "factorial" and len(args) == 1 and args[0].denominator == 1 and 0 <= args[0].numerator <= 12:
            return fractions.Fraction(math.factorial(args[0].numerator))
        if fn == "comb" and len(args) == 2 and all(a.denominator == 1 and 0 <= a.numerator <= 25 for a in args):
            return fractions.Fraction(math.comb(args[0].numerator, args[1].numerator))
        raise ValueError(f"Disallowed math call: {fn}")
    raise ValueError(f"Disallowed math AST node: {type(node).__name__}")


def _has_trivial_math_noop(tree: ast.AST) -> bool:
    """Reject trivial math no-ops (`* 1`, `* 0`, `+ 0`, `- 0`, `/ 1`, `a - a`, `a // a`)."""
    if _has_ast_tautology(tree):
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp):
            lc = node.left.value if isinstance(node.left, ast.Constant) and isinstance(node.left.value, (int, float)) else None
            rc = node.right.value if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) else None
            if isinstance(node.op, (ast.Add, ast.Sub)) and (lc == 0 or rc == 0):
                return True
            if isinstance(node.op, ast.Mult) and (lc == 1 or rc == 1):
                return True
            if isinstance(node.op, (ast.Div, ast.FloorDiv)) and rc == 1:
                return True
            if isinstance(node.op, ast.Div) and ast.dump(node.left) == ast.dump(node.right):
                return True
    return False


def _format_fraction_gold(val: fractions.Fraction) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    if val.numerator < 0:
        return f"-\\frac{{{-val.numerator}}}{{{val.denominator}}}"
    return f"\\frac{{{val.numerator}}}{{{val.denominator}}}"


def _solve_unique_rational_equation(lhs_s: str, rhs_s: str) -> fractions.Fraction | None:
    """Solve `lhs = rhs` for unique exact rational `x` via SymPy (with exact Fraction fallback)."""
    # Try SymPy first for broad algebraic support (linear, rational, perfect-square quadratic)
    try:
        import sympy as sp

        x = sp.Symbol("x")
        lhs_sp = sp.sympify(lhs_s, locals={"x": x})
        rhs_sp = sp.sympify(rhs_s, locals={"x": x})
        diff = sp.simplify(lhs_sp - rhs_sp)
        if diff == 0:
            return None  # identity (infinitely many solutions!)
        sols = sp.solve(sp.Eq(lhs_sp, rhs_sp), x)
        if len(sols) != 1:
            return None
        s0 = sp.simplify(sols[0])
        if not s0.is_rational:
            return None
        num, den = sp.fraction(sp.together(s0))
        if not (num.is_integer and den.is_integer and int(den) != 0):
            return None
        return fractions.Fraction(int(num), int(den))
    except Exception:
        pass

    # Pure-Python exact Fraction linear fallback: f(x) = lhs(x) - rhs(x)
    try:
        lhs_ast = ast.parse(lhs_s, mode="eval")
        rhs_ast = ast.parse(rhs_s, mode="eval")
        f0 = _eval_safe_math_ast(lhs_ast, {"x": fractions.Fraction(0)}) - _eval_safe_math_ast(rhs_ast, {"x": fractions.Fraction(0)})
        f1 = _eval_safe_math_ast(lhs_ast, {"x": fractions.Fraction(1)}) - _eval_safe_math_ast(rhs_ast, {"x": fractions.Fraction(1)})
        f2 = _eval_safe_math_ast(lhs_ast, {"x": fractions.Fraction(2)}) - _eval_safe_math_ast(rhs_ast, {"x": fractions.Fraction(2)})
        # Check linearity: f2 - 2*f1 + f0 == 0
        if (f2 - 2 * f1 + f0) != 0:
            return None
        slope = f1 - f0
        if slope == 0:
            return None
        sol = -f0 / slope
        # Verify at solution
        chk = _eval_safe_math_ast(lhs_ast, {"x": sol}) - _eval_safe_math_ast(rhs_ast, {"x": sol})
        return sol if chk == 0 else None
    except Exception:
        return None


def validate_and_build_selfplay_math_task(proposal_text: str) -> tuple[dict[str, Any] | None, str]:
    """Validate proposed symbolic/multi-step math puzzle and compute independent exact ground truth."""
    body = proposal_text.split("</think>")[-1] if "</think>" in proposal_text else proposal_text

    m_eq = re.search(r"(?im)^\s*EQUATION\s*:\s*`?([^\n`]+)`?", body)
    if m_eq:
        raw_eq = m_eq.group(1).strip().rstrip(".")
        if len(raw_eq) > 180 or raw_eq.count("=") != 1:
            return None, "bad_equation_format"
        lhs_raw, rhs_raw = [p.strip() for p in raw_eq.split("=", 1)]
        lhs_s = _normalize_implicit_mul(lhs_raw)
        rhs_s = _normalize_implicit_mul(rhs_raw)
        try:
            lhs_ast = ast.parse(lhs_s, mode="eval")
            rhs_ast = ast.parse(rhs_s, mode="eval")
        except SyntaxError:
            return None, "equation_syntax_error"

        # Strict AST whitelist: only variable `x` and safe numeric arithmetic
        n_ops = 0
        has_x = False
        for tree in (lhs_ast, rhs_ast):
            if _has_trivial_math_noop(tree):
                return None, "trivial_math_noop"
            for nd in ast.walk(tree):
                if isinstance(nd, (ast.Expression, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
                    continue
                if isinstance(nd, ast.Constant) and isinstance(nd.value, (int, float)) and not isinstance(nd.value, bool):
                    if abs(nd.value) > 10**6:
                        return None, "huge_constant"
                    continue
                if isinstance(nd, ast.Name) and nd.id == "x":
                    has_x = True
                    continue
                if isinstance(nd, ast.BinOp):
                    if isinstance(nd.op, ast.Pow):
                        if not (isinstance(nd.right, ast.Constant) and isinstance(nd.right.value, int) and 1 <= nd.right.value <= 2):
                            return None, "bad_eq_power"
                    elif not isinstance(nd.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                        return None, "disallowed_eq_op"
                    n_ops += 1
                    continue
                if isinstance(nd, ast.UnaryOp) and isinstance(nd.op, (ast.UAdd, ast.USub)):
                    continue
                return None, f"disallowed_eq_ast:{type(nd).__name__}"

        if not has_x or n_ops < 2:
            return None, "trivial_equation"
        sol = _solve_unique_rational_equation(lhs_s, rhs_s)
        if sol is None or abs(sol) > 10**6 or sol.denominator > 100:
            return None, "no_unique_clean_solution"

        gold = _format_fraction_gold(sol)
        canonical_spec = f"equation: {lhs_s} = {rhs_s}"
        prompt = f"Solve for x: {lhs_raw} = {rhs_raw}. Give the exact integer or reduced fraction inside \\boxed{{}}."
        return {
            "kind": "selfplay_math",
            "subkind": "equation",
            "prompt": prompt,
            "gold": gold,
            "canonical_spec": canonical_spec,
            "meta": {"equation": f"{lhs_s} = {rhs_s}"},
        }, "ok"

    m_ex = re.search(r"(?im)^\s*EXPR\s*:\s*`?([^\n`]+)`?", body)
    if m_ex:
        raw_ex = m_ex.group(1).strip().rstrip(".")
        if len(raw_ex) > 180 or "=" in raw_ex:
            return None, "bad_expr_format"
        expr_s = raw_ex.replace("^", "**")
        try:
            ex_ast = ast.parse(expr_s, mode="eval")
        except SyntaxError:
            return None, "expr_syntax_error"
        if _has_trivial_math_noop(ex_ast):
            return None, "trivial_math_noop"

        n_ops = sum(1 for nd in ast.walk(ex_ast) if isinstance(nd, (ast.BinOp, ast.Call)))
        if n_ops < 2:
            return None, "too_few_math_ops"
        try:
            val = _eval_safe_math_ast(ex_ast)
        except Exception:
            return None, "math_eval_failed"
        if abs(val) > 10**12 or val.denominator > 1000:
            return None, "unbounded_math_answer"

        gold = _format_fraction_gold(val)
        canonical_spec = f"expr: {expr_s}"
        prompt = f"Evaluate the exact value of: {raw_ex}. Give the exact integer or reduced fraction inside \\boxed{{}}."
        return {
            "kind": "selfplay_math",
            "subkind": "expr",
            "prompt": prompt,
            "gold": gold,
            "canonical_spec": canonical_spec,
            "meta": {"expr": expr_s},
        }, "ok"

    return None, "missing_expr_or_equation"


def _eval_csp_ast(node: ast.AST, env: dict[str, int]) -> Any:
    """Strictly evaluate a whitelisted integer constraint / query AST over integer `env`."""
    if isinstance(node, ast.Expression):
        return _eval_csp_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise ValueError(f"Unknown var: {node.id}")
    if isinstance(node, ast.UnaryOp):
        v = _eval_csp_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        raise ValueError("Disallowed unary")
    if isinstance(node, ast.BinOp):
        l = _eval_csp_ast(node.left, env)
        r = _eval_csp_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.FloorDiv):
            if r == 0:
                raise ZeroDivisionError
            return l // r
        if isinstance(node.op, ast.Mod):
            if r == 0:
                raise ZeroDivisionError
            return l % r
        raise ValueError("Disallowed csp binop")
    if isinstance(node, ast.Compare):
        left = _eval_csp_ast(node.left, env)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_csp_ast(comp, env)
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            else:
                raise ValueError("Disallowed compare")
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.BoolOp):
        vals = [_eval_csp_ast(v, env) for v in node.values]
        if isinstance(node.op, ast.And):
            return all(vals)
        if isinstance(node.op, ast.Or):
            return any(vals)
        raise ValueError("Disallowed boolop")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "abs" and len(node.args) == 1 and not node.keywords:
        return abs(_eval_csp_ast(node.args[0], env))
    raise ValueError(f"Disallowed csp AST: {type(node).__name__}")


def validate_and_build_selfplay_logic_task(proposal_text: str) -> tuple[dict[str, Any] | None, str]:
    """Validate proposed formal modular / recurrence / integer-constraint logic puzzle via exact solver."""
    body = proposal_text.split("</think>")[-1] if "</think>" in proposal_text else proposal_text

    # 1. Modular congruence system: `MOD: 3 mod 5; 2 mod 7`
    m_mod = re.search(r"(?im)^\s*MOD\s*:\s*`?([^\n`]+)`?", body)
    if m_mod:
        raw_mod = m_mod.group(1).strip().rstrip(".")
        parts = [p.strip() for p in raw_mod.split(";") if p.strip()]
        if not (2 <= len(parts) <= 3):
            return None, "bad_mod_count"
        congs: list[tuple[int, int]] = []
        seen_m: set[int] = set()
        for part in parts:
            mc = re.fullmatch(r"(-?\d+)\s*mod\s*(\d+)", part, flags=re.IGNORECASE)
            if not mc:
                return None, "bad_mod_clause"
            r, m = int(mc.group(1)), int(mc.group(2))
            if not (3 <= m <= 25) or m in seen_m:
                return None, "bad_modulus"
            seen_m.add(m)
            congs.append((r % m, m))
        lcm_val = 1
        for _, m in congs:
            lcm_val = math.lcm(lcm_val, m)
        if lcm_val < 12 or lcm_val > 5000:
            return None, "bad_lcm_range"
        sols = [x for x in range(1, lcm_val + 1) if all(x % m == r for r, m in congs)]
        if len(sols) != 1 or sols[0] <= 1:
            return None, "inconsistent_or_trivial_mod"
        sol = sols[0]
        cong_str = ", ".join(f"x ≡ {r} (mod {m})" for r, m in congs)
        canonical_spec = "mod: " + " ".join(f"{r}mod{m}" for r, m in sorted(congs, key=lambda t: t[1]))
        prompt = (
            f"Find the smallest positive integer x satisfying the congruences: {cong_str}. "
            "Put your final answer inside \\boxed{}."
        )
        return {
            "kind": "selfplay_logic",
            "subkind": "mod_system",
            "prompt": prompt,
            "gold": str(sol),
            "canonical_spec": canonical_spec,
            "meta": {"congruences": congs},
        }, "ok"

    # 2. Linear recurrence: `RECURRENCE: a0=2, a1=3, c1=2, c2=-1, d=1, target=6`
    m_rec = re.search(r"(?im)^\s*RECURRENCE\s*:\s*`?([^\n`]+)`?", body)
    if m_rec:
        raw_rec = m_rec.group(1).strip()
        kv = dict(re.findall(r"\b(a0|a1|c1|c2|d|target)\s*=\s*(-?\d+)\b", raw_rec))
        if set(kv.keys()) != {"a0", "a1", "c1", "c2", "d", "target"}:
            return None, "missing_recurrence_params"
        a0, a1 = int(kv["a0"]), int(kv["a1"])
        c1, c2 = int(kv["c1"]), int(kv["c2"])
        d, target = int(kv["d"]), int(kv["target"])
        if not (abs(a0) <= 20 and abs(a1) <= 20 and abs(c1) <= 5 and abs(c2) <= 5 and abs(d) <= 20):
            return None, "recurrence_bounds"
        if not (5 <= target <= 9) or c1 == 0 or (c2 == 0 and d == 0):
            return None, "trivial_recurrence"
        seq = [a0, a1]
        for _ in range(2, target + 1):
            nxt = c1 * seq[-1] + c2 * seq[-2] + d
            if abs(nxt) > 10**9:
                return None, "recurrence_overflow"
            seq.append(nxt)
        if len(set(seq[:4])) < 3:
            return None, "constant_or_degenerate_recurrence"
        canonical_spec = f"recurrence: a0={a0} a1={a1} c1={c1} c2={c2} d={d} target={target}"
        terms = [f"{c1}*a_{{n-1}}"]
        if c2 != 0:
            terms.append(f"+ {c2}*a_{{n-2}}" if c2 > 0 else f"- {-c2}*a_{{n-2}}")
        if d != 0:
            terms.append(f"+ {d}" if d > 0 else f"- {-d}")
        rec_formula = " ".join(terms)
        prompt = (
            f"A sequence is defined by a_0 = {a0}, a_1 = {a1}, and a_n = {rec_formula} for n >= 2. "
            f"Find the exact integer value of a_{target}. Put your final answer inside \\boxed{{}}."
        )
        return {
            "kind": "selfplay_logic",
            "subkind": "recurrence",
            "prompt": prompt,
            "gold": str(seq[target]),
            "canonical_spec": canonical_spec,
            "meta": {"params": {k: int(v) for k, v in kv.items()}},
        }, "ok"

    # 3. Integer Constraint Satisfaction: `VARS: a, b in [1, 15]`, `CONSTRAINTS: ...`, `QUERY: ...`
    m_vars = re.search(r"(?im)^\s*VARS\s*:\s*([a-z](?:\s*,\s*[a-z]){1,2})\s+in\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", body)
    m_cons = re.search(r"(?im)^\s*CONSTRAINTS\s*:\s*`?([^\n`]+)`?", body)
    m_qry = re.search(r"(?im)^\s*QUERY\s*:\s*`?([^\n`]+)`?", body)
    if m_vars and m_cons and m_qry:
        var_names = [v.strip() for v in m_vars.group(1).split(",")]
        if len(var_names) != len(set(var_names)) or not (2 <= len(var_names) <= 3):
            return None, "bad_csp_vars"
        lo, hi = int(m_vars.group(2)), int(m_vars.group(3))
        span = hi - lo + 1
        if span < 3 or (span ** len(var_names)) > 4096 or abs(lo) > 50 or abs(hi) > 50:
            return None, "bad_csp_domain"

        raw_cons = [c.strip() for c in m_cons.group(1).split(";") if c.strip()]
        raw_qry = m_qry.group(1).strip().rstrip(".")
        if len(raw_cons) < 2 or len(raw_cons) > 6 or not raw_qry:
            return None, "bad_csp_constraints_count"
        try:
            cons_asts = [ast.parse(c, mode="eval") for c in raw_cons]
            qry_ast = ast.parse(raw_qry, mode="eval")
        except SyntaxError:
            return None, "csp_syntax_error"

        var_set = set(var_names)
        multi_var_constraint = False
        for ca in cons_asts:
            if _has_ast_tautology(ca):
                return None, "csp_tautology"
            used = {nd.id for nd in ast.walk(ca) if isinstance(nd, ast.Name) and nd.id in var_set}
            if len(used) >= 2:
                multi_var_constraint = True
        if not multi_var_constraint:
            return None, "csp_no_coupled_constraint"
        if not any(isinstance(nd, ast.Name) and nd.id in var_set for nd in ast.walk(qry_ast)):
            return None, "csp_constant_query"

        sols: list[dict[str, int]] = []
        try:
            for vals in itertools.product(range(lo, hi + 1), repeat=len(var_names)):
                env = dict(zip(var_names, vals))
                if all(bool(_eval_csp_ast(ca, env)) for ca in cons_asts):
                    sols.append(env)
                    if len(sols) > 1:
                        return None, "csp_non_unique"
        except Exception:
            return None, "csp_eval_error"
        if len(sols) != 1:
            return None, "csp_unsolvable"
        try:
            q_val = _eval_csp_ast(qry_ast, sols[0])
        except Exception:
            return None, "csp_query_error"
        if not isinstance(q_val, int) or isinstance(q_val, bool) or abs(q_val) > 10**9:
            return None, "csp_bad_query_val"

        vlist = ", ".join(var_names)
        clist = "; ".join(raw_cons)
        canonical_spec = f"csp: vars={vlist} range={lo}..{hi} cons={clist} query={raw_qry}"
        prompt = (
            f"Integers {vlist} each lie in [{lo}, {hi}] and satisfy: {clist}. "
            f"Find the exact integer value of {raw_qry}. Put your final answer inside \\boxed{{}}."
        )
        return {
            "kind": "selfplay_logic",
            "subkind": "constraint",
            "prompt": prompt,
            "gold": str(q_val),
            "canonical_spec": canonical_spec,
            "meta": {"vars": var_names, "solution": sols[0]},
        }, "ok"

    return None, "missing_logic_spec"


def parse_and_validate_proposal(
    proposal_text: str,
    family: str,
    code_timeout: float = 2.0,
) -> tuple[dict[str, Any] | None, str]:
    """Dispatch a raw Proposer completion to the exact sandboxed validator for its family."""
    if family == "selfplay_code":
        return validate_and_build_selfplay_code_task(proposal_text, code_timeout=code_timeout)
    if family == "selfplay_math":
        return validate_and_build_selfplay_math_task(proposal_text)
    if family == "selfplay_logic":
        return validate_and_build_selfplay_logic_task(proposal_text)
    return None, f"unknown_family:{family}"


def compute_proposer_learnability_reward(
    n_solved: int,
    group_size: int,
    novelty_mult: float = 1.0,
    valid: bool = True,
) -> float:
    """
    Absolute-Zero Learnability Reward:
      - `valid=False` or `p == 0` (broken/impossible) or `p == 1` (too trivial) -> `0.0`
      - `0 < p < 1` (exact competence frontier!) -> `4.0 * p * (1.0 - p) * novelty_mult`
    Peaks strictly at `p = 0.5` (`1.0 * novelty_mult`).
    """
    if not valid or group_size <= 0:
        return 0.0
    if n_solved <= 0 or n_solved >= group_size:
        return 0.0
    p = float(n_solved) / float(group_size)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    nm = max(0.0, min(1.0, float(novelty_mult)))
    return float(4.0 * p * (1.0 - p) * nm)


def _canonical_fingerprint(task: dict[str, Any]) -> str:
    spec = str(task.get("canonical_spec") or task.get("prompt") or "")
    norm = re.sub(r"\s+", " ", spec.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _canonical_token_set(task: dict[str, Any]) -> frozenset[str]:
    """Extract normalized unigram + bigram tokens from canonical formal spec (immune to prompt boilerplate)."""
    spec = str(task.get("canonical_spec") or task.get("prompt") or "").lower()
    toks = re.findall(r"[a-z_]\w*=-?\d+|-?\d+mod\d+|[a-z_]\w*|\d+|==|!=|<=|>=|//|\*\*|[+\-*/%<>()\[\]:,]", spec)
    if not toks:
        return frozenset({"empty"})
    feats = set(toks)
    for i in range(len(toks) - 1):
        feats.add(f"{toks[i]}~{toks[i + 1]}")
    return frozenset(feats)


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


class SelfPlayCurriculumBuffer:
    """
    Persistent atomic ring buffer (`selfplay_curriculum.jsonl`) for verified frontier self-play puzzles.
    Enforces exact-fingerprint + Jaccard novelty deduplication and survives crashes/resumes cleanly.
    """

    def __init__(
        self,
        path: Path,
        max_size: int = 256,
        max_novelty_jaccard: float = 0.65,
        backup_dir: Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.max_size = max(1, int(max_size))
        self.max_novelty_jaccard = float(max_novelty_jaccard)
        self.backup_dir = Path(backup_dir) if backup_dir is not None else None
        self.items: list[dict[str, Any]] = []
        self._fingerprints: set[str] = set()
        self._token_sets: list[frozenset[str]] = []
        if self.path.exists():
            self.load()
        elif self.backup_dir is not None and (self.backup_dir / self.path.name).exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.backup_dir / self.path.name, self.path)
            self.load()

    def __len__(self) -> int:
        return len(self.items)

    def _rebuild_index(self) -> None:
        self._fingerprints = {str(it.get("fingerprint") or _canonical_fingerprint(it)) for it in self.items}
        self._token_sets = [_canonical_token_set(it) for it in self.items]

    def load(self) -> None:
        loaded: list[dict[str, Any]] = []
        try:
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                        if isinstance(obj, dict) and "kind" in obj and "prompt" in obj and "gold" in obj:
                            obj.setdefault("fingerprint", _canonical_fingerprint(obj))
                            loaded.append(obj)
                    except Exception:
                        continue
        except Exception:
            loaded = []
        self.items = loaded[-self.max_size :]
        self._rebuild_index()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for it in self.items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
            f.flush()
        os.replace(tmp, self.path)
        if self.backup_dir is not None:
            self.backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.path, self.backup_dir / self.path.name)

    def score_novelty(
        self,
        task: dict[str, Any],
        extra_fingerprints: set[str] | None = None,
        extra_token_sets: list[frozenset[str]] | None = None,
    ) -> tuple[float, float]:
        """
        Return `(novelty_mult, max_jaccard)`.
        Exact duplicate or `max_jaccard >= max_novelty_jaccard` -> `(0.0, max_jaccard)`.
        Otherwise -> `(1.0 - max_jaccard, max_jaccard)`.
        """
        fp = _canonical_fingerprint(task)
        if fp in self._fingerprints or (extra_fingerprints and fp in extra_fingerprints):
            return 0.0, 1.0
        tset = _canonical_token_set(task)
        max_j = 0.0
        for existing in self._token_sets:
            j = jaccard_similarity(tset, existing)
            if j > max_j:
                max_j = j
                if max_j >= self.max_novelty_jaccard:
                    return 0.0, max_j
        if extra_token_sets:
            for existing in extra_token_sets:
                j = jaccard_similarity(tset, existing)
                if j > max_j:
                    max_j = j
                    if max_j >= self.max_novelty_jaccard:
                        return 0.0, max_j
        return max(0.0, 1.0 - max_j), max_j

    def add(
        self,
        task: dict[str, Any],
        pass_rate: float,
        proposer_reward: float,
        step: int,
        worker_id: int = 0,
    ) -> bool:
        """Add a verified frontier puzzle if novel; evict oldest on ring overflow and persist atomically."""
        novelty_mult, max_j = self.score_novelty(task)
        if novelty_mult <= 0.0:
            return False
        entry = {
            "kind": str(task["kind"]),
            "subkind": str(task.get("subkind", "")),
            "prompt": str(task["prompt"]),
            "gold": str(task["gold"]),
            "canonical_spec": str(task.get("canonical_spec", "")),
            "fingerprint": _canonical_fingerprint(task),
            "pass_rate": round(float(pass_rate), 4),
            "proposer_reward": round(float(proposer_reward), 4),
            "novelty_jaccard": round(float(max_j), 4),
            "step": int(step),
            "worker_id": int(worker_id),
        }
        self.items.append(entry)
        if len(self.items) > self.max_size:
            self.items = self.items[-self.max_size :]
        self._rebuild_index()
        self.save()
        return True

    def sample(self, rng: random.Random) -> dict[str, Any]:
        return rng.choice(self.items)


def build_proposer_prompt(
    family: str,
    rng: random.Random,
    curriculum_buf: SelfPlayCurriculumBuffer | None = None,
) -> str:
    """Build a crisp ChatML Proposer prompt asking Dice-Zero to invent a novel frontier puzzle."""
    hint = ""
    if curriculum_buf is not None and len(curriculum_buf) > 0:
        same_fam = [it for it in curriculum_buf.items if it.get("kind") == family]
        if same_fam:
            ex = rng.choice(same_fam)
            hint = f"\nAvoid repeating this existing puzzle:\n{ex.get('canonical_spec', '')[:220]}\n"

    if family == "selfplay_code":
        user_msg = (
            "Propose a NEW, non-trivial, self-contained pure Python function (using loops, conditionals, or recursion; "
            "no I/O, no os/sys/random) and ONE concrete literal call `CALL: fn(args)` whose return value requires "
            "careful step-by-step tracing (neither trivial nor impossible).\n"
            "Output strictly in this format:\n"
            "```python\n"
            "def solve(nums):\n"
            "    ...\n"
            "```\n"
            "CALL: solve([3, 1, 4, 1, 5])"
            f"{hint}"
        )
    elif family == "selfplay_math":
        mode_eq = rng.random() < 0.5
        if mode_eq:
            user_msg = (
                "Propose a NEW, challenging single-variable equation in x with a unique exact integer or rational solution "
                "(at least 2 operations, no trivial tautologies).\n"
                "Output strictly one line starting with `EQUATION:`:\n"
                "EQUATION: 7*x - 19 = 3*x + 25"
                f"{hint}"
            )
        else:
            user_msg = (
                "Propose a NEW, challenging multi-step exact arithmetic/combinatorics expression using +, -, *, /, //, %, "
                "or math ops (abs, gcd, comb, factorial; at least 3 operations, clean exact answer).\n"
                "Output strictly one line starting with `EXPR:`:\n"
                "EXPR: (19 * 17 - 43) // 5 + gcd(84, 36)"
                f"{hint}"
            )
    else:
        sub = rng.choice(("mod_system", "recurrence", "constraint"))
        if sub == "mod_system":
            user_msg = (
                "Propose a NEW, non-trivial modular congruence system with 2 or 3 distinct moduli in [3, 25] that has a "
                "unique smallest positive integer solution > 1.\n"
                "Output strictly one line starting with `MOD:`:\n"
                "MOD: 3 mod 5; 4 mod 7; 2 mod 9"
                f"{hint}"
            )
        elif sub == "recurrence":
            user_msg = (
                "Propose a NEW, non-trivial linear recurrence `a_n = c1*a_{n-1} + c2*a_{n-2} + d` with integer parameters "
                "and target index in [5, 9].\n"
                "Output strictly one line starting with `RECURRENCE:`:\n"
                "RECURRENCE: a0=2, a1=5, c1=2, c2=-1, d=3, target=6"
                f"{hint}"
            )
        else:
            user_msg = (
                "Propose a NEW, uniquely solvable integer constraint puzzle over 2 or 3 variables in a small integer range "
                "with at least 2 coupled constraints and an integer query expression.\n"
                "Output strictly in this 3-line format:\n"
                "VARS: a, b in [1, 15]\n"
                "CONSTRAINTS: a + b == 17; a * b == 72; a < b\n"
                "QUERY: 3*a + 2*b"
                f"{hint}"
            )

    return (
        "<|im_start|>system\nReasoning: medium<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def run_selfplay_proposer_step(
    model: DiceZeroModel,
    ref_model: DiceZeroModel,
    opt: torch.optim.Optimizer,
    tok: HFTokenizer,
    curriculum_buf: SelfPlayCurriculumBuffer,
    family: str,
    group_size: int,
    propose_max_tokens: int,
    solver_max_tokens: int,
    step: int,
    worker_id: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    eos_id: int,
    stop_ids: set[int],
    temperature: float,
    kl_beta: float,
    clip_eps: float,
    grpo_epochs: int,
    code_timeout: float,
    rng: random.Random,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    """
    Execute one full Absolute-Zero Proposer-Solver step:
      1. Generate `G` candidate verifiable puzzles from Proposer (`model`, `R=2`).
      2. Validate each via strict AST sandbox / exact solver + novelty deduplication.
      3. For each valid novel puzzle, run `G` Solver rollouts -> exact pass rate `p = k / G`.
      4. Compute `r_proposer = 4*p*(1-p)*novelty_mult` (strictly `0.0` if invalid, dup, `p==0`, or `p==1`).
      5. Push frontier puzzles (`0 < p < 1`) into persistent atomic `selfplay_curriculum.jsonl`.
      6. Update Proposer via clipped GRPO anchored to frozen Stage 3 SFT `ref_model`.
    """
    prop_prefix = build_proposer_prompt(family, rng, curriculum_buf)
    prop_p_ids = tok.encode(prop_prefix).ids
    R_prop = EFFORT_TO_LOOPS["medium"]

    prop_rollouts = batched_rollout_o1(
        model,
        prop_p_ids,
        group_size,
        propose_max_tokens,
        R_prop,
        device,
        amp_dtype,
        stop_ids,
        temperature=temperature,
    )

    prop_rewards: list[float] = []
    proposed_valid = 0
    frontier_accepted = 0
    tokens_used = sum(len(g_ids) for g_ids in prop_rollouts)
    batch_fps: set[str] = set()
    batch_tsets: list[frozenset[str]] = []

    for g_ids in prop_rollouts:
        if has_doom_loop(g_ids):
            prop_rewards.append(0.0)
            continue
        prop_txt = tok.decode(g_ids, skip_special_tokens=False)
        task, _reason = parse_and_validate_proposal(prop_txt, family, code_timeout=code_timeout)
        if task is None:
            prop_rewards.append(0.0)
            continue

        novelty_mult, _max_j = curriculum_buf.score_novelty(
            task, extra_fingerprints=batch_fps, extra_token_sets=batch_tsets
        )
        if novelty_mult <= 0.0:
            prop_rewards.append(0.0)
            continue

        proposed_valid += 1
        batch_fps.add(_canonical_fingerprint(task))
        batch_tsets.append(_canonical_token_set(task))

        # Run G Solver rollouts on this verified novel puzzle to measure exact competence frontier p = k / G
        sol_prefix = (
            "<|im_start|>system\nReasoning: medium<|im_end|>\n"
            f"<|im_start|>user\n{task['prompt'].strip()}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        sol_p_ids = tok.encode(sol_prefix).ids
        sol_rollouts = batched_rollout_o1(
            model,
            sol_p_ids,
            group_size,
            solver_max_tokens,
            EFFORT_TO_LOOPS["medium"],
            device,
            amp_dtype,
            stop_ids,
            temperature=temperature,
        )
        tokens_used += sum(len(s_ids) for s_ids in sol_rollouts)
        n_solved = 0
        for s_ids in sol_rollouts:
            s_txt = tok.decode(s_ids, skip_special_tokens=False)
            if verify_task_completion(s_txt, task, code_timeout=code_timeout):
                n_solved += 1

        r_prop = compute_proposer_learnability_reward(
            n_solved=n_solved,
            group_size=group_size,
            novelty_mult=novelty_mult,
            valid=True,
        )
        prop_rewards.append(r_prop)

        if 0 < n_solved < group_size and r_prop > 0.0:
            if curriculum_buf.add(
                task,
                pass_rate=float(n_solved) / float(group_size),
                proposer_reward=r_prop,
                step=step,
                worker_id=worker_id,
            ):
                frontier_accepted += 1

    grpo_stats = grpo_update_step(
        model=model,
        ref_model=ref_model,
        opt=opt,
        prompt_ids=prop_p_ids,
        rollouts=prop_rollouts,
        rewards=prop_rewards,
        num_loops=R_prop,
        device=device,
        amp_dtype=amp_dtype,
        eos_id=eos_id,
        kl_beta=kl_beta,
        clip_eps=clip_eps,
        grpo_epochs=grpo_epochs,
        scaler=scaler,
    )

    return {
        "proposed_total": group_size,
        "proposed_valid": proposed_valid,
        "frontier_accepted": frontier_accepted,
        "mean_proposer_reward": float(np.mean(prop_rewards)) if prop_rewards else 0.0,
        "proposer_rewards": prop_rewards,
        "tokens_used": tokens_used,
        "grpo_stats": grpo_stats,
    }


def compute_verifiable_reward(
    text: str,
    gen_ids: list[int],
    task: dict[str, Any],
    effort: str,
    tok: HFTokenizer,
    code_timeout: float = 2.5,
) -> float:
    """
    Effort-calibrated verifiable reward:
      1. Core verifiable correctness: +1.0 (exact match / unit tests pass / exact logic deduction)
      2. Clean `<think>...</think>` + non-empty final answer format: +0.10
      3. Effort-budget calibration (stronger when correct -> zero reward hacking by rambling!):
           - `low`    (R=1): think_toks <= 32  (+0.20 if correct, +0.05 if wrong; -0.15 if think_toks > 64)
           - `medium` (R=2): 40 <= think_toks <= 380 (+0.20 if correct, +0.05 if wrong)
           - `high`   (R=3): think_toks >= 180 (+0.20 if correct, +0.05 if wrong; +0.05 extra if verified & correct)
      4. Anti-doom 4-gram loop penalty: -0.50
    """
    correct = verify_task_completion(text, task, code_timeout=code_timeout)
    r = 1.0 if correct else 0.0

    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if m and m.group(2).strip():
        r += 0.10
        thought_str = m.group(1).strip()
        think_toks = len(tok.encode(thought_str).ids) if thought_str else 0
        budget_bonus = 0.20 if correct else 0.05

        if effort == "low":
            if think_toks <= 32:
                r += budget_bonus
            elif think_toks > 64:
                r -= 0.15
        elif effort == "medium":
            if 40 <= think_toks <= 380:
                r += budget_bonus
            elif think_toks > 600:
                r -= 0.10
        elif effort == "high":
            if think_toks >= 180:
                r += budget_bonus
                if correct and _HIGH_VERIFY_RE.search(thought_str):
                    r += 0.05
            elif think_toks < 40:
                r -= 0.10

    if has_doom_loop(gen_ids):
        r -= 0.50
    return r


def _hf_retry_rlvr(fn, retries: int = 3, base_delay: float = 2.0):
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                raise
            time.sleep(base_delay * (2.0 ** attempt))
    assert last_exc is not None
    raise last_exc


def _read_hf_parquet_rows(
    repo_id: str,
    filename: str,
    columns: list[str] | None = None,
    revision: str = "main",
    max_rows: int = 0,
) -> list[dict[str, Any]]:
    """Read rows from a HuggingFace Parquet file via `huggingface_hub` + `pyarrow.parquet` (ZERO `datasets` dep!)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="dz_rlvr_pq_") as td:
        local_pq = _hf_retry_rlvr(
            lambda: hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision, local_dir=td)
        )
        pf = pq.ParquetFile(local_pq)
        avail = set(pf.schema_arrow.names)
        need_cols = [c for c in (columns or pf.schema_arrow.names) if c in avail]
        try:
            for rgi in range(pf.num_row_groups):
                if max_rows > 0 and len(rows) >= max_rows:
                    break
                tbl = pf.read_row_group(rgi, columns=need_cols)
                n_r = tbl.num_rows
                col_lists = {c: tbl[c].to_pylist() for c in need_cols}
                del tbl
                take = n_r if max_rows <= 0 else min(n_r, max_rows - len(rows))
                for i in range(take):
                    rows.append({c: col_lists[c][i] for c in need_cols})
                del col_lists
        finally:
            del pf
            gc.collect()
    return rows


def load_rlvr_tasks(
    seed: int = 42,
    synthetic_only: bool = False,
    cache_path: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Load all 4 verifiable RLVR families via Direct Parquet (ZERO `datasets` dependency!) with atomic disk cache:
      1. GSM8K-train + OpenR1-Math-220k (`math`)
      2. MBPP-sanitized-train + algorithmic coding (`code`)
      3. Deductive Logic Puzzles (`logic`)
      4. Multi-step Arithmetic & Word Problems (`arith`)
    """
    cache_meta = {"version": 2, "seed": int(seed), "synthetic_only": bool(synthetic_only)}
    if cache_path is not None and cache_path.exists():
        try:
            t_c = time.perf_counter()
            ck = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(ck, dict) and ck.get("meta") == cache_meta and isinstance(ck.get("tasks"), list) and ck["tasks"]:
                dt = time.perf_counter() - t_c
                print(f"[RLVR Cache] Loaded {len(ck['tasks'])} tasks in {dt:.2f}s <- {cache_path}", flush=True)
                return ck["tasks"]
        except Exception:
            pass

    tasks: list[dict[str, Any]] = []

    if not synthetic_only:
        # 1a. GSM8K-train exact math tasks (2.3 MB Direct Parquet, strictly train split!)
        try:
            gsm_rows = _read_hf_parquet_rows(
                "openai/gsm8k", "main/train-00000-of-00001.parquet", columns=["question", "answer"]
            )
            for row in gsm_rows:
                m = re.search(r"####\s*([-+]?\d+(?:,\d+)*(?:\.\d+)?)", str(row.get("answer") or ""))
                if m and row.get("question"):
                    tasks.append({"kind": "math", "prompt": str(row["question"]).strip(), "gold": m.group(1).replace(",", "")})
        except Exception as exc:
            print(f"[RLVR] GSM8K load skipped: {exc}", flush=True)

        # 1b. OpenR1-Math / MATH boxed subset via Direct Parquet (single Parquet = 9,374 rows -> capped at 2,000)
        try:
            r1_rows = _read_hf_parquet_rows(
                "open-r1/OpenR1-Math-220k",
                "data/train-00000-of-00010.parquet",
                columns=["problem", "answer"],
                max_rows=5000,
            )
            added_math = 0
            for row in r1_rows:
                if added_math >= 2000:
                    break
                prob = str(row.get("problem") or "").strip()
                ans = str(row.get("answer") or "").strip()
                if prob and ans and len(prob) < 1200 and len(ans) < 64:
                    tasks.append({
                        "kind": "math",
                        "prompt": f"{prob}\nPut your final answer inside \\boxed{{}}.",
                        "gold": ans,
                    })
                    added_math += 1
        except Exception as exc:
            print(f"[RLVR] OpenR1-Math load skipped: {exc}", flush=True)

        # 2. MBPP-sanitized-train exact Python unit test tasks via Direct Parquet (preserves test_imports!)
        try:
            mbpp_rows = _read_hf_parquet_rows(
                "google-research-datasets/mbpp",
                "sanitized/train-00000-of-00001.parquet",
                columns=["prompt", "test_list", "test_imports"],
            )
            for row in mbpp_rows:
                imp_lines = row.get("test_imports") or []
                test_lines = row.get("test_list") or []
                tests = "\n".join(list(imp_lines) + list(test_lines)).strip()
                if tests and row.get("prompt"):
                    tasks.append({
                        "kind": "code",
                        "prompt": f"Write a Python function to solve the following task. Wrap your final code in ```python ... ```.\n\n{row['prompt']}",
                        "tests": tests,
                    })
        except Exception as exc:
            print(f"[RLVR] MBPP load skipped: {exc}", flush=True)

    # Always include programmatic Code, Logic (Knights & Knaves / Syllogism / Sequence), and Multi-step Arith!
    tasks.extend(generate_coding_tasks(seed=seed) * (3 if synthetic_only else 15))
    tasks.extend(generate_logic_puzzles(n_puzzles=120 if synthetic_only else 1200, seed=seed + 1))
    tasks.extend(generate_multistep_arith_tasks(n_tasks=120 if synthetic_only else 1200, seed=seed + 2))

    rng = random.Random(seed)
    rng.shuffle(tasks)
    counts: dict[str, int] = {}
    for t in tasks:
        counts[t["kind"]] = counts.get(t["kind"], 0) + 1
    print(f"[RLVR] Loaded {len(tasks)} verifiable tasks across 4 families: {counts}", flush=True)

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_name(cache_path.name + ".tmp")
            tmp.write_text(json.dumps({"meta": cache_meta, "tasks": tasks}, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, cache_path)
            print(f"[RLVR Cache] Saved prompt pool -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        except Exception as exc:
            print(f"[RLVR Cache] WARN failed to write cache {cache_path}: {exc}", flush=True)
    return tasks


# ---------------------------------------------------------------------------
# 4. O(1)-Memory Batched Rollout & Clipped GRPO Update Step
# ---------------------------------------------------------------------------


@torch.no_grad()
def batched_rollout_o1(
    model: DiceZeroModel,
    prompt_ids: list[int],
    group_size: int,
    max_new_tokens: int,
    num_loops: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    stop_ids: set[int],
    temperature: float = 0.85,
) -> list[list[int]]:
    """Fast O(1)-memory parallel group rollout using Pure-RNN recurrent state!"""
    was_train = model.training
    model.eval()
    st = model.init_state(group_size, device, num_loops=num_loops)
    logits = None
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for tid in prompt_ids:
            t_in = torch.full((group_size,), tid, device=device, dtype=torch.long)
            logits = model.step(t_in, st, isolate_docs=False, num_loops=num_loops)

    finished = [False] * group_size
    outs: list[list[int]] = [[] for _ in range(group_size)]

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for _ in range(max_new_tokens):
            probs = F.softmax(logits.float() / max(0.1, temperature), dim=-1)
            nxt = torch.multinomial(probs, 1).squeeze(-1)  # [G]
            nxt_list = nxt.tolist()
            all_done = True
            for g in range(group_size):
                if not finished[g]:
                    tok_id = nxt_list[g]
                    outs[g].append(tok_id)
                    if tok_id in stop_ids:
                        finished[g] = True
                    else:
                        all_done = False
            if all_done:
                break
            logits = model.step(nxt, st, isolate_docs=False, num_loops=num_loops)

    if was_train:
        model.train()
    return outs


def seq_logprobs(
    model: DiceZeroModel,
    full_ids: torch.Tensor,   # [G, L]
    prompt_len: int,
    num_loops: int,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token logprobs over completion tokens `[prompt_len-1 .. L-2]`."""
    x = full_ids[:, :-1]
    y = full_ids[:, 1:]
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=x.is_cuda):
        h, _ = model.forward_hidden(x, isolate_docs=False, num_loops=num_loops, return_inter_hidden=False, loop_bptt=0)
        h_comp = h[:, prompt_len - 1 :, :]
        y_comp = y[:, prompt_len - 1 :]
        logits = F.linear(h_comp, model.lm_head_weight().to(h_comp.dtype)).float()
        logp = F.log_softmax(logits, dim=-1)
        tok_lp = logp.gather(-1, y_comp.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return tok_lp, (y_comp != -100).float()


def grpo_update_step(
    model: DiceZeroModel,
    ref_model: DiceZeroModel,
    opt: torch.optim.Optimizer,
    prompt_ids: list[int],
    rollouts: list[list[int]],
    rewards: list[float],
    num_loops: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    eos_id: int,
    kl_beta: float = 0.04,
    clip_eps: float = 0.20,
    grpo_epochs: int = 2,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """
    Execute clipped PPO/GRPO update(s) with exact non-negative reverse-KL anchor (Schulman k3):
      L = E[ -min(r * A, clip(r, 1-eps, 1+eps) * A) + kl_beta * (exp(log_ref - log_pol) - (log_ref - log_pol) - 1) ]
    where r = exp(log_pol - log_old).
    """
    rew_t = torch.tensor(rewards, device=device, dtype=torch.float32)
    rew_std = float(rew_t.std().item()) if rew_t.numel() > 1 else 0.0
    if rew_std < 1e-4:
        model.reset_moe_counts()
        return {"skipped": 1.0, "loss": 0.0, "kl": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}

    adv = (rew_t - rew_t.mean()) / (rew_t.std() + 1e-4)
    group_size = len(rollouts)
    max_c = max(max(len(r) for r in rollouts), 1)
    L_tot = len(prompt_ids) + max_c
    full = torch.full((group_size, L_tot), eos_id, device=device, dtype=torch.long)
    mask_pad = torch.zeros((group_size, max_c), device=device, dtype=torch.float32)
    p_tensor = torch.tensor(prompt_ids, device=device, dtype=torch.long)
    for g, g_ids in enumerate(rollouts):
        full[g, : len(prompt_ids)] = p_tensor
        if g_ids:
            full[g, len(prompt_ids) : len(prompt_ids) + len(g_ids)] = torch.tensor(g_ids, device=device, dtype=torch.long)
            mask_pad[g, : len(g_ids)] = 1.0

    tok_denom = mask_pad.sum().clamp_min(1.0)

    # Snapshot exact old policy & frozen reference log-probabilities before inner PPO/GRPO epochs
    with torch.no_grad():
        old_lp, _ = seq_logprobs(model, full, len(prompt_ids), num_loops, amp_dtype)
        ref_lp, _ = seq_logprobs(ref_model, full, len(prompt_ids), num_loops, amp_dtype)
    # Clear any MoE routing counts accumulated during old_lp forward while model.training == True
    model.reset_moe_counts()

    use_scaler = scaler is not None and scaler.is_enabled()
    last_loss = 0.0
    last_kl = 0.0
    last_clip = 0.0
    last_gn = 0.0
    adv_tok = adv.unsqueeze(1)

    model.train()
    for _ in range(max(1, grpo_epochs)):
        opt.zero_grad(set_to_none=True)
        pol_lp, _ = seq_logprobs(model, full, len(prompt_ids), num_loops, amp_dtype)

        log_ratio = (pol_lp - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_tok
        pg_loss = -torch.minimum(surr1, surr2)

        log_ref_diff = (ref_lp - pol_lp).clamp(-20.0, 20.0)
        kl = torch.exp(log_ref_diff) - log_ref_diff - 1.0

        per_tok = pg_loss + kl_beta * kl
        loss = (per_tok * mask_pad).sum() / tok_denom

        if torch.isfinite(loss):
            if use_scaler and scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if math.isfinite(gn):
                    scaler.step(opt)
                    model.update_moe_biases()
                else:
                    model.reset_moe_counts()
                scaler.update()
            else:
                loss.backward()
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if math.isfinite(gn):
                    opt.step()
                    model.update_moe_biases()
                else:
                    model.reset_moe_counts()

            clipped = (((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).float() * mask_pad).sum() / tok_denom
            last_loss = float(loss.item())
            last_kl = float(((kl * mask_pad).sum() / tok_denom).item())
            last_clip = float(clipped.item())
            last_gn = gn
        else:
            model.reset_moe_counts()

    return {
        "skipped": 0.0,
        "loss": last_loss,
        "kl": last_kl,
        "clip_frac": last_clip,
        "grad_norm": last_gn,
    }


def partition_rlvr_tasks(
    tasks: list[dict[str, Any]],
    worker_id: int,
    num_workers: int,
) -> list[dict[str, Any]]:
    """Disjoint worker-sharded view of RLVR tasks (`tasks[worker_id::num_workers]`, safe fallback if tiny)."""
    assert 0 <= worker_id < num_workers, f"Invalid worker_id={worker_id} for num_workers={num_workers}"
    if num_workers <= 1 or len(tasks) < num_workers:
        return tasks
    return tasks[worker_id::num_workers]


# ---------------------------------------------------------------------------
# 4b. General-Chat & Coding SFT Replay Anchor (AGENTS.md #6 Anti-Regression!)
# Prevents `\boxed{}` math rewards from hijacking open-ended chat & coding.
# ---------------------------------------------------------------------------

_BUILTIN_CHAT_REPLAY_TURNS: list[tuple[str, str, str, str]] = [
    ("low", "Explain photosynthesis in two sentences.", "",
     "Photosynthesis is the process by which plants, algae, and some bacteria convert sunlight, water, and carbon dioxide into glucose and oxygen. It happens primarily inside chloroplasts using the green pigment chlorophyll."),
    ("low", "What is the capital of Japan?", "",
     "The capital of Japan is Tokyo."),
    ("low", "Write a Python function to reverse a string.", "",
     "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```"),
    ("low", "What is the difference between a list and a tuple in Python?", "",
     "A list is mutable (you can add, remove, or change elements after creation using square brackets `[]`), whereas a tuple is immutable (fixed once created using parentheses `()`)."),
    ("low", "Give me three tips for writing clean code.", "",
     "1. Use clear, descriptive names for functions and variables.\n2. Keep functions small and focused on a single responsibility.\n3. Write automated tests for edge cases before refactoring."),
    ("medium", "Why is the sky blue during the day?",
     "Recall Rayleigh scattering: shorter blue wavelengths scatter much more strongly off atmospheric nitrogen and oxygen molecules than longer red wavelengths.",
     "The sky looks blue because of Rayleigh scattering. Sunlight contains all visible colors, and when it enters Earth's atmosphere, air molecules scatter shorter blue wavelengths far more strongly than longer red wavelengths, sending blue light toward your eyes from every direction."),
    ("medium", "Write a Python function to check if a word is a palindrome ignoring case and spaces.",
     "Normalize the string by lowercasing and keeping alphanumeric characters, then compare it with its reverse.",
     "```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```"),
    ("high", "Compare recursion and iteration for traversing a binary tree.",
     "Consider call-stack usage, code clarity, and worst-case skewed trees. Recursion maps naturally to tree structure but risks stack overflow on deep unbalanced trees; an explicit stack avoids call-stack limits while keeping O(h) space.",
     "Both approaches visit every node in O(n) time and O(h) auxiliary space (where h is tree height). Recursion is concise and mirrors the tree's inductive definition, while iteration with an explicit stack avoids language recursion-depth limits on heavily skewed trees."),
]


def build_chat_replay_pool(
    tok: HFTokenizer,
    max_seq_len: int = 1024,
    sft_cache_path: str | Path = "",
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Build general-chat/coding SFT replay pool (optional Stage-3 cache + built-in non-boxed anchors)."""
    pool: dict[str, list[tuple[list[int], list[int]]]] = {"low": [], "medium": [], "high": []}

    # 1. Built-in open-ended chat, factual Q&A, identity & clean coding anchors (NEVER use \boxed{}!)
    for eff, u, th, a in _BUILTIN_CHAT_REPLAY_TURNS:
        item = tokenize_and_mask_dialogue(tok, [(u, th, a)], effort=eff, max_seq_len=max_seq_len, filter_brand=False)
        if item is not None:
            pool[eff].append(item)
    for row in DICE_ZERO_IDENTITY_TURNS:
        if len(row) == 4:
            eff, u, th, a = row
        else:
            eff, u, a = row
            th = ""
        item = tokenize_and_mask_dialogue(tok, [(u, th, a)], effort=eff, max_seq_len=max_seq_len, filter_brand=False)
        if item is not None:
            pool[eff].append(item)
    for eff, turns in DICE_ZERO_IDENTITY_DIALOGUES:
        item = tokenize_and_mask_dialogue(tok, turns, effort=eff, max_seq_len=max_seq_len, filter_brand=False)
        if item is not None:
            pool[eff].append(item)

    # 2. Optional Stage-3 cached SFT buckets (filtered to keep non-boxed general chat/coding diversity!)
    if sft_cache_path:
        cp = Path(sft_cache_path)
        if cp.exists():
            try:
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                packed = ck.get("packed", {}) if isinstance(ck, dict) else {}
                for eff in ("low", "medium", "high"):
                    if eff not in packed:
                        continue
                    d = packed[eff]
                    inp_l = d["inp"].tolist()
                    tgt_l = d["tgt"].tolist()
                    offs = d["off"].tolist()
                    added = 0
                    for i in range(len(offs) - 1):
                        in_seq = inp_l[offs[i] : offs[i + 1]]
                        tg_seq = tgt_l[offs[i] : offs[i + 1]]
                        if len(in_seq) <= max_seq_len:
                            pool[eff].append((in_seq, tg_seq))
                            added += 1
                            if added >= 2000:
                                break
            except Exception as exc:
                print(f"[RLVR ChatReplay] WARN failed loading {cp}: {exc}", flush=True)

    return pool


def sft_chat_replay_step(
    model: DiceZeroModel,
    ref_model: DiceZeroModel,
    opt: torch.optim.Optimizer,
    samples: list[tuple[list[int], list[int]]],
    num_loops: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    eos_id: int,
    kl_beta: float = 0.04,
    replay_weight: float = 0.35,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Masked assistant-only SFT + reverse-KL replay step protecting open-ended chat & coding during RLVR."""
    if not samples:
        return {"skipped": 1.0, "ce": 0.0, "kl": 0.0, "grad_norm": 0.0}
    max_len = max(len(s[0]) for s in samples)
    B = len(samples)
    inp = torch.full((B, max_len), eos_id, device=device, dtype=torch.long)
    tgt = torch.full((B, max_len), -100, device=device, dtype=torch.long)
    for b, (x_s, y_s) in enumerate(samples):
        inp[b, : len(x_s)] = torch.tensor(x_s, device=device, dtype=torch.long)
        tgt[b, : len(y_s)] = torch.tensor(y_s, device=device, dtype=torch.long)

    mask = (tgt != -100).float()
    denom = mask.sum().clamp_min(1.0)
    use_scaler = scaler is not None and scaler.is_enabled()

    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            h_ref, _ = ref_model.forward_hidden(inp, isolate_docs=True, num_loops=num_loops, return_inter_hidden=False, loop_bptt=0)
            ref_logits = F.linear(h_ref, ref_model.lm_head_weight().to(h_ref.dtype)).float()
            ref_lp = F.log_softmax(ref_logits, dim=-1).gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)

    model.train()
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        h_pol, _ = model.forward_hidden(inp, isolate_docs=True, num_loops=num_loops, return_inter_hidden=False, loop_bptt=0)
        pol_logits = F.linear(h_pol, model.lm_head_weight().to(h_pol.dtype)).float()
        pol_lp = F.log_softmax(pol_logits, dim=-1).gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)

    ce = ((-pol_lp) * mask).sum() / denom
    log_ref_diff = (ref_lp - pol_lp).clamp(-20.0, 20.0)
    kl = ((torch.exp(log_ref_diff) - log_ref_diff - 1.0) * mask).sum() / denom
    loss = replay_weight * (ce + kl_beta * kl)

    gn = 0.0
    if torch.isfinite(loss):
        if use_scaler and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gn):
                scaler.step(opt)
                model.update_moe_biases()
            else:
                model.reset_moe_counts()
            scaler.update()
        else:
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gn):
                opt.step()
                model.update_moe_biases()
            else:
                model.reset_moe_counts()
    else:
        model.reset_moe_counts()

    return {"skipped": 0.0, "ce": float(ce.item()), "kl": float(kl.item()), "grad_norm": gn}


def _save_rlvr_checkpoint(
    path: Path,
    cfg: DiceZeroConfig,
    model: DiceZeroModel,
    opt: torch.optim.Optimizer,
    step: int,
    rew_hist: dict[str, list[float]],
    pass_hist: dict[str, list[float]],
    backup_dir: Path | None = None,
    selfplay_state: dict[str, Any] | None = None,
) -> None:
    payload = {
        "cfg": cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in _strip_orig_mod(model.state_dict()).items()},
        "opt": opt.state_dict(),
        "step": step,
        "rew_hist": {k: v[-200:] for k, v in rew_hist.items()},
        "pass_hist": {k: v[-200:] for k, v in pass_hist.items()},
    }
    if selfplay_state is not None:
        payload["selfplay_state"] = selfplay_state
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_dir / path.name)


def _write_metrics_rlvr(
    path: Path,
    metrics: dict[str, Any],
    backup_dir: Path | None = None,
) -> None:
    """Atomically persist live RLVR & Level-2 self-play telemetry to `metrics_rlvr.json`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_dir / path.name)


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Stage 4 Effort-Calibrated Verifiable Clipped GRPO + Level-2 Self-Play RLVR")
    ap.add_argument("--init-ckpt", required=True, help="Stage 3 SFT checkpoint (also used as frozen KL ref_model)")
    ap.add_argument("--tok-json", default="results_gpu/smollm2_tokenizer.json")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Execution device (cpu forces zero GPU use)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--round-steps", type=int, default=0, help="DiLoCo inner steps H per round (0 = run all --steps)")
    ap.add_argument("--global-step", type=int, default=-1, help="Optional global step override for respawned DiLoCo workers")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Optional linear LR warmup steps (0 = constant --lr)")
    ap.add_argument("--worker-id", type=int, default=0, help="DiLoCo worker index [0..num_workers-1]")
    ap.add_argument("--num-workers", type=int, default=1, help="Total DiLoCo workers K")
    ap.add_argument("--init-weights", default="", help="Optional global DiLoCo policy weights (.pt) applied after --resume")
    ap.add_argument("--export-weights-fp16", default="", help="Optional atomic FP16 policy state_dict dump at end of round")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--clip-eps", type=float, default=0.20)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--code-timeout", type=float, default=2.5)
    ap.add_argument("--kernel-backend", default="auto", help="CUDA recurrence backend (auto, cuda_sram, ref_fp32)")
    ap.add_argument("--grad-ckpt", dest="grad_ckpt", action="store_true", default=True, help="Enable gradient checkpointing (default True)")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false", help="Disable gradient checkpointing")
    ap.add_argument("--max-solver-tokens", type=int, default=0, help="Optional override cap for Solver rollout max_new_tokens (0 = default by effort)")
    ap.add_argument("--task-cache", default="", help="Optional RLVR task pool cache path (defaults to work_dir/rlvr_tasks_cache.json)")
    # Level 2 Self-Play RLVR (`Absolute Zero` Proposer-Solver Loop)
    ap.add_argument("--selfplay-ratio", type=float, default=0.0, help="Fraction of Solver steps drawn from frontier self-play curriculum (0.0 disables self-play; max 0.85)")
    ap.add_argument("--selfplay-propose-every", type=int, default=4, help="Run a Proposer-Solver frontier step every N steps when --selfplay-ratio > 0")
    ap.add_argument("--selfplay-buffer-size", type=int, default=256, help="Max frontier puzzles retained in selfplay_curriculum.jsonl ring buffer")
    ap.add_argument("--selfplay-max-novelty-jaccard", type=float, default=0.65, help="Reject near-duplicate proposals with Jaccard >= threshold")
    ap.add_argument("--selfplay-propose-tokens", type=int, default=256, help="Max new tokens for Proposer puzzle generation")
    # General-chat & coding SFT replay safeguard (AGENTS.md #6: prevents \boxed{} hijacking open-ended prompts!)
    ap.add_argument("--chat-replay-ratio", type=float, default=0.15, help="Fraction of RLVR steps running general-chat/coding SFT replay anchor (0.0 disables; default 0.15)")
    ap.add_argument("--chat-replay-weight", type=float, default=0.35, help="Loss weight for general-chat SFT replay anchor step")
    ap.add_argument("--chat-replay-cache", default="", help="Optional Stage-3 sft_buckets_cache.pt path for general-chat replay")
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--work-dir", default="/content/dice_zero_rlvr")
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--resume-ckpt", default="")
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=202)
    args = ap.parse_args()

    assert 0 <= args.worker_id < args.num_workers, f"Invalid worker_id={args.worker_id} for num_workers={args.num_workers}"
    assert 0.0 <= args.selfplay_ratio <= 0.85, (
        f"--selfplay-ratio must be in [0.0, 0.85] to preserve >= 15% immutable anchor tasks, got {args.selfplay_ratio}"
    )
    assert 0.0 <= args.chat_replay_ratio <= 0.50, (
        f"--chat-replay-ratio must be in [0.0, 0.50], got {args.chat_replay_ratio}"
    )
    assert args.selfplay_propose_every >= 1, f"--selfplay-propose-every must be >= 1, got {args.selfplay_propose_every}"
    torch.manual_seed(args.seed + 1009 * args.worker_id)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        assert torch.cuda.is_available(), "--device cuda requested but CUDA is not available"
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bf16_ok = (device.type == "cuda") and _is_native_bf16()
    amp_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if device.type == "cuda" else torch.float32)
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=4096.0)

    tok = HFTokenizer.from_file(args.tok_json)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    # Always build frozen KL reference from --init-ckpt (Stage 3 SFT anchor!)
    init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = DiceZeroConfig(**init_ck["cfg"])
    cfg.kernel_backend = args.kernel_backend if device.type == "cuda" else "ref_fp32"
    cfg.grad_checkpointing = bool(args.grad_ckpt)
    cfg.use_mtp = False
    ref_sd = _strip_orig_mod(init_ck["model"])
    ref_model = DiceZeroModel(cfg).to(device).eval()
    ref_model.load_state_dict(ref_sd, strict=False)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model = DiceZeroModel(cfg).to(device)
    model.load_state_dict(ref_sd, strict=False)
    del init_ck, ref_sd

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(device.type == "cuda")
    )

    efforts = ["low", "medium", "high"]
    families = ["math", "code", "logic", "arith", "selfplay_code", "selfplay_math", "selfplay_logic"]
    rew_hist: dict[str, list[float]] = {e: [] for e in efforts}
    pass_hist: dict[str, list[float]] = {f: [] for f in families}
    start_step = 0

    # Level-2 self-play state & persistent atomic curriculum ring buffer
    curriculum_buf = SelfPlayCurriculumBuffer(
        work_dir / "selfplay_curriculum.jsonl",
        max_size=args.selfplay_buffer_size,
        max_novelty_jaccard=args.selfplay_max_novelty_jaccard,
        backup_dir=backup_dir,
    )
    sp_state: dict[str, Any] = {
        "proposed_total": 0,
        "proposed_valid": 0,
        "frontier_accepted": 0,
        "propose_rounds": 0,
        "proposer_rew_hist": [],
        "anchor_pass_hist": [],
        "selfplay_pass_hist": [],
        "anchor_steps": 0,
        "selfplay_steps": 0,
        "selfplay_eligible_steps": 0,
    }

    resume_path: Path | None = None
    if args.resume_ckpt:
        resume_path = Path(args.resume_ckpt)
    elif args.resume and (work_dir / "ckpt_rlvr_latest.pt").exists():
        resume_path = work_dir / "ckpt_rlvr_latest.pt"

    if resume_path is not None and resume_path.exists():
        rck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(_strip_orig_mod(rck["model"]), strict=False)
        if "opt" in rck:
            opt.load_state_dict(rck["opt"])
        start_step = int(rck.get("step", 0))
        if "rew_hist" in rck:
            for e in efforts:
                rew_hist[e] = list(rck["rew_hist"].get(e, []))
        if "pass_hist" in rck:
            for f in families:
                pass_hist[f] = list(rck["pass_hist"].get(f, []))
        if "selfplay_state" in rck and isinstance(rck["selfplay_state"], dict):
            for k in sp_state:
                if k in rck["selfplay_state"]:
                    v = rck["selfplay_state"][k]
                    sp_state[k] = list(v)[-200:] if isinstance(v, list) else int(v)
        del rck
        print(
            f"[RLVR Resume w{args.worker_id}/{args.num_workers}] Resumed from {resume_path} at step {start_step}/{args.steps} "
            f"(curriculum={len(curriculum_buf)})",
            flush=True,
        )

    # DiLoCo global theta_t policy sync (applied AFTER --resume so local AdamW state persists; ref_model stays anchored!)
    if args.init_weights:
        load_init_weights(model, args.init_weights)
        print(f"[RLVR DiLoCo w{args.worker_id}/{args.num_workers}] Loaded global init-weights from {args.init_weights}", flush=True)
    gc.collect()

    task_cache_path = Path(args.task_cache) if args.task_cache else (work_dir / "rlvr_tasks_cache.json")
    tasks = partition_rlvr_tasks(
        load_rlvr_tasks(seed=args.seed, synthetic_only=args.synthetic_only, cache_path=task_cache_path),
        args.worker_id,
        args.num_workers,
    )
    chat_replay_pool: dict[str, list[tuple[list[int], list[int]]]] = {}
    if args.chat_replay_ratio > 0.0:
        chat_replay_pool = build_chat_replay_pool(tok, max_seq_len=1024, sft_cache_path=args.chat_replay_cache)
        print(
            f"[RLVR ChatReplay] Enabled anti-regression replay ratio={args.chat_replay_ratio:.2f} "
            f"(low={len(chat_replay_pool['low'])} med={len(chat_replay_pool['medium'])} high={len(chat_replay_pool['high'])})",
            flush=True,
        )
    replay_steps = 0
    replay_ce_hist: list[float] = []
    stop_ids = {cfg.eos_id, cfg.im_end_id}
    if args.max_solver_tokens > 0:
        cap = int(args.max_solver_tokens)
        max_new_by_effort = {"low": min(160, cap), "medium": min(512, cap), "high": min(1024, cap)}
    else:
        max_new_by_effort = {"low": 160, "medium": 512, "high": 1024}

    if args.global_step >= 0:
        start_step = args.global_step
    end_step = min(args.steps, start_step + args.round_steps) if args.round_steps > 0 else args.steps
    kl_hist: list[float] = []
    clip_hist: list[float] = []
    round_rews: list[float] = []
    round_tokens = 0
    sp_rng = random.Random(args.seed + 7919 * args.worker_id + start_step)
    t0 = time.perf_counter()

    def _build_metrics_snapshot(cur_step: int) -> dict[str, Any]:
        return {
            "step": cur_step,
            "steps": args.steps,
            "worker_id": args.worker_id,
            "num_workers": args.num_workers,
            "device": str(device),
            "selfplay_ratio": float(args.selfplay_ratio),
            "round_tokens": int(round_tokens),
            "proposed_total": int(sp_state["proposed_total"]),
            "proposed_valid": int(sp_state["proposed_valid"]),
            "frontier_accepted": int(sp_state["frontier_accepted"]),
            "mean_proposer_reward": (
                float(np.mean(sp_state["proposer_rew_hist"][-100:])) if sp_state["proposer_rew_hist"] else 0.0
            ),
            "curriculum_size": int(len(curriculum_buf)),
            "anchor_pass_rate": (
                float(np.mean(sp_state["anchor_pass_hist"][-100:])) if sp_state["anchor_pass_hist"] else 0.0
            ),
            "selfplay_pass_rate": (
                float(np.mean(sp_state["selfplay_pass_hist"][-100:])) if sp_state["selfplay_pass_hist"] else 0.0
            ),
            "anchor_steps": int(sp_state["anchor_steps"]),
            "selfplay_steps": int(sp_state["selfplay_steps"]),
            "effort_mean_reward": {
                e: float(np.mean(rew_hist[e][-50:])) for e in efforts if rew_hist[e]
            },
            "family_pass_rate": {
                f: float(np.mean(pass_hist[f][-50:])) for f in families if pass_hist[f]
            },
            "mean_kl": float(np.mean(kl_hist[-50:])) if kl_hist else 0.0,
            "mean_clip_frac": float(np.mean(clip_hist[-50:])) if clip_hist else 0.0,
            "chat_replay_ratio": float(args.chat_replay_ratio),
            "chat_replay_steps": int(replay_steps),
            "mean_replay_ce": float(np.mean(replay_ce_hist[-50:])) if replay_ce_hist else 0.0,
        }

    for step in range(start_step + 1, end_step + 1):
        if args.warmup_steps > 0:
            cur_lr = args.lr * min(1.0, float(step) / float(args.warmup_steps))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
        # 1. Periodic Absolute-Zero Proposer-Solver frontier discovery step
        if args.selfplay_ratio > 0.0 and (
            (step % args.selfplay_propose_every == 0)
            or (step == start_step + 1 and len(curriculum_buf) == 0)
        ):
            prop_fam = SELFPLAY_FAMILIES[(sp_state["propose_rounds"] + args.worker_id) % len(SELFPLAY_FAMILIES)]
            prop_res = run_selfplay_proposer_step(
                model=model,
                ref_model=ref_model,
                opt=opt,
                tok=tok,
                curriculum_buf=curriculum_buf,
                family=prop_fam,
                group_size=args.group_size,
                propose_max_tokens=args.selfplay_propose_tokens,
                solver_max_tokens=max_new_by_effort["medium"],
                step=step,
                worker_id=args.worker_id,
                device=device,
                amp_dtype=amp_dtype,
                eos_id=cfg.eos_id,
                stop_ids=stop_ids,
                temperature=args.temperature,
                kl_beta=args.kl_beta,
                clip_eps=args.clip_eps,
                grpo_epochs=args.grpo_epochs,
                code_timeout=args.code_timeout,
                rng=sp_rng,
                scaler=scaler,
            )
            sp_state["propose_rounds"] += 1
            sp_state["proposed_total"] += int(prop_res["proposed_total"])
            sp_state["proposed_valid"] += int(prop_res["proposed_valid"])
            sp_state["frontier_accepted"] += int(prop_res["frontier_accepted"])
            sp_state["proposer_rew_hist"].append(float(prop_res["mean_proposer_reward"]))
            sp_state["proposer_rew_hist"] = sp_state["proposer_rew_hist"][-200:]
            round_tokens += int(prop_res["tokens_used"])
            p_stats = prop_res["grpo_stats"]
            if p_stats["skipped"] == 0.0:
                kl_hist.append(p_stats["kl"])
                clip_hist.append(p_stats["clip_frac"])

        # 2. Solver Step (deterministic non-bursty anti-collapse quota: ALWAYS >= (1 - selfplay_ratio) immutable anchor tasks!)
        use_selfplay = False
        if args.selfplay_ratio > 0.0 and len(curriculum_buf) > 0:
            sp_state["selfplay_eligible_steps"] += 1
            max_sp_allowed = math.floor(sp_state["selfplay_eligible_steps"] * args.selfplay_ratio + 1e-9)
            if (sp_state["selfplay_steps"] + 1) <= max_sp_allowed:
                use_selfplay = True
        if use_selfplay:
            task = curriculum_buf.sample(sp_rng)
            sp_state["selfplay_steps"] += 1
        else:
            task = tasks[(step - 1) % len(tasks)]
            sp_state["anchor_steps"] += 1

        effort = efforts[(step + args.worker_id) % len(efforts)]
        R_loop = EFFORT_TO_LOOPS[effort]
        prefix = (
            f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n"
            f"<|im_start|>user\n{task['prompt'].strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        p_ids = tok.encode(prefix).ids

        rollouts = batched_rollout_o1(
            model,
            p_ids,
            args.group_size,
            max_new_by_effort[effort],
            R_loop,
            device,
            amp_dtype,
            stop_ids,
            temperature=args.temperature,
        )
        rewards: list[float] = []
        passes: list[float] = []
        for g_ids in rollouts:
            txt = tok.decode(g_ids, skip_special_tokens=False)
            passes.append(1.0 if verify_task_completion(txt, task, code_timeout=args.code_timeout) else 0.0)
            rewards.append(compute_verifiable_reward(txt, g_ids, task, effort, tok, code_timeout=args.code_timeout))

        mean_pass = float(np.mean(passes))
        rew_hist[effort].append(float(np.mean(rewards)))
        round_rews.append(float(np.mean(rewards)))
        round_tokens += sum(len(g_ids) for g_ids in rollouts)
        fam_k = task["kind"] if task["kind"] in pass_hist else "math"
        pass_hist[fam_k].append(mean_pass)
        if use_selfplay:
            sp_state["selfplay_pass_hist"].append(mean_pass)
            sp_state["selfplay_pass_hist"] = sp_state["selfplay_pass_hist"][-200:]
        else:
            sp_state["anchor_pass_hist"].append(mean_pass)
            sp_state["anchor_pass_hist"] = sp_state["anchor_pass_hist"][-200:]

        stats = grpo_update_step(
            model=model,
            ref_model=ref_model,
            opt=opt,
            prompt_ids=p_ids,
            rollouts=rollouts,
            rewards=rewards,
            num_loops=R_loop,
            device=device,
            amp_dtype=amp_dtype,
            eos_id=cfg.eos_id,
            kl_beta=args.kl_beta,
            clip_eps=args.clip_eps,
            grpo_epochs=args.grpo_epochs,
            scaler=scaler,
        )
        if stats["skipped"] == 0.0:
            kl_hist.append(stats["kl"])
            clip_hist.append(stats["clip_frac"])

        # 3. General-chat & coding SFT replay anchor (AGENTS.md #6: prevents \boxed{} hijacking chat!)
        if args.chat_replay_ratio > 0.0 and chat_replay_pool.get(effort):
            target_replays = math.floor((step - start_step) * args.chat_replay_ratio + 1e-9)
            if replay_steps < target_replays:
                pool_eff = chat_replay_pool[effort]
                k_rep = min(2, len(pool_eff))
                rep_batch = [pool_eff[(step * 3 + j) % len(pool_eff)] for j in range(k_rep)]
                rep_stats = sft_chat_replay_step(
                    model=model,
                    ref_model=ref_model,
                    opt=opt,
                    samples=rep_batch,
                    num_loops=R_loop,
                    device=device,
                    amp_dtype=amp_dtype,
                    eos_id=cfg.eos_id,
                    kl_beta=args.kl_beta,
                    replay_weight=args.chat_replay_weight,
                    scaler=scaler,
                )
                replay_steps += 1
                if rep_stats["skipped"] == 0.0:
                    replay_ce_hist.append(rep_stats["ce"])

        if step % 25 == 0 or step == end_step:
            el = (time.perf_counter() - t0) / 60.0
            r_str = " | ".join(f"{e}={np.mean(rew_hist[e][-20:]):.3f}" for e in efforts if rew_hist[e])
            p_str = " ".join(f"{f}={100.0 * np.mean(pass_hist[f][-20:]):.0f}%" for f in families if pass_hist[f])
            kl_m = float(np.mean(kl_hist[-20:])) if kl_hist else 0.0
            cl_m = float(np.mean(clip_hist[-20:])) if clip_hist else 0.0
            sp_str = ""
            if args.selfplay_ratio > 0.0:
                m_pr = float(np.mean(sp_state["proposer_rew_hist"][-20:])) if sp_state["proposer_rew_hist"] else 0.0
                sp_str = (
                    f" | SP(val={sp_state['proposed_valid']} acc={sp_state['frontier_accepted']} "
                    f"buf={len(curriculum_buf)} r_p={m_pr:.3f})"
                )
            print(
                f"[RLVR w{args.worker_id} step {step:4d}/{args.steps} | {el:5.1f}m] {r_str} | pass({p_str}){sp_str} | kl={kl_m:.4f} clip={cl_m:.2f}",
                flush=True,
            )
            _write_metrics_rlvr(work_dir / "metrics_rlvr.json", _build_metrics_snapshot(step), backup_dir=backup_dir)

        if (args.save_every > 0 and step % args.save_every == 0) or step == end_step:
            out_pt = work_dir / "ckpt_rlvr_latest.pt"
            _save_rlvr_checkpoint(
                out_pt, cfg, model, opt, step, rew_hist, pass_hist, backup_dir=backup_dir, selfplay_state=sp_state
            )
            _write_metrics_rlvr(work_dir / "metrics_rlvr.json", _build_metrics_snapshot(step), backup_dir=backup_dir)

    if end_step == start_step:
        _write_metrics_rlvr(work_dir / "metrics_rlvr.json", _build_metrics_snapshot(end_step), backup_dir=backup_dir)

    if args.export_weights_fp16:
        round_metric = float(np.mean(round_rews)) if round_rews else 0.0
        wp = export_weights_fp16(
            model,
            args.export_weights_fp16,
            step=end_step,
            tokens_seen=round_tokens,
            round_tokens=round_tokens,
            worker_id=args.worker_id,
            round_ce=round_metric,
        )
        print(f"[RLVR DiLoCo w{args.worker_id}] Exported FP16 weights -> {wp} ({wp.stat().st_size / 1e6:.1f} MB)", flush=True)

    if end_step >= args.steps and not args.export_weights_fp16:
        out_dicernn = work_dir / "dice_zero_rlvr_int8.dicernn"
        export_dice_zero_to_dicernn(model, out_dicernn, args.tok_json, quantize_int8=True)
        if backup_dir is not None:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_dicernn, backup_dir / out_dicernn.name)
        print(f"[RLVR Done] Exported {out_dicernn}", flush=True)


if __name__ == "__main__":
    main()
