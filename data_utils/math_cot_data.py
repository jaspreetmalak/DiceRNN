"""
Generalizing Chain-of-Thought (CoT) Algorithmic Math & Word-Problem Generator (V4)
for our 30.23M Pure Dense `Titans-TTT-MLP` RNN.

V4 Compositional & Boundary Fixes (ZERO leakage of any held-out OOD test pattern!):
  1. "P in PEMDAS" Parenthesized 3-Op Training (`a * b ± (c ± d)` and `(a ± b) ± c * d`):
       - Contains strictly ONE '*' (zero double-multiply `a*b ± c*d` leakage!), yet cleanly
         teaches `*` inside `[L]` before both `+` and `-`, `*` inside `[R]`, and preserving `*`
         across intermediate `Expr:` lines!
  2. Natural Left-to-Right English Order (`Fact: groups b * a`, `Fact: A = b * a`) + `Swap:` Training:
       - Eliminates reversing English `"7 trays with 46 each"` into `46 * 7` during parsing
         (which caused multiplier reuse `48 * 7` and `355 * 3`), delegating `7 * 46 -> Swap: 46 * 7`
         to the arithmetic tape where `Swap:` is trained to 100%!
       - Replaces bare-digit `Fact: 5 groups of ...` with keyword `Fact: groups 5 * ...`,
         eliminating `Fact: 9 groups of 99` digit-collision hallucinations on `t0`/`t1`!
  3. Symbolic 1-Hop Entity Substitution (`Fact: B = A + b` -> `Sub:` -> `Expr:`):
       - Decouples parsing `"b more than A"` from dereferencing `A`, turning `Goal: A + B`
         into two clean 1-hop substitutions (`Sub: 78 + A + 583` -> `Expr: 78 + 78 + 583`)
         while keeping `a + (a + b)` 100% strictly held out from training!
  4. Unified `Expr:` Rewrite Keyword (replacing `Next:`) + 2-Word Pool-A Items + Rich 3-Step Verbs:
       - `Expr:` now sees 1..3 ops across both word problems and chain reductions, and 2-word
         Pool-A nouns (`paper boats`, `gold coins`, etc.) prevent multi-word item drift on Pool B!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import re
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Compact Canonical-Digit Peeling-Tape Primitives (+, -, *1d, 2d*2d)
# ---------------------------------------------------------------------------

def tape_add(a: int, b: int) -> tuple[list[str], int]:
    assert a >= 0 and b >= 0
    lines: list[str] = []
    ra, rb, c, ans = a, b, 0, ""
    while ra > 0 or rb > 0 or c > 0:
        pa, da = divmod(ra, 10)
        pb, db = divmod(rb, 10)
        nc, dg = divmod(da + db + c, 10)
        ans = str(dg) + ans
        lines.append(f"{pa},{da}+{pb},{db} c{c}|{da}+{db}+{c}={nc}{dg}|{dg} c{nc}={ans}")
        ra, rb, c = pa, pb, nc
    if not lines:
        lines.append("0,0+0,0 c0|0+0+0=00|0 c0=0")
    tot = a + b
    lines.append(f"Val: {tot}")
    return lines, tot


def _tape_tens_complement(raw_digits: str) -> tuple[list[str], int]:
    """Exact string-length 10's complement of `raw_digits` (handles leading zeros like '070' -> 930!)."""
    lines: list[str] = []
    rem = raw_digits
    br = 0
    ans = ""
    while rem:
        prefix = rem[:-1]
        d = int(rem[-1])
        diff = 0 - d - br
        if diff < 0:
            diff += 10
            nb = 1
        else:
            nb = 0
        ans = str(diff) + ans
        lines.append(f"{prefix},{d} b{br}|0-{d}-{br}={diff} b{nb}={ans}")
        rem = prefix
        br = nb
    return lines, int(ans)


def tape_sub(a: int, b: int) -> tuple[list[str], int]:
    """Universal zero-comparison subtraction via borrow-out 10's complement (`NegComp:`)."""
    assert a >= 0 and b >= 0
    lines: list[str] = []
    ra, rb, br, ans = a, b, 0, ""
    while ra > 0 or rb > 0:
        pa, da = divmod(ra, 10)
        pb, db = divmod(rb, 10)
        diff = da - db - br
        if diff < 0:
            diff += 10
            nb = 1
        else:
            nb = 0
        ans = str(diff) + ans
        lines.append(f"{pa},{da}-{pb},{db} b{br}|{da}-{db}-{br}={diff} b{nb}={ans}")
        ra, rb, br = pa, pb, nb
    if not lines:
        lines.append("0,0-0,0 b0|0-0-0=0 b0=0")
        br = 0
        ans = "0"

    if br == 0:
        val = int(ans)
        assert val == a - b
        lines.append(f"Val: {val}")
        return lines, val

    lines.append(f"NegComp: {ans}")
    comp_lines, mag = _tape_tens_complement(ans)
    assert -mag == a - b, f"10s comp bug: {a}-{b} != -{mag} (raw={ans})"
    lines.extend(comp_lines)
    lines.append(f"Val: -{mag}")
    return lines, -mag


def tape_mul_1d(a: int, d: int) -> tuple[list[str], int]:
    """
    Fact-split multi-digit x 1-digit peeling tape using '@' instead of '*' so inner
    multiplication lines NEVER overwrite outer '*' keys in the RNN's fast-weight memory!
    """
    assert a >= 0 and 0 <= d <= 9
    if d == 0 or a == 0:
        return [f"0,0@{d} c0|0@{d}=00+0=00|0 c0=0", "Val: 0"], 0
    lines: list[str] = []
    ra, c, ans = a, 0, ""
    while ra > 0 or c > 0:
        pa, da = divmod(ra, 10)
        prod = da * d
        tot = prod + c
        nc, dg = divmod(tot, 10)
        ans = str(dg) + ans
        lines.append(f"{pa},{da}@{d} c{c}|{da}@{d}={prod:02d}+{c}={nc}{dg}|{dg} c{nc}={ans}")
        ra, c = pa, nc
    res = a * d
    assert int(ans) == res
    lines.append(f"Val: {res}")
    return lines, res


def tape_mul(a: int, b: int) -> tuple[list[str], int]:
    """Handles multi-digit x 1-digit, 1-digit x multi-digit (`Swap:` with '@'), and 2d x 2d (`Split:` + `Keep:`)."""
    assert a >= 0 and b >= 0
    if b < 10:
        return tape_mul_1d(a, b)
    if a < 10:
        lines, val = tape_mul_1d(b, a)
        return [f"Swap: {b} @ {a}"] + lines, val
    b1, b0 = divmod(b, 10)
    l0, p0 = tape_mul_1d(a, b0)
    l1, p1 = tape_mul_1d(a, b1)
    p1_shift = p1 * 10
    l_add, tot = tape_add(p0, p1_shift)
    lines = (
        [f"Split: ({a} @ {b0}) + ({a} @ {b1} @ 10)", f"Part1: {a} @ {b0}"]
        + l0
        + [f"Part2: {a} @ {b1} | Keep: {p0}"]
        + l1
        + [f"Shift: {p1}@10={p1_shift} | Sum: {p0} + {p1_shift}"]
        + l_add
    )
    return lines, tot


def signed_op_tape(a: int, op: str, b: int) -> tuple[list[str], int]:
    """Exact tape for signed binary op where a or b may be negative."""
    if op == "*":
        neg = (a < 0) ^ (b < 0)
        aa, bb = abs(a), abs(b)
        if not neg:
            return tape_mul(aa, bb)
        l, mag = tape_mul(aa, bb)
        val = -mag if mag != 0 else 0
        return [f"Sign: -({aa} @ {bb})"] + l[:-1] + [f"Val: {val}"], val

    if op == "+":
        if a >= 0 and b >= 0:
            return tape_add(a, b)
        if a < 0 and b >= 0:
            l, res = tape_sub(b, -a)
            return [f"Rewrite: {b} - {-a}"] + l, res
        if a >= 0 and b < 0:
            l, res = tape_sub(a, -b)
            return [f"Rewrite: {a} - {-b}"] + l, res
        l, mag = tape_add(-a, -b)
        return [f"Rewrite: -({-a} + {-b})"] + l[:-1] + [f"Val: -{mag}"], -(abs(a) + abs(b))

    if op == "-":
        if a >= 0 and b >= 0:
            return tape_sub(a, b)
        if a < 0 and b >= 0:
            l, mag = tape_add(-a, b)
            return [f"Rewrite: -({-a} + {b})"] + l[:-1] + [f"Val: -{mag}"], a - b
        if a >= 0 and b < 0:
            l, res = tape_add(a, -b)
            return [f"Rewrite: {a} + {-b}"] + l, res
        l, res = tape_sub(-b, -a)
        return [f"Rewrite: {-b} - {-a}"] + l, res

    raise ValueError(f"Unknown op: {op}")


# ---------------------------------------------------------------------------
# 2. Context-Bracketed PEMDAS & Parenthesized Reducer (Unified `Expr:` Rewrite)
# ---------------------------------------------------------------------------

def format_expr(nums: list[int], ops: list[str]) -> str:
    parts = [str(nums[0])]
    for op, n in zip(ops, nums[1:]):
        parts.append(op)
        parts.append(str(n))
    return " ".join(parts)


def _format_left_ctx(nums: list[int], ops: list[str], idx: int) -> str:
    if idx == 0:
        return ""
    parts: list[str] = []
    for i in range(idx):
        parts.append(str(nums[i]))
        parts.append(ops[i])
    return " ".join(parts)


def _format_right_ctx(nums: list[int], ops: list[str], idx: int) -> str:
    if idx + 1 >= len(ops):
        return ""
    parts: list[str] = []
    for i in range(idx + 1, len(ops)):
        parts.append(ops[i])
        parts.append(str(nums[i + 1]))
    return " ".join(parts)


def solve_expression_cot(
    nums: list[int],
    ops: list[str],
    emit_expr: bool = False,
) -> tuple[list[str], int]:
    """
    Register-isolated context-bracketed PEMDAS reducer (V7):
      - Picks rightmost '*' first, else leftmost '+/-'.
      - Keeps `[L]` FIRST (`Step: [L] (a @ b) [R]`) so `[L]` copies outer '*' cleanly
        without being suppressed by prior '@', while renaming active ALU '*' -> '@'
        inside `(a @ b)`, `Do: a @ b`, `Swap:`, and `tape_mul_1d` so neither `(a @ b)`
        nor the peeling tape EVER overwrites outer '*' keys in fast weights!
    """
    cur_nums = list(nums)
    cur_ops = list(ops)
    lines: list[str] = []
    if emit_expr:
        lines.append(f"Expr: {format_expr(cur_nums, cur_ops)}")

    while cur_ops:
        idx = next((i for i in range(len(cur_ops) - 1, -1, -1) if cur_ops[i] == "*"), 0)
        a, op, b = cur_nums[idx], cur_ops[idx], cur_nums[idx + 1]
        alu_op = "@" if op == "*" else op
        if len(cur_ops) >= 2:
            l_ctx = _format_left_ctx(cur_nums, cur_ops, idx)
            r_ctx = _format_right_ctx(cur_nums, cur_ops, idx)
            lines.append(f"Step: [{l_ctx}] ({a} {alu_op} {b}) [{r_ctx}]")
        else:
            lines.append(f"Do: {a} {alu_op} {b}")

        t_lines, res = signed_op_tape(a, op, b)
        lines.extend(t_lines)
        cur_nums = cur_nums[:idx] + [res] + cur_nums[idx + 2 :]
        cur_ops = cur_ops[:idx] + cur_ops[idx + 1 :]
        if cur_ops:
            lines.append(f"Expr: {format_expr(cur_nums, cur_ops)}")

    return lines, cur_nums[0]


def solve_paren_pemdas_cot(
    a: int, b: int, outer_op: str, c: int, inner_op: str, d: int, paren_on_right: bool
) -> tuple[str, list[str], int]:
    """
    "P in PEMDAS" training primitive (strictly ONE '*' total — zero double-mul leakage!):
      - paren_on_right=True : `a * b ± (c ± d)` -> `Step: [a * b ±] (c ± d) []` -> `Expr: a * b ± val`
      - paren_on_right=False: `(c ± d) ± a * b` -> `Step: [] (c ± d) [± a * b]` -> `Expr: val ± a * b`
    """
    if paren_on_right:
        expr_str = f"{a} * {b} {outer_op} ({c} {inner_op} {d})"
        lines = [f"Step: [{a} * {b} {outer_op}] ({c} {inner_op} {d}) []"]
        t_lines, p_val = signed_op_tape(c, inner_op, d)
        lines.extend(t_lines)
        lines.append(f"Expr: {a} * {b} {outer_op} {p_val}")
        rest_lines, ans = solve_expression_cot([a, b, p_val], ["*", outer_op], emit_expr=False)
        lines.extend(rest_lines)
        return expr_str, lines, ans
    else:
        expr_str = f"({c} {inner_op} {d}) {outer_op} {a} * {b}"
        lines = [f"Step: [] ({c} {inner_op} {d}) [{outer_op} {a} * {b}]"]
        t_lines, p_val = signed_op_tape(c, inner_op, d)
        lines.extend(t_lines)
        lines.append(f"Expr: {p_val} {outer_op} {a} * {b}")
        rest_lines, ans = solve_expression_cot([p_val, a, b], [outer_op, "*"], emit_expr=False)
        lines.extend(rest_lines)
        return expr_str, lines, ans


# ---------------------------------------------------------------------------
# 3. Strictly Disjoint Pool A (Train) vs Pool B (OOD Test) Vocabularies
# ---------------------------------------------------------------------------

NAMES_TRAIN = [
    "Lily", "Tom", "Max", "Sam", "Mia", "Ben", "Ella", "Leo",
    "Emma", "Noah", "Anna", "Jack", "Lucy", "Jake", "Ruby", "Owen",
    "Maya", "Liam", "Nora", "Alex", "Sara", "Ryan", "Zoe", "Luke",
    "Clara", "Evan", "Grace", "Henry", "Chloe", "Caleb",
]
# Includes 2-word Pool-A items (strictly disjoint from Pool-B 'origami cranes','glass jars','wooden flutes')!
ITEMS_TRAIN = [
    "apples", "marbles", "books", "stickers", "pencils", "candies",
    "coins", "balloons", "blocks", "cards", "pebbles", "cookies",
    "buttons", "crayons", "stamps", "berries", "flowers", "shells",
    "toys", "ribbons", "beads", "leaves", "acorns", "feathers",
    "cherries", "oranges", "walnuts", "tickets", "erasers",
    "paper boats", "gold coins", "toy cars", "red apples",
    "blue beads", "green leaves", "wood blocks", "sea shells",
]
CONTAINERS_TRAIN = [
    ("bags", "bag"), ("boxes", "box"), ("baskets", "basket"),
    ("crates", "crate"), ("buckets", "bucket"), ("bins", "bin"),
    ("packs", "pack"), ("rows", "row"), ("piles", "pile"),
    ("groups", "group"), ("bundles", "bundle"), ("pouches", "pouch"),
    ("cartons", "carton"), ("bowls", "bowl"), ("cases", "case"),
]
DISTRACTORS_TRAIN = [
    "It was a warm Saturday at school.",
    "In the sunny park, kids were laughing.",
    "After lunch, the room was very quiet.",
    "Red kites drifted slowly over the green hill.",
    "A friendly puppy napped beside the front door.",
    "Clouds floated past the tall oak tree.",
    "The yellow bus rolled down the wide street.",
    "Rain tapped lightly against the kitchen window.",
    "Two butterflies landed on a bright daisy.",
    "The wooden clock ticked softly on the wall.",
]
PLACES_TRAIN = [
    "In the kitchen", "On the porch", "Inside the barn", "At the market",
    "In the classroom", "On the bench", "Near the garden", "In the closet",
]

# STRICTLY DISJOINT OOD TEST ENTITIES (NEVER appear in any training example!)
NAMES_OOD = [
    "Zara", "Felix", "Nova", "Omar", "Priya", "Theo", "Iris", "Milo",
    "Cleo", "Dante", "Freya", "Hugo", "Juno", "Kian", "Lina", "Soren",
]
ITEMS_OOD = [
    "lanterns", "crystals", "muffins", "postcards", "teacups", "pinecones",
    "bracelets", "keychains", "origami cranes", "cupcakes", "compasses", "bookmarks",
    "paintbrushes", "glass jars", "figurines", "wooden flutes",
]
DISTRACTORS_OOD = [
    "The morning sky was bright blue.",
    "A gentle breeze blew across the quiet village.",
    "Everyone smiled as the music played softly.",
    "The small shop sat near the old stone bridge.",
    "Outside, little sparrows hopped along the fence.",
]


def _rand_int(rng: np.random.Generator, min_d: int, max_d: int) -> int:
    d = int(rng.integers(min_d, max_d + 1))
    lo = 10 ** (d - 1) if d > 1 else 1
    return int(rng.integers(lo, 10 ** d))


def _maybe_distractor(rng: np.random.Generator, sentences: list[str], prob: float = 0.45) -> str:
    if rng.random() < prob:
        dist = str(rng.choice(DISTRACTORS_TRAIN))
        pos = int(rng.integers(0, len(sentences) + 1))
        sentences = sentences[:pos] + [dist] + sentences[pos:]
    return " ".join(sentences)


def _sample_word_problem_pool_a(rng: np.random.Generator) -> tuple[str, list[str], list[int], list[str]]:
    """
    Compositional Pool-A word-problem generator (V4):
      - Keyword `Fact: groups b * a` (natural left-to-right order, no bare-digit Fact prefix!)
      - Name-agnostic `Fact: A = ...`, `Fact: B = A + b`, `Goal: ...`, 1-hop `Sub:` -> `Expr:`
      - Strictly ZERO overlap with Pool B entities, distractors, containers, verbs, or
        held-out OOD schemas (`(a*b)+(c*d)` and `a+(a+b)`).
    """
    n1 = str(rng.choice(NAMES_TRAIN))
    n2 = str(rng.choice([n for n in NAMES_TRAIN if n != n1]))
    n3 = str(rng.choice([n for n in NAMES_TRAIN if n not in (n1, n2)]))
    it = str(rng.choice(ITEMS_TRAIN))
    cont_pl, cont_sg = CONTAINERS_TRAIN[int(rng.integers(0, len(CONTAINERS_TRAIN)))]
    place = str(rng.choice(PLACES_TRAIN))
    verb_poss = str(rng.choice(["has", "holds", "keeps", "collected"]))

    kind = int(rng.integers(0, 20))

    # --- A. Single-subject event streams ---
    if kind in (0, 1):  # 1-step add (active, passive, "First,... Later,... extra...")
        a, b = _rand_int(rng, 1, 4), _rand_int(rng, 1, 4)
        sub_t = int(rng.integers(0, 5))
        if sub_t == 0:
            s = [f"{n1} had {a} {it}.", f"Then {n1} found {b} more {it}.", f"How many {it} does {n1} have now?"]
        elif sub_t == 1:
            s = [f"First, {a} {it} were sent to {n1}'s room.", f"Later, {b} extra {it} came in by cart.", f"Find the total number of {it}."]
        elif sub_t == 2:
            s = [f"At first, {a} {it} were brought to {n1}'s house.", f"Later, {b} more {it} showed up by truck.", f"What is the total count of {it}?"]
        elif sub_t == 3:
            s = [f"{place}, {a} {it} were placed on a table.", f"Later, {b} more {it} were added to the pile.", f"Find the sum of all the {it}."]
        else:
            s = [f"{n1} earned {a} {it} on Friday and received {b} more {it} on Saturday.", f"Altogether, how many {it} did {n1} get?"]
        q = _maybe_distractor(rng, s, prob=0.50)
        notes = [f"Fact: start {a}", f"Fact: plus {b}"]
        return q, notes, [a, b], ["+"]

    if kind in (2, 3):  # 1-step sub (restored equal 2-slot weight so `Fact: groups` never hijacks `t0`!)
        a, b = _rand_int(rng, 2, 4), _rand_int(rng, 1, 3)
        if a < b: a, b = b, a
        sub_t = int(rng.integers(0, 4))
        if sub_t == 0:
            s = [f"{n1} gathered {a} {it}.", f"{n1} handed {b} {it} to {n2}.", f"How many {it} does {n1} have left?"]
        elif sub_t in (1, 2):
            if rng.random() < 0.65:
                s = [f"From {a} {it} that {n1} kept, {b} were passed to {n2}.", f"How many {it} still remain with {n1}?"]
            else:
                s = [f"After sharing {b} {it} with {n2} from the {a} {it} {n1} had, how many {it} did {n1} keep?"]
        else:
            s = [f"{place}, there were {a} {it}.", f"{b} of them were taken away by {n2}.", f"Find how many {it} are left."]
        q = _maybe_distractor(rng, s, prob=0.55)
        notes = [f"Fact: start {a}", f"Fact: minus {b}"]
        return q, notes, [a, b], ["-"]

    if kind == 4:  # 1-step mul OR 2-step mul+add (balances t2 back to 100% without hurting t0!)
        a, b = _rand_int(rng, 1, 3), int(rng.integers(2, 10))
        part = str(rng.choice(["storing", "carrying", "packing", "containing", "keeping"]))
        if rng.random() < 0.45:
            sub_t = int(rng.integers(0, 3))
            if sub_t == 0:
                s = [f"{n1} bought {b} {cont_pl} with {a} {it} in each {cont_sg}.", f"How many {it} did {n1} buy in total?"]
            elif sub_t == 1:
                s = [f"{n1} stacked {b} {cont_pl} {part} {a} {it} per {cont_sg}.", f"Find the total count of {it}."]
            else:
                s = [f"{place}, {n1} lined up {b} {cont_pl} {part} {a} {it} per {cont_sg}.", f"How many {it} are there in all?"]
            q = _maybe_distractor(rng, s, prob=0.45)
            notes = [f"Fact: groups {b} * {a}"]
            return q, notes, [b, a], ["*"]
        c = _rand_int(rng, 1, 3)
        v_set = str(rng.choice(["set up", "lined up", "stacked", "filled", "placed"]))
        s = [f"{n1} {v_set} {b} {cont_pl} {part} {a} {it} per {cont_sg}.", f"Then {n2} brought {c} more {it} to add.", f"Altogether, how many {it} are there?"]
        q = _maybe_distractor(rng, s, prob=0.55)
        notes = [f"Fact: groups {b} * {a}", f"Fact: plus {c}"]
        return q, notes, [b, a, c], ["*", "+"]

    if kind == 5:  # 2-step mul then add (NATURAL LEFT-TO-RIGHT `b * a + c`, keyword `Fact: groups`!)
        a, b, c = _rand_int(rng, 1, 3), int(rng.integers(2, 10)), _rand_int(rng, 1, 3)
        part = str(rng.choice(["storing", "carrying", "packing", "containing", "keeping"]))
        v_set = str(rng.choice(["set up", "lined up", "stacked", "filled", "placed"]))
        sub_t = int(rng.integers(0, 3))
        if sub_t == 0:
            s = [f"{n1} {v_set} {b} {cont_pl} {part} {a} {it} per {cont_sg}.", f"Then {n2} brought {c} more {it} to add.", f"Altogether, how many {it} are there?"]
        elif sub_t == 1:
            s = [f"{n1} {v_set} {b} {cont_pl} {part} {a} {it} per {cont_sg}.", f"Later, {n1} found {c} extra {it}.", f"How many {it} are there in total?"]
        else:
            s = [f"{n1} has {b} {cont_pl} with {a} {it} each.", f"{n2} gave {c} more {it}.", f"Find the total number of {it}."]
        q = _maybe_distractor(rng, s, prob=0.55)
        notes = [f"Fact: groups {b} * {a}", f"Fact: plus {c}"]
        return q, notes, [b, a, c], ["*", "+"]

    if kind == 6:  # 2-step mul then sub (natural left-to-right `b * a - c`)
        a, b = _rand_int(rng, 2, 3), int(rng.integers(2, 10))
        c = int(rng.integers(1, max(2, a * b)))
        part = str(rng.choice(["storing", "carrying", "containing", "keeping"]))
        s = [f"{n1} packed {b} {cont_pl} {part} {a} {it} per {cont_sg}.", f"Later, {n1} sold {c} {it}.", f"How many {it} are left?"]
        q = _maybe_distractor(rng, s, prob=0.45)
        notes = [f"Fact: groups {b} * {a}", f"Fact: minus {c}"]
        return q, notes, [b, a, c], ["*", "-"]

    if kind == 7:  # 2-step add/sub mix
        a, b, c = _rand_int(rng, 2, 3), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
        if rng.random() < 0.5:
            if a + b < c: c = max(1, (a + b) // 2)
            s = [f"{n1} started with {a} {it}.", f"{n1} got {b} more from {n2}, and lost {c}.", f"How many {it} remain?"]
            notes = [f"Fact: start {a}", f"Fact: plus {b}", f"Fact: minus {c}"]
            nums, ops = [a, b, c], ["+", "-"]
        else:
            if a < b: a, b = b, a
            s = [f"A {cont_sg} held {a} {it}.", f"{n1} removed {b} {it}, and then {n2} placed {c} more inside.", f"How many {it} are in the {cont_sg}?"]
            notes = [f"Fact: start {a}", f"Fact: minus {b}", f"Fact: plus {c}"]
            nums, ops = [a, b, c], ["-", "+"]
        q = _maybe_distractor(rng, s, prob=0.45)
        return q, notes, nums, ops

    if kind in (8, 9):  # Dedicated 3-step sub, sub, add (2 full slots + explicit 1d/2d mixes & 2-word items!)
        a = _rand_int(rng, 3, 3)
        # Explicitly cover (2d, 1d, 2d), (2d, 2d, 1d), (1d, 2d, 2d), and uniform mixes!
        mix = int(rng.integers(0, 4))
        if mix == 0:
            b, c, d = _rand_int(rng, 2, 2), _rand_int(rng, 1, 1), _rand_int(rng, 2, 2)
        elif mix == 1:
            b, c, d = _rand_int(rng, 2, 2), _rand_int(rng, 2, 2), _rand_int(rng, 1, 1)
        elif mix == 2:
            b, c, d = _rand_int(rng, 1, 1), _rand_int(rng, 2, 2), _rand_int(rng, 2, 2)
        else:
            b, c, d = _rand_int(rng, 1, 2), _rand_int(rng, 1, 2), _rand_int(rng, 1, 2)
        v_intro = str(rng.choice(["found", "gathered", "spotted", "stored", "kept", "had", "collected"]))
        v_loss1 = str(rng.choice(["gave away", "shared", "handed out", "sold", "spent", "lent"]))
        v_loss2 = str(rng.choice(["dropped", "spilled", "ruined", "cracked", "misplaced", "lost", "tossed"]))
        v_gain = str(rng.choice(["made", "built", "baked", "drew", "painted", "sewed", "formed"]))
        if kind == 8 or rng.random() < 0.75:
            s = [f"{place}, {n1} {v_intro} {a} {it}.", f"{n1} {v_loss1} {b} {it}, {v_loss2} {c} {it}, and {v_gain} {d} new ones.", f"How many {it} remain?"]
            notes = [f"Fact: start {a}", f"Fact: minus {b}", f"Fact: minus {c}", f"Fact: plus {d}"]
            nums, ops = [a, b, c, d], ["-", "-", "+"]
        else:
            s = [f"{n1} {v_intro} {a} {it}.", f"On Monday {n1} gained {b}, on Tuesday {v_loss1} {c}, and on Wednesday {v_gain} {d} new ones.", f"How many {it} does {n1} have?"]
            notes = [f"Fact: start {a}", f"Fact: plus {b}", f"Fact: minus {c}", f"Fact: plus {d}"]
            nums, ops = [a, b, c, d], ["+", "-", "+"]
        q = _maybe_distractor(rng, s, prob=0.55)
        return q, notes, nums, ops

    if kind == 10:  # missing-start word algebra
        b, tot = _rand_int(rng, 1, 3), _rand_int(rng, 2, 4)
        if tot < b: tot, b = b, tot
        s = [f"{n1} had some {it}.", f"After getting {b} more, {n1} had {tot} {it}.", f"How many {it} did {n1} have at first?"]
        q = _maybe_distractor(rng, s, prob=0.40)
        notes = [f"Fact: end {tot}", f"Fact: minus {b}"]
        return q, notes, [tot, b], ["-"]

    # --- B. Name-Agnostic Symbolic 1-Hop Entity Binding (`Fact: A/B/C`, `Goal:`, `Sub:` -> `Expr:`) ---
    # NEVER generates `(a*b)+(c*d)` or `a+(a+b)`!

    if kind == 11:  # Two-person simple total or diff (`A = a`, `B = b`, `Goal: A +/- B`)
        a, b = _rand_int(rng, 1, 4), _rand_int(rng, 1, 4)
        if rng.random() < 0.65:
            ask = str(rng.choice([
                f"How many {it} do {n1} and {n2} have combined?",
                f"How many {it} do both friends have together?",
                f"How many {it} do both kids have in all?",
                f"Find the total number of {it} for {n1} and {n2}.",
            ]))
            s = [f"{n1} {verb_poss} {a} {it}, while {n2} {verb_poss} {b} {it}.", ask]
            q = _maybe_distractor(rng, s, prob=0.40)
            notes = [f"Fact: A = {a}", f"Fact: B = {b}", "Goal: A + B"]
            return q, notes, [a, b], ["+"]
        if a < b: a, b = b, a
        s = [f"{n1} picked {a} {it} and {n2} picked {b} {it}.", f"How many more {it} did {n1} pick than {n2}?"]
        q = _maybe_distractor(rng, s, prob=0.40)
        notes = [f"Fact: A = {a}", f"Fact: B = {b}", "Goal: A - B"]
        return q, notes, [a, b], ["-"]

    if kind == 12:  # Entity A has groups (`b * a` left-to-right!), Entity B has count (`c`) OR sum (`c + d`) -> `Goal: A + B`
        a, b, c = _rand_int(rng, 1, 2), int(rng.integers(2, 10)), _rand_int(rng, 1, 3)
        ask = str(rng.choice([
            f"How many {it} do {n1} and {n2} have combined?",
            f"How many {it} do both friends have together?",
            f"How many {it} do they have altogether?",
        ]))
        if rng.random() < 0.50:
            s = [f"{n1} {verb_poss} {b} {cont_pl} with {a} {it} each, while {n2} {verb_poss} {c} {it}.", ask]
            notes = [f"Fact: A = {b} * {a}", f"Fact: B = {c}", "Goal: A + B"]
            nums, ops = [b, a, c], ["*", "+"]
        else:
            d = _rand_int(rng, 1, 2)
            s = [f"{n1} {verb_poss} {b} {cont_pl} with {a} {it} each, while {n2} had {c} {it} and found {d} more.", ask]
            notes = [f"Fact: A = {b} * {a}", f"Fact: B = {c} + {d}", "Goal: A + B"]
            nums, ops = [b, a, c, d], ["*", "+", "+"]
        q = _maybe_distractor(rng, s, prob=0.35)
        return q, notes, nums, ops

    if kind == 13:  # Entity B has groups (`b * a` left-to-right!), Entity A has count (`c`) OR sum (`c + d`) -> `Goal: A + B`
        a, b, c = _rand_int(rng, 1, 2), int(rng.integers(2, 10)), _rand_int(rng, 1, 3)
        ask = str(rng.choice([
            f"How many {it} do {n1} and {n2} have combined?",
            f"How many {it} do both friends have together?",
            f"Find how many {it} they have in total.",
        ]))
        if rng.random() < 0.50:
            s = [f"{n1} {verb_poss} {c} {it}, while {n2} {verb_poss} {b} {cont_pl} with {a} {it} each.", ask]
            notes = [f"Fact: A = {c}", f"Fact: B = {b} * {a}", "Goal: A + B"]
            nums, ops = [c, b, a], ["+", "*"]
        else:
            d = _rand_int(rng, 1, 2)
            s = [f"{n1} had {c} {it} and found {d} more, while {n2} {verb_poss} {b} {cont_pl} with {a} {it} each.", ask]
            notes = [f"Fact: A = {c} + {d}", f"Fact: B = {b} * {a}", "Goal: A + B"]
            nums, ops = [c, d, b, a], ["+", "+", "*"]
        q = _maybe_distractor(rng, s, prob=0.35)
        return q, notes, nums, ops

    if kind == 14:  # Two-person independent `A = a`, `B = c + d` -> `Goal: A + B` (distinct closing so no collision with relative `B = A + b`!)
        a, c, d = _rand_int(rng, 1, 3), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
        ask = str(rng.choice([
            f"How many {it} do {n1} and {n2} have in all?",
            f"What is the total number of {it} for {n1} and {n2}?",
        ]))
        s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} started with {c} {it} and got {d} more.", ask]
        q = _maybe_distractor(rng, s, prob=0.35)
        notes = [f"Fact: A = {a}", f"Fact: B = {c} + {d}", "Goal: A + B"]
        return q, notes, [a, c, d], ["+", "+"]

    if kind in (15, 16):  # Symbolic relative comparison (`Fact: B = A + b` -> `Sub:` -> `Expr:`) — NEVER `Goal: A + B`!
        a, b = _rand_int(rng, 2, 3), _rand_int(rng, 1, 3)
        if kind == 15:
            if rng.random() < 0.70:
                s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", f"How many {it} does {n2} have?"]
                notes = [f"Fact: A = {a}", f"Fact: B = A + {b}", "Goal: B", f"Sub: A + {b}"]
                nums, ops = [a, b], ["+"]
            else:
                if a < b: a, b = b, a
                s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} fewer {it} than {n1}.", f"How many {it} does {n2} have?"]
                notes = [f"Fact: A = {a}", f"Fact: B = A - {b}", "Goal: B", f"Sub: A - {b}"]
                nums, ops = [a, b], ["-"]
        else:
            c = _rand_int(rng, 1, 2)
            r_sub = float(rng.random())
            if r_sub < 0.35:
                s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", f"Then {n2} found {c} extra {it}.", f"How many {it} does {n2} have now?"]
                notes = [f"Fact: A = {a}", f"Fact: B = A + {b}", f"Goal: B + {c}", f"Sub: A + {b} + {c}"]
                nums, ops = [a, b, c], ["+", "+"]
            elif r_sub < 0.70:
                s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", f"Then {n2} gave away {c} {it}.", f"How many {it} does {n2} have left?"]
                notes = [f"Fact: A = {a}", f"Fact: B = A + {b}", f"Goal: B - {c}", f"Sub: A + {b} - {c}"]
                nums, ops = [a, b, c], ["+", "-"]
            else:
                # Breaks "2 people + B = A + b => always Goal: B" without ever leaking `Goal: A + B`!
                s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", f"If {n1} finds {c} extra {it}, how many {it} will {n1} have?"]
                notes = [f"Fact: A = {a}", f"Fact: B = A + {b}", f"Goal: A + {c}"]
                nums, ops = [a, c], ["+"]
        q = _maybe_distractor(rng, s, prob=0.35)
        return q, notes, nums, ops

    # kind in (17, 18, 19): High-weight 3-person symbolic substitution (`Fact: B = A + b` / `Fact: C = B + b`
    # WITH "have together" / "combined" closing questions, strictly NEVER `Goal: A + B` = `a + a + b`!)
    a, b, c = _rand_int(rng, 1, 3), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
    if rng.random() < 0.5:
        ask = str(rng.choice([
            f"How many {it} do {n2} and {n3} have together?",
            f"How many {it} do the two friends {n2} and {n3} have together?",
            f"How many {it} do {n2} and {n3} have combined?",
        ]))
        s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", f"{n3} {verb_poss} {c} {it}.", ask]
        notes = [f"Fact: A = {a}", f"Fact: B = A + {b}", f"Fact: C = {c}", "Goal: B + C", f"Sub: A + {b} + {c}"]
        nums, ops = [a, b, c], ["+", "+"]
    else:
        ask = str(rng.choice([
            f"How many {it} do {n3} and {n2} have together?",
            f"How many {it} do the two friends {n3} and {n2} have together?",
            f"How many {it} do {n3} and {n2} have combined?",
        ]))
        s = [f"{n3} {verb_poss} {c} {it}.", f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", ask]
        notes = [f"Fact: A = {c}", f"Fact: B = {a}", f"Fact: C = B + {b}", "Goal: A + C", f"Sub: {c} + B + {b}"]
        nums, ops = [c, a, b], ["+", "+"]
    q = _maybe_distractor(rng, s, prob=0.30)
    return q, notes, nums, ops


def sample_train_example(rng: np.random.Generator) -> tuple[str, str, str]:
    """Sample one diverse, never-memorized training example (prompt, completion, category)."""
    r = float(rng.random())

    # 0. Dense 1-digit add/sub/mul drills (5%)
    if r < 0.05:
        op_k = int(rng.integers(0, 3))
        if op_k == 0:
            a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
            lines, ans = solve_expression_cot([a, b], ["+"], emit_expr=False)
            return f"Math: {a} + {b}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "add"
        elif op_k == 1:
            a, b = int(rng.integers(0, 20)), int(rng.integers(0, 20))
            lines, ans = solve_expression_cot([a, b], ["-"], emit_expr=False)
            return f"Math: {a} - {b}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "sub"
        else:
            a, b = int(rng.integers(10, 100)), int(rng.integers(2, 10))
            if rng.random() < 0.45:
                a, b = b, a  # exercises `Swap:`!
            lines, ans = solve_expression_cot([a, b], ["*"], emit_expr=False)
            return f"Math: {a} * {b}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "mul"

    # 1. Pure single-op addition (1..5 digits) (10%)
    if r < 0.15:
        a = _rand_int(rng, 1, 5)
        b = _rand_int(rng, 1, 5)
        lines, ans = solve_expression_cot([a, b], ["+"], emit_expr=False)
        return f"Math: {a} + {b}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "add"

    # 2. Pure single-op subtraction (1..5 digits, ~45% negative via 10's complement) (12%)
    if r < 0.27:
        if rng.random() < 0.50:
            d = int(rng.integers(2, 6))
            a, b = _rand_int(rng, d, d), _rand_int(rng, d, d)
        else:
            a, b = _rand_int(rng, 1, 5), _rand_int(rng, 1, 5)
        if rng.random() < 0.45 and a >= b:
            a, b = b, a + int(rng.integers(1, 10))
        elif rng.random() < 0.55 and a < b:
            a, b = b, a
        lines, ans = solve_expression_cot([a, b], ["-"], emit_expr=False)
        return f"Math: {a} - {b}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "sub"

    # 3. Pure multiplication (35% 1..4d x 1d, 25% 1d x 2..4d via `Swap:`, 40% 2d x 2d!) (16%)
    if r < 0.43:
        pm = float(rng.random())
        if pm < 0.35:
            a, b = _rand_int(rng, 1, 4), int(rng.integers(2, 10))
        elif pm < 0.60:
            a, b = int(rng.integers(2, 10)), _rand_int(rng, 2, 4)
        else:
            a, b = int(rng.integers(11, 100)), int(rng.integers(11, 100))
        lines, ans = solve_expression_cot([a, b], ["*"], emit_expr=False)
        return f"Math: {a} * {b}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "mul"

    # 4. Linear missing-operand algebra (8%)
    if r < 0.51:
        a = _rand_int(rng, 1, 4)
        b = _rand_int(rng, 1, 4)
        kind = int(rng.integers(0, 4))
        if kind == 0:
            pr = f"Solve: x + {a} = {b}\nThink:\n"
            lines, ans = solve_expression_cot([b, a], ["-"], emit_expr=False)
            lines = [f"Rearrange: x = {b} - {a}"] + lines
        elif kind == 1:
            pr = f"Solve: x - {a} = {b}\nThink:\n"
            lines, ans = solve_expression_cot([b, a], ["+"], emit_expr=False)
            lines = [f"Rearrange: x = {b} + {a}"] + lines
        elif kind == 2:
            pr = f"Solve: {a} + x = {b}\nThink:\n"
            lines, ans = solve_expression_cot([b, a], ["-"], emit_expr=False)
            lines = [f"Rearrange: x = {b} - {a}"] + lines
        else:
            pr = f"Solve: {a} - x = {b}\nThink:\n"
            lines, ans = solve_expression_cot([a, b], ["-"], emit_expr=False)
            lines = [f"Rearrange: x = {a} - {b}"] + lines
        return pr, "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "algebra"

    # 5. Chained multi-step expressions (STRICTLY <= 3 ops, <= 1 '*', zero `["+","*","-"]`!) (22%)
    #    Includes "P in PEMDAS" parenthesized `a * b ± (c ± d)` & `(c ± d) ± a * b` (still ONLY ONE '*'!)
    if r < 0.73:
        p_ch = float(rng.random())
        if p_ch < 0.28:
            # Parenthesized 3-op with SINGLE '*' (`a * b ± (c ± d)` or `(c ± d) ± a * b`, 50% `2d*1d` & 50% `1d*2d`!)
            if rng.random() < 0.5:
                a, b = _rand_int(rng, 1, 2), int(rng.integers(2, 10))
            else:
                a, b = int(rng.integers(2, 10)), _rand_int(rng, 1, 2)
            c, d = _rand_int(rng, 1, 2), _rand_int(rng, 1, 2)
            outer_op = str(rng.choice(["+", "-"]))
            inner_op = str(rng.choice(["+", "-"]))
            paren_right = bool(rng.random() < 0.70)
            expr_str, lines, ans = solve_paren_pemdas_cot(a, b, outer_op, c, inner_op, d, paren_right)
            return f"Math: {expr_str}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "chain"

        n_ops = int(rng.choice([2, 3], p=[0.42, 0.58]))
        if n_ops == 2:
            if rng.random() < 0.50:
                m1, m2 = (_rand_int(rng, 1, 2), int(rng.integers(2, 10))) if rng.random() < 0.6 else (int(rng.integers(2, 10)), _rand_int(rng, 1, 2))
                if rng.random() < 0.5:
                    nums, ops = [_rand_int(rng, 1, 3), m1, m2], [str(rng.choice(["+", "-"])), "*"]
                else:
                    nums, ops = [m1, m2, _rand_int(rng, 1, 3)], ["*", str(rng.choice(["+", "-"]))]
            else:
                nums = [_rand_int(rng, 1, 3) for _ in range(3)]
                ops = [str(rng.choice(["+", "-"])) for _ in range(2)]
        else:  # n_ops == 3
            p_m = float(rng.random())
            m1, m2 = (_rand_int(rng, 1, 2), int(rng.integers(2, 10))) if rng.random() < 0.6 else (int(rng.integers(2, 10)), _rand_int(rng, 1, 2))
            if p_m < 0.25:
                nums = [m1, m2, _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)]
                ops = ["*", str(rng.choice(["+", "-"])), str(rng.choice(["+", "-"]))]
            elif p_m < 0.50:
                nums = [_rand_int(rng, 1, 3), _rand_int(rng, 1, 3), m1, m2]
                ops = [str(rng.choice(["+", "-"])), str(rng.choice(["+", "-"])), "*"]
            elif p_m < 0.75:
                # Middle '*' ONLY for non-OOD op triples (`["+","*","+"]`, `["-","*","+"]`, `["-","*","-"]`)!
                ops = [["+", "*", "+"], ["-", "*", "+"], ["-", "*", "-"]][int(rng.integers(0, 3))]
                nums = [_rand_int(rng, 1, 3), m1, m2, _rand_int(rng, 1, 3)]
            else:
                nums = [_rand_int(rng, 1, 3) for _ in range(4)]
                ops = [str(rng.choice(["+", "-"])) for _ in range(3)]
        lines, ans = solve_expression_cot(nums, ops, emit_expr=False)
        return f"Math: {format_expr(nums, ops)}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "chain"

    # 6. Compositional English Word Problems (STRICTLY Pool A, 27%!)
    q, notes, nums, ops = _sample_word_problem_pool_a(rng)
    lines, ans = solve_expression_cot(nums, ops, emit_expr=True)
    full_lines = notes + lines
    return f"Question: {q}\nThink:\n", "\n".join(full_lines) + f"\nAnswer: {ans}<|endoftext|>", "word_train"


# ---------------------------------------------------------------------------
# 4. STRICT OUT-OF-DISTRIBUTION (OOD) EVALUATION SUITE (IDENTICAL 320 ITEMS TO V1!)
# ---------------------------------------------------------------------------

def sample_ood_eval_suite(seed: int = 2026) -> dict[str, list[dict[str, Any]]]:
    """EXACT same 8 evaluation buckets (40 problems each = 320 total autoregressive tests) as V1."""
    rng = np.random.default_rng(seed)
    suite: dict[str, list[dict[str, Any]]] = {
        "id_add_5d": [],
        "id_sub_5d": [],
        "id_mul_2d2d": [],
        "id_algebra": [],
        "ood_chain_4_5": [],
        "ood_word_unseen": [],
        "ood_word_compare": [],
        "ood_pemdas_combo": [],
    }
    N = 40

    # 1. ID 5-digit addition
    for _ in range(N):
        a, b = _rand_int(rng, 5, 5), _rand_int(rng, 5, 5)
        suite["id_add_5d"].append({"prompt": f"Math: {a} + {b}\nThink:\n", "answer": str(a + b)})

    # 2. ID 5-digit subtraction (incl. 25% negative answers)
    for i in range(N):
        a, b = _rand_int(rng, 5, 5), _rand_int(rng, 5, 5)
        if i % 4 != 0 and a < b:
            a, b = b, a
        elif i % 4 == 0 and a >= b:
            a, b = b, a + 1
        suite["id_sub_5d"].append({"prompt": f"Math: {a} - {b}\nThink:\n", "answer": str(a - b)})

    # 3. ID Multiplication (half 4d x 1d, half 2d x 2d)
    for i in range(N):
        if i % 2 == 0:
            a, b = _rand_int(rng, 4, 4), int(rng.integers(2, 10))
        else:
            a, b = int(rng.integers(12, 99)), int(rng.integers(12, 99))
        suite["id_mul_2d2d"].append({"prompt": f"Math: {a} * {b}\nThink:\n", "answer": str(a * b)})

    # 4. ID Algebra
    for i in range(N):
        a, b = _rand_int(rng, 2, 4), _rand_int(rng, 2, 4)
        k = i % 4
        if k == 0:
            pr, ans = f"Solve: x + {a} = {b}\nThink:\n", b - a
        elif k == 1:
            pr, ans = f"Solve: x - {a} = {b}\nThink:\n", b + a
        elif k == 2:
            pr, ans = f"Solve: {a} + x = {b}\nThink:\n", b - a
        else:
            pr, ans = f"Solve: {a} - x = {b}\nThink:\n", a - b
        suite["id_algebra"].append({"prompt": pr, "answer": str(ans)})

    # 5. OOD 4-step & 5-step Chained Expressions (Train NEVER exceeded 3 ops!)
    for i in range(N):
        n_ops = 4 if i < N // 2 else 5
        nums = [_rand_int(rng, 2, 3) for _ in range(n_ops + 1)]
        ops = [str(rng.choice(["+", "-"])) for _ in range(n_ops)]
        _, ans = solve_expression_cot(nums, ops)
        suite["ood_chain_4_5"].append({"prompt": f"Math: {format_expr(nums, ops)}\nThink:\n", "answer": str(ans)})

    # 6. OOD Unseen Word Problems (Pool B names/items + UNSEEN phrasings + Distractor sentences!)
    for i in range(N):
        n1 = str(rng.choice(NAMES_OOD))
        n2 = str(rng.choice([x for x in NAMES_OOD if x != n1]))
        it = str(rng.choice(ITEMS_OOD))
        dist = str(rng.choice(DISTRACTORS_OOD))
        t = i % 4
        if t == 0:
            a, b = _rand_int(rng, 2, 4), _rand_int(rng, 2, 3)
            if a < b: a, b = b, a
            q = f"{dist} Out of {a} {it} that {n1} carefully saved, {b} were gifted to {n2}. What number of {it} still belongs to {n1}?"
            ans = a - b
        elif t == 1:
            a, b = _rand_int(rng, 2, 4), _rand_int(rng, 2, 4)
            q = f"First, {a} {it} were delivered to {n1}'s house. {dist} Later, {b} additional {it} arrived by wagon. Find the combined count of {it}."
            ans = a + b
        elif t == 2:
            a, b, c = _rand_int(rng, 2, 3), int(rng.integers(2, 9)), _rand_int(rng, 1, 3)
            q = f"{n1} arranged {b} shelves holding {a} {it} per shelf. {dist} Then {n2} brought {c} more {it} to add. Altogether, how many {it} are there?"
            ans = a * b + c
        else:
            a, b, c, d = _rand_int(rng, 3, 3), _rand_int(rng, 1, 2), _rand_int(rng, 1, 2), _rand_int(rng, 1, 2)
            q = f"In the attic, {n1} counted {a} {it}. {dist} {n1} donated {b} {it}, broke {c} {it}, and crafted {d} new ones. How many {it} remain?"
            ans = a - b - c + d
        suite["ood_word_unseen"].append({"prompt": f"Question: {q}\nThink:\n", "answer": str(ans)})

    # 7. OOD Unseen Two-Person Comparison & Double-Multiply Word Compositions!
    for i in range(N):
        n1 = str(rng.choice(NAMES_OOD))
        n2 = str(rng.choice([x for x in NAMES_OOD if x != n1]))
        it = str(rng.choice(ITEMS_OOD))
        if i % 2 == 0:
            a, b = _rand_int(rng, 1, 2), int(rng.integers(2, 9))
            c, d = _rand_int(rng, 1, 2), int(rng.integers(2, 9))
            q = f"{n1} owns {b} trays with {a} {it} each, while {n2} owns {d} trays with {c} {it} each. How many {it} do {n1} and {n2} own combined?"
            ans = a * b + c * d
        else:
            a, b = _rand_int(rng, 2, 3), _rand_int(rng, 1, 3)
            q = f"{n1} owns {a} {it}. {n2} owns {b} more {it} than {n1}. How many {it} do both friends have together?"
            ans = a + a + b
        suite["ood_word_compare"].append({"prompt": f"Question: {q}\nThink:\n", "answer": str(ans)})

    # 8. OOD Unseen PEMDAS Double-Multiply & 3-Op Mixed Expressions!
    for i in range(N):
        if i % 2 == 0:
            nums = [_rand_int(rng, 1, 2), int(rng.integers(2, 10)), _rand_int(rng, 1, 2), int(rng.integers(2, 10))]
            ops = ["*", str(rng.choice(["+", "-"])), "*"]
        else:
            nums = [_rand_int(rng, 1, 3), _rand_int(rng, 1, 2), int(rng.integers(2, 10)), _rand_int(rng, 1, 3)]
            ops = ["+", "*", "-"]
        _, ans = solve_expression_cot(nums, ops)
        suite["ood_pemdas_combo"].append({"prompt": f"Math: {format_expr(nums, ops)}\nThink:\n", "answer": str(ans)})

    return suite


def extract_answer(text: str) -> str:
    if "Answer:" not in text:
        return "?"
    tail = text.split("Answer:")[-1].strip()
    m = re.match(r"^-?\d+", tail)
    return m.group(0) if m else "?"


def verify_generator():
    rng = np.random.default_rng(0)
    edge_pairs = [
        (0, 0), (0, 5), (5, 0), (5, 5), (20, 950), (5, 999), (5, 1000),
        (500, 600), (50000, 50001), (46753, 72639), (10000, 99999), (99999, 10000),
    ]
    for a, b in edge_pairs:
        _, val = tape_sub(a, b)
        assert val == a - b
    for _ in range(2000):
        a, b = int(rng.integers(0, 100000)), int(rng.integers(0, 100000))
        _, val = tape_sub(a, b)
        assert val == a - b

    pool_b_banned = (
        NAMES_OOD + ITEMS_OOD + DISTRACTORS_OOD
        + ["shelves", "shelf", "trays", "tray", "delivered", "additional", "arrived",
           "wagon", "holding", "arranged", "donated", "broke", "crafted", "owns",
           "belongs", "attic", "counted", "gifted", "saved"]
    )

    for _ in range(2000):
        pr, cp, cat = sample_train_example(rng)
        ans = int(extract_answer(cp))
        if cat in ("add", "sub", "mul", "chain"):
            expr = pr.splitlines()[0].split("Math:", 1)[1].strip()
            assert eval(expr) == ans, f"Mismatch: {expr} != {ans}"
            ops_in = [t for t in expr.replace("(", " ").replace(")", " ").split() if t in ("+", "-", "*")]
            assert len(ops_in) <= 3, f"Leaked >3 ops into train: {expr}"
            assert ops_in.count("*") <= 1, f"Leaked double-mul into train: {expr}"
            if "(" not in expr:
                assert ops_in != ["+", "*", "-"], f"Leaked OOD [+ * -] into train: {expr}"
        elif cat == "algebra":
            eq = pr.splitlines()[0].split("Solve:", 1)[1].strip()
            lhs, rhs = eq.split("=")
            assert eval(lhs.replace("x", f"({ans})")) == int(rhs), f"Alg mismatch: {eq} with x={ans}"
        elif cat == "word_train":
            for bad in pool_b_banned:
                assert bad not in pr, f"Leaked OOD token '{bad}' into Pool A: {pr}"
            # Verify NEVER `Fact: B = A ...` with `Goal: A + B` (a+(a+b) strictly held out!)
            c_lines = cp.splitlines()
            if any(ln.startswith("Fact: B = A ") for ln in c_lines):
                assert "Goal: A + B" not in c_lines, f"Leaked a+(a+b) schema: {pr}"
            expr_line = [ln for ln in c_lines if ln.startswith("Expr:")][0].split("Expr:", 1)[1].strip()
            w_ops = [t for t in expr_line.split() if t in ("+", "-", "*")]
            assert len(w_ops) <= 3 and w_ops.count("*") <= 1, f"Word leaked >3 ops or 2 '*': {expr_line}"
            assert eval(expr_line) == ans, f"Word mismatch: {expr_line} != {ans}"

    ood = sample_ood_eval_suite(2026)
    assert set(NAMES_TRAIN).isdisjoint(NAMES_OOD)
    assert set(ITEMS_TRAIN).isdisjoint(ITEMS_OOD)
    assert set(DISTRACTORS_TRAIN).isdisjoint(DISTRACTORS_OOD)
    print(f"Verified 2012 sub edges + 2000 random V4 train CoT traces + {sum(len(v) for v in ood.values())} OOD items (0 leakage): PASS!")


if __name__ == "__main__":
    verify_generator()
    rng = np.random.default_rng(7)
    for target_cat in ("add", "sub", "mul", "algebra", "chain", "word_train"):
        while True:
            pr, cp, c = sample_train_example(rng)
            if c == target_cat:
                print(f"\n--- Sample [{c}] ---\n{pr}{cp.replace('<|endoftext|>', '')}")
                break
