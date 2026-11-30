"""
Zero-Leakage Conversational & Multi-Readout Micro-Op Compiler (V4)
for our Frontier-Clean Layer-5 `CalcExpert` inside `FrontierPureRNN` (ZERO external tools!).

V4 Upgrades:
  1. Natural Conversational Mid-Sentence & Multi-Readout Completions:
       - `SYM_DONE` returns cleanly to prose instead of forcing `<EOS>` — so Layers 6..7 weave
         exact 24-digit weight-space ALU results naturally into full English sentences:
         `"It's 4."`, `"That would be 6."`, `"Maya now has 8 apples."`, AND multi-readout
         explanations like `"Lina has 26 teacups, so together they have 44 teacups."`!
       - Supports BOTH unprompted free-form questions (`"two plus two\n"`, `"What is twelve times five?\n"`)
         AND user-prefixed continuations (`"What is three plus three? That would be"` -> `" 6."`)!
       - Structured `Math:/Solve:/Question:\nThink:\n` benchmarks stay concise (`"Answer: <val>"`).
  2. Fixes V3's Leading-Digit Free-Form Gap (still strictly holding out `"Compute"`, `"Tell me"`,
     `"Evaluate"`, `"How much is"`, AND unseen conversational prefixes `"So that makes"`,
     `"That comes to"`, `"Which equals"`, `"Altogether, that is"`, `"That leaves us with"`!).
  3. Brand-New 100-Problem Strictly Held-Out `ConvMath-OOD` Suite -> 840 Total Zero-Shot Tests!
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
import torch

from training.debug_boundaries_v8 import sample_hard_ood_suite
from data_utils.math_calc_data import sample_whole_math_ood_suite
from data_utils.math_cot_data import (
    CONTAINERS_TRAIN,
    DISTRACTORS_OOD,
    ITEMS_OOD,
    ITEMS_TRAIN,
    NAMES_OOD,
    NAMES_TRAIN,
    _maybe_distractor,
    _rand_int,
    format_expr,
    sample_ood_eval_suite,
)
from models.neural_alu import (
    CTX_DIM,
    MODE_EXEC_READ,
    MODE_EXEC_SILENT,
    MODE_NOP,
    MODE_PUSH_NEW,
    MODE_PUSH_SAME,
    MODE_READ_NEXT,
    MODE_STACK_DIG_NEW,
    MODE_STACK_DIG_SAME,
    MODE_STACK_OP,
    MODE_WORD_REG_CONT,
    MODE_WORD_REG_NEW,
    MODE_WORD_STACK_CONT,
    MODE_WORD_STACK_NEW,
    NUM_READ_SYMS,
    OP_ADD,
    OP_DIV,
    OP_MOD,
    OP_MUL,
    OP_SUB,
    REG_CONST_1,
    REG_CONST_2,
    REG_CONST_3,
    REG_CONST_100,
    SOP_ADD,
    SOP_CLEAR,
    SOP_DIV,
    SOP_FLUSH_READ,
    SOP_LPAREN,
    SOP_MOD,
    SOP_MUL,
    SOP_RPAREN,
    SOP_SUB,
    SYM_DONE,
    SYM_NEG_MINUS,
    SYM_POS_SPACE,
    WOP_BILLION,
    WOP_HUNDRED,
    WOP_MILLION,
    WOP_PROMOTE_TEN,
    WOP_TEEN,
    WOP_TEN,
    WOP_THOUSAND,
    WOP_UNIT,
    CalcExpert,
)
from data_utils.tinystories_data import StoryBPETokenizer


_NUM_DISTRACTORS_TRAIN = [
    "At 3 pm,",
    "On day 2,",
    "In room 4,",
    "At 7 am,",
    "On page 5,",
]

_DIGIT_CHARS = set("0123456789")
_SOP_MAP = {
    "+": SOP_ADD,
    "-": SOP_SUB,
    "*": SOP_MUL,
    "/": SOP_DIV,
    "%": SOP_MOD,
    "(": SOP_LPAREN,
    ")": SOP_RPAREN,
}
_PREC = {SOP_ADD: 1, SOP_SUB: 1, SOP_MUL: 2, SOP_DIV: 2, SOP_MOD: 2, SOP_LPAREN: 0}

# Training conversational lead-ins (rich capitalized + mid-clause lowercase endings!
# Strictly holds out OOD lead-ins: "So that makes", "That comes to", "Which equals",
# "Altogether, that is", "That leaves us with")
_TRAIN_CONV_LEADS = [
    "It's",
    "It is",
    "That's",
    "That is",
    "That would be",
    "The answer is",
    "That equals",
    "That comes out to",
    "That adds up to",
    "You get",
    "That gives",
    "This gives us",
    "The result is",
    "So, it is",
    "In total, that is",
    "In the end, that equals",
    "Well, that would be",
    "That makes",
    "All in all, you get",
]

# Expanded strictly Pool-A names (110+ diverse names, 0 overlap with NAMES_OOD!)
# Forces Layers 6..7 to learn general associative prompt-copying instead of memorizing 16 names!
_NAMES_TRAIN_EXT = list(NAMES_TRAIN) + [
    "Alice", "Arthur", "Bella", "Blake", "Caleb", "Cara", "Chloe", "Clara", "Cole", "Cora",
    "Daisy", "Daniel", "David", "Diana", "Dylan", "Elena", "Eli", "Eliza", "Ella", "Elliot",
    "Emily", "Eric", "Ethan", "Eva", "Evelyn", "Finn", "Gabe", "Grace", "Grant", "Hannah",
    "Harper", "Hazel", "Henry", "Holly", "Isaac", "Isla", "Ivy", "Jack", "Jacob", "Jade",
    "James", "Jane", "Jasper", "Jenna", "Joel", "Jonah", "Jordan", "Julia", "June", "Kate",
    "Katie", "Kevin", "Kyle", "Laura", "Lauren", "Layla", "Leah", "Logan", "Lola", "Lucy",
    "Luke", "Lydia", "Macy", "Maddie", "Marco", "Maria", "Mark", "Mason", "Mateo", "Max",
    "Megan", "Miles", "Molly", "Nadia", "Naomi", "Nathan", "Nora", "Oliver", "Olivia", "Oscar",
    "Owen", "Paige", "Parker", "Paul", "Penny", "Peter", "Piper", "Quinn", "Rachel", "Reed",
    "Riley", "Robin", "Rosa", "Ruby", "Ryan", "Sadie", "Sam", "Sara", "Seth", "Simon",
    "Sofia", "Stella", "Tessa", "Toby", "Tyler", "Vera", "Victor", "Violet", "Will", "Wyatt",
]

# Expanded strictly Pool-A items (150+ single- & multi-subword nouns, 0 overlap with ITEMS_OOD!)
# Forces Layers 6..7 to copy arbitrary unseen nouns (like Pool-B "teacups" & "lanterns") cleanly!
_ITEMS_TRAIN_EXT = list(ITEMS_TRAIN) + [
    "pencils", "stickers", "notebooks", "paintings", "sandwiches", "crayons", "feathers",
    "pebbles", "acorns", "ribbons", "candies", "strawberries", "pancakes", "stamps",
    "envelopes", "scissors", "necklaces", "seashells", "backpacks", "umbrellas", "whistles",
    "puzzles", "candles", "blankets", "pillows", "spoons", "forks", "plates", "napkins",
    "mugs", "bottles", "towels", "mittens", "scarves", "boots", "sneakers", "jackets",
    "helmets", "watches", "rings", "earrings", "badges", "medals", "trophies", "drums",
    "violins", "trumpets", "guitars", "pianos", "balloons", "kites", "frisbees", "bicycles",
    "scooters", "sleds", "canoes", "kayaks", "tents", "flashlights", "hammers", "wrenches",
    "nails", "screws", "bolts", "boards", "bricks", "tiles", "pots", "pans", "kettles",
    "pitchers", "shovels", "rakes", "seeds", "bulbs", "sprouts", "tulips", "daisies",
    "roses", "lilies", "violets", "orchids", "ferns", "bananas", "peaches", "pears",
    "plums", "grapes", "melons", "lemons", "limes", "mangoes", "kiwis", "carrots",
    "potatoes", "tomatoes", "onions", "peppers", "radishes", "turnips", "pumpkins",
    "beans", "peas", "almonds", "pecans", "pretzels", "crackers", "biscuits", "waffles",
    "donuts", "brownies", "pies", "tarts", "puddings", "magnets", "rollers", "wheels",
    "gears", "springs", "wires", "bulbs", "lenses", "prisms", "mirrors", "clocks",
    "timers", "rulers", "clips", "pins", "tacks", "hooks", "chains", "locks",
    "keys", "bells", "chimes", "rattles", "yo-yos", "dominoes", "checkers", "cards",
    "posters", "banners", "flags", "patches", "buttons", "zippers", "buckles", "straps",
]

_ONES_W = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS_W = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS_W = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_SIMPLE_WORD_MAP: dict[str, tuple[int, int]] = {
    "zero": (WOP_UNIT, 0), "one": (WOP_UNIT, 1), "two": (WOP_UNIT, 2), "three": (WOP_UNIT, 3),
    "four": (WOP_UNIT, 4), "five": (WOP_UNIT, 5), "six": (WOP_UNIT, 6), "seven": (WOP_UNIT, 7),
    "eight": (WOP_UNIT, 8), "nine": (WOP_UNIT, 9), "ten": (WOP_TEEN, 0), "eleven": (WOP_TEEN, 1),
    "twelve": (WOP_TEEN, 2), "thirteen": (WOP_TEEN, 3), "fifteen": (WOP_TEEN, 5), "seventeen": (WOP_TEEN, 7),
    "nineteen": (WOP_TEEN, 9), "twenty": (WOP_TEN, 2), "thirty": (WOP_TEN, 3), "forty": (WOP_TEN, 4),
    "fifty": (WOP_TEN, 5), "seventy": (WOP_TEN, 7), "ninety": (WOP_TEN, 9),
    "hundred": (WOP_HUNDRED, -100), "thousand": (WOP_THOUSAND, -100),
    "million": (WOP_MILLION, -100), "billion": (WOP_BILLION, -100),
}

_CAUSAL_SPLIT_WORD_MAP: dict[str, tuple[int, tuple[int, int], tuple[int, int]]] = {
    "fourteen": (4, (WOP_UNIT, 4), (WOP_TEEN, 0)),
    "sixteen": (3, (WOP_UNIT, 6), (WOP_TEEN, 0)),
    "sixty": (3, (WOP_UNIT, 6), (WOP_PROMOTE_TEN, 6)),
    "eighteen": (5, (WOP_UNIT, 8), (WOP_TEEN, 0)),
    "eighty": (5, (WOP_UNIT, 8), (WOP_PROMOTE_TEN, 8)),
}

_CAUSAL_WHOLE_FALLBACK: dict[str, tuple[int, int]] = {
    "fourteen": (WOP_TEEN, 4),
    "sixteen": (WOP_TEEN, 6),
    "sixty": (WOP_TEN, 6),
    "eighteen": (WOP_TEEN, 8),
    "eighty": (WOP_TEN, 8),
}

_ALL_NUM_WORDS = sorted(set(_SIMPLE_WORD_MAP) | set(_CAUSAL_SPLIT_WORD_MAP), key=len, reverse=True)
_NUM_WORD_RE = re.compile(r"\b(" + "|".join(_ALL_NUM_WORDS) + r")\b", re.IGNORECASE)

_WORD_OP_PATTERNS: list[tuple[str, int]] = [
    (r"\bmultiplied\s+by\b", SOP_MUL),
    (r"\bdivided\s+by\b", SOP_DIV),
    (r"\badded\s+to\b", SOP_ADD),
    (r"\btake\s+away\b", SOP_SUB),
    (r"\bsubtract\b", SOP_SUB),
    (r"\bmodulo\b", SOP_MOD),
    (r"\btimes\b", SOP_MUL),
    (r"\bminus\b", SOP_SUB),
    (r"\bplus\b", SOP_ADD),
    (r"\bmod\b", SOP_MOD),
]
_STACK_TOKEN_RE = re.compile(
    r"(?P<num>\d+)"
    r"|(?P<wop>" + "|".join(p for p, _ in _WORD_OP_PATTERNS) + r")"
    r"|(?P<wnum>\b(?:" + "|".join(_ALL_NUM_WORDS) + r")\b)"
    r"|(?P<sym>[+\-*/%()])",
    re.IGNORECASE,
)


def int_to_words(
    n: int,
    rng: np.random.Generator | None = None,
    use_and: bool | None = None,
    use_hyphen: bool | None = None,
    allow_a_prefix: bool = False,
) -> str:
    assert n >= 0
    if n == 0:
        return "zero"
    if use_and is None:
        use_and = bool(rng is not None and rng.random() < 0.42)
    if use_hyphen is None:
        use_hyphen = bool(rng is not None and rng.random() < 0.35)

    def _under_1000(v: int, is_leading: bool) -> str:
        parts: list[str] = []
        h, rem = divmod(v, 100)
        if h > 0:
            if h == 1 and is_leading and allow_a_prefix and rng is not None and rng.random() < 0.16:
                parts.append("a hundred")
            else:
                parts.append(f"{_ONES_W[h]} hundred")
            if rem > 0 and use_and:
                parts.append("and")
        if rem >= 20:
            t, u = divmod(rem, 10)
            if u > 0:
                parts.append(f"{_TENS_W[t]}-{_ONES_W[u]}" if use_hyphen else f"{_TENS_W[t]} {_ONES_W[u]}")
            else:
                parts.append(_TENS_W[t])
        elif rem >= 10:
            parts.append(_TEENS_W[rem - 10])
        elif rem > 0:
            parts.append(_ONES_W[rem])
        return " ".join(parts)

    scales = [(1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")]
    rem = n
    chunks: list[str] = []
    first = True
    for div, name in scales:
        q, rem = divmod(rem, div)
        if q > 0:
            if q == 1 and first and allow_a_prefix and rng is not None and rng.random() < 0.14:
                chunks.append(f"a {name}")
            else:
                chunks.append(f"{_under_1000(q, is_leading=False)} {name}")
            first = False
    if rem > 0:
        if chunks and rem < 100 and use_and:
            chunks.append(f"and {_under_1000(rem, is_leading=False)}")
        else:
            chunks.append(_under_1000(rem, is_leading=first))
    return " ".join(chunks)


def _apply_bin_int(op_id: int, a: int, b: int) -> int:
    if op_id == OP_ADD:
        return a + b
    if op_id == OP_SUB:
        return a - b
    if op_id == OP_MUL:
        return a * b
    if op_id == OP_DIV:
        if b == 0:
            return 0
        return (abs(a) // abs(b)) * (-1 if (a < 0) ^ (b < 0) else 1)
    if b == 0:
        return 0
    return (abs(a) % abs(b)) * (-1 if a < 0 else 1)


def _apply_word_int(hi: int, lo: int, wop: int, d: int) -> tuple[int, int, int]:
    if wop == WOP_UNIT:
        lo = lo + d
    elif wop == WOP_TEEN:
        lo = lo + 10 + d
    elif wop == WOP_TEN:
        lo = lo + 10 * d
    elif wop == WOP_PROMOTE_TEN:
        lo = lo + 9 * d
    elif wop == WOP_HUNDRED:
        lo = (1 if lo == 0 else lo) * 100
    elif wop == WOP_THOUSAND:
        hi = hi + (1 if lo == 0 else lo) * 1000
        lo = 0
    elif wop == WOP_MILLION:
        hi = hi + (1 if lo == 0 else lo) * 1_000_000
        lo = 0
    elif wop == WOP_BILLION:
        hi = hi + (1 if lo == 0 else lo) * 1_000_000_000
        lo = 0
    return hi, lo, hi + lo


def _align_token_spans(p_pieces: list[str]) -> tuple[list[tuple[int, int]], dict[int, int]]:
    spans: list[tuple[int, int]] = []
    end_to_tok: dict[int, int] = {}
    pos = 0
    for idx, pc in enumerate(p_pieces):
        s, e = pos, pos + len(pc)
        spans.append((s, e))
        end_to_tok[e] = idx
        pos = e
    return spans, end_to_tok


def _tok_covering_end(spans: list[tuple[int, int]], ch_end: int) -> int:
    """Return the token index covering the final character `ch_end - 1` (handles merged punct like `)?`)."""
    target = max(0, ch_end - 1)
    for ti, (s, e) in enumerate(spans):
        if s <= target < e:
            return ti
    return len(spans) - 1


def _word_events_for_span(
    word_lower: str,
    w_start: int,
    w_end: int,
    end_to_tok: dict[int, int],
    spans: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int, int]]:
    end_ti = end_to_tok[w_end] if w_end in end_to_tok else _tok_covering_end(spans or [], w_end)
    if word_lower in _CAUSAL_SPLIT_WORD_MAP:
        pref_len, (pw, pd), (ew, ed) = _CAUSAL_SPLIT_WORD_MAP[word_lower]
        mid_ch = w_start + pref_len
        if mid_ch in end_to_tok:
            return [(end_to_tok[mid_ch], pw, pd), (end_ti, ew, ed)]
        wop, dig = _CAUSAL_WHOLE_FALLBACK[word_lower]
        return [(end_ti, wop, dig)]
    wop, dig = _SIMPLE_WORD_MAP[word_lower]
    return [(end_ti, wop, dig)]


def _match_word_op(txt: str) -> int:
    tl = txt.lower()
    for pat, sop in _WORD_OP_PATTERNS:
        if re.fullmatch(pat, tl):
            return sop
    raise ValueError(f"Unknown word op: {txt!r}")


def _build_ctx_and_sym_arrays(
    ids: list[int],
    mode: list[int],
    op_arr: list[int],
    ds_arr: list[int],
    sop_arr: list[int],
    read_vals: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast bit-exact CPU precomputation of `(ctx_before, ctx_after, read_sym)` supporting
    1 OR MULTIPLE re-entrant mid-sentence ALU readouts per trace (`read_vals[t] = exact_int`)!
    Asserted `0.00e+00` identical to live `CalcExpert._apply_micro_ops` in `verify_nalu_data()`!
    """
    T = len(ids)
    ctx_b = np.zeros((T, CTX_DIM), dtype=np.float32)
    ctx_a = np.zeros((T, CTX_DIM), dtype=np.float32)
    r_sym = np.zeros((T, NUM_READ_SYMS), dtype=np.float32)

    in_ptr_idx = -1
    exec_step_idx = -1
    last_op_idx = -1
    last_dst_idx = -1
    read_phase = 0
    read_done = 0.0
    stack_active = 0.0
    word_active = 0.0
    read_digs_msd: list[int] = []
    read_cursor = 0

    def _fill_ctx(arr: np.ndarray, row: int) -> None:
        if 0 <= in_ptr_idx < 8:
            arr[row, in_ptr_idx] = 1.0
        if 0 <= exec_step_idx < 8:
            arr[row, 8 + exec_step_idx] = 1.0
        if 0 <= last_op_idx < 5:
            arr[row, 16 + last_op_idx] = 1.0
        if 0 <= last_dst_idx < 12:
            arr[row, 21 + last_dst_idx] = 1.0
        arr[row, 33 + read_phase] = 1.0
        arr[row, 36] = read_done
        arr[row, 37] = stack_active
        arr[row, 38] = word_active

    for t in range(T):
        _fill_ctx(ctx_b, t)
        m = mode[t]
        if m == MODE_PUSH_NEW:
            in_ptr_idx = 0 if in_ptr_idx < 0 else min(7, in_ptr_idx + 1)
            word_active = 0.0
        elif m in (MODE_EXEC_SILENT, MODE_EXEC_READ):
            exec_step_idx = 0 if exec_step_idx < 0 else min(7, exec_step_idx + 1)
            last_op_idx = op_arr[t]
            last_dst_idx = ds_arr[t]
            word_active = 0.0
            if m == MODE_EXEC_READ:
                rv = read_vals[t]
                read_phase = 2
                read_done = 0.0
                r_sym[t, SYM_POS_SPACE if rv >= 0 else SYM_NEG_MINUS] = 1.0
                read_digs_msd = [int(ch) for ch in str(abs(rv))]
                read_cursor = 0
        elif m == MODE_STACK_DIG_NEW:
            stack_active = 1.0
            word_active = 0.0
        elif m == MODE_STACK_DIG_SAME:
            stack_active = 1.0
        elif m == MODE_STACK_OP:
            if sop_arr[t] == SOP_CLEAR:
                stack_active = 0.0
                word_active = 0.0
            else:
                stack_active = 1.0
                word_active = 0.0
                if sop_arr[t] == SOP_FLUSH_READ:
                    rv = read_vals[t]
                    read_phase = 2
                    read_done = 0.0
                    r_sym[t, SYM_POS_SPACE if rv >= 0 else SYM_NEG_MINUS] = 1.0
                    read_digs_msd = [int(ch) for ch in str(abs(rv))]
                    read_cursor = 0
        elif m == MODE_WORD_REG_NEW:
            in_ptr_idx = 0 if in_ptr_idx < 0 else min(7, in_ptr_idx + 1)
            word_active = 1.0
        elif m == MODE_WORD_REG_CONT:
            word_active = 1.0
        elif m in (MODE_WORD_STACK_NEW, MODE_WORD_STACK_CONT):
            stack_active = 1.0
            word_active = 1.0
        elif m == MODE_READ_NEXT:
            if read_cursor < len(read_digs_msd):
                r_sym[t, read_digs_msd[read_cursor]] = 1.0
                read_cursor += 1
                if read_cursor >= len(read_digs_msd):
                    read_done = 1.0
            else:
                r_sym[t, SYM_DONE] = 1.0
                read_done = 1.0
                read_phase = 0
        _fill_ctx(ctx_a, t)

    return ctx_b, ctx_a, r_sym


def _strip_operand_markers(text: str) -> tuple[str, list[tuple[int, int]]]:
    out: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "«":
            j = text.index("»", i + 1)
            body = text[i + 1 : j]
            spans.append((pos, pos + len(body)))
            out.append(body)
            pos += len(body)
            i = j + 1
        else:
            out.append(ch)
            pos += 1
            i += 1
    return "".join(out), spans


_READOUT_TID_CACHE: dict[int, tuple[int, int, list[int]]] = {}


def _get_readout_tids(tok: Any) -> tuple[int, int, list[int]]:
    """Resolve `(space_tid, neg_minus_tid, digit_tids[0..9])` dynamically for any digit-safe BPE tokenizer."""
    key = id(tok)
    cached = _READOUT_TID_CACHE.get(key)
    if cached is not None:
        return cached
    sp = tok.encode(" ")
    ng = tok.encode(" -")
    assert len(sp) == 1, f"Expected single token for ' ', got {sp}"
    assert len(ng) == 1, f"Expected single token for ' -', got {ng}"
    digs: list[int] = []
    for d in range(10):
        di = tok.encode(str(d))
        assert len(di) == 1, f"Expected single token for digit {d}, got {di}"
        digs.append(di[0])
    res = (sp[0], ng[0], digs)
    _READOUT_TID_CACHE[key] = res
    return res


def _build_readout_segments(
    tok: StoryBPETokenizer,
    base_len: int,
    segments: list[tuple[str, Any, int | None]],
    prompt_lead_in: bool = False,
) -> tuple[list[int], list[int], list[int], list[int], list[int], list[int], list[int], list[int], dict[int, int]]:
    """
    Build tokenized completion (or prompt-prefix + completion) supporting ANY natural phrasing
    AND multiple mid-sentence ALU readouts!
      - Each segment `(text_before_num, trigger, val)`:
          * If `trigger == "FLUSH"`: fires `MODE_STACK_OP(SOP_FLUSH_READ)` on LAST token of `text_before_num`!
          * If `trigger` is `(op, s1, s2, dst)`: fires `MODE_EXEC_READ` on LAST token of `text_before_num`!
          * If `trigger is None`: trailing prose (`"."`, `" apples."`, `""`), followed by `<EOS>`!
      - If `prompt_lead_in=True`: the FIRST segment's `text_before_num` is treated as part of the prompt
        (`lm_sup = 0`), teaching seamless completion of user-provided prefixes like `"That would be"`!
    """
    c_ids: list[int] = []
    c_sup: list[int] = []
    c_modes: list[int] = []
    c_ops: list[int] = []
    c_s1: list[int] = []
    c_s2: list[int] = []
    c_ds: list[int] = []
    c_sops: list[int] = []
    read_vals: dict[int, int] = {}

    for seg_i, (lead_txt, trig, val) in enumerate(segments):
        lead_ids = tok.encode(lead_txt) if lead_txt else []
        is_user_lead = prompt_lead_in and (seg_i == 0)
        for tid in lead_ids:
            c_ids.append(tid)
            c_sup.append(0 if is_user_lead else 1)
            c_modes.append(MODE_NOP)
            c_ops.append(-100)
            c_s1.append(-100)
            c_s2.append(-100)
            c_ds.append(-100)
            c_sops.append(-100)

        if trig is not None:
            assert val is not None
            assert len(lead_ids) >= 1, f"Trigger segment needs >= 1 lead token before readout: {segments!r}"
            trig_local = len(c_ids) - 1
            trig_abs = base_len + trig_local
            read_vals[trig_abs] = val
            if trig == "FLUSH":
                c_modes[trig_local] = MODE_STACK_OP
                c_sops[trig_local] = SOP_FLUSH_READ
            else:
                op_id, s1, s2, ds = trig
                c_modes[trig_local] = MODE_EXEC_READ
                c_ops[trig_local], c_s1[trig_local], c_s2[trig_local], c_ds[trig_local] = op_id, s1, s2, ds

            sp_tid, neg_tid, dig_map = _get_readout_tids(tok)
            sign_tid = sp_tid if val >= 0 else neg_tid
            dig_tids = [dig_map[int(ch)] for ch in str(abs(val))]
            num_toks = [sign_tid] + dig_tids
            for tid in num_toks:
                c_ids.append(tid)
                c_sup.append(1)
                c_modes.append(MODE_READ_NEXT)
                c_ops.append(-100)
                c_s1.append(-100)
                c_s2.append(-100)
                c_ds.append(-100)
                c_sops.append(-100)

    c_ids.append(tok.eos_id)
    c_sup.append(1)
    c_modes.append(MODE_NOP)
    c_ops.append(-100)
    c_s1.append(-100)
    c_s2.append(-100)
    c_ds.append(-100)
    c_sops.append(-100)
    return c_ids, c_sup, c_modes, c_ops, c_s1, c_s2, c_ds, c_sops, read_vals


# ---------------------------------------------------------------------------
# 1. Stack-Mode Compiler (Symbolic + Worded + Mixed + Conversational Replies!)
# ---------------------------------------------------------------------------

def compile_nalu_stack_example(
    tok: StoryBPETokenizer,
    prompt: str,
    allow_word_nums: bool = False,
    lead_text: str = "Answer:",
    tail_text: str = "",
    prompt_lead_in: bool = False,
) -> dict[str, Any]:
    p_ids = tok.encode(prompt)
    p_pieces = [tok.decode([tid]) for tid in p_ids]
    p_len = len(p_ids)
    spans, end_to_tok = _align_token_spans(p_pieces)
    assert "".join(p_pieces) == prompt

    p_modes = [MODE_NOP] * p_len
    p_digs = [-100] * p_len
    p_sops = [-100] * p_len
    p_wops = [-100] * p_len

    vals: list[int] = []
    ops_s: list[int] = []

    def _reduce_one() -> None:
        op_k = ops_s.pop()
        b = vals.pop()
        a = vals.pop()
        vals.append(_apply_bin_int(op_k, a, b))

    def _push_sop(sop: int) -> None:
        if sop == SOP_LPAREN:
            ops_s.append(SOP_LPAREN)
        elif sop == SOP_RPAREN:
            while ops_s and ops_s[-1] != SOP_LPAREN:
                _reduce_one()
            if ops_s and ops_s[-1] == SOP_LPAREN:
                ops_s.pop()
        else:
            while ops_s and ops_s[-1] != SOP_LPAREN and _PREC[ops_s[-1]] >= _PREC[sop]:
                _reduce_one()
            ops_s.append(sop)

    if not allow_word_nums:
        in_expr = False
        in_num = False
        for i, pc in enumerate(p_pieces):
            if pc == ":" and not in_expr:
                in_expr = True
                continue
            if not in_expr:
                continue
            if pc == "\n":
                break
            if len(pc) == 1 and pc in _DIGIT_CHARS:
                d = int(pc)
                if not in_num:
                    p_modes[i] = MODE_STACK_DIG_NEW
                    vals.append(d)
                    in_num = True
                else:
                    p_modes[i] = MODE_STACK_DIG_SAME
                    vals[-1] = vals[-1] * 10 + d
                p_digs[i] = d
            elif pc == " 3":
                p_modes[i] = MODE_STACK_DIG_NEW
                p_digs[i] = 3
                vals.append(3)
                in_num = True
            else:
                in_num = False
                s_clean = pc.strip()
                if s_clean in _SOP_MAP:
                    sop = _SOP_MAP[s_clean]
                    p_modes[i] = MODE_STACK_OP
                    p_sops[i] = sop
                    _push_sop(sop)
    else:
        line_end = prompt.find("\n")
        if line_end < 0:
            line_end = len(prompt)
        body = prompt[:line_end]

        in_word_num = False
        prev_wnum_end = -1
        word_hi = 0
        word_lo = 0

        for m in _STACK_TOKEN_RE.finditer(body):
            s_ch, e_ch = m.start(), m.end()
            if m.group("num") is not None:
                in_word_num = False
                first_d = True
                for ti, (ts, te) in enumerate(spans):
                    if te <= s_ch:
                        continue
                    if ts >= e_ch:
                        break
                    pc = p_pieces[ti]
                    if pc == " 3":
                        p_modes[ti] = MODE_STACK_DIG_NEW
                        p_digs[ti] = 3
                        vals.append(3)
                        first_d = False
                    elif len(pc) == 1 and pc in _DIGIT_CHARS:
                        d = int(pc)
                        if first_d:
                            p_modes[ti] = MODE_STACK_DIG_NEW
                            vals.append(d)
                            first_d = False
                        else:
                            p_modes[ti] = MODE_STACK_DIG_SAME
                            vals[-1] = vals[-1] * 10 + d
                        p_digs[ti] = d
                    else:
                        raise ValueError(f"Unexpected digit piece {pc!r} in {prompt!r}")
            elif m.group("wnum") is not None:
                wl = m.group("wnum").lower()
                is_cont = False
                if in_word_num:
                    gap = body[prev_wnum_end:s_ch]
                    if re.fullmatch(r"[\s,\-]+|[\s,]+and[\s,]+", gap, re.IGNORECASE):
                        is_cont = True
                events = _word_events_for_span(wl, s_ch, e_ch, end_to_tok, spans)
                for ev_k, (ti, wop_id, dig_v) in enumerate(events):
                    use_cont = is_cont or (ev_k > 0)
                    if not use_cont:
                        word_hi, word_lo = 0, 0
                        p_modes[ti] = MODE_WORD_STACK_NEW
                        word_hi, word_lo, val_now = _apply_word_int(word_hi, word_lo, wop_id, max(0, dig_v))
                        vals.append(val_now)
                    else:
                        p_modes[ti] = MODE_WORD_STACK_CONT
                        word_hi, word_lo, val_now = _apply_word_int(word_hi, word_lo, wop_id, max(0, dig_v))
                        vals[-1] = val_now
                    p_wops[ti] = wop_id
                    if dig_v >= 0:
                        p_digs[ti] = dig_v
                in_word_num = True
                prev_wnum_end = e_ch
            elif m.group("wop") is not None:
                in_word_num = False
                sop = _match_word_op(m.group("wop"))
                ti = end_to_tok[e_ch] if e_ch in end_to_tok else _tok_covering_end(spans, e_ch)
                p_modes[ti] = MODE_STACK_OP
                p_sops[ti] = sop
                _push_sop(sop)
            elif m.group("sym") is not None:
                sym = m.group("sym")
                if sym == "-" and s_ch > 0 and e_ch < len(body) and body[s_ch - 1].isalpha() and body[e_ch].isalpha():
                    continue
                in_word_num = False
                sop = _SOP_MAP[sym]
                ti = end_to_tok[e_ch] if e_ch in end_to_tok else _tok_covering_end(spans, e_ch)
                p_modes[ti] = MODE_STACK_OP
                p_sops[ti] = sop
                _push_sop(sop)

    while ops_s:
        if ops_s[-1] == SOP_LPAREN:
            ops_s.pop()
        else:
            _reduce_one()
    ans_val = vals[-1] if vals else 0

    segments = [(lead_text, "FLUSH", ans_val), (tail_text, None, None)]
    c_ids, c_sup, c_modes, c_ops, c_s1, c_s2, c_ds, c_sops, read_vals = _build_readout_segments(
        tok, p_len, segments, prompt_lead_in=prompt_lead_in
    )
    c_len = len(c_ids)

    ids = p_ids + c_ids
    lm_sup = [0] * p_len + c_sup
    mode = p_modes + c_modes
    digit = p_digs + [-100] * c_len
    op_arr = [-100] * p_len + c_ops
    s1_arr = [-100] * p_len + c_s1
    s2_arr = [-100] * p_len + c_s2
    ds_arr = [-100] * p_len + c_ds
    sop_arr = p_sops + c_sops
    wop_arr = p_wops + [-100] * c_len

    ctx_b, ctx_a, r_sym = _build_ctx_and_sym_arrays(ids, mode, op_arr, ds_arr, sop_arr, read_vals)
    return {
        "ids": ids, "lm_sup": lm_sup, "mode": mode, "digit": digit,
        "op": op_arr, "src1": s1_arr, "src2": s2_arr, "dst": ds_arr, "sop": sop_arr, "wop": wop_arr,
        "ctx_before": ctx_b, "ctx_after": ctx_a, "read_sym": r_sym,
        "ans": str(ans_val), "read_vals": read_vals,
    }


# ---------------------------------------------------------------------------
# 2. Register-Bank + Multi-Readout Conversational Compiler
# ---------------------------------------------------------------------------

def compile_nalu_reg_example(
    tok: StoryBPETokenizer,
    prompt: str,
    end_ops: list[tuple[int, int, int, int]],
    prompt_ops: list[tuple[str, int, tuple[int, int, int, int]]] | None = None,
    skip_first_num: bool = False,
    operand_spans: list[tuple[int, int]] | None = None,
    conv_segments: list[tuple[str, tuple[int, int, int, int] | None]] | None = None,
    prompt_lead_in: bool = False,
    completion_newline: bool = False,
) -> dict[str, Any]:
    """
    Compile `Solve:`, `Question:`, `Problem:`, or conversational word problems into unified
    16-slot register micro-ops.
      - If `conv_segments` is None: classic concise `[~...]\nAnswer: <val><EOS>`.
      - If `conv_segments` is provided: e.g.
          `[(f"{n2} has", (OP_MUL, 1, REG_CONST_1, 9)), (f" {it}, so together they have", (OP_ADD, 0, 1, 8)), (f" {it}.", None)]`
        executes each op live mid-sentence with ZERO `~` tokens and full natural prose!
    """
    p_ids = tok.encode(prompt)
    p_pieces = [tok.decode([tid]) for tid in p_ids]
    p_len = len(p_ids)
    spans, end_to_tok = _align_token_spans(p_pieces)
    assert "".join(p_pieces) == prompt

    p_modes = [MODE_NOP] * p_len
    p_digs = [-100] * p_len
    p_ops = [-100] * p_len
    p_s1 = [-100] * p_len
    p_s2 = [-100] * p_len
    p_ds = [-100] * p_len
    p_wops = [-100] * p_len

    regs = [0] * 16
    regs[REG_CONST_1], regs[REG_CONST_2], regs[REG_CONST_3], regs[REG_CONST_100] = 1, 2, 3, 100

    pending_pops: dict[tuple[str, int], tuple[int, int, int, int]] = {}
    if prompt_ops:
        for ch, n_loaded, op_tup in prompt_ops:
            pending_pops[(ch, n_loaded)] = op_tup

    if operand_spans is None:
        in_num = False
        raw_num_cnt = 0
        loaded_cnt = 0
        skipping_cur = False
        cur_val = 0
        for i, pc in enumerate(p_pieces):
            if len(pc) == 1 and pc in _DIGIT_CHARS:
                d = int(pc)
                if not in_num:
                    in_num = True
                    raw_num_cnt += 1
                    skipping_cur = skip_first_num and (raw_num_cnt == 1)
                    cur_val = d
                    if not skipping_cur:
                        p_modes[i] = MODE_PUSH_NEW
                        p_digs[i] = d
                        loaded_cnt += 1
                        regs[min(7, loaded_cnt - 1)] = cur_val
                else:
                    cur_val = cur_val * 10 + d
                    if not skipping_cur:
                        p_modes[i] = MODE_PUSH_SAME
                        p_digs[i] = d
                        regs[min(7, loaded_cnt - 1)] = cur_val
            elif pc == " 3":
                in_num = True
                raw_num_cnt += 1
                skipping_cur = skip_first_num and (raw_num_cnt == 1)
                cur_val = 3
                if not skipping_cur:
                    p_modes[i] = MODE_PUSH_NEW
                    p_digs[i] = 3
                    loaded_cnt += 1
                    regs[min(7, loaded_cnt - 1)] = 3
            else:
                in_num = False
                skipping_cur = False
                key = (pc.strip(), loaded_cnt)
                if key in pending_pops:
                    op_id, s1, s2, ds = pending_pops.pop(key)
                    p_modes[i] = MODE_EXEC_SILENT
                    p_ops[i], p_s1[i], p_s2[i], p_ds[i] = op_id, s1, s2, ds
                    regs[ds] = _apply_bin_int(op_id, regs[s1], regs[s2])
    else:
        tok_actions: dict[int, tuple[int, int, int, int]] = {}
        for op_idx, (os_ch, oe_ch) in enumerate(operand_spans, start=1):
            frag = prompt[os_ch:oe_ch]
            if frag.isdigit():
                first_d = True
                for ti, (ts, te) in enumerate(spans):
                    if te <= os_ch:
                        continue
                    if ts >= oe_ch:
                        break
                    pc = p_pieces[ti]
                    if pc == " 3":
                        tok_actions[ti] = (MODE_PUSH_NEW, 3, -100, op_idx)
                        first_d = False
                    elif len(pc) == 1 and pc in _DIGIT_CHARS:
                        m_id = MODE_PUSH_NEW if first_d else MODE_PUSH_SAME
                        tok_actions[ti] = (m_id, int(pc), -100, op_idx)
                        first_d = False
                    else:
                        raise ValueError(f"Unexpected digit piece {pc!r} in span {frag!r} of {prompt!r}")
            else:
                first_w = True
                for wm in _NUM_WORD_RE.finditer(frag):
                    wl = wm.group(1).lower()
                    abs_s, abs_e = os_ch + wm.start(), os_ch + wm.end()
                    for ti, wop_id, dig_v in _word_events_for_span(wl, abs_s, abs_e, end_to_tok, spans):
                        m_id = MODE_WORD_REG_NEW if first_w else MODE_WORD_REG_CONT
                        tok_actions[ti] = (m_id, dig_v, wop_id, op_idx)
                        first_w = False

        loaded_cnt = 0
        word_hi = 0
        word_lo = 0
        for i, pc in enumerate(p_pieces):
            if i in tok_actions:
                m_id, dig_v, wop_id, op_idx = tok_actions[i]
                p_modes[i] = m_id
                if dig_v >= 0:
                    p_digs[i] = dig_v
                if wop_id >= 0:
                    p_wops[i] = wop_id
                slot = min(7, op_idx - 1)
                loaded_cnt = max(loaded_cnt, op_idx)
                if m_id == MODE_PUSH_NEW:
                    regs[slot] = dig_v
                elif m_id == MODE_PUSH_SAME:
                    regs[slot] = regs[slot] * 10 + dig_v
                elif m_id == MODE_WORD_REG_NEW:
                    word_hi, word_lo, val_now = _apply_word_int(0, 0, wop_id, max(0, dig_v))
                    regs[slot] = val_now
                elif m_id == MODE_WORD_REG_CONT:
                    word_hi, word_lo, val_now = _apply_word_int(word_hi, word_lo, wop_id, max(0, dig_v))
                    regs[slot] = val_now
            else:
                key = (pc.strip(), loaded_cnt)
                if key in pending_pops:
                    op_id, s1, s2, ds = pending_pops.pop(key)
                    p_modes[i] = MODE_EXEC_SILENT
                    p_ops[i], p_s1[i], p_s2[i], p_ds[i] = op_id, s1, s2, ds
                    regs[ds] = _apply_bin_int(op_id, regs[s1], regs[s2])

    assert not pending_pops, f"Unfired prompt_ops {pending_pops} on prompt: {prompt!r}"

    if conv_segments is not None:
        # Conversational / Multi-Readout completion!
        built_segs: list[tuple[str, Any, int | None]] = []
        ans_val = 0
        for lead_txt, trig_op in conv_segments:
            if trig_op is not None:
                op_id, s1, s2, ds = trig_op
                res = _apply_bin_int(op_id, regs[s1], regs[s2])
                regs[ds] = res
                ans_val = res
                built_segs.append((lead_txt, trig_op, res))
            else:
                built_segs.append((lead_txt, None, None))
        c_ids, c_sup, c_modes, c_ops, c_s1, c_s2, c_ds, c_sops, read_vals = _build_readout_segments(
            tok, p_len, built_segs, prompt_lead_in=prompt_lead_in
        )
    else:
        assert len(end_ops) >= 1
        ans_val = 0
        for op_id, s1, s2, ds in end_ops:
            res = _apply_bin_int(op_id, regs[s1], regs[s2])
            regs[ds] = res
            ans_val = res
        n_silent = len(end_ops) - 1
        nl_pref = "\n" if completion_newline else ""
        if n_silent == 0:
            built_segs = [(f"{nl_pref}Answer:", end_ops[0], ans_val), ("", None, None)]
            c_ids, c_sup, c_modes, c_ops, c_s1, c_s2, c_ds, c_sops, read_vals = _build_readout_segments(
                tok, p_len, built_segs, prompt_lead_in=False
            )
        else:
            tilde_tids = tok.encode("~")
            assert len(tilde_tids) == 1, f"Expected single token for '~', got {tilde_tids}"
            prefix_ids = (tok.encode(nl_pref) if nl_pref else []) + [tilde_tids[0]] * n_silent + tok.encode("\nAnswer:")
            p_c_pieces = [tok.decode([tid]) for tid in prefix_ids]
            sp_tid, neg_tid, dig_map = _get_readout_tids(tok)
            sign_tid = sp_tid if ans_val >= 0 else neg_tid
            dig_tids = [dig_map[int(ch)] for ch in str(abs(ans_val))]
            c_ids = prefix_ids + [sign_tid] + dig_tids + [tok.eos_id]
            c_len_loc = len(c_ids)
            c_sup = [1] * c_len_loc
            c_modes = [MODE_NOP] * c_len_loc
            c_ops = [-100] * c_len_loc
            c_s1 = [-100] * c_len_loc
            c_s2 = [-100] * c_len_loc
            c_ds = [-100] * c_len_loc
            c_sops = [-100] * c_len_loc

            tilde_idxs = [j for j, pc in enumerate(p_c_pieces) if pc == "~"]
            assert len(tilde_idxs) == n_silent
            for k, tj in enumerate(tilde_idxs):
                op_id, s1, s2, ds = end_ops[k]
                c_modes[tj] = MODE_EXEC_SILENT
                c_ops[tj], c_s1[tj], c_s2[tj], c_ds[tj] = op_id, s1, s2, ds

            colon_idx = next(j for j in range(tilde_idxs[-1] + 1, len(p_c_pieces)) if p_c_pieces[j].endswith(":"))
            op_id, s1, s2, ds = end_ops[-1]
            c_modes[colon_idx] = MODE_EXEC_READ
            c_ops[colon_idx], c_s1[colon_idx], c_s2[colon_idx], c_ds[colon_idx] = op_id, s1, s2, ds
            read_vals = {p_len + colon_idx: ans_val}
            for j in range(colon_idx + 1, c_len_loc - 1):
                c_modes[j] = MODE_READ_NEXT

    c_len = len(c_ids)
    ids = p_ids + c_ids
    lm_sup = [0] * p_len + c_sup
    mode = p_modes + c_modes
    digit = p_digs + [-100] * c_len
    op_arr = p_ops + c_ops
    s1_arr = p_s1 + c_s1
    s2_arr = p_s2 + c_s2
    ds_arr = p_ds + c_ds
    sop_arr = [-100] * p_len + c_sops
    wop_arr = p_wops + [-100] * c_len

    ctx_b, ctx_a, r_sym = _build_ctx_and_sym_arrays(ids, mode, op_arr, ds_arr, sop_arr, read_vals)
    return {
        "ids": ids, "lm_sup": lm_sup, "mode": mode, "digit": digit,
        "op": op_arr, "src1": s1_arr, "src2": s2_arr, "dst": ds_arr, "sop": sop_arr, "wop": wop_arr,
        "ctx_before": ctx_b, "ctx_after": ctx_a, "read_sym": r_sym,
        "ans": str(ans_val), "read_vals": read_vals,
    }


def _maybe_num_distractor(rng: np.random.Generator, sentences: list[str], prob: float = 0.08) -> tuple[str, bool]:
    if rng.random() < prob:
        prefix = str(rng.choice(_NUM_DISTRACTORS_TRAIN))
        s0 = sentences[0]
        body = (
            f"{prefix} {s0[0].lower() + s0[1:]}"
            if (len(s0) > 1 and s0[0].isupper() and not any(s0.startswith(nm) for nm in NAMES_TRAIN))
            else f"{prefix} {s0}"
        )
        return " ".join([body] + sentences[1:]), True
    return _maybe_distractor(rng, sentences, prob=0.40), False


# ---------------------------------------------------------------------------
# 3. Pool-A Training Samplers (ZERO OOD / Pool-B / Multi-Scale / Lead-In Leakage!)
# ---------------------------------------------------------------------------

def _pick_conv_reply_for_stack(rng: np.random.Generator, is_think_prompt: bool, ends_with_nl: bool) -> tuple[str, str, bool]:
    """Choose concise `Answer:` for `Think:` prompts vs natural conversational replies for free-form prompts!"""
    if is_think_prompt:
        return "Answer:", "", False
    u = float(rng.random())
    if u < 0.14:
        return ("\nAnswer:" if not ends_with_nl else "Answer:"), "", False
    lead = str(rng.choice(_TRAIN_CONV_LEADS))
    if not ends_with_nl and rng.random() < 0.42:
        # User-prefixed continuation! e.g. "What is three plus three? That would be" -> " 6."
        return f" {lead}", ".", True
    prefix_nl = "\n" if not ends_with_nl else ""
    return f"{prefix_nl}{lead}", ".", False


def _gen_math_stack(tok: StoryBPETokenizer, rng: np.random.Generator) -> tuple[dict[str, Any], str, str]:
    """Strictly <= 5 digits, <= 4 ops, <= 2 '*'s, paren depth <= 1."""
    r = float(rng.random())
    if r < 0.34:
        op_s = str(rng.choice(["+", "-", "*", "/", "%"], p=[0.26, 0.26, 0.26, 0.14, 0.08]))
        if op_s in ("+", "-"):
            da, db = int(rng.integers(1, 6)), int(rng.integers(1, 6))
            a, b = _rand_int(rng, da, da), _rand_int(rng, db, db)
        elif op_s == "*":
            a, b = (_rand_int(rng, 1, 4), _rand_int(rng, 1, 2)) if rng.random() < 0.55 else (_rand_int(rng, 2, 3), _rand_int(rng, 2, 3))
        elif op_s == "/":
            b = int(rng.integers(2, 50))
            a = _rand_int(rng, 1, 3) * b
        else:
            b, a = int(rng.integers(2, 50)), _rand_int(rng, 2, 4)
        expr, cat = f"{a} {op_s} {b}", "math_bin"
    elif r < 0.58:
        a, b, c, d = _rand_int(rng, 1, 3), _rand_int(rng, 1, 3), _rand_int(rng, 1, 2), _rand_int(rng, 1, 2)
        op1, op2, op3 = str(rng.choice(["+", "-"])), str(rng.choice(["*", "+", "-"], p=[0.55, 0.22, 0.23])), str(rng.choice(["+", "-"]))
        sh = int(rng.integers(0, 4))
        if sh == 0:
            expr = f"({a} {op1} {b}) {op2} {c}"
        elif sh == 1:
            expr = f"{c} {op2} ({a} {op1} {b})"
        elif sh == 2:
            expr = f"({a} {op1} {b}) {op2} {c} {op3} {d}"
        else:
            expr = f"({a} {op1} {b}) {op2} ({c} {op3} {d})"
        cat = "math_paren"
    else:
        n_ops = int(rng.choice([2, 3, 4], p=[0.25, 0.35, 0.40]))
        nums = [_rand_int(rng, 1, 3) for _ in range(n_ops + 1)]
        op_strs: list[str] = []
        mul_cnt = 0
        for _ in range(n_ops):
            if mul_cnt < 2 and rng.random() < 0.34:
                op_strs.append("*")
                mul_cnt += 1
            else:
                op_strs.append(str(rng.choice(["+", "-"])))
        for idx, op in enumerate(op_strs):
            if op == "*":
                nums[idx], nums[idx + 1] = _rand_int(rng, 1, 2), int(rng.integers(2, 20))
        expr, cat = format_expr(nums, op_strs), "math_chain"

    u = float(rng.random())
    if u < 0.72:
        pr = f"Math: {expr}\nThink:\n"
        return compile_nalu_stack_example(tok, pr, allow_word_nums=False, lead_text="Answer:", tail_text=""), pr, cat

    # Free-form symbolic expressions (fixes V3's leading-digit gap & teaches natural replies!)
    wk = str(rng.choice(["what_nl", "what_raw", "find_nl", "calc_nl", "bare_nl", "math_nl"]))
    if wk == "what_nl":
        pr, nl = f"What is {expr}?\n", True
    elif wk == "what_raw":
        pr, nl = f"What is {expr}?", False
    elif wk == "find_nl":
        pr, nl = f"Find {expr}.\n", True
    elif wk == "calc_nl":
        pr, nl = f"Calculate {expr}.\n", True
    elif wk == "bare_nl":
        pr, nl = f"{expr}\n", True
    else:
        pr, nl = f"Math: {expr}\n", True
    lead, tail, p_lead = _pick_conv_reply_for_stack(rng, is_think_prompt=False, ends_with_nl=nl)
    return compile_nalu_stack_example(tok, pr, allow_word_nums=True, lead_text=lead, tail_text=tail, prompt_lead_in=p_lead), pr, cat


def _sample_train_worded_num(rng: np.random.Generator, scale_mode: str) -> int:
    if scale_mode == "small":
        u = float(rng.random())
        if u < 0.34:
            return int(rng.integers(0, 20))
        if u < 0.66:
            return int(rng.integers(20, 100))
        return int(rng.integers(100, 1000))
    if scale_mode == "simple_k":
        k = int(rng.integers(1, 100))
        rem = 0 if rng.random() < 0.35 else int(rng.integers(1, 100))
        return k * 1000 + rem
    if scale_mode == "simple_m":
        m = int(rng.integers(1, 10))
        rem = 0 if rng.random() < 0.45 else int(rng.integers(1, 1000))
        return m * 1_000_000 + rem
    b = int(rng.integers(1, 10))
    rem = 0 if rng.random() < 0.55 else int(rng.integers(1, 100))
    return b * 1_000_000_000 + rem


def _op_word_str(op_sym: str, rng: np.random.Generator, allow_sym: bool = False) -> str:
    if allow_sym and rng.random() < 0.30:
        return op_sym
    if op_sym == "+":
        return str(rng.choice(["plus", "added to"], p=[0.84, 0.16]))
    if op_sym == "-":
        return str(rng.choice(["minus", "subtract", "take away"], p=[0.74, 0.16, 0.10]))
    if op_sym == "*":
        return str(rng.choice(["times", "multiplied by"], p=[0.76, 0.24]))
    if op_sym == "/":
        return "divided by"
    return str(rng.choice(["modulo", "mod"], p=[0.65, 0.35]))


def _gen_worded_math_stack(tok: StoryBPETokenizer, rng: np.random.Generator) -> tuple[dict[str, Any], str, str]:
    r = float(rng.random())
    if r < 0.42:
        n_ops = 1 if rng.random() < 0.65 else 2
        if n_ops == 1:
            op1 = str(rng.choice(["+", "-", "*", "/", "%"], p=[0.30, 0.25, 0.25, 0.14, 0.06]))
            if op1 in ("+", "-"):
                a, b = _sample_train_worded_num(rng, "small"), _sample_train_worded_num(rng, "small")
            elif op1 == "*":
                a = _sample_train_worded_num(rng, "small")
                b = int(rng.integers(0, 100)) if rng.random() < 0.7 else _sample_train_worded_num(rng, "small")
            elif op1 == "/":
                b = int(rng.integers(2, 30))
                a = int(rng.integers(1, 35)) * b
            else:
                b, a = int(rng.integers(2, 30)), int(rng.integers(5, 300))
            expr = f"{int_to_words(a, rng, allow_a_prefix=True)} {_op_word_str(op1, rng)} {int_to_words(b, rng, allow_a_prefix=True)}"
        else:
            op1 = str(rng.choice(["+", "-", "*"], p=[0.36, 0.32, 0.32]))
            op2 = str(rng.choice(["+", "-", "*"], p=[0.36, 0.32, 0.32]))
            a = int(rng.integers(1, 60)) if op1 == "*" else _sample_train_worded_num(rng, "small")
            b = int(rng.integers(2, 25)) if (op1 == "*" or op2 == "*") else _sample_train_worded_num(rng, "small")
            c = int(rng.integers(2, 25)) if op2 == "*" else _sample_train_worded_num(rng, "small")
            wa, wb, wc = int_to_words(a, rng), int_to_words(b, rng), int_to_words(c, rng)
            if rng.random() < 0.22:
                expr = f"({wa} {_op_word_str(op1, rng)} {wb}) {_op_word_str(op2, rng)} {wc}"
            else:
                expr = f"{wa} {_op_word_str(op1, rng)} {wb} {_op_word_str(op2, rng)} {wc}"
        cat = "wmath_small"
    elif r < 0.62:
        op1 = str(rng.choice(["+", "-", "*"], p=[0.46, 0.38, 0.16]))
        a = _sample_train_worded_num(rng, "simple_k")
        b = int(rng.integers(2, 30)) if op1 == "*" else _sample_train_worded_num(rng, "simple_k" if rng.random() < 0.55 else "small")
        expr = f"{int_to_words(a, rng, allow_a_prefix=True)} {_op_word_str(op1, rng)} {int_to_words(b, rng, allow_a_prefix=True)}"
        cat = "wmath_simple_k"
    elif r < 0.74:
        sc = "simple_m" if rng.random() < 0.78 else "simple_b"
        op1 = str(rng.choice(["+", "-"], p=[0.55, 0.45]))
        a = _sample_train_worded_num(rng, sc)
        b = _sample_train_worded_num(rng, sc if rng.random() < 0.45 else "small")
        expr = f"{int_to_words(a, rng, allow_a_prefix=True)} {_op_word_str(op1, rng)} {int_to_words(b, rng, allow_a_prefix=True)}"
        cat = "wmath_simple_mb"
    else:
        n_ops = 1 if rng.random() < 0.55 else 2
        if n_ops == 1:
            op1 = str(rng.choice(["+", "-", "*", "/"], p=[0.32, 0.28, 0.26, 0.14]))
            if op1 == "/":
                b = int(rng.integers(2, 25))
                a = int(rng.integers(2, 35)) * b
                if a >= 1000:
                    sa, sb = str(a), int_to_words(b, rng)
                else:
                    sa, sb = (int_to_words(a, rng), str(b)) if rng.random() < 0.5 else (str(a), int_to_words(b, rng))
            elif op1 == "*":
                wv, dv = _sample_train_worded_num(rng, "small"), int(rng.integers(2, 99))
                sa, sb = (int_to_words(wv, rng), str(dv)) if rng.random() < 0.5 else (str(dv), int_to_words(wv, rng))
            else:
                wv = _sample_train_worded_num(rng, "simple_k" if rng.random() < 0.25 else "small")
                dv = _rand_int(rng, 1, 4)
                sa, sb = (int_to_words(wv, rng), str(dv)) if rng.random() < 0.5 else (str(dv), int_to_words(wv, rng))
            expr = f"{sa} {_op_word_str(op1, rng, allow_sym=True)} {sb}"
        else:
            op1 = str(rng.choice(["+", "-", "*"]))
            op2 = str(rng.choice(["+", "-", "*"]))
            vals3 = [
                int(rng.integers(5, 800)) if op1 != "*" else int(rng.integers(2, 60)),
                int(rng.integers(2, 25)) if (op1 == "*" or op2 == "*") else int(rng.integers(5, 800)),
                int(rng.integers(2, 25)) if op2 == "*" else int(rng.integers(5, 800)),
            ]
            mask_w = [bool(rng.random() < 0.5) for _ in range(3)]
            if all(mask_w):
                mask_w[int(rng.integers(0, 3))] = False
            if not any(mask_w):
                mask_w[int(rng.integers(0, 3))] = True
            s3 = [int_to_words(v, rng) if mw else str(v) for v, mw in zip(vals3, mask_w)]
            expr = f"{s3[0]} {_op_word_str(op1, rng, allow_sym=True)} {s3[1]} {_op_word_str(op2, rng, allow_sym=True)} {s3[2]}"
        cat = "wmath_mixed"

    wkind = str(rng.choice(
        ["bare_nl", "bare_raw", "what_is_nl", "what_is_raw", "math_nl", "math_think", "find_nl", "calc_nl"],
        p=[0.18, 0.14, 0.22, 0.16, 0.10, 0.06, 0.07, 0.07],
    ))
    is_think = (wkind == "math_think")
    ends_nl = wkind in ("bare_nl", "what_is_nl", "math_nl", "math_think", "find_nl", "calc_nl")
    if wkind in ("bare_nl", "bare_raw"):
        expr_out = (expr[0].upper() + expr[1:]) if (rng.random() < 0.35 and not expr.lower().startswith("one ") and expr[0].isalpha()) else expr
        pr = f"{expr_out}\n" if wkind == "bare_nl" else expr_out
    elif wkind == "what_is_nl":
        pr = f"What is {expr}?\n"
    elif wkind == "what_is_raw":
        pr = f"What is {expr}?"
    elif wkind == "math_nl":
        pr = f"Math: {expr}\n"
    elif wkind == "math_think":
        pr = f"Math: {expr}\nThink:\n"
    elif wkind == "find_nl":
        pr = f"Find {expr}.\n"
    else:
        pr = f"Calculate {expr}.\n"

    lead, tail, p_lead = _pick_conv_reply_for_stack(rng, is_think_prompt=is_think, ends_with_nl=ends_nl)
    return compile_nalu_stack_example(tok, pr, allow_word_nums=True, lead_text=lead, tail_text=tail, prompt_lead_in=p_lead), pr, cat


def _gen_algebra_v2(tok: StoryBPETokenizer, rng: np.random.Generator) -> tuple[dict[str, Any], str, str]:
    kind = str(rng.choice(
        ["x+a", "a+x", "x-a", "a-x", "ax", "x/a", "ax+b", "ax-b", "b-ax", "x/a+b", "x/a-b", "a(x+b)", "a(x-b)", "(x+a)b", "(x+a)/b", "ax+b=cx+d", "ax-b=cx-d"],
        p=[0.04, 0.04, 0.04, 0.05, 0.04, 0.05, 0.08, 0.09, 0.07, 0.05, 0.05, 0.05, 0.05, 0.06, 0.07, 0.08, 0.09],
    ))
    if kind == "x+a":
        a, b = _rand_int(rng, 1, 4), _rand_int(rng, 1, 4)
        eq, ops = f"x + {a} = {b}", [(OP_SUB, 1, 0, 8)]
    elif kind == "a+x":
        a, b = _rand_int(rng, 1, 4), _rand_int(rng, 1, 4)
        eq, ops = f"{a} + x = {b}", [(OP_SUB, 1, 0, 8)]
    elif kind == "x-a":
        a, b = _rand_int(rng, 1, 4), _rand_int(rng, 1, 4)
        eq, ops = f"x - {a} = {b}", [(OP_ADD, 1, 0, 8)]
    elif kind == "a-x":
        a, b = _rand_int(rng, 1, 4), _rand_int(rng, 1, 4)
        eq, ops = f"{a} - x = {b}", [(OP_SUB, 0, 1, 8)]
    elif kind == "ax":
        a, x = int(rng.integers(2, 40)), _rand_int(rng, 1, 3)
        eq, ops = f"{a} * x = {a * x}", [(OP_DIV, 1, 0, 8)]
    elif kind == "x/a":
        a, b = int(rng.integers(2, 30)), _rand_int(rng, 1, 3)
        eq, ops = f"x / {a} = {b}", [(OP_MUL, 1, 0, 8)]
    elif kind == "ax+b":
        a, x, b = int(rng.integers(2, 30)), _rand_int(rng, 1, 3), _rand_int(rng, 1, 4)
        eq, ops = f"{a} * x + {b} = {a * x + b}", [(OP_SUB, 2, 1, 8), (OP_DIV, 8, 0, 9)]
    elif kind == "ax-b":
        a, x, b = int(rng.integers(2, 30)), _rand_int(rng, 1, 3), _rand_int(rng, 1, 4)
        c = a * x - b
        if c < 0:
            eq, ops = f"{a} * x + {b} = {a * x + b}", [(OP_SUB, 2, 1, 8), (OP_DIV, 8, 0, 9)]
        else:
            eq, ops = f"{a} * x - {b} = {c}", [(OP_ADD, 2, 1, 8), (OP_DIV, 8, 0, 9)]
    elif kind == "b-ax":
        a, x, c = int(rng.integers(2, 25)), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
        eq, ops = f"{c + a * x} - {a} * x = {c}", [(OP_SUB, 0, 2, 8), (OP_DIV, 8, 1, 9)]
    elif kind == "x/a+b":
        a, q, b = int(rng.integers(2, 25)), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
        eq, ops = f"x / {a} + {b} = {q + b}", [(OP_SUB, 2, 1, 8), (OP_MUL, 8, 0, 9)]
    elif kind == "x/a-b":
        a, b, c = int(rng.integers(2, 25)), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
        eq, ops = f"x / {a} - {b} = {c}", [(OP_ADD, 2, 1, 8), (OP_MUL, 8, 0, 9)]
    elif kind == "a(x+b)":
        a, x, b = int(rng.integers(2, 25)), _rand_int(rng, 1, 3), _rand_int(rng, 1, 3)
        eq, ops = f"{a} * (x + {b}) = {a * (x + b)}", [(OP_DIV, 2, 0, 8), (OP_SUB, 8, 1, 9)]
    elif kind == "a(x-b)":
        a, b = int(rng.integers(2, 25)), _rand_int(rng, 1, 3)
        x = b + _rand_int(rng, 1, 3)
        eq, ops = f"{a} * (x - {b}) = {a * (x - b)}", [(OP_DIV, 2, 0, 8), (OP_ADD, 8, 1, 9)]
    elif kind == "(x+a)b":
        a, b = _rand_int(rng, 1, 3), int(rng.integers(2, 25))
        if rng.random() < 0.5:
            x = _rand_int(rng, 1, 3)
            eq, ops = f"(x + {a}) * {b} = {(x + a) * b}", [(OP_DIV, 2, 1, 8), (OP_SUB, 8, 0, 9)]
        else:
            x = a + _rand_int(rng, 1, 3)
            eq, ops = f"(x - {a}) * {b} = {(x - a) * b}", [(OP_DIV, 2, 1, 8), (OP_ADD, 8, 0, 9)]
    elif kind == "(x+a)/b":
        a, b, c = _rand_int(rng, 1, 3), int(rng.integers(2, 20)), _rand_int(rng, 2, 3)
        if c * b <= a:
            c = a + 5
        eq, ops = f"(x + {a}) / {b} = {c}", [(OP_MUL, 2, 1, 8), (OP_SUB, 8, 0, 9)]
    elif kind == "ax+b=cx+d":
        c = int(rng.integers(2, 18))
        a = c + int(rng.integers(1, 15))
        x, b = _rand_int(rng, 1, 2), _rand_int(rng, 1, 3)
        eq, ops = f"{a} * x + {b} = {c} * x + {(a - c) * x + b}", [(OP_SUB, 0, 2, 8), (OP_SUB, 3, 1, 9), (OP_DIV, 9, 8, 10)]
    else:
        c = int(rng.integers(2, 18))
        a = c + int(rng.integers(1, 15))
        x, d = _rand_int(rng, 1, 2), _rand_int(rng, 1, 3)
        eq, ops = f"{a} * x - {(a - c) * x + d} = {c} * x - {d}", [(OP_SUB, 0, 2, 8), (OP_SUB, 1, 3, 9), (OP_DIV, 9, 8, 10)]

    pr = f"Solve: {eq}\nThink:\n"
    return compile_nalu_reg_example(tok, pr, ops), pr, f"alg_{kind}"


def _fmt_op(val: int, rng: np.random.Generator, mode: str) -> str:
    if mode == "digit":
        return f"«{val}»"
    if mode == "word":
        return f"«{int_to_words(val, rng, allow_a_prefix=True)}»"
    return f"«{int_to_words(val, rng, allow_a_prefix=True)}»" if rng.random() < 0.55 else f"«{val}»"


def _wrap_word_prompt(q_marked: str, rng: np.random.Generator, allow_freeform: bool) -> tuple[str, list[tuple[int, int]], bool, bool]:
    """Return `(clean_prompt, operand_spans, is_think, ends_with_nl)`."""
    if not allow_freeform:
        clean, op_spans = _strip_operand_markers(f"Question: {q_marked}\nThink:\n")
        return clean, op_spans, True, True
    w = float(rng.random())
    if w < 0.50:
        clean, op_spans = _strip_operand_markers(f"Question: {q_marked}\nThink:\n")
        return clean, op_spans, True, True
    if w < 0.74:
        clean, op_spans = _strip_operand_markers(f"Problem: {q_marked}\n")
        return clean, op_spans, False, True
    if w < 0.88:
        clean, op_spans = _strip_operand_markers(f"{q_marked}\n")
        return clean, op_spans, False, True
    clean, op_spans = _strip_operand_markers(q_marked)
    return clean, op_spans, False, False


def _gen_pool_a_word_v4(tok: StoryBPETokenizer, rng: np.random.Generator) -> tuple[dict[str, Any], str, str]:
    """
    100% Pool-A word problems with digits, worded numbers, mixed numbers, single-sentence phrasing,
    AND natural conversational + multi-readout full-sentence answers (when not in `Think:` mode)!
    """
    n1, n2, n3 = [str(x) for x in rng.choice(_NAMES_TRAIN_EXT, size=3, replace=False)]
    it = str(rng.choice(_ITEMS_TRAIN_EXT))
    cont_pl, cont_sg = CONTAINERS_TRAIN[int(rng.integers(0, len(CONTAINERS_TRAIN)))]
    verb_poss = str(rng.choice(["has", "holds", "keeps", "collected", "started with"]))

    nr = float(rng.random())
    num_mode = "digit" if nr < 0.56 else ("word" if nr < 0.84 else "mixed")
    F = lambda v: _fmt_op(v, rng, num_mode)

    def _w_int(max_d: int = 3) -> int:
        if num_mode == "digit":
            return _rand_int(rng, 1, max_d)
        if max_d >= 4 and rng.random() < 0.25:
            return _sample_train_worded_num(rng, "simple_k")
        return _sample_train_worded_num(rng, "small") if max_d >= 2 else int(rng.integers(1, 20))

    r = float(rng.random())
    p_ops: list[tuple[str, int, tuple[int, int, int, int]]] = []
    conv_segs: list[tuple[str, tuple[int, int, int, int] | None]] | None = None
    p_lead = False

    # A. Core Pool-A Event & Container Stories + Single-Sentence Natural Phrasing (40%)
    if r < 0.40:
        sub = str(rng.choice(
            ["add2", "add2_1sent", "sub2", "sub2_1sent", "sub_passive", "passive_add", "mul_1sent", "mul_add", "mul_sub", "chain3", "chain4", "share_div"],
            p=[0.08, 0.10, 0.07, 0.09, 0.10, 0.09, 0.08, 0.10, 0.08, 0.07, 0.07, 0.07],
        ))
        if sub == "add2":
            a, b = _w_int(4), _w_int(4)
            v = str(rng.choice(["found", "bought", "picked up", "got", "received"]))
            ask = str(rng.choice([f"How many {it} does {n1} have now?", f"How many {it} are there in total?", f"Find the combined count of {it}."]))
            q, _ = _maybe_num_distractor(rng, [f"{n1} {verb_poss} {F(a)} {it}.", f"{n1} {v} {F(b)} more {it}.", ask])
            end_ops = [(OP_ADD, 0, 1, 8)]
        elif sub == "add2_1sent":
            a, b = _w_int(3), _w_int(3)
            v = str(rng.choice(["buys", "gets", "finds", "receives", "picks up", "bought", "found"]))
            vp = "has" if v in ("buys", "gets", "finds", "receives", "picks up") else "had"
            # 35% bare declarative statement (no question sentence -> continues seamlessly on "So {n1} has"!)
            if rng.random() < 0.35:
                q = f"{n1} {vp} {F(a)} {it} and {v} {F(b)} more."
                end_ops = [(OP_ADD, 0, 1, 8)]
                pr, op_spans = _strip_operand_markers(f"Problem: {q}" if rng.random() < 0.35 else q)
                lead_d = str(rng.choice([f" So {n1} has", f" Now {n1} has", f" Therefore, {n1} has", " Altogether, there are", " In total, that is"]))
                tail_d = f" {it}." if ("has" in lead_d or "there are" in lead_d) else f" {it}."
                return compile_nalu_reg_example(
                    tok, pr, end_ops, operand_spans=op_spans,
                    conv_segments=[(lead_d, end_ops[0]), (tail_d, None)], prompt_lead_in=True,
                ), pr, "wordA_add2_decl"
            ask = str(rng.choice([f"How many {it} does {n1} have?", f"How many {it} does {n1} have now?", f"How many {it} in total?"]))
            q, _ = _maybe_num_distractor(rng, [f"{n1} {vp} {F(a)} {it} and {v} {F(b)} more.", ask], prob=0.04)
            end_ops = [(OP_ADD, 0, 1, 8)]
        elif sub == "sub2":
            a = max(2, _w_int(4))
            b = int(rng.integers(1, a + 1))
            v = str(rng.choice(["gave away", "lost", "spent", "used", "sold"]))
            ask = str(rng.choice([f"How many {it} does {n1} have left?", f"How many {it} remain?"]))
            q, _ = _maybe_num_distractor(rng, [f"{n1} {verb_poss} {F(a)} {it}.", f"{n1} {v} {F(b)} {it}.", ask])
            end_ops = [(OP_SUB, 0, 1, 8)]
        elif sub == "sub2_1sent":
            a = max(2, _w_int(3))
            b = int(rng.integers(1, a + 1))
            v = str(rng.choice(["gives away", "loses", "uses", "sells", "gave away", "lost", "spent"]))
            vp = "has" if v in ("gives away", "loses", "uses", "sells") else "had"
            if rng.random() < 0.35:
                q = f"{n1} {vp} {F(a)} {it} and {v} {F(b)}."
                end_ops = [(OP_SUB, 0, 1, 8)]
                pr, op_spans = _strip_operand_markers(f"Problem: {q}" if rng.random() < 0.35 else q)
                lead_d = str(rng.choice([f" So {n1} has", f" Now {n1} has", " That leaves", " Remaining, there are"]))
                tail_d = f" {it} left." if "has" in lead_d else f" {it}."
                return compile_nalu_reg_example(
                    tok, pr, end_ops, operand_spans=op_spans,
                    conv_segments=[(lead_d, end_ops[0]), (tail_d, None)], prompt_lead_in=True,
                ), pr, "wordA_sub2_decl"
            ask = str(rng.choice([f"How many {it} does {n1} have left?", f"How many {it} are left?", f"How many {it} remain?"]))
            q, _ = _maybe_num_distractor(rng, [f"{n1} {vp} {F(a)} {it} and {v} {F(b)}.", ask], prob=0.04)
            end_ops = [(OP_SUB, 0, 1, 8)]
        elif sub == "sub_passive":
            a = max(2, _w_int(4))
            b = int(rng.integers(1, a + 1))
            v = str(rng.choice(["given", "handed", "sent", "passed", "sold"]))
            sv = str(rng.choice(["kept", "stored", "put away", "collected"]))
            ask = str(rng.choice([f"What number of {it} still stays with {n1}?", f"What number of {it} does {n1} still have?", f"How many {it} are left with {n1}?"]))
            q, _ = _maybe_num_distractor(rng, [f"Out of {F(a)} {it} that {n1} {sv}, {F(b)} were {v} to {n2}.", ask])
            end_ops = [(OP_SUB, 0, 1, 8)]
        elif sub == "passive_add":
            a, b = _w_int(4), _w_int(4)
            if rng.random() < 0.5:
                s = [f"There were {F(a)} {it} in the {cont_sg}.", f"Later, {F(b)} more {it} were put inside.", f"How many {it} are in the {cont_sg} now?"]
            else:
                s = [f"First, {F(a)} {it} were placed at {n1}'s house.", f"Later, {F(b)} more {it} came in by cart.", f"Find the combined count of {it}."]
            q, _ = _maybe_num_distractor(rng, s)
            end_ops = [(OP_ADD, 0, 1, 8)]
        elif sub == "mul_1sent":
            k, each = int(rng.integers(2, 20)), _w_int(2)
            ask = str(rng.choice([f"How many {it} are there in total?", f"How many {it} in all?"]))
            if rng.random() < 0.5:
                s = [f"There are {F(k)} {cont_pl} with {F(each)} {it} in each {cont_sg}.", ask]
            else:
                s = [f"{n1} {verb_poss} {F(k)} {cont_pl} with {F(each)} {it} in each {cont_sg}.", ask]
            q, _ = _maybe_num_distractor(rng, s, prob=0.04)
            end_ops = [(OP_MUL, 0, 1, 8)]
        elif sub == "mul_add":
            k, each, extra = int(rng.integers(2, 15)), _w_int(3), _w_int(3)
            if rng.random() < 0.5:
                s = [f"{n1} {verb_poss} {F(k)} {cont_pl} with {F(each)} {it} in each {cont_sg}.", f"{n1} also found {F(extra)} loose {it}.", f"How many {it} does {n1} have in all?"]
            else:
                s = [f"{n1} set up {F(k)} {cont_pl} with {F(each)} {it} per {cont_sg}.", f"Then {n2} brought {F(extra)} more {it} to add.", f"Altogether, how many {it} are there?"]
            q, _ = _maybe_num_distractor(rng, s)
            end_ops = [(OP_MUL, 0, 1, 8), (OP_ADD, 8, 2, 8)]
        elif sub == "mul_sub":
            k, each = int(rng.integers(2, 15)), max(1, _w_int(3))
            lost = int(rng.integers(1, max(2, k * each)))
            v = str(rng.choice(["gave away", "lost", "sold", "used"]))
            s = [f"{n1} packed {F(k)} {cont_pl} with {F(each)} {it} each.", f"Then {n1} {v} {F(lost)} {it}.", f"How many {it} remain?"]
            q, _ = _maybe_num_distractor(rng, s)
            end_ops = [(OP_MUL, 0, 1, 8), (OP_SUB, 8, 2, 8)]
        elif sub == "chain3":
            a = max(2, _w_int(3))
            if rng.random() < 0.5:
                b = _w_int(3)
                c = int(rng.integers(1, max(2, a + b)))
                s = [f"{n1} started with {F(a)} {it}.", f"{n1} bought {F(b)} more {it}, then gave away {F(c)} {it}.", f"How many {it} does {n1} have left?"]
                end_ops = [(OP_ADD, 0, 1, 8), (OP_SUB, 8, 2, 8)]
            else:
                b = int(rng.integers(1, a + 1))
                c = _w_int(3)
                s = [f"{n1} started with {F(a)} {it}.", f"{n1} lost {F(b)} {it}, and later found {F(c)} more {it}.", f"How many {it} does {n1} have now?"]
                end_ops = [(OP_SUB, 0, 1, 8), (OP_ADD, 8, 2, 8)]
            q, _ = _maybe_num_distractor(rng, s)
        elif sub == "chain4":
            a = _rand_int(rng, 3, 3) if num_mode == "digit" else int(rng.integers(150, 999))
            b, c, d = _rand_int(rng, 1, 2), _rand_int(rng, 1, 2), _rand_int(rng, 1, 2)
            if rng.random() < 0.65:
                s = [f"In the room, {n1} had {F(a)} {it}.", f"{n1} gave away {F(b)} {it}, dropped {F(c)} {it}, and made {F(d)} new ones.", f"How many {it} remain?"]
                end_ops = [(OP_SUB, 0, 1, 8), (OP_SUB, 8, 2, 8), (OP_ADD, 8, 3, 8)]
            else:
                s = [f"In the yard, {n1} collected {F(a)} {it}.", f"{n1} found {F(b)} more {it}, sold {F(c)} {it}, and lost {F(d)} {it}.", f"How many {it} remain?"]
                end_ops = [(OP_ADD, 0, 1, 8), (OP_SUB, 8, 2, 8), (OP_SUB, 8, 3, 8)]
            q, _ = _maybe_num_distractor(rng, s)
        else:
            groups, per = int(rng.integers(2, 20)), max(1, _w_int(2))
            tot = groups * per
            if rng.random() < 0.65:
                s = [f"{n1} {verb_poss} {F(tot)} {it} and puts them equally into {F(groups)} {cont_pl}.", f"How many {it} go in each {cont_sg}?"]
                end_ops = [(OP_DIV, 0, 1, 8)]
            else:
                rem = int(rng.integers(1, groups))
                s = [f"{n1} {verb_poss} {F(tot + rem)} {it} and packs as many full {cont_pl} of {F(groups)} {it} as possible.", f"How many {it} are left over?"]
                end_ops = [(OP_MOD, 0, 1, 8)]
            q, _ = _maybe_num_distractor(rng, s)

        pr, op_spans, is_think, ends_nl = _wrap_word_prompt(q, rng, allow_freeform=True)
        if not is_think and rng.random() < 0.85:
            if len(end_ops) == 1:
                nl_p = "" if ends_nl else "\n"
                if not ends_nl and rng.random() < 0.42:
                    # User-prefixed word-problem continuation: "... So Maya has" -> " 8 apples."
                    lead_u = str(rng.choice([f" So {n1} has", f" {n1} now has", " That would be", " The total is", " It's"]))
                    tail_u = f" {it}." if ("has" in lead_u or "would be" in lead_u) else "."
                    conv_segs = [(lead_u, end_ops[0]), (tail_u, None)]
                    p_lead = True
                else:
                    if sub in ("add2", "add2_1sent"):
                        lead_c = str(rng.choice([f"{n1} now has", f"{n1} has", "There are", "That would be", "It's"]))
                        tail_c = f" {it}." if lead_c != "It's" else f" {it}."
                    elif sub in ("sub2", "sub2_1sent", "sub_passive"):
                        lead_c = str(rng.choice([f"{n1} has", "There are", "That leaves", "It's"]))
                        tail_c = f" {it} left." if lead_c in (f"{n1} has", "There are") else f" {it}."
                    elif sub == "mul_1sent":
                        lead_c = str(rng.choice(["There are", "That makes", "The total is", "That would be"]))
                        tail_c = f" {it} in total." if lead_c == "There are" else f" {it}."
                    else:
                        lead_c = str(rng.choice(["There are", "That would be", "The answer is", "It's"]))
                        tail_c = f" {it}." if lead_c == "There are" else "."
                    conv_segs = [(f"{nl_p}{lead_c}", end_ops[0]), (tail_c, None)]
            elif len(end_ops) == 2 and sub in ("mul_add", "mul_sub"):
                # Multi-readout natural explanation (ZERO `~` tokens!)
                nl_p = "" if ends_nl else "\n"
                if sub == "mul_add":
                    conv_segs = [(f"{nl_p}That is", end_ops[0]), (f" {it}, so in total there are", end_ops[1]), (f" {it}.", None)]
                else:
                    conv_segs = [(f"{nl_p}That is", end_ops[0]), (f" {it}, so", end_ops[1]), (f" {it} remain.", None)]
        return compile_nalu_reg_example(
            tok, pr, end_ops, prompt_ops=p_ops, operand_spans=op_spans,
            conv_segments=conv_segs, prompt_lead_in=p_lead, completion_newline=(not ends_nl and conv_segs is None),
        ), pr, f"wordA_{sub}"

    # B. In-Place Sentence-Boundary Entity Resolution + Multi-Readout Explanations (34%)
    if r < 0.74:
        sub = str(rng.choice(
            ["cmp_b", "cmp_sum", "cmp_mul", "dm_sum", "2p_sum_sub", "3p_sum_sub", "3p_rel_c", "3p_mix_sum", "3p_par_sum"],
            p=[0.10, 0.17, 0.10, 0.14, 0.10, 0.08, 0.12, 0.10, 0.09],
        ))
        if sub == "cmp_b":
            a, b = max(2, _w_int(4)), _w_int(4)
            if rng.random() < 0.6:
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} more {it} than {n1}.", f"How many {it} does {n2} have?"]
                p_ops = [(".", 2, (OP_ADD, 0, 1, 1))]
                end_ops = [(OP_MUL, 1, REG_CONST_1, 8)]
            else:
                b = int(rng.integers(1, a))
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} fewer {it} than {n1}.", f"How many {it} does {n2} have?"]
                p_ops = [(".", 2, (OP_SUB, 0, 1, 1))]
                end_ops = [(OP_MUL, 1, REG_CONST_1, 8)]
        elif sub == "cmp_sum":
            a, b = max(2, _w_int(4)), _w_int(4)
            if rng.random() < 0.75:
                ask = str(rng.choice([f"How many {it} do both friends have together?", f"How many {it} do {n1} and {n2} have combined?", f"How many {it} do they have together?"]))
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} more {it} than {n1}.", ask]
                p_ops = [(".", 2, (OP_ADD, 0, 1, 1))]
                end_ops = [(OP_ADD, 0, 1, 8)]
            else:
                b = int(rng.integers(1, a))
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} fewer {it} than {n1}.", f"How many {it} do {n1} and {n2} have together?"]
                p_ops = [(".", 2, (OP_SUB, 0, 1, 1))]
                end_ops = [(OP_ADD, 0, 1, 8)]
        elif sub == "cmp_mul":
            a, k = _w_int(3), int(rng.integers(2, 9))
            p_ops = [(".", 2, (OP_MUL, 0, 1, 1))]
            if rng.random() < 0.5:
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(k)} times as many {it} as {n1}.", f"How many {it} do they have together?"]
                end_ops = [(OP_ADD, 0, 1, 8)]
            else:
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(k)} times as many {it} as {n1}.", f"How many more {it} does {n2} have than {n1}?"]
                end_ops = [(OP_SUB, 1, 0, 8)]
        elif sub == "dm_sum":
            b, a = int(rng.integers(2, 12)), _w_int(3)
            d, c = int(rng.integers(2, 12)), _w_int(3)
            ask = str(rng.choice([f"How many {it} do {n1} and {n2} have combined?", f"How many {it} do both friends have together?", f"How many {it} do they have in total?"]))
            s = [f"{n1} {verb_poss} {F(b)} {cont_pl} with {F(a)} {it} each, while {n2} {verb_poss} {F(d)} {cont_pl} with {F(c)} {it} each.", ask]
            p_ops = [(",", 2, (OP_MUL, 0, 1, 8)), (".", 4, (OP_MUL, 2, 3, 9))]
            end_ops = [(OP_ADD, 8, 9, 10)]
        elif sub == "2p_sum_sub":
            a, b = max(2, _w_int(3)), max(2, _w_int(3))
            e = int(rng.integers(1, a + b))
            s = [f"{n1} {verb_poss} {F(a)} {it}, while {n2} {verb_poss} {F(b)} {it}.", f"Together they gave away {F(e)} {it}.", f"How many {it} remain?"]
            p_ops = [(",", 1, (OP_MUL, 0, REG_CONST_1, 8)), (".", 2, (OP_MUL, 1, REG_CONST_1, 9))]
            end_ops = [(OP_ADD, 8, 9, 10), (OP_SUB, 10, 2, 10)]
        elif sub == "3p_sum_sub":
            a, b, c = max(2, _w_int(2)), max(2, _w_int(2)), max(2, _w_int(2))
            e = int(rng.integers(1, a + b + c))
            s = [f"{n1} {verb_poss} {F(a)} {it}, {n2} {verb_poss} {F(b)} {it}, and {n3} {verb_poss} {F(c)} {it}.", f"Together they gave away {F(e)} {it}.", f"How many {it} remain?"]
            p_ops = [(",", 2, (OP_ADD, 0, 1, 8)), (".", 3, (OP_ADD, 8, 2, 10))]
            end_ops = [(OP_SUB, 10, 3, 10)]
        elif sub == "3p_rel_c":
            a, b, c = _w_int(3), _w_int(3), _w_int(3)
            p_ops = [(".", 2, (OP_ADD, 0, 1, 1)), (".", 3, (OP_ADD, 1, 2, 2))]
            if rng.random() < 0.55:
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} more {it} than {n1}.", f"{n3} {verb_poss} {F(c)} more {it} than {n2}.", f"How many {it} does {n3} have?"]
                end_ops = [(OP_MUL, 2, REG_CONST_1, 8)]
            else:
                s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} more {it} than {n1}.", f"{n3} {verb_poss} {F(c)} more {it} than {n2}.", f"How many {it} do {n1} and {n3} have combined?"]
                end_ops = [(OP_ADD, 0, 2, 8)]
        elif sub == "3p_mix_sum":
            a, b, c = _w_int(3), _w_int(3), _w_int(3)
            s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} more {it} than {n1}.", f"{n3} {verb_poss} {F(c)} {it}.", f"How many {it} do all three friends have together?"]
            p_ops = [(".", 2, (OP_ADD, 0, 1, 1))]
            end_ops = [(OP_ADD, 0, 1, 8), (OP_ADD, 8, 2, 8)]
        else:
            a, b, c = _w_int(3), _w_int(3), _w_int(3)
            s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} {it}.", f"{n3} {verb_poss} {F(c)} {it}.", f"How many {it} do all three friends have together?"]
            end_ops = [(OP_ADD, 0, 1, 8), (OP_ADD, 8, 2, 8)]

        q, _ = _maybe_num_distractor(rng, s)
        pr, op_spans, is_think, ends_nl = _wrap_word_prompt(q, rng, allow_freeform=True)
        if not is_think and len(end_ops) == 1 and rng.random() < 0.85:
            nl_p = "" if ends_nl else "\n"
            if sub in ("cmp_sum", "cmp_mul") and rng.random() < 0.55 and ends_nl:
                # Re-entrant MULTI-READOUT explanation! e.g. "Lina has 26 teacups, so together they have 44 teacups."
                conv_segs = [
                    (f"{n2} has", (OP_MUL, 1, REG_CONST_1, 9)),
                    (f" {it}, so together they have", end_ops[0]),
                    (f" {it}.", None),
                ]
            elif not ends_nl and rng.random() < 0.40:
                lead_u = str(rng.choice([" Together they have", " That would be", " The total is", " It's"]))
                tail_u = f" {it}." if "have" in lead_u else "."
                conv_segs = [(lead_u, end_ops[0]), (tail_u, None)]
                p_lead = True
            else:
                lead_c = str(rng.choice(["Together they have", "They have", "That would be", f"{n2} has" if sub == "cmp_b" else "The total is"]))
                tail_c = f" {it} together." if lead_c == "They have" else f" {it}."
                conv_segs = [(f"{nl_p}{lead_c}", end_ops[0]), (tail_c, None)]
        return compile_nalu_reg_example(
            tok, pr, end_ops, prompt_ops=p_ops, operand_spans=op_spans,
            conv_segments=conv_segs, prompt_lead_in=p_lead, completion_newline=(not ends_nl and conv_segs is None),
        ), pr, f"wordA_{sub}"

    # C. Pool-A Applied Whole-Math (26%)
    sub = str(rng.choice(
        ["pct_of", "pct_chg", "pct_qty", "unit_rate", "split_take", "dist_speed", "avg_par", "geom", "geom_cost", "profit"],
        p=[0.09, 0.10, 0.11, 0.11, 0.11, 0.09, 0.12, 0.09, 0.10, 0.08],
    ))
    num_mode = "digit" if rng.random() < 0.78 else ("word" if rng.random() < 0.6 else "mixed")
    F = lambda v: _fmt_op(v, rng, num_mode)

    if sub == "pct_of":
        pct = int(rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80]))
        base = int(rng.integers(2, 45 if num_mode != "digit" else 150)) * 20
        q, _ = _maybe_num_distractor(rng, [f"A collection has {F(base)} {it}.", f"What is {F(pct)}% of {base} {it}?"], prob=0.05)
        end_ops = [(OP_MUL, 0, 1, 8), (OP_DIV, 8, REG_CONST_100, 8)]
    elif sub == "pct_chg":
        pct = int(rng.choice([5, 10, 15, 20, 25, 30, 40, 50]))
        price = int(rng.integers(2, 45 if num_mode != "digit" else 120)) * 20
        if rng.random() < 0.55:
            q, _ = _maybe_num_distractor(rng, [f"One {cont_sg} costs {F(price)} dollars.", f"After a {F(pct)}% discount, what is the sale price?"])
            end_ops = [(OP_SUB, REG_CONST_100, 1, 8), (OP_MUL, 0, 8, 8), (OP_DIV, 8, REG_CONST_100, 8)]
        else:
            q, _ = _maybe_num_distractor(rng, [f"One {cont_sg} costs {F(price)} dollars.", f"The price increases by {F(pct)}%. What is the new price?"])
            end_ops = [(OP_ADD, REG_CONST_100, 1, 8), (OP_MUL, 0, 8, 8), (OP_DIV, 8, REG_CONST_100, 8)]
    elif sub == "pct_qty":
        pct = int(rng.choice([10, 15, 20, 25, 30, 50]))
        price = int(rng.integers(3, 45 if num_mode != "digit" else 60)) * 20
        qty = int(rng.integers(2, 12))
        q, _ = _maybe_num_distractor(rng, [f"Each {cont_sg} of {it} costs {F(price)} dollars.", f"After a {F(pct)}% discount, how much do {F(qty)} {cont_pl} cost?"])
        end_ops = [(OP_SUB, REG_CONST_100, 1, 8), (OP_MUL, 0, 8, 8), (OP_DIV, 8, REG_CONST_100, 8), (OP_MUL, 8, 2, 9)]
    elif sub == "unit_rate":
        unit, n_a, n_b = int(rng.integers(3, 50)), int(rng.integers(2, 15)), int(rng.integers(2, 20))
        q, _ = _maybe_num_distractor(rng, [f"{F(n_a)} {cont_pl} cost {F(unit * n_a)} dollars.", f"At the same rate, how much do {F(n_b)} {cont_pl} cost?"])
        end_ops = [(OP_DIV, 1, 0, 8), (OP_MUL, 8, 2, 9)]
    elif sub == "split_take":
        groups, per = int(rng.integers(5, 16)), int(rng.integers(10, 60))
        rem_g = int(rng.integers(1, groups - 1))
        v = str(rng.choice(["gives away", "sells", "uses"]))
        q, _ = _maybe_num_distractor(rng, [f"{n1} splits {F(groups * per)} {it} equally into {F(groups)} {cont_pl}, then {v} {F(rem_g)} full {cont_pl}.", f"How many {it} remain?"])
        end_ops = [(OP_DIV, 0, 1, 8), (OP_SUB, 1, 2, 9), (OP_MUL, 9, 8, 10)]
    elif sub == "dist_speed":
        spd, hrs = int(rng.integers(15, 90)), int(rng.integers(2, 15))
        if rng.random() < 0.6:
            q, _ = _maybe_num_distractor(rng, [f"{n1} rides a bike at {F(spd)} miles per hour for {F(hrs)} hours.", f"How many miles does {n1} travel?"])
            end_ops = [(OP_MUL, 0, 1, 8)]
        else:
            q, _ = _maybe_num_distractor(rng, [f"{n1} travels {F(spd * hrs)} miles in {F(hrs)} hours.", f"What is {n1}'s average speed in miles per hour?"])
            end_ops = [(OP_DIV, 0, 1, 8)]
    elif sub == "avg_par":
        a, b, c = _rand_int(rng, 2, 2), _rand_int(rng, 2, 2), _rand_int(rng, 2, 2)
        rem = (a + b + c) % 3
        if rem:
            c += 3 - rem
        if rng.random() < 0.65:
            s = [f"{n1} {verb_poss} {F(a)} {it}.", f"{n2} {verb_poss} {F(b)} {it}.", f"{n3} {verb_poss} {F(c)} {it}.", f"What is the average number of {it} per friend?"]
            q, _ = _maybe_num_distractor(rng, s)
        else:
            q, _ = _maybe_num_distractor(rng, [f"{n1} scored {F(a)}, {F(b)}, and {F(c)} points in 3 games.", "What is the average score?"], prob=0.05)
        end_ops = [(OP_ADD, 0, 1, 8), (OP_ADD, 8, 2, 8), (OP_DIV, 8, REG_CONST_3, 9)]
    elif sub == "geom":
        w, h = int(rng.integers(3, 80)), int(rng.integers(3, 80))
        gkind = str(rng.choice(["rect_area", "rect_perim", "tri_area"]))
        if gkind == "rect_area":
            q, _ = _maybe_num_distractor(rng, [f"A rectangular room is {F(w)} meters wide and {F(h)} meters long.", "What is the area of the room in square meters?"])
            end_ops = [(OP_MUL, 0, 1, 8)]
        elif gkind == "rect_perim":
            q, _ = _maybe_num_distractor(rng, [f"A rectangular garden is {F(w)} meters wide and {F(h)} meters long.", "What is the perimeter of the garden in meters?"])
            end_ops = [(OP_ADD, 0, 1, 8), (OP_MUL, 8, REG_CONST_2, 9)]
        else:
            if (w * h) % 2 == 1:
                w += 1
            q, _ = _maybe_num_distractor(rng, [f"A triangle has a base of {F(w)} units and a height of {F(h)} units.", "What is the area of the triangle?"])
            end_ops = [(OP_MUL, 0, 1, 8), (OP_DIV, 8, REG_CONST_2, 9)]
    elif sub == "geom_cost":
        w, h, cost = int(rng.integers(4, 30)), int(rng.integers(4, 30)), int(rng.integers(3, 25))
        q, _ = _maybe_num_distractor(rng, [f"{n1} paints a rectangular wall that is {F(w)} meters wide and {F(h)} meters long.", f"Paint costs {F(cost)} dollars per square meter. What is the total paint cost?"])
        end_ops = [(OP_MUL, 0, 1, 8), (OP_MUL, 8, 2, 9)]
    else:
        buy, margin, qty = int(rng.integers(5, 60)), int(rng.integers(2, 40)), int(rng.integers(3, 40))
        q, _ = _maybe_num_distractor(rng, [f"{n1} bought {F(qty)} {cont_pl} for {F(buy)} dollars each and sold each for {F(buy + margin)} dollars.", f"What was {n1}'s total profit in dollars?"])
        end_ops = [(OP_SUB, 2, 1, 8), (OP_MUL, 8, 0, 9)]

    pr, op_spans, is_think, ends_nl = _wrap_word_prompt(q, rng, allow_freeform=(num_mode != "digit"))
    return compile_nalu_reg_example(
        tok, pr, end_ops, prompt_ops=p_ops, operand_spans=op_spans, completion_newline=(not ends_nl),
    ), pr, f"wordA_{sub}"


def sample_nalu_train_example(tok: StoryBPETokenizer, rng: np.random.Generator) -> tuple[dict[str, Any], str, str]:
    r = float(rng.random())
    if r < 0.23:
        return _gen_math_stack(tok, rng)
    if r < 0.45:
        return _gen_worded_math_stack(tok, rng)
    if r < 0.60:
        return _gen_algebra_v2(tok, rng)
    return _gen_pool_a_word_v4(tok, rng)


# ---------------------------------------------------------------------------
# 4. Held-Out OOD Eval Suites: `WordedMath-OOD 150` + `ConvMath-OOD 100`
# ---------------------------------------------------------------------------

def sample_worded_math_ood_suite(seed: int = 2027) -> dict[str, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    suite: dict[str, list[dict[str, Any]]] = {
        "wmo_basic_and_freeform": [],
        "wmo_multiscale_big": [],
        "wmo_pemdas_chains": [],
        "wmo_poolB_worded": [],
        "wmo_mixed_word_digit": [],
    }
    fixed_basic = [
        ("two plus two\n", "4"),
        ("What is two plus two?\n", "4"),
        ("What is twelve times five?\n", "60"),
        ("How much is twenty five plus seventeen?\n", "42"),
        ("Compute forty-eight divided by six.\n", "8"),
        ("Tell me sixty eight plus fourteen.\n", "82"),
        ("Evaluate eighty six minus eighteen.\n", "68"),
        ("How much is sixteen times nineteen?\n", "304"),
    ]
    for p, a in fixed_basic:
        suite["wmo_basic_and_freeform"].append({"prompt": p, "answer": a})
    unseen_wraps = [
        lambda e: f"How much is {e}?\n",
        lambda e: f"Compute {e}.\n",
        lambda e: f"Tell me {e}.\n",
        lambda e: f"Evaluate {e}.\n",
        lambda e: f"{e}\n",
    ]
    while len(suite["wmo_basic_and_freeform"]) < 30:
        op = str(rng.choice(["+", "-", "*", "/"], p=[0.30, 0.25, 0.30, 0.15]))
        if op == "/":
            b = int(rng.integers(2, 25))
            a = int(rng.integers(2, 40)) * b
            ans = a // b
        elif op == "*":
            a, b = int(rng.integers(6, 99)), int(rng.integers(3, 40))
            ans = a * b
        elif op == "+":
            a, b = int(rng.integers(10, 999)), int(rng.integers(10, 999))
            ans = a + b
        else:
            a, b = int(rng.integers(10, 999)), int(rng.integers(10, 999))
            ans = a - b
        expr = f"{int_to_words(a, rng)} {_op_word_str(op, rng)} {int_to_words(b, rng)}"
        suite["wmo_basic_and_freeform"].append({"prompt": unseen_wraps[int(rng.integers(0, len(unseen_wraps)))](expr), "answer": str(ans)})

    for idx in range(30):
        if idx < 18:
            a = int(rng.integers(101, 999)) * 1000 + int(rng.integers(101, 999))
            if idx < 12:
                b = int(rng.integers(101, 999)) * 1000 + int(rng.integers(101, 999))
                op = "+" if idx % 2 == 0 else "-"
                ans = a + b if op == "+" else a - b
            else:
                b, op = int(rng.integers(102, 499)), "*"
                ans = a * b
        else:
            a = int(rng.integers(2, 85)) * 1_000_000 + int(rng.integers(101, 999)) * 1000 + int(rng.integers(11, 999))
            b = int(rng.integers(1, 50)) * 1_000_000 + int(rng.integers(101, 999)) * 1000 + int(rng.integers(11, 999))
            op = "+" if idx % 2 == 0 else "-"
            ans = a + b if op == "+" else a - b
        expr = f"{int_to_words(a, rng)} {_op_word_str(op, rng)} {int_to_words(b, rng)}"
        suite["wmo_multiscale_big"].append({"prompt": f"What is {expr}?\n" if idx % 2 == 0 else f"Compute {expr}.\n", "answer": str(ans)})

    for idx in range(30):
        n_ops = int(rng.choice([3, 4, 5]))
        ops = [str(rng.choice(["+", "-", "*"], p=[0.35, 0.35, 0.30])) for _ in range(n_ops)]
        if "*" not in ops:
            ops[int(rng.integers(0, n_ops))] = "*"
        nums = [int(rng.integers(3, 95)) for _ in range(n_ops + 1)]
        for k, op in enumerate(ops):
            if op == "*":
                nums[k], nums[k + 1] = int(rng.integers(3, 35)), int(rng.integers(2, 25))
        ans = int(eval(format_expr(nums, ops)))
        parts = [int_to_words(nums[0], rng)]
        for op, nv in zip(ops, nums[1:]):
            parts.extend([_op_word_str(op, rng), int_to_words(nv, rng)])
        w_expr = " ".join(parts)
        suite["wmo_pemdas_chains"].append({"prompt": f"What is {w_expr}?\n" if idx % 2 == 0 else f"{w_expr}\n", "answer": str(ans)})

    suite["wmo_poolB_worded"].append({
        "prompt": "Problem: Dante owns eighteen teacups. Lina owns eight more than Dante. How many teacups do they have together?\n",
        "answer": "44",
    })
    suite["wmo_poolB_worded"].append({
        "prompt": "Problem: Zara has three lanterns and buys five more. How many lanterns does Zara have?\n",
        "answer": "8",
    })
    pool_b_cont = [("trays", "tray"), ("shelves", "shelf")]
    while len(suite["wmo_poolB_worded"]) < 30:
        idx = len(suite["wmo_poolB_worded"])
        p1, p2 = [str(x) for x in rng.choice(NAMES_OOD, size=2, replace=False)]
        item = str(rng.choice(ITEMS_OOD))
        cpl, csg = pool_b_cont[idx % 2]
        dist = str(rng.choice(DISTRACTORS_OOD))
        kind = idx % 5
        if kind == 0:
            a, b = int(rng.integers(12, 600)), int(rng.integers(12, 400))
            pr, ans = f"Problem: {p1} owns {int_to_words(a, rng)} {item} and acquires {int_to_words(b, rng)} more. How many {item} does {p1} have?\n", a + b
        elif kind == 1:
            a = int(rng.integers(50, 900))
            b = int(rng.integers(10, a - 1))
            pr, ans = f"{p1} owns {int_to_words(a, rng)} {item} and donated {int_to_words(b, rng)}. How many {item} remain?\n", a - b
        elif kind == 2:
            a, b = int(rng.integers(15, 400)), int(rng.integers(8, 250))
            pr, ans = f"Question: {p1} owns {int_to_words(a, rng)} {item}. {dist} {p2} owns {int_to_words(b, rng)} more {item} than {p1}. How many {item} do both friends have together?\nThink:\n", a + (a + b)
        elif kind == 3:
            k, each = int(rng.integers(3, 18)), int(rng.integers(11, 95))
            pr, ans = f"Problem: {p1} arranged {int_to_words(k, rng)} {cpl} with {int_to_words(each, rng)} {item} in each {csg}. How many {item} in total?\n", k * each
        else:
            k, each = int(rng.integers(3, 14)), int(rng.integers(12, 85))
            lost = int(rng.integers(5, k * each - 1))
            pr, ans = f"Question: {p1} owns {int_to_words(k, rng)} {cpl} with {int_to_words(each, rng)} {item} each. {dist} Then {p1} donated {int_to_words(lost, rng)} {item}. How many {item} remain?\nThink:\n", k * each - lost
        suite["wmo_poolB_worded"].append({"prompt": pr, "answer": str(ans)})

    for idx in range(30):
        if idx < 18:
            op1, op2 = str(rng.choice(["+", "-", "*"])), str(rng.choice(["+", "-", "*"]))
            a = int(rng.integers(12, 800)) if op1 != "*" else int(rng.integers(6, 55))
            b = int(rng.integers(3, 40)) if (op1 == "*" or op2 == "*") else int(rng.integers(15, 900))
            c = int(rng.integers(3, 40)) if op2 == "*" else int(rng.integers(15, 900))
            ans = int(eval(f"{a} {op1} {b} {op2} {c}"))
            sa, sb, sc = (int_to_words(a, rng), str(b), int_to_words(c, rng)) if idx % 2 == 0 else (str(a), int_to_words(b, rng), int_to_words(c, rng))
            expr = f"{sa} {_op_word_str(op1, rng, allow_sym=True)} {sb} {_op_word_str(op2, rng, allow_sym=True)} {sc}"
            pr = f"How much is {expr}?\n" if idx % 2 == 0 else f"Compute {expr}.\n"
        else:
            p1, p2 = [str(x) for x in rng.choice(NAMES_OOD, size=2, replace=False)]
            item = str(rng.choice(ITEMS_OOD))
            if idx % 2 == 0:
                a, b = int(rng.integers(15, 500)), int(rng.integers(6, 180))
                pr, ans = f"Problem: {p1} owns {a} {item}. {p2} owns {int_to_words(b, rng)} more {item} than {p1}. How many {item} do they have together?\n", a + (a + b)
            else:
                k, each = int(rng.integers(4, 16)), int(rng.integers(15, 120))
                lost = int(rng.integers(5, k * each - 1))
                pr, ans = f"Problem: {p1} owns {int_to_words(k, rng)} trays with {each} {item} each. Then {p1} donated {int_to_words(lost, rng)} {item}. How many {item} remain?\n", k * each - lost
        suite["wmo_mixed_word_digit"].append({"prompt": pr, "answer": str(ans)})

    return suite


def sample_conv_math_ood_suite(seed: int = 2028) -> dict[str, list[dict[str, Any]]]:
    """
    100 strictly held-out Conversational Mid-Sentence & Multi-Readout Math OOD tests:
      1. `conv_freeform_reply` (30): bare & natural questions -> expects exact answer in natural prose!
      2. `conv_prefix_continue` (35): user-provided conversational prefixes (incl. STRICTLY UNSEEN lead-ins:
         "So that makes", "That comes to", "Which equals", "Altogether, that is", "That leaves us with"!).
      3. `conv_poolB_sentence` (35): strictly Pool-B names/items/worded numbers -> natural full sentences!
    """
    rng = np.random.default_rng(seed)
    suite: dict[str, list[dict[str, Any]]] = {
        "conv_freeform_reply": [],
        "conv_prefix_continue": [],
        "conv_poolB_sentence": [],
    }

    # 1) Freeform natural questions (30)
    fixed_ff = [
        ("two plus two\n", "4"),
        ("What is three plus three?\n", "6"),
        ("What is twelve times five?\n", "60"),
        ("What is 145 * 23 + 87?\n", str(145 * 23 + 87)),
        ("What is seven hundred eighty four thousand two hundred nineteen times three hundred six?\n", str(784219 * 306)),
    ]
    for p, a in fixed_ff:
        suite["conv_freeform_reply"].append({"prompt": p, "answer": a})
    while len(suite["conv_freeform_reply"]) < 30:
        idx = len(suite["conv_freeform_reply"])
        if idx % 3 == 0:
            a, b = int(rng.integers(12, 999)), int(rng.integers(12, 999))
            op = str(rng.choice(["+", "-", "*"]))
            if op == "*":
                a, b = int(rng.integers(6, 95)), int(rng.integers(3, 45))
            ans = a + b if op == "+" else (a - b if op == "-" else a * b)
            pr = f"What is {int_to_words(a, rng)} {_op_word_str(op, rng)} {int_to_words(b, rng)}?\n"
        elif idx % 3 == 1:
            a, b, c = int(rng.integers(5, 80)), int(rng.integers(3, 30)), int(rng.integers(5, 80))
            ans = a + b * c
            pr = f"What is {a} + {b} * {c}?\n"
        else:
            a = int(rng.integers(101, 900)) * 1000 + int(rng.integers(101, 900))
            b = int(rng.integers(101, 900)) * 1000 + int(rng.integers(101, 900))
            ans = a + b
            pr = f"What is {int_to_words(a, rng)} plus {int_to_words(b, rng)}?\n"
        suite["conv_freeform_reply"].append({"prompt": pr, "answer": str(ans)})

    # 2) User-prefixed mid-sentence continuations (20 seen-style + 15 STRICTLY UNSEEN lead-ins!) (35)
    fixed_pref = [
        ("What is two plus two? That would be", "4"),
        ("What is three plus three? It is", "6"),
        ("What is twelve times five? The answer is", "60"),
        ("What is twenty five plus seventeen? So that makes", "42"),
        ("What is 84 times 19? Which equals", str(84 * 19)),
        ("What is four hundred and twenty minus ninety five? That comes to", "325"),
    ]
    for p, a in fixed_pref:
        suite["conv_prefix_continue"].append({"prompt": p, "answer": a})
    unseen_leads = ["So that makes", "That comes to", "Which equals", "Altogether, that is", "That leaves us with"]
    seen_leads = ["That would be", "It's", "It is", "The answer is", "That equals", "You get"]
    while len(suite["conv_prefix_continue"]) < 35:
        idx = len(suite["conv_prefix_continue"])
        op = str(rng.choice(["+", "-", "*"]))
        if op == "*":
            a, b = int(rng.integers(4, 85)), int(rng.integers(3, 40))
            ans = a * b
        else:
            a, b = int(rng.integers(10, 950)), int(rng.integers(10, 950))
            ans = a + b if op == "+" else a - b
        expr = f"{int_to_words(a, rng)} {_op_word_str(op, rng)} {int_to_words(b, rng)}" if idx % 2 == 0 else f"{a} {op} {b}"
        lead = unseen_leads[idx % len(unseen_leads)] if idx < 21 else seen_leads[idx % len(seen_leads)]
        suite["conv_prefix_continue"].append({"prompt": f"What is {expr}? {lead}", "answer": str(ans)})

    # 3) Strictly Pool-B Natural Full-Sentence Word Problems (incl. 2-person multi-readout!) (35)
    suite["conv_poolB_sentence"].append({
        "prompt": "Problem: Zara has three lanterns and buys five more. So Zara has",
        "answer": "8",
    })
    suite["conv_poolB_sentence"].append({
        "prompt": "Problem: Dante owns eighteen teacups. Lina owns eight more than Dante. How many teacups do they have together?\n",
        "answer": "44",
    })
    while len(suite["conv_poolB_sentence"]) < 35:
        idx = len(suite["conv_poolB_sentence"])
        p1, p2 = [str(x) for x in rng.choice(NAMES_OOD, size=2, replace=False)]
        item = str(rng.choice(ITEMS_OOD))
        kind = idx % 4
        if kind == 0:
            a, b = int(rng.integers(5, 400)), int(rng.integers(5, 300))
            sa, sb = (int_to_words(a, rng), int_to_words(b, rng)) if idx % 2 == 0 else (str(a), str(b))
            pr, ans = f"Problem: {p1} owns {sa} {item} and buys {sb} more. How many {item} does {p1} have?\n", a + b
        elif kind == 1:
            a = int(rng.integers(30, 500))
            b = int(rng.integers(5, a - 1))
            pr, ans = f"{p1} owns {int_to_words(a, rng)} {item} and gave away {int_to_words(b, rng)}. How many {item} are left?\n", a - b
        elif kind == 2:
            a, b = int(rng.integers(12, 300)), int(rng.integers(5, 180))
            pr, ans = f"Problem: {p1} owns {int_to_words(a, rng)} {item}. {p2} owns {int_to_words(b, rng)} more {item} than {p1}. How many {item} do they have together?\n", a + (a + b)
        else:
            a, b = int(rng.integers(5, 250)), int(rng.integers(5, 250))
            pr, ans = f"{p1} has {int_to_words(a, rng)} {item} and finds {int_to_words(b, rng)} more. So {p1} has", a + b
        suite["conv_poolB_sentence"].append({"prompt": pr, "answer": str(ans)})

    return suite


def verify_nalu_data(tok: StoryBPETokenizer, n_samples: int = 600) -> None:
    """Assert 0 leakage AND 0.00e+00 match between precomputed arrays & LIVE Layer-5 `CalcExpert`!"""
    rng = np.random.default_rng(0)
    ce = CalcExpert(d_model=64, n_digits=24).eval()
    pool_b_banned = (
        NAMES_OOD + ITEMS_OOD + DISTRACTORS_OOD
        + ["shelves", "shelf", "trays", "tray", "delivered", "additional", "arrived",
           "wagon", "holding", "arranged", "donated", "broke", "crafted", "owns",
           "belongs", "attic", "counted", "gifted", "saved", "vault", "deck", "flooring",
           "Compute ", "Tell me ", "Evaluate ", "How much is ",
           "So that makes", "That comes to", "Which equals", "Altogether, that is", "That leaves us with"]
    )

    multi_readout_seen = 0
    conv_seen = 0

    for _ in range(n_samples):
        ex, pr, cat = sample_nalu_train_example(tok, rng)
        st = ce.init_state(1, torch.device("cpu"))
        ids = ex["ids"]
        readout_strings: list[str] = []
        cur_read_toks: list[int] | None = None

        for t in range(len(ids)):
            live_cb = ce._extract_ctx(st)[0].numpy()
            assert np.allclose(live_cb, ex["ctx_before"][t], atol=1e-6), f"ctx_before mismatch at {t} ({cat}: {pr!r})"
            m = ex["mode"][t]
            if m != MODE_NOP:
                st, sym = ce._apply_micro_ops(
                    st,
                    torch.tensor([m]),
                    torch.tensor([max(0, ex["digit"][t])]),
                    torch.tensor([max(0, ex["op"][t])]),
                    torch.tensor([max(0, ex["src1"][t])]),
                    torch.tensor([max(0, ex["src2"][t])]),
                    torch.tensor([max(0, ex["dst"][t])]),
                    torch.tensor([max(0, ex["sop"][t])]),
                    torch.tensor([max(0, ex["wop"][t])]),
                )
                assert np.allclose(sym[0].numpy(), ex["read_sym"][t], atol=1e-6), f"read_sym mismatch at {t} ({pr!r})"
                is_trig = (m == MODE_EXEC_READ) or (m == MODE_STACK_OP and ex["sop"][t] == SOP_FLUSH_READ)
                sp_tid, neg_tid, dig_map = _get_readout_tids(tok)
                if is_trig:
                    s_idx = int(sym[0].argmax().item())
                    exp_tid = sp_tid if s_idx == SYM_POS_SPACE else neg_tid
                    assert ids[t + 1] == exp_tid, f"Sign mismatch at {t}: {exp_tid} vs {ids[t+1]} ({pr!r})"
                    cur_read_toks = [exp_tid]
                elif m == MODE_READ_NEXT:
                    s_idx = int(sym[0].argmax().item())
                    if s_idx < 10:
                        exp_tid = dig_map[s_idx]
                        assert ids[t + 1] == exp_tid, f"Digit mismatch at {t}: {exp_tid} vs {ids[t+1]} ({pr!r})"
                        assert cur_read_toks is not None
                        cur_read_toks.append(exp_tid)
                    else:
                        assert s_idx == SYM_DONE
                        assert cur_read_toks is not None
                        readout_strings.append(tok.decode(cur_read_toks).strip())
                        cur_read_toks = None
            else:
                assert np.allclose(ex["read_sym"][t], 0.0, atol=1e-6)
            live_ca = ce._extract_ctx(st)[0].numpy()
            assert np.allclose(live_ca, ex["ctx_after"][t], atol=1e-6), f"ctx_after mismatch at {t} ({cat}: {pr!r})"

        assert readout_strings and readout_strings[-1] == ex["ans"], f"Readout mismatch {readout_strings} vs {ex['ans']} ({cat}: {pr!r})"
        if len(readout_strings) >= 2:
            multi_readout_seen += 1
        full_txt = tok.decode(ids)
        if "Answer:" not in full_txt:
            conv_seen += 1

        if cat.startswith("math_") and pr.startswith("Math:"):
            expr = pr.splitlines()[0].split("Math:", 1)[1].strip()
            for ns in re.findall(r"\d+", expr):
                assert len(ns) <= 5
            ops_in = [t for t in expr.replace("(", " ").replace(")", " ").split() if t in ("+", "-", "*", "/", "%")]
            assert len(ops_in) <= 4 and ops_in.count("*") <= 2 and "((" not in expr
            if "/" not in expr and "%" not in expr:
                assert int(eval(expr)) == int(ex["ans"])
        elif cat.startswith("wmath_"):
            low = pr.lower().splitlines()[0]
            op_split = re.split(r"\b(?:plus|added to|minus|subtract|take away|times|multiplied by|divided by|modulo|mod)\b|[+\-*/%()]", low)
            for chunk in op_split:
                assert not ("hundred" in chunk and "thousand" in chunk), f"Multi-scale leak: {pr!r}"
                assert not ("million" in chunk and "thousand" in chunk), f"Multi-scale leak: {pr!r}"
            for bad in ("compute ", "tell me ", "evaluate ", "how much is "):
                assert bad not in low, f"OOD wrapper leak: {pr!r}"
        elif cat.startswith("alg_"):
            eq = pr.splitlines()[0].split("Solve:", 1)[1].strip()
            lhs, rhs = eq.split("=")
            assert abs(eval(lhs.replace("x", f"({ex['ans']})")) - eval(rhs.replace("x", f"({ex['ans']})"))) < 1e-6
        else:
            for bad in pool_b_banned:
                assert bad not in full_txt, f"Leaked Pool-B/OOD token '{bad}' in: {full_txt!r}"

    s1 = sample_ood_eval_suite(2026)
    s2 = sample_hard_ood_suite(9090)
    s3 = sample_whole_math_ood_suite(31415)
    s4 = sample_worded_math_ood_suite(2027)
    s5 = sample_conv_math_ood_suite(2028)
    tot = sum(len(v) for s in (s1, s2, s3, s4, s5) for v in s.values())
    print(
        f"Verified {n_samples} Frontier-Clean CalcExpert-V4 traces "
        f"(0 leakage, 0.00e+00 live ALU parity, conv={conv_seen}, multi_readout={multi_readout_seen}) + {tot} eval tests: PASS!"
    )


if __name__ == "__main__":
    from pathlib import Path
    ck = torch.load("results_pure_frontier/checkpoints/flagship_titans_ttt_30m_fp16.pt", map_location="cpu", weights_only=False)
    tok = StoryBPETokenizer.train_or_load(Path("data/tinystories/train_150mb.txt"), Path(ck["tokenizer_path"]), vocab_size=ck["model_kwargs"]["vocab_size"])
    verify_nalu_data(tok, n_samples=600)
