"""
Dice Identity + Metacognitive Self-Normalizing `SOP_CLEAR` Math + Multi-Turn Follow-Up Data Module.

Permanent pretraining & distillation data module enabling:
  1. Native "Dice" assistant identity (both ChatML and ### Instruction formats, single- & multi-turn).
  2. Metacognitive Self-Normalizing `CalcExpert` traces using `SOP_CLEAR`:
       - Messy human shorthand (`25*25k`, `12k+8k`, `3m/4`, `5 grand * 14`)
       - Percentages (`15% of 400`, `25% of 840`)
       - Powers (`17 squared`, `12^3`, `9 cubed`)
       - Currency & commas (`$1,250 * 48`, `12,500 + 3,750`)
       - Units & time (`7 hours in seconds`, `3 dozen * 14`, `5 days in hours`, `4 feet in inches`)
       - Operator slang (`25x25000`, `120 ÷ 8`)
     The language model itself explains the conversion in natural English, fires `SOP_CLEAR` to wipe
     any messy/partial causal user stack, writes the clean canonical expression (`25 * 25000 =`), and
     triggers `CalcExpert` (`SOP_FLUSH_READ`) for exact 24-digit weight-space execution!
  3. Multi-Turn Follow-Up Wrapper (`prepend_multiturn_context`):
     Prepends 1-2 realistic non-math dialogue turns BEFORE a math/VM turn with ZERO `<|endoftext|>`
     reset so `CalcRouter` / `VMRouter` stay 100% accurate on Turn 2, Turn 3, Turn 10+!
  4. iOS Smart Curly Quotes (`’` U+2019) & natural conversational follow-up prefixes (`What’s`,
     `What about`, `How about`, `And`, `Now what’s`).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

from typing import Any

import numpy as np
import torch

from data_utils.math_neural_alu_data import (
    _build_ctx_and_sym_arrays,
    compile_nalu_stack_example,
)
from models.neural_alu import (
    CalcExpert,
    MODE_NOP,
    MODE_STACK_DIG_NEW,
    MODE_STACK_DIG_SAME,
    MODE_STACK_OP,
    NUM_READ_SYMS,
    SOP_ADD,
    SOP_CLEAR,
    SOP_DIV,
    SOP_FLUSH_READ,
    SOP_MUL,
    SOP_SUB,
    reg_tensors_to_int,
)

IM_START_ID = 1
IM_END_ID = 2


def get_chatml_special_ids(tok: Any) -> tuple[int, int]:
    """Return `(im_start_id, im_end_id)` dynamically for SmolLM2 (1, 2) or Qwen2.5 (151644, 151645)."""
    inner = getattr(tok, "tok", tok)
    t2i = getattr(inner, "token_to_id", None)
    if callable(t2i):
        s_id = t2i("<|im_start|>")
        e_id = t2i("<|im_end|>")
        if s_id is not None and e_id is not None:
            return int(s_id), int(e_id)
    return IM_START_ID, IM_END_ID

# ---------------------------------------------------------------------------
# 1. Native "Dice" Identity Dialogues (Single-Turn & Multi-Turn, Zero Slop!)
# ---------------------------------------------------------------------------

DICE_IDENTITY_TURNS: list[list[tuple[str, str]]] = [
    [("Who are you?", "I'm Dice, an AI assistant built on a 100% pure RNN architecture with constant O(1) memory and a built-in exact calculator. How can I help you today?")],
    [("Who are you ?", "I'm Dice! I'm a pure RNN assistant with zero attention layers and a built-in exact calculator. What's on your mind?")],
    [("who are u", "I'm Dice, your pure-RNN AI assistant. Ask me anything or throw some big math my way!")],
    [("What's your name?", "My name is Dice! How can I help you today?")],
    [("What\u2019s your name?", "My name is Dice! Nice to meet you.")],
    [("What\u2019s your name baby", "Haha, my name is Dice! What can I help you with today?")],
    [("whats your name", "I'm Dice! What's up?")],
    [("yo what's your name", "Yo! I'm Dice. What do you need help with?")],
    [("Introduce yourself", "Hey, I'm Dice! I'm an AI assistant running on a pure recurrent neural network with constant O(1) memory and an exact built-in math expert.")],
    [("Tell me about yourself", "I'm Dice, a lightweight pure-RNN assistant. Unlike transformers, I use zero attention and zero KV cache, plus I have an exact calculator built right into my weights.")],
    [("What can you do?", "I'm Dice! I can chat, explain concepts, brainstorm ideas, help with questions, and run exact multi-digit math using my built-in calculator. What would you like to try?")],
    [("What can you do ?", "I can answer questions, explain topics simply, chat with you, and solve exact arithmetic using my built-in math expert. Give me something to work on!")],
    [("Are you Alex?", "Nope, I'm Dice! Not Alex. How can I help you?")],
    [("Are you ChatGPT?", "No, I'm Dice — a custom pure-RNN AI assistant with zero attention layers and constant O(1) state.")],
    [("Are you a transformer?", "Nope! I'm Dice, and I run on a 100% pure recurrent neural network — zero attention, zero KV cache, just constant O(1) memory.")],
    [("How do you work?", "I'm Dice, a pure dense RNN! I compress our whole conversation into a fixed-size recurrent state instead of a growing KV cache, and I have a weight-space calculator expert inside my layers for exact math.")],
    [("hi", "Hey! I'm Dice. How can I help you today?")],
    [("hey dice", "Hey! What's going on? How can I help?")],
    [("yo dice", "Yo! What's up? Ready whenever you are.")],
    [("I'm getting help from you bruh", "Haha fair point, I got you! I'm Dice — hit me with whatever you need.")],
    [("I\u2019m getting help from you bruh", "Haha my bad, I got you! Tell me what you need and I'll handle it.")],
    [("Wait who am I talking to?", "You're talking to Dice, your pure-RNN AI assistant!")],
    [("Why are you called Dice?", "I'm Dice — short, punchy, and always ready to roll on questions or exact math!")],
    [
        ("Who are you?", "I'm Dice, a pure-RNN AI assistant with a built-in exact calculator."),
        ("What can you do?", "I can chat, explain concepts, help you think through problems, and compute exact big-number math right inside my layers."),
        ("Cool, nice to meet you Dice", "Nice to meet you too! What should we dive into first?"),
    ],
    [
        ("hey", "Hey there! I'm Dice. What's on your mind?"),
        ("What\u2019s your name again?", "Dice! Always happy to help."),
    ],
    [
        ("Are you an AI?", "Yep, I'm Dice — an AI assistant running on a pure RNN architecture with constant O(1) memory."),
        ("Can you do big math?", "Yes! I have an exact calculator built directly into my weights, so even huge multiplications or messy shorthand like 25k are no problem."),
    ],
    [
        ("hi dice", "Hey! How's it going?"),
        ("bruh whats photosythsis", "Photosynthesis is the process plants, algae, and some bacteria use to turn sunlight, water, and carbon dioxide into glucose (sugar) and oxygen."),
    ],
    [
        ("Who are you?", "I'm Dice, a pure-RNN assistant with zero attention layers and constant O(1) state."),
        ("What is a black hole?", "A black hole is a region in space where gravity is so strong that nothing — not even light — can escape once it crosses the event horizon."),
    ],
    # Casual slang banter & self-aware reactions (prevents robotic intro spam or off-distribution drift!)
    [("whats goody gang", "Yo, all good! What's up? Ready to chat or crunch some numbers.")],
    [("yo whats good", "All good over here! What are we getting into today?")],
    [("sup", "Not much! What's on your mind?")],
    [("thats crazy", "Right? Pretty wild stuff. What do you want to try next?")],
    [("you still suck huh", "Haha fair enough, I'm still leveling up! Give me a real test and let's see what I've got.")],
    [("bruh now you acting sped", "My bad, let me lock back in! What did you actually want me to help with?")],
    [("im disappointed", "Fair, I messed that one up. Tell me what you want to try and I'll do better.")],
    # Metacognitive awareness of CalcExpert's exact integer scope (+, -, *, /, %) vs floats/sqrt (MODE_NOP!)
    [("whats the sqrt of 17", "Since 4 * 4 = 16 and 5 * 5 = 25, the square root of 17 is about 4.123.")],
    [("whats the square root of 2", "The square root of 2 is approximately 1.414.")],
    [("whats the sqrt of 50", "Since 7 * 7 = 49, the square root of 50 is just over 7, about 7.071.")],
]

# Post-math casual exit / recall turns appended after finished Calc traces (fixes "stuck in math mode" + trains recall!)
POST_MATH_EXIT_TURNS: list[tuple[str, str]] = [
    ("thats crazy", "Right? Big numbers escalate fast! What else do you want to test?"),
    ("damn thats huge", "Yeah, those numbers blow up quick! Got another one?"),
    ("nice thanks", "Anytime! What's next?"),
    ("hmm true", "Yep! Anything else you want to check?"),
    ("cool", "Glad that helped! What's on your mind next?"),
    ("what was the answer to that math problem", "The answer was {ans}."),
    ("wait what was that answer again", "It was {ans}."),
    ("can you repeat that number", "Sure, the answer was {ans}."),
]

# Short casual filler dialogue turns prepended before multi-turn math/VM questions!
MULTITURN_CONTEXT_TURNS: list[tuple[str, str]] = [
    ("Who are you?", "I'm Dice, a pure-RNN AI assistant with an exact built-in calculator."),
    ("What's your name?", "My name is Dice! How can I help you today?"),
    ("What can you do?", "I can chat, explain topics clearly, and solve exact math using my built-in calculator."),
    ("hi", "Hey! I'm Dice. What's on your mind?"),
    ("hey whats up", "Not much! Ready to help with whatever you need."),
    ("bruh whats photosythsis", "Photosynthesis is how plants turn sunlight, water, and carbon dioxide into sugar and oxygen."),
    ("What is a black hole?", "A black hole is a region of space where gravity is so intense that not even light can escape."),
    ("Why is the sky blue?", "Earth's atmosphere scatters shorter blue wavelengths of sunlight much more strongly than red wavelengths."),
    ("Tell me a fun fact about Mars.", "Mars is called the Red Planet because iron oxide rust covers much of its dusty surface."),
    ("Nice, thanks Dice", "Anytime! Let me know what else you want to check."),
    ("I'm testing you from my phone", "Awesome! Running smoothly on constant O(1) memory — throw whatever you want at me."),
    ("Cool", "Glad to hear it! What's next?"),
]


def format_dialogue(turns: list[tuple[str, str]], chat_format: str = "chatml") -> str:
    if chat_format == "chatml":
        return "".join(
            f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
            for u, a in turns
        )
    return "".join(f"### Instruction:\n{u}\n\n### Response:\n{a}\n\n" for u, a in turns)


def get_dice_identity_token_seqs(tok: Any, chat_format: str = "chatml") -> list[list[int]]:
    seqs: list[list[int]] = []
    for turns in DICE_IDENTITY_TURNS:
        txt = format_dialogue(turns, chat_format=chat_format).rstrip("\n")
        ids = tok.encode(txt)
        if not ids or ids[-1] != tok.eos_id:
            ids.append(tok.eos_id)
        seqs.append(ids)
    return seqs


# ---------------------------------------------------------------------------
# 2. Metacognitive Self-Normalizing `SOP_CLEAR` Calc Compiler
# ---------------------------------------------------------------------------

_SN_PREFIXES = (
    "What\u2019s ",
    "What's ",
    "whats ",
    "what's ",
    "What about ",
    "How about ",
    "what is ",
    "What is ",
    "yo whats ",
    "And what\u2019s ",
    "Now whats ",
    "",
)


def _simulate_causal_partial_user_ops(
    tok: Any,
    user_ids: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """
    Simulate realistic causal partial pushes on a messy user turn (e.g. `25*25` inside `What's 25*25k`)
    so `CalcRouter` learns to fire `SOP_CLEAR` even when `stack_active == 1.0` from prior partial digits!
    """
    n = len(user_ids)
    modes = [MODE_NOP] * n
    digs = [-100] * n
    sops = [-100] * n
    in_num = False
    op_map = {"+": SOP_ADD, "-": SOP_SUB, "*": SOP_MUL, "/": SOP_DIV}
    for i, tid in enumerate(user_ids):
        pc = tok.tok.decode([tid], skip_special_tokens=False)
        if len(pc) == 1 and pc in "0123456789":
            modes[i] = MODE_STACK_DIG_SAME if in_num else MODE_STACK_DIG_NEW
            digs[i] = int(pc)
            in_num = True
        else:
            in_num = False
            sc = pc.strip()
            if sc in op_map:
                modes[i] = MODE_STACK_OP
                sops[i] = op_map[sc]
    return modes, digs, sops


def compile_self_norm_calc_example(
    tok: Any,
    user_q: str,
    asst_lead: str,
    clean_expr: str,
    expected_ans: int,
    tail_text: str = ".",
    chat_format: str = "chatml",
    simulate_dirty_user: bool = True,
) -> dict[str, Any] | None:
    """
    Compile a 100% causal metacognitive self-normalizing CalcExpert trace:
      User     : messy real-world query (`What's 25*25k`, `whats 15% of 400`, `whats 17 squared`, etc.)
      Assistant: `<asst_lead>` (ends with `SOP_CLEAR` wiping any dirty user stack!)
                 + ` <clean_expr> =` (`CalcExpert` parses assistant's OWN clean canonical expression!)
                 + ` <exact_ans><tail_text><|im_end|>`
    """
    nl_ids = tok.encode("\n")
    if len(nl_ids) != 1:
        return None

    # 1. Compile the clean canonical expression starting right after `asst_lead`!
    #    Use a leading space before `clean_expr` so BPE tokens match `"so 25 * 25000 ="` cleanly!
    try:
        core = compile_nalu_stack_example(
            tok,
            f" {clean_expr}",
            allow_word_nums=True,
            lead_text=" =",
            tail_text=tail_text,
            prompt_lead_in=False,
        )
    except Exception:
        return None
    if core["ans"] != str(expected_ans):
        return None

    # Strip trailing eos_id from core so we attach chat tail cleanly
    core_n = len(core["ids"]) - (1 if (core["ids"] and core["ids"][-1] == tok.eos_id) else 0)

    # 2. Build chat header + user_q + assistant header + asst_lead
    user_ids = tok.encode(user_q)
    lead_ids = tok.encode(asst_lead)
    if not user_ids or not lead_ids:
        return None

    im_start_id, im_end_id = get_chatml_special_ids(tok)
    if chat_format == "chatml":
        pre_u = [im_start_id] + tok.encode("user\n")
        mid = [im_end_id, nl_ids[0], im_start_id] + tok.encode("assistant\n")
        tail = [im_end_id, tok.eos_id]
        tail_sup = [1, 0]
    else:
        pre_u = tok.encode("### Instruction:\n")
        mid = tok.encode("\n\n### Response:\n")
        tail = [tok.eos_id]
        tail_sup = [1]

    # Optionally simulate realistic causal partial pushes on `user_ids` (50% dirty / 50% clean)!
    if simulate_dirty_user:
        u_modes, u_digs, u_sops = _simulate_causal_partial_user_ops(tok, user_ids)
    else:
        u_modes = [MODE_NOP] * len(user_ids)
        u_digs = [-100] * len(user_ids)
        u_sops = [-100] * len(user_ids)

    # Last token of `asst_lead` emits `SOP_CLEAR` (wipes dirty user stack cleanly before `clean_expr`!)
    lead_modes = [MODE_NOP] * len(lead_ids)
    lead_digs = [-100] * len(lead_ids)
    lead_sops = [-100] * len(lead_ids)
    lead_modes[-1] = MODE_STACK_OP
    lead_sops[-1] = SOP_CLEAR

    prefix_len = len(pre_u) + len(user_ids) + len(mid) + len(lead_ids)
    ids = pre_u + user_ids + mid + lead_ids + list(core["ids"][:core_n]) + tail
    T = len(ids)

    # Supervise the ENTIRE assistant turn: `lead_ids` + `clean_expr` + ` = <ans><tail>` + `<|im_end|>`!
    asst_offset = len(pre_u) + len(user_ids) + len(mid)
    lm_sup = [0] * asst_offset + [1] * (len(lead_ids) + core_n) + tail_sup

    mode = (
        [MODE_NOP] * len(pre_u)
        + u_modes
        + [MODE_NOP] * len(mid)
        + lead_modes
        + list(core["mode"][:core_n])
        + [MODE_NOP] * len(tail)
    )
    digit = (
        [-100] * len(pre_u)
        + u_digs
        + [-100] * len(mid)
        + lead_digs
        + list(core["digit"][:core_n])
        + [-100] * len(tail)
    )
    sop = (
        [-100] * len(pre_u)
        + u_sops
        + [-100] * len(mid)
        + lead_sops
        + list(core["sop"][:core_n])
        + [-100] * len(tail)
    )
    op_arr = [-100] * prefix_len + list(core["op"][:core_n]) + [-100] * len(tail)
    s1_arr = [-100] * prefix_len + list(core["src1"][:core_n]) + [-100] * len(tail)
    s2_arr = [-100] * prefix_len + list(core["src2"][:core_n]) + [-100] * len(tail)
    ds_arr = [-100] * prefix_len + list(core["dst"][:core_n]) + [-100] * len(tail)
    wop_arr = [-100] * prefix_len + list(core["wop"][:core_n]) + [-100] * len(tail)

    # Shift read_vals indices by `prefix_len` and recompute exact `(ctx_before, ctx_after, read_sym)`!
    read_vals = {prefix_len + k: v for k, v in core["read_vals"].items() if k < core_n}
    ctx_b, ctx_a, r_sym = _build_ctx_and_sym_arrays(ids, mode, op_arr, ds_arr, sop, read_vals)

    return {
        "ids": ids,
        "lm_sup": lm_sup,
        "mode": mode,
        "digit": digit,
        "op": op_arr,
        "src1": s1_arr,
        "src2": s2_arr,
        "dst": ds_arr,
        "sop": sop,
        "wop": wop_arr,
        "ctx_before": ctx_b,
        "ctx_after": ctx_a,
        "read_sym": r_sym,
        "ans": str(expected_ans),
        "read_vals": read_vals,
    }


def sample_self_normalizing_calc_example(
    tok: Any,
    rng: np.random.Generator,
    chat_format: str = "chatml",
) -> dict[str, Any] | None:
    """Sample one diverse metacognitive self-normalizing CalcExpert trace across 6 real-world families."""
    fam = int(rng.choice([0, 1, 2, 3, 4, 5], p=[0.32, 0.16, 0.14, 0.14, 0.14, 0.10]))
    pref = str(rng.choice(_SN_PREFIXES))
    qmark = "?" if (pref and rng.random() < 0.35) else ""
    sp = "" if rng.random() < 0.60 else " "
    dirty = bool(rng.random() < 0.60)  # 60% dirty causal user stack + 40% clean -> handles BOTH!

    if fam == 0:
        # Family 0: k / K / m / M / grand suffixes (`25*25k`, `12k+8k`, `3m/4`, `5 grand * 14`)
        sub = int(rng.integers(0, 4))
        if sub == 0:
            a = int(rng.integers(2, 950))
            b = int(rng.integers(2, 500))
            suf = str(rng.choice(["k", "K"]))
            op = str(rng.choice(["*", "+", "-"], p=[0.55, 0.30, 0.15]))
            b_exp = b * 1000
            if op == "-" and a < b_exp:
                # swap so k is first
                uq = f"{pref}{b}{suf}{sp}-{sp}{a}{qmark}"
                lead = f"{b}{suf} is {b_exp}, so"
                clean = f"{b_exp} - {a}"
                ans = b_exp - a
            else:
                uq = f"{pref}{a}{sp}{op}{sp}{b}{suf}{qmark}"
                lead = f"{b}{suf} is {b_exp}, so"
                clean = f"{a} {op} {b_exp}"
                ans = a * b_exp if op == "*" else (a + b_exp if op == "+" else a - b_exp)
        elif sub == 1:
            # Double-k with both symbols and word ops (`25k * 25k`, `25k times 25k`, `12k plus 8k`)
            a = int(rng.integers(2, 500))
            b = a if rng.random() < 0.35 else int(rng.integers(2, 500))
            suf = str(rng.choice(["k", "K"]))
            op = str(rng.choice(["*", "+", "-"], p=[0.45, 0.35, 0.20]))
            word_op_map = {"*": " times ", "+": " plus ", "-": " minus "}
            op_txt = word_op_map[op] if rng.random() < 0.45 else f"{sp}{op}{sp}"
            a_exp, b_exp = a * 1000, b * 1000
            uq = f"{pref}{a}{suf}{op_txt}{b}{suf}{qmark}"
            if a == b:
                lead = f"{a}{suf} is {a_exp}, so"
            else:
                lead = f"{a}{suf} is {a_exp} and {b}{suf} is {b_exp}, so"
            clean = f"{a_exp} {op} {b_exp}"
            ans = a_exp + b_exp if op == "+" else (a_exp - b_exp if op == "-" else a_exp * b_exp)
        elif sub == 2:
            a = int(rng.integers(1, 50))
            b = int(rng.choice([2, 4, 5, 8, 10, 20, 25, 40, 50, 100]))
            suf = str(rng.choice(["m", "M"]))
            op = str(rng.choice(["/", "+", "*"], p=[0.50, 0.25, 0.25]))
            a_exp = a * 1_000_000
            uq = f"{pref}{a}{suf}{sp}{op}{sp}{b}{qmark}"
            lead = f"{a}{suf} is {a_exp}, so"
            clean = f"{a_exp} {op} {b}"
            ans = a_exp // b if op == "/" else (a_exp + b if op == "+" else a_exp * b)
        else:
            a = int(rng.integers(2, 100))
            b = int(rng.integers(2, 100))
            a_exp = a * 1000
            op = str(rng.choice(["*", "+"]))
            uq = f"{pref}{a} grand {op} {b}{qmark}"
            lead = f"{a} grand is {a_exp}, so"
            clean = f"{a_exp} {op} {b}"
            ans = a_exp * b if op == "*" else a_exp + b
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, ".", chat_format, dirty)

    elif fam == 1:
        # Family 1: Exact integer percentages (`15% of 400`, `25% of 840`)
        p = int(rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80]))
        base_m = int(rng.integers(1, 500))
        n = base_m * (20 if p % 5 == 0 else 100)
        uq = f"{pref}{p}% of {n}{qmark}"
        lead = f"{p}% of {n} is"
        clean = f"{n} * {p} / 100"
        ans = (n * p) // 100
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, ".", chat_format, dirty)

    elif fam == 2:
        # Family 2: Squares & cubes (`17 squared`, `24^2`, `12 cubed`, `9^3`)
        if rng.random() < 0.70:
            a = int(rng.integers(3, 999))
            fmt = str(rng.choice([f"{a} squared", f"{a}^2"]))
            uq = f"{pref}{fmt}{qmark}"
            lead = f"{a} squared is"
            clean = f"{a} * {a}"
            ans = a * a
        else:
            a = int(rng.integers(2, 99))
            fmt = str(rng.choice([f"{a} cubed", f"{a}^3"]))
            uq = f"{pref}{fmt}{qmark}"
            lead = f"{a} cubed is"
            clean = f"{a} * {a} * {a}"
            ans = a * a * a
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, ".", chat_format, dirty)

    elif fam == 3:
        # Family 3: Currency & comma-formatted numbers (`$1,250 * 48`, `12,500 + 3,750`)
        op = str(rng.choice(["*", "+", "-"], p=[0.45, 0.35, 0.20]))
        a = int(rng.integers(1000, 99999))
        b = int(rng.integers(2, 500)) if op == "*" else int(rng.integers(1000, 99999))
        cur = "$" if rng.random() < 0.55 else ""
        a_s = f"{cur}{a:,}"
        b_s = f"{b:,}" if op != "*" else str(b)
        uq = f"{pref}{a_s}{sp}{op}{sp}{b_s}{qmark}"
        lead = "Without formatting, that's"
        clean = f"{a} {op} {b}"
        ans = a * b if op == "*" else (a + b if op == "+" else a - b)
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, ".", chat_format, dirty)

    elif fam == 4:
        # Family 4: Dozen & time/unit conversions (`7 hours in seconds`, `3 dozen * 14`, `5 days in hours`)
        sub = int(rng.integers(0, 4))
        if sub == 0:
            n = int(rng.integers(2, 200))
            uq = f"how many seconds in {n} hours{qmark}"
            lead = "There are 3600 seconds in an hour, so"
            clean = f"{n} * 3600"
            ans = n * 3600
            tail = " seconds."
        elif sub == 1:
            n = int(rng.integers(2, 500))
            uq = f"how many hours in {n} days{qmark}"
            lead = "There are 24 hours in a day, so"
            clean = f"{n} * 24"
            ans = n * 24
            tail = " hours."
        elif sub == 2:
            d = int(rng.integers(2, 30))
            b = int(rng.integers(2, 99))
            d_exp = d * 12
            uq = f"{pref}{d} dozen * {b}{qmark}"
            lead = f"{d} dozen is {d_exp}, so"
            clean = f"{d_exp} * {b}"
            ans = d_exp * b
            tail = "."
        else:
            n = int(rng.integers(2, 500))
            uq = f"how many inches in {n} feet{qmark}"
            lead = "There are 12 inches in a foot, so"
            clean = f"{n} * 12"
            ans = n * 12
            tail = " inches."
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, tail, chat_format, dirty)

    else:
        # Family 5: Messy operator slang (`25x25000`, `120 ÷ 8`)
        if rng.random() < 0.70:
            a = int(rng.integers(2, 999))
            b = int(rng.integers(2, 99999))
            uq = f"{pref}{a}x{b}{qmark}"
            lead = f"{a} times {b} is"
            clean = f"{a} * {b}"
            ans = a * b
        else:
            b = int(rng.integers(2, 50))
            q = int(rng.integers(2, 999))
            a = b * q
            uq = f"{pref}{a} \u00f7 {b}{qmark}"
            lead = f"{a} divided by {b} is"
            clean = f"{a} / {b}"
            ans = q
        return compile_self_norm_calc_example(tok, uq, lead, clean, ans, ".", chat_format, dirty)


# ---------------------------------------------------------------------------
# 3. Multi-Turn Follow-Up Context Prepender (Fixes Turn-2..10 RNN State Drift!)
# ---------------------------------------------------------------------------

def append_post_math_exit_turn(
    ex: dict[str, Any],
    tok: Any,
    rng: np.random.Generator,
    chat_format: str = "chatml",
) -> dict[str, Any]:
    """
    Append ONE casual post-math reaction OR recall turn AFTER a finished Calc trace (before EOS)
    with `MODE_NOP` on every follow-up token and `lm_sup=1` on the assistant's exit/recall reply.
    Fixes "stuck in math mode" (`thats crazy -> That's 2500000`) AND trains multi-turn answer recall!
    """
    ids_in = list(ex["ids"])
    if not ids_in:
        return ex
    has_eos = (ids_in[-1] == tok.eos_id)
    body_n = len(ids_in) - (1 if has_eos else 0)
    if body_n < 2:
        return ex

    u_raw, a_tmpl = POST_MATH_EXIT_TURNS[int(rng.integers(0, len(POST_MATH_EXIT_TURNS)))]
    ans_str = str(ex.get("ans", ""))
    if "{ans}" in a_tmpl and not ans_str:
        u_raw, a_tmpl = POST_MATH_EXIT_TURNS[0]
    a_txt = a_tmpl.format(ans=ans_str)

    _, im_end_id = get_chatml_special_ids(tok)
    if chat_format == "chatml":
        u_part = tok.encode(f"\n<|im_start|>user\n{u_raw}<|im_end|>\n<|im_start|>assistant\n")
        a_part = tok.encode(a_txt) + [im_end_id]
        add_ids = u_part + a_part + ([tok.eos_id] if has_eos else [])
        add_sup = [0] * len(u_part) + [1] * len(a_part) + ([0] if has_eos else [])
    else:
        u_part = tok.encode(f"\n\n### Instruction:\n{u_raw}\n\n### Response:\n")
        a_part = tok.encode(a_txt)
        add_ids = u_part + a_part + ([tok.eos_id] if has_eos else [])
        add_sup = [0] * len(u_part) + [1] * len(a_part) + ([1] if has_eos else [])

    add_n = len(add_ids)
    ctx_last = ex["ctx_after"][body_n - 1]
    out: dict[str, Any] = {}
    out["ids"] = ids_in[:body_n] + add_ids
    out["lm_sup"] = list(ex["lm_sup"][:body_n]) + add_sup
    out["mode"] = list(ex["mode"][:body_n]) + [MODE_NOP] * add_n
    for k in ("digit", "op", "src1", "src2", "dst", "sop", "wop"):
        out[k] = list(ex[k][:body_n]) + [-100] * add_n
    out["ctx_before"] = np.concatenate([ex["ctx_before"][:body_n], np.repeat(ctx_last[None], add_n, 0)], axis=0)
    out["ctx_after"] = np.concatenate([ex["ctx_after"][:body_n], np.repeat(ctx_last[None], add_n, 0)], axis=0)
    out["read_sym"] = np.concatenate([ex["read_sym"][:body_n], np.zeros((add_n, NUM_READ_SYMS), np.float32)], axis=0)
    if "ans" in ex:
        out["ans"] = ex["ans"]
    return out


def prepend_multiturn_context(
    ex: dict[str, Any],
    tok: Any,
    rng: np.random.Generator,
    chat_format: str = "chatml",
    is_vm: bool = False,
    n_prior_turns: int | None = None,
) -> dict[str, Any]:
    """
    Prepend 1-2 realistic non-math dialogue turns BEFORE an already chat-wrapped Calc/VM trace
    (and optionally append a casual post-math exit/recall turn on 35% of Calc traces) with ZERO
    `<|endoftext|>` reset, teaching Layer-k routers to enter AND exit math mode cleanly!
    """
    k_turns = int(rng.integers(1, 3)) if n_prior_turns is None else n_prior_turns
    idxs = rng.choice(len(MULTITURN_CONTEXT_TURNS), size=min(k_turns, len(MULTITURN_CONTEXT_TURNS)), replace=False)
    prior_txt = format_dialogue([MULTITURN_CONTEXT_TURNS[int(i)] for i in idxs], chat_format=chat_format)
    pre_ids = tok.encode(prior_txt)
    if not pre_ids:
        return ex
    pre_n = len(pre_ids)
    nop_mode = 0  # MODE_NOP == VM_NOP == 0
    ctx0 = ex["ctx_before"][0]

    out: dict[str, Any] = {}
    out["ids"] = pre_ids + list(ex["ids"])
    out["lm_sup"] = [0] * pre_n + list(ex["lm_sup"])
    out["mode"] = [nop_mode] * pre_n + list(ex["mode"])
    keys = ("digit", "op", "cmp", "src1", "src2", "dst") if is_vm else ("digit", "op", "src1", "src2", "dst", "sop", "wop")
    for k in keys:
        out[k] = [-100] * pre_n + list(ex[k])
    out["ctx_before"] = np.concatenate([np.repeat(ctx0[None], pre_n, 0), ex["ctx_before"]], axis=0)
    out["ctx_after"] = np.concatenate([np.repeat(ctx0[None], pre_n, 0), ex["ctx_after"]], axis=0)
    out["read_sym"] = np.concatenate([np.zeros((pre_n, NUM_READ_SYMS), np.float32), ex["read_sym"]], axis=0)
    if "ans" in ex:
        out["ans"] = ex["ans"]
    if (not is_vm) and rng.random() < 0.35:
        out = append_post_math_exit_turn(out, tok, rng, chat_format=chat_format)
    return out


def verify_self_norm_data(tok: Any, chat_format: str = "chatml", n_tests: int = 60) -> None:
    """Verify bit-exact `0.00e+00` live CalcExpert ALU parity across all 6 self-normalizing families + multi-turn."""
    rng = np.random.default_rng(1234)
    ce = CalcExpert(64).eval()
    max_err = 0.0
    ok = 0
    for i in range(n_tests):
        ex = sample_self_normalizing_calc_example(tok, rng, chat_format=chat_format)
        assert ex is not None, f"Failed to sample self-norm example {i}"
        if i % 2 == 0:
            ex = prepend_multiturn_context(ex, tok, rng, chat_format=chat_format, is_vm=False)
        st = ce.init_state(1, torch.device("cpu"))
        T = len(ex["ids"])
        for t in range(T):
            cb_live = ce._extract_ctx(st)[0].numpy()
            max_err = max(max_err, float(np.abs(cb_live - ex["ctx_before"][t]).max()))
            m = torch.tensor([ex["mode"][t]], dtype=torch.long)
            d = torch.tensor([max(0, ex["digit"][t])], dtype=torch.long)
            op = torch.tensor([max(0, ex["op"][t])], dtype=torch.long)
            s1 = torch.tensor([max(0, ex["src1"][t])], dtype=torch.long)
            s2 = torch.tensor([max(0, ex["src2"][t])], dtype=torch.long)
            ds = torch.tensor([max(0, ex["dst"][t])], dtype=torch.long)
            sp = torch.tensor([max(0, ex["sop"][t])], dtype=torch.long)
            wp = torch.tensor([max(0, ex["wop"][t])], dtype=torch.long)
            st, rs_live = ce._apply_micro_ops(st, m, d, op, s1, s2, ds, sp, wp)
            ca_live = ce._extract_ctx(st)[0].numpy()
            max_err = max(max_err, float(np.abs(ca_live - ex["ctx_after"][t]).max()))
            max_err = max(max_err, float(np.abs(rs_live[0].numpy() - ex["read_sym"][t]).max()))
        got_ans = reg_tensors_to_int(st["read_d"][0], st["read_s"][0])
        assert str(got_ans) == ex["ans"], f"Live ALU mismatch: got {got_ans} vs expected {ex['ans']}"
        ok += 1
    assert max_err == 0.0, f"Non-zero parity drift: {max_err}"
    print(f"[verify_self_norm_data] PASS ({chat_format}): {ok}/{n_tests} traces (incl. dirty user stacks + multi-turn), max_err={max_err:.2e}!")
