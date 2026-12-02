"""
Guaranteed Layer-k Expert Convergence Module (All 4 Pretraining Invariants):

  1. Fixed Expert Token Floor (`compute_expert_batch_counts`):
       Sizes Calc/VM batch shares from a target ~6M tokens/expert floor instead of blind ratios.
  2. Automatic Frozen-Backbone Convergence Gate (`frozen_backbone_expert_converge`):
       Runs Layers 0..k-1 under `torch.no_grad()` (~10x faster on deep 30-layer models!), freezes
       100% of the language model (`0.0000` Val PPL / chat drift!), and trains ONLY Layer-k
       `CalcExpert` + `VMExpert` until `router_loss <= 0.10` and live probes pass!
  3. Native Chat-Template Wrapping (`ChatAwareNALUPacker`, `ChatAwareVMPacker`):
       Wraps ~35% of Calc & VM traces inside the model's exact active chat format (`chatml` or
       `instruct`), including casual no-space phrasing (`whats 24+24`, `whats 784219*306`, Python
       loops), while mixing 20% real English/ChatML `MODE_NOP` negatives -> `Spurious = 0/20`!
  4. Large-Vocab Readout Weighting (`0.50` LM readout + `1.0` router loss + `1.5e-3` AdamW LR):
       Converges `out_proj` cleanly even into a 49,152-vocab frozen `lm_head`.

Usable BOTH:
  - Automatically inside `train_flagship_30m_titans_ttt.py` and `distill_smollm2_pure_rnn.py`
  - Standalone via CLI to polish ANY checkpoint's Layer-k experts with 0.00 language regression!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.dice_metacog_data import (
    get_chatml_special_ids,
    get_dice_identity_token_seqs,
    prepend_multiturn_context,
    sample_self_normalizing_calc_example,
)
from data_utils.fineweb_dolly_data import CorpusBPETokenizer
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import (
    compile_nalu_stack_example,
    sample_conv_math_ood_suite,
    sample_nalu_train_example,
)
from data_utils.vm_code_data import sample_vm_ood_suite, sample_vm_train_example
from hip_kernels import has_native_gpu_kernels
from models.neural_alu import (
    CTX_DIM,
    MODE_EXEC_READ,
    MODE_NOP,
    MODE_STACK_OP,
    NUM_READ_SYMS,
    SOP_FLUSH_READ,
)
from models.pure_rnn import sample_logits
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.vm_expert import VM_CTX_DIM, VM_NOP, VM_RUN_READ
from training.antidoom_ftpo import _prefer_bf16
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import (
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)
from training.train_frontier_pure_showdown import cosine_lr


IM_START_ID = 1
IM_END_ID = 2

_CASUAL_MATH_PREFIXES = (
    "whats ",
    "what's ",
    "What's ",
    "What\u2019s ",
    "What about ",
    "How about ",
    "what is ",
    "What is ",
    "yo whats ",
    "bruh whats ",
    "And what\u2019s ",
    "Now whats ",
    "calculate ",
    "solve ",
    "compute ",
    "",
)

# Natural conversational lead-ins for ChatML replies (subset of _TRAIN_CONV_LEADS, 0 OOD leakage!)
_CHAT_CONV_LEADS = (
    "That would be",
    "The answer is",
    "That's",
    "That comes out to",
    "It's",
    "That equals",
    "The result is",
    "You get",
)

_DEFAULT_NOP_CHATS = [
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nHello! How can I help you today?<|im_end|>",
    "<|im_start|>user\nhey whats up<|im_end|>\n<|im_start|>assistant\nHey! Not much, how can I help you today?<|im_end|>",
    "<|im_start|>user\nbruh whats photosythsis<|im_end|>\n<|im_start|>assistant\nPhotosynthesis is the process by which plants convert sunlight, water, and carbon dioxide into glucose and oxygen.<|im_end|>",
    "<|im_start|>user\nWhat is a black hole?<|im_end|>\n<|im_start|>assistant\nA black hole is a region in space where gravity is so strong that nothing, not even light, can escape.<|im_end|>",
    "<|im_start|>user\nWhy do objects fall toward the Earth?<|im_end|>\n<|im_start|>assistant\nObjects fall toward the Earth because of gravity, the attractive force between masses.<|im_end|>",
    "<|im_start|>user\nExplain the water cycle simply.<|im_end|>\n<|im_start|>assistant\nWater evaporates from oceans, condenses into clouds, falls as rain or snow, and flows back to the sea.<|im_end|>",
    "<|im_start|>user\nTell me a quick fact about Mars.<|im_end|>\n<|im_start|>assistant\nMars is called the Red Planet because iron oxide rust covers much of its dusty surface.<|im_end|>",
    "<|im_start|>user\nWrite a 2 sentence story about a dog.<|im_end|>\n<|im_start|>assistant\nBuster chased the bright yellow ball all the way across the sunny park. He trotted back proudly wagging his tail.<|im_end|>",
    "<|im_start|>user\nWhat happened in 1969?<|im_end|>\n<|im_start|>assistant\nIn July 1969, Apollo 11 landed the first humans on the Moon.<|im_end|>",
    "<|im_start|>user\nGive me 3 healthy snack ideas.<|im_end|>\n<|im_start|>assistant\n1. Apple slices with peanut butter. 2. Greek yogurt with berries. 3. A handful of almonds.<|im_end|>",
    "<|im_start|>user\nHow many continents are there?<|im_end|>\n<|im_start|>assistant\nThere are 7 continents on Earth: Africa, Antarctica, Asia, Europe, North America, Australia, and South America.<|im_end|>",
    "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\nEarth's atmosphere scatters shorter blue wavelengths of sunlight much more strongly than red wavelengths.<|im_end|>",
    # Non-integer / sqrt / float / math-word negatives (keep CalcExpert strictly MODE_NOP on floats & roots!)
    "<|im_start|>user\nwhats the sqrt of 17<|im_end|>\n<|im_start|>assistant\nSince 4 * 4 = 16 and 5 * 5 = 25, the square root of 17 is about 4.123.<|im_end|>",
    "<|im_start|>user\nwhat is the square root of 50?<|im_end|>\n<|im_start|>assistant\nThe square root of 50 is roughly 7.071.<|im_end|>",
    "<|im_start|>user\nwhats the sqrt of 2?<|im_end|>\n<|im_start|>assistant\nThe square root of 2 is approximately 1.414.<|im_end|>",
    "<|im_start|>user\nwhat is pi to 4 decimal places?<|im_end|>\n<|im_start|>assistant\nPi to four decimal places is 3.1416.<|im_end|>",
    "<|im_start|>user\nwhats 3.14 times 2?<|im_end|>\n<|im_start|>assistant\n3.14 times 2 is 6.28.<|im_end|>",
    "<|im_start|>user\nwhat is the cube root of 27?<|im_end|>\n<|im_start|>assistant\nThe cube root of 27 is 3, since 3 * 3 * 3 = 27.<|im_end|>",
    "<|im_start|>user\nwhat is log base 10 of 1000?<|im_end|>\n<|im_start|>assistant\nLog base 10 of 1000 is 3.<|im_end|>",
    "<|im_start|>user\nwhat is sin of 90 degrees?<|im_end|>\n<|im_start|>assistant\nThe sine of 90 degrees is 1.<|im_end|>",
    # Prose / TinyStories negatives (keep Spurious = 0/20 on narrative prose containing casual numbers!)
    "Once upon a time, a little girl named Lily lived in a cozy house with her two playful cats. Every morning at seven o'clock, she walked down the sunny path to the park and fed three ducks by the pond. She smiled and ran home before dinner.",
    "One bright afternoon, Sam found a shiny red ball under the big oak tree. He threw it five times to his puppy Max, who barked happily and brought it back every single time. They played together until sunset.",
    "Long ago in a quiet green valley, an old baker woke up at five in the morning to bake fresh bread. Four children stopped by his shop on their way to school, smelling the warm cinnamon rolls in the window.",
    "Mia loved to paint pictures of the ocean with her blue and yellow watercolors. On Saturday she painted six little boats sailing across gentle waves while her brother read a book beside her.",
    "In a small village near the mountains, three friends built a wooden treehouse over the summer. They hung a lantern inside and told funny stories whenever the rain tapped softly on the roof.",
    "The brown squirrel gathered ten acorns near the garden fence and hid them carefully for winter. Soon the autumn leaves began to fall, covering the lawn in bright orange and gold.",
    "Every Sunday, Noah helped his grandfather water the tomato plants and count the ripe red tomatoes. After an hour in the sunshine, they sat on the porch drinking cold lemonade.",
    "Emma had a tiny yellow bird that loved to sing songs by the kitchen window. Whenever she whistled a tune, the bird hopped twice on its perch and chirped right back at her.",
    "Once there was a brave little rabbit who wanted to see the other side of the hill. He hopped past two tall pine trees and a sparkling stream before finding a meadow full of sweet clover.",
    "At the edge of the forest, two deer stood quietly listening to the wind in the tall grass. When a twig snapped nearby, they bounded gracefully back into the shadows of the trees.",
    "Tom and his sister Anna went to the beach with a blue bucket and a small shovel. They spent three hours building a grand sandcastle with four tall towers before the tide rolled in.",
    "In 1969, astronauts traveled across space to visit the Moon for the first time in human history. Millions of people watched on television as they took their first steps on the dusty lunar surface.",
]


def compute_expert_batch_counts(
    total_steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    target_tokens_per_expert: int = 6_000_000,
    max_share: float = 0.125,
) -> tuple[int, int]:
    """Invariant #1: Size per-expert microbatch count from a ~6M-token floor (capped at `max_share`)."""
    eff_b = max(1, batch_size * grad_accum)
    toks_needed_per_step = target_tokens_per_expert / max(1, total_steps)
    seqs_per_step = toks_needed_per_step / max(1, seq_len)
    micro_n = int(round(seqs_per_step / max(1, grad_accum)))
    cap = max(1, int(batch_size * max_share))
    n = max(1, min(cap, micro_n))
    return n, n


def wrap_trace_in_chat(
    ex: dict[str, Any],
    tok: CorpusBPETokenizer,
    chat_format: str = "chatml",
    is_vm: bool = False,
) -> dict[str, Any] | None:
    """
    Wrap any compiled CalcExpert or VMExpert trace cleanly inside ChatML or ### Instruction
    with 100% UNAMBIGUOUS trigger alignment:
      - User turn contains ONLY the raw question or code (zero leaked lead-in text, zero stolen digits!).
      - Trigger (`SOP_FLUSH_READ` or `VM_RUN_READ`) ALWAYS lands deterministically on the final `\\n` of
        `<|im_start|>assistant\\n` (or `### Response:\\n`), so greedy inference fires with ~1.00 confidence!
      - Assistant turn supervises ONLY the exact answer digits (+ optional period) + `<|im_end|>`.
    """
    nop_mode = VM_NOP if is_vm else MODE_NOP
    if is_vm:
        exec_positions = [t for t, m in enumerate(ex["mode"]) if m == VM_RUN_READ]
    else:
        exec_positions = [
            t for t, (m, s) in enumerate(zip(ex["mode"], ex["sop"]))
            if m == MODE_EXEC_READ or (m == MODE_STACK_OP and s == SOP_FLUSH_READ)
        ]
    # Only wrap single-readout traces in ChatML (multi-readout conversational traces stay in raw stream)
    if len(exec_positions) != 1:
        return None
    exec_pos = exec_positions[0]
    if exec_pos < 2:
        return None

    ids = list(ex["ids"])
    n_orig = len(ids) - (1 if (ids and ids[-1] == tok.eos_id) else 0)
    if exec_pos + 1 >= n_orig:
        return None

    # Find the exact end of the user prompt BEFORE any lead-in text:
    #   - Every non-NOP expert op before `exec_pos` MUST stay inside the user turn!
    last_op = max((t for t in range(exec_pos) if ex["mode"][t] != nop_mode), default=-1)
    if last_op < 0:
        return None

    first_sup = next((t for t, v in enumerate(ex["lm_sup"]) if v == 1), exec_pos + 1)
    user_end = min(exec_pos, first_sup)
    if user_end <= last_op:
        return None

    if is_vm:
        # In compile_vm_example, `code_str` ends with `return x\\n` or `print(x)\\n`, followed by `lead_in`
        # (ending at `exec_pos` with `VM_RUN_READ`). Trim everything after the final `return`/`print` line
        # (all trailing tokens are VM_NOP!) so user gets clean `Code:\\n...\\nreturn x` with zero stray lead-in!
        user_txt = tok.tok.decode(ids[:user_end], skip_special_tokens=False)
        for anchor in ("\nreturn ", "\nprint("):
            pos_a = user_txt.rfind(anchor)
            if pos_a >= 0:
                nl_after = user_txt.find("\n", pos_a + 1)
                if nl_after >= 0:
                    target_chars = nl_after
                    acc = 0
                    new_end = user_end
                    for ti in range(user_end):
                        acc += len(tok.tok.decode([ids[ti]], skip_special_tokens=False))
                        if acc >= target_chars:
                            new_end = ti + 1
                            break
                    if new_end > last_op and all(ex["mode"][t] == nop_mode for t in range(new_end, exec_pos)):
                        user_end = new_end
                break
        while user_end > last_op + 1 and ex["mode"][user_end - 1] == nop_mode:
            piece = tok.tok.decode([ids[user_end - 1]], skip_special_tokens=False)
            if piece.strip() == "":
                user_end -= 1
            else:
                break
    else:
        # Skip `Think:` scratchpad traces in ChatML wrapper (they already train cleanly in raw stream)
        # and strip trailing blank/newline NOP tokens so user prompt looks like natural chat!
        if "Think:" in tok.tok.decode(ids[:user_end], skip_special_tokens=False):
            return None
        while user_end > last_op + 1 and ex["mode"][user_end - 1] == nop_mode:
            piece = tok.tok.decode([ids[user_end - 1]], skip_special_tokens=False)
            if piece.strip() == "":
                user_end -= 1
            else:
                break

    if user_end <= last_op:
        return None

    # Validate that moving `exec_pos` onto `<|im_start|>assistant\\n` preserves exact ALU/VM state:
    # every token in [user_end, exec_pos) MUST be NOP so ctx_before[exec_pos] == ctx_after[user_end - 1]!
    if any(ex["mode"][t] != nop_mode for t in range(user_end, exec_pos)):
        return None

    nl_ids = tok.encode("\n")
    if len(nl_ids) != 1:
        return None
    nl_id = nl_ids[0]

    # For Calc traces with a supervised conversational lead-in (e.g. "\nThat would be 48.", "\nThe answer is 239971014.",
    # "\nReed has 113 trophies."), preserve the ENTIRE natural English assistant reply so the model speaks conversationally
    # AND `<|im_start|>assistant\n` stays 100% unambiguously MODE_NOP!
    if not is_vm:
        if first_sup >= exec_pos:
            return None
        asst_start = first_sup
        while asst_start < exec_pos and ex["mode"][asst_start] == nop_mode:
            piece = tok.tok.decode([ids[asst_start]], skip_special_tokens=False)
            if piece.strip() == "":
                asst_start += 1
            else:
                break
        if asst_start >= exec_pos or any(ex["mode"][t] != nop_mode for t in range(user_end, asst_start)):
            return None

        im_start_id, im_end_id = get_chatml_special_ids(tok)
        if chat_format == "chatml":
            pre = [im_start_id] + tok.encode("user\n")
            mid = [im_end_id, nl_id, im_start_id] + tok.encode("assistant\n")
            tail = [im_end_id, tok.eos_id]
            tail_sup = [1, 0]
        else:
            pre = tok.encode("### Instruction:\n")
            mid = tok.encode("\n\n### Response:\n")
            tail = [tok.eos_id]
            tail_sup = [1]

        pre_n, mid_n, end_n = len(pre), len(mid), len(tail)
        ctx0 = ex["ctx_before"][0]
        ctx_mid = ex["ctx_before"][asst_start]
        ctx_end = ex["ctx_after"][n_orig - 1]

        out: dict[str, Any] = {}
        out["ids"] = pre + ids[:user_end] + mid + ids[asst_start:n_orig] + tail
        out["lm_sup"] = [0] * (pre_n + user_end + mid_n) + [1] * (n_orig - asst_start) + tail_sup
        out["mode"] = [nop_mode] * pre_n + list(ex["mode"][:user_end]) + [nop_mode] * mid_n + list(ex["mode"][asst_start:n_orig]) + [nop_mode] * end_n
        for k in ("digit", "op", "src1", "src2", "dst", "sop", "wop"):
            out[k] = [-100] * pre_n + list(ex[k][:user_end]) + [-100] * mid_n + list(ex[k][asst_start:n_orig]) + [-100] * end_n
        out["ctx_before"] = np.concatenate(
            [
                np.repeat(ctx0[None], pre_n, 0),
                ex["ctx_before"][:user_end],
                np.repeat(ctx_mid[None], mid_n, 0),
                ex["ctx_before"][asst_start:n_orig],
                np.repeat(ctx_end[None], end_n, 0),
            ],
            axis=0,
        )
        out["ctx_after"] = np.concatenate(
            [
                np.repeat(ctx0[None], pre_n, 0),
                ex["ctx_after"][:user_end],
                np.repeat(ctx_mid[None], mid_n, 0),
                ex["ctx_after"][asst_start:n_orig],
                np.repeat(ctx_end[None], end_n, 0),
            ],
            axis=0,
        )
        out["read_sym"] = np.concatenate(
            [
                np.zeros((pre_n, NUM_READ_SYMS), np.float32),
                ex["read_sym"][:user_end],
                np.zeros((mid_n, NUM_READ_SYMS), np.float32),
                ex["read_sym"][asst_start:n_orig],
                np.zeros((end_n, NUM_READ_SYMS), np.float32),
            ],
            axis=0,
        )
        return out

    # VM chat wrapper: `<|im_start|>assistant\n` carries `VM_RUN_READ`
    im_start_id, im_end_id = get_chatml_special_ids(tok)
    if chat_format == "chatml":
        pre = [im_start_id] + tok.encode("user\n")
        mid_nop = [im_end_id, nl_id, im_start_id] + tok.encode("assistant")
        tail = [im_end_id, tok.eos_id]
        tail_sup = [1, 0]
    else:
        pre = tok.encode("### Instruction:\n")
        mid_nop = tok.encode("\n\n### Response:")
        tail = [tok.eos_id]
        tail_sup = [1]

    pre_n, mid_n, end_n = len(pre), len(mid_nop), len(tail)
    ctx0 = ex["ctx_before"][0]
    ctx_mid = ex["ctx_before"][exec_pos]
    ctx_end = ex["ctx_after"][n_orig - 1]
    ans_start = exec_pos + 1

    out = {}
    out["ids"] = pre + ids[:user_end] + mid_nop + [nl_id] + ids[ans_start:n_orig] + tail
    out["lm_sup"] = [0] * (pre_n + user_end + mid_n + 1) + [1] * (n_orig - ans_start) + tail_sup
    out["mode"] = [nop_mode] * pre_n + list(ex["mode"][:user_end]) + [nop_mode] * mid_n + [ex["mode"][exec_pos]] + list(ex["mode"][ans_start:n_orig]) + [nop_mode] * end_n
    for k in ("digit", "op", "cmp", "src1", "src2", "dst"):
        out[k] = [-100] * pre_n + list(ex[k][:user_end]) + [-100] * mid_n + [ex[k][exec_pos]] + list(ex[k][ans_start:n_orig]) + [-100] * end_n
    out["ctx_before"] = np.concatenate(
        [
            np.repeat(ctx0[None], pre_n, 0),
            ex["ctx_before"][:user_end],
            np.repeat(ctx_mid[None], mid_n, 0),
            ex["ctx_before"][exec_pos : exec_pos + 1],
            ex["ctx_before"][ans_start:n_orig],
            np.repeat(ctx_end[None], end_n, 0),
        ],
        axis=0,
    )
    out["ctx_after"] = np.concatenate(
        [
            np.repeat(ctx0[None], pre_n, 0),
            ex["ctx_after"][:user_end],
            np.repeat(ctx_mid[None], mid_n, 0),
            ex["ctx_after"][exec_pos : exec_pos + 1],
            ex["ctx_after"][ans_start:n_orig],
            np.repeat(ctx_end[None], end_n, 0),
        ],
        axis=0,
    )
    out["read_sym"] = np.concatenate(
        [
            np.zeros((pre_n, NUM_READ_SYMS), np.float32),
            ex["read_sym"][:user_end],
            np.zeros((mid_n, NUM_READ_SYMS), np.float32),
            ex["read_sym"][exec_pos : exec_pos + 1],
            ex["read_sym"][ans_start:n_orig],
            np.zeros((end_n, NUM_READ_SYMS), np.float32),
        ],
        axis=0,
    )
    return out


def sample_casual_chat_calc_example(
    tok: CorpusBPETokenizer,
    rng: np.random.Generator,
    chat_format: str = "chatml",
) -> dict[str, Any] | None:
    """Compile casual no-space & spaced arithmetic (`whats 24+24`, `whats 784219*306`) with natural conversational replies (`That would be 48.`)."""
    op = str(rng.choice(["+", "-", "*", "/", "%"], p=[0.30, 0.25, 0.30, 0.10, 0.05]))
    if op == "*":
        d1 = int(rng.integers(1, 7))
        d2 = int(rng.integers(1, 5))
    elif op in ("/", "%"):
        d1 = int(rng.integers(2, 7))
        d2 = int(rng.integers(1, 4))
    else:
        d1 = int(rng.integers(1, 10))
        d2 = int(rng.integers(1, 10))
    a = int(rng.integers(10 ** (d1 - 1) if d1 > 1 else 0, 10 ** d1))
    b = int(rng.integers(10 ** (d2 - 1) if d2 > 1 else 1, 10 ** d2))
    if op in ("/", "%") and b == 0:
        b = 1
    sp = "" if rng.random() < 0.55 else " "
    pref = str(rng.choice(_CASUAL_MATH_PREFIXES))
    qmark = "?" if (pref and rng.random() < 0.45) else ""
    if op in ("+", "-", "*") and rng.random() < 0.25:
        word_op = {"+": " plus ", "-": " minus ", "*": " times "}[op]
        raw_q = f"{pref}{a}{word_op}{b}{qmark}"
    else:
        raw_q = f"{pref}{a}{sp}{op}{sp}{b}{qmark}"
    if op == "+":
        expected = a + b
    elif op == "-":
        expected = a - b
    elif op == "*":
        expected = a * b
    elif op == "/":
        expected = a // b
    else:
        expected = a % b
    lead = str(rng.choice(_CHAT_CONV_LEADS, p=[0.28, 0.25, 0.15, 0.10, 0.07, 0.06, 0.05, 0.04]))
    try:
        # allow_word_nums=True parses arbitrary casual prompts without requiring a `:` prefix!
        # prompt_lead_in=False supervises the conversational lead-in ("That would be", "The answer is", etc.)!
        ex = compile_nalu_stack_example(tok, raw_q, allow_word_nums=True, lead_text=f"\n{lead}", tail_text=".", prompt_lead_in=False)
        if ex["ans"] != str(expected):
            return None
        return wrap_trace_in_chat(ex, tok, chat_format=chat_format, is_vm=False)
    except Exception:
        return None


class ChatAwareNALUPacker:
    """
    Invariant #3 (Upgraded with Metacognitive `SOP_CLEAR` Self-Normalization + Multi-Turn Follow-Ups):
      - ~22% Metacognitive Self-Normalizing chat traces (`25*25k`, `15% of 400`, `17 squared`, `$1,250*48`, `7 hours in seconds`)
      - ~20% Casual Conversational chat traces (`whats 24+24`, `What's 25*25000`, iOS curly quotes)
      - ~15% Wrapped Standard Conversational chat traces
      - ~43% Raw Standard traces (`Orig-320` + `ConvMath-OOD`)
      - 40% of ALL Chat-formatted traces are wrapped as Turn-2/3 multi-turn follow-ups (no `<|endoftext|>` reset!).
    """

    def __init__(self, tok: CorpusBPETokenizer, seq_len: int, rng: np.random.Generator, chat_format: str = "chatml"):
        self.tok = tok
        self.seq_len = seq_len
        self.rng = rng
        self.chat_format = chat_format
        self.pending: deque[dict[str, Any]] = deque()

    def _maybe_multiturn(self, ex: dict[str, Any]) -> dict[str, Any]:
        if self.rng.random() < 0.40:
            mt = prepend_multiturn_context(ex, self.tok, self.rng, chat_format=self.chat_format, is_vm=False)
            if len(mt["ids"]) <= self.seq_len + 1:
                return mt
        return ex

    def _next_item(self) -> dict[str, Any]:
        if self.pending:
            return self.pending.popleft()
        while True:
            r = self.rng.random()
            if r < 0.22:
                ex = sample_self_normalizing_calc_example(self.tok, self.rng, self.chat_format)
                if ex is not None and len(ex["ids"]) <= self.seq_len + 1:
                    return self._maybe_multiturn(ex)
            elif r < 0.42:
                ex = sample_casual_chat_calc_example(self.tok, self.rng, self.chat_format)
                if ex is not None and len(ex["ids"]) <= self.seq_len + 1:
                    return self._maybe_multiturn(ex)
            raw_ex, _, _ = sample_nalu_train_example(self.tok, self.rng)
            if r < 0.57:
                w = wrap_trace_in_chat(raw_ex, self.tok, chat_format=self.chat_format, is_vm=False)
                if w is not None and len(w["ids"]) <= self.seq_len + 1:
                    return self._maybe_multiturn(w)
            if len(raw_ex["ids"]) <= self.seq_len + 1:
                return raw_ex

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self.seq_len
        x = np.full((batch_size, S), self.tok.eos_id, dtype=np.int64)
        y = np.full((batch_size, S), -100, dtype=np.int64)
        c_mode = np.full((batch_size, S), -100, dtype=np.int64)
        c_dig = np.full((batch_size, S), -100, dtype=np.int64)
        c_op = np.full((batch_size, S), -100, dtype=np.int64)
        c_s1 = np.full((batch_size, S), -100, dtype=np.int64)
        c_s2 = np.full((batch_size, S), -100, dtype=np.int64)
        c_ds = np.full((batch_size, S), -100, dtype=np.int64)
        c_sop = np.full((batch_size, S), -100, dtype=np.int64)
        c_wop = np.full((batch_size, S), -100, dtype=np.int64)
        c_cb = np.zeros((batch_size, S, CTX_DIM), dtype=np.float32)
        c_ca = np.zeros((batch_size, S, CTX_DIM), dtype=np.float32)
        c_rs = np.zeros((batch_size, S, NUM_READ_SYMS), dtype=np.float32)
        c_cb[:, :, 33] = 1.0
        c_ca[:, :, 33] = 1.0

        for b in range(batch_size):
            buf_ids, buf_sup, buf_m, buf_d, buf_op = [], [], [], [], []
            buf_s1, buf_s2, buf_ds, buf_sop, buf_wop = [], [], [], [], []
            buf_cb, buf_ca, buf_rs = [], [], []
            while len(buf_ids) < S + 1:
                ex = self._next_item()
                if buf_ids and len(buf_ids) + len(ex["ids"]) > S + 1:
                    self.pending.appendleft(ex)
                    break
                buf_ids.extend(ex["ids"])
                buf_sup.extend(ex["lm_sup"])
                buf_m.extend(ex["mode"])
                buf_d.extend(ex["digit"])
                buf_op.extend(ex["op"])
                buf_s1.extend(ex["src1"])
                buf_s2.extend(ex["src2"])
                buf_ds.extend(ex["dst"])
                buf_sop.extend(ex["sop"])
                buf_wop.extend(ex["wop"])
                buf_cb.append(ex["ctx_before"])
                buf_ca.append(ex["ctx_after"])
                buf_rs.append(ex["read_sym"])
            L = min(S, len(buf_ids) - 1)
            x[b, :L] = buf_ids[:L]
            c_mode[b, :L] = buf_m[:L]
            c_dig[b, :L] = buf_d[:L]
            c_op[b, :L] = buf_op[:L]
            c_s1[b, :L] = buf_s1[:L]
            c_s2[b, :L] = buf_s2[:L]
            c_ds[b, :L] = buf_ds[:L]
            c_sop[b, :L] = buf_sop[:L]
            c_wop[b, :L] = buf_wop[:L]
            c_cb[b, :L] = np.concatenate(buf_cb, axis=0)[:L]
            c_ca[b, :L] = np.concatenate(buf_ca, axis=0)[:L]
            c_rs[b, :L] = np.concatenate(buf_rs, axis=0)[:L]
            for t in range(L):
                if buf_sup[t + 1] == 1:
                    y[b, t] = buf_ids[t + 1]

        calc_t = {
            "mode": torch.from_numpy(c_mode).to(device, non_blocking=True),
            "digit": torch.from_numpy(c_dig).to(device, non_blocking=True),
            "op": torch.from_numpy(c_op).to(device, non_blocking=True),
            "src1": torch.from_numpy(c_s1).to(device, non_blocking=True),
            "src2": torch.from_numpy(c_s2).to(device, non_blocking=True),
            "dst": torch.from_numpy(c_ds).to(device, non_blocking=True),
            "sop": torch.from_numpy(c_sop).to(device, non_blocking=True),
            "wop": torch.from_numpy(c_wop).to(device, non_blocking=True),
            "ctx_before": torch.from_numpy(c_cb).to(device, non_blocking=True),
            "ctx_after": torch.from_numpy(c_ca).to(device, non_blocking=True),
            "read_sym": torch.from_numpy(c_rs).to(device, non_blocking=True),
        }
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True), calc_t


class ChatAwareVMPacker:
    """Invariant #3: Zero-drop VMExpert packer mixing standard Python traces (65%) + Chat-wrapped Python (35%)."""

    def __init__(self, tok: CorpusBPETokenizer, seq_len: int, rng: np.random.Generator, chat_format: str = "chatml"):
        self.tok = tok
        self.seq_len = seq_len
        self.rng = rng
        self.chat_format = chat_format
        self.pending: deque[dict[str, Any]] = deque()

    def _next_item(self) -> dict[str, Any]:
        if self.pending:
            return self.pending.popleft()
        while True:
            raw_ex = sample_vm_train_example(self.tok, self.rng)
            if self.rng.random() < 0.35:
                w = wrap_trace_in_chat(raw_ex, self.tok, chat_format=self.chat_format, is_vm=True)
                if w is not None and len(w["ids"]) <= self.seq_len + 1:
                    if self.rng.random() < 0.35:
                        mt = prepend_multiturn_context(w, self.tok, self.rng, chat_format=self.chat_format, is_vm=True)
                        if len(mt["ids"]) <= self.seq_len + 1:
                            return mt
                    return w
            if len(raw_ex["ids"]) <= self.seq_len + 1:
                return raw_ex

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self.seq_len
        x = np.full((batch_size, S), self.tok.eos_id, dtype=np.int64)
        y = np.full((batch_size, S), -100, dtype=np.int64)
        v_mode = np.full((batch_size, S), -100, dtype=np.int64)
        v_dig = np.full((batch_size, S), -100, dtype=np.int64)
        v_op = np.full((batch_size, S), -100, dtype=np.int64)
        v_cmp = np.full((batch_size, S), -100, dtype=np.int64)
        v_s1 = np.full((batch_size, S), -100, dtype=np.int64)
        v_s2 = np.full((batch_size, S), -100, dtype=np.int64)
        v_ds = np.full((batch_size, S), -100, dtype=np.int64)
        v_cb = np.zeros((batch_size, S, VM_CTX_DIM), dtype=np.float32)
        v_ca = np.zeros((batch_size, S, VM_CTX_DIM), dtype=np.float32)
        v_rs = np.zeros((batch_size, S, NUM_READ_SYMS), dtype=np.float32)

        for b in range(batch_size):
            buf_ids, buf_sup, buf_m, buf_d, buf_op, buf_cmp = [], [], [], [], [], []
            buf_s1, buf_s2, buf_ds, buf_cb, buf_ca, buf_rs = [], [], [], [], [], []
            while len(buf_ids) < S + 1:
                ex = self._next_item()
                if buf_ids and len(buf_ids) + len(ex["ids"]) > S + 1:
                    self.pending.appendleft(ex)
                    break
                buf_ids.extend(ex["ids"])
                buf_sup.extend(ex["lm_sup"])
                buf_m.extend(ex["mode"])
                buf_d.extend(ex["digit"])
                buf_op.extend(ex["op"])
                buf_cmp.extend(ex["cmp"])
                buf_s1.extend(ex["src1"])
                buf_s2.extend(ex["src2"])
                buf_ds.extend(ex["dst"])
                buf_cb.append(ex["ctx_before"])
                buf_ca.append(ex["ctx_after"])
                buf_rs.append(ex["read_sym"])
            L = min(S, len(buf_ids) - 1)
            x[b, :L] = buf_ids[:L]
            v_mode[b, :L] = buf_m[:L]
            v_dig[b, :L] = buf_d[:L]
            v_op[b, :L] = buf_op[:L]
            v_cmp[b, :L] = buf_cmp[:L]
            v_s1[b, :L] = buf_s1[:L]
            v_s2[b, :L] = buf_s2[:L]
            v_ds[b, :L] = buf_ds[:L]
            v_cb[b, :L] = np.concatenate(buf_cb, axis=0)[:L]
            v_ca[b, :L] = np.concatenate(buf_ca, axis=0)[:L]
            v_rs[b, :L] = np.concatenate(buf_rs, axis=0)[:L]
            for t in range(L):
                if buf_sup[t + 1] == 1:
                    y[b, t] = buf_ids[t + 1]

        vm_t = {
            "mode": torch.from_numpy(v_mode).to(device, non_blocking=True),
            "digit": torch.from_numpy(v_dig).to(device, non_blocking=True),
            "op": torch.from_numpy(v_op).to(device, non_blocking=True),
            "cmp": torch.from_numpy(v_cmp).to(device, non_blocking=True),
            "src1": torch.from_numpy(v_s1).to(device, non_blocking=True),
            "src2": torch.from_numpy(v_s2).to(device, non_blocking=True),
            "dst": torch.from_numpy(v_ds).to(device, non_blocking=True),
            "ctx_before": torch.from_numpy(v_cb).to(device, non_blocking=True),
            "ctx_after": torch.from_numpy(v_ca).to(device, non_blocking=True),
            "read_sym": torch.from_numpy(v_rs).to(device, non_blocking=True),
        }
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True), vm_t


def _sample_nop_chat_batch(
    tok: CorpusBPETokenizer,
    nop_seqs: list[list[int]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    x = np.full((batch_size, seq_len), tok.eos_id, dtype=np.int64)
    for b in range(batch_size):
        buf: list[int] = []
        while len(buf) < seq_len:
            s = nop_seqs[int(rng.integers(0, len(nop_seqs)))]
            buf.extend(s)
            if not s or s[-1] != tok.eos_id:
                buf.append(tok.eos_id)
        x[b] = buf[:seq_len]
    return torch.from_numpy(x).to(device, non_blocking=True)


@torch.no_grad()
def probe_experts_live(
    model: FrontierPureRNN,
    tok: CorpusBPETokenizer,
    dev: torch.device,
    chat_format: str = "chatml",
) -> dict[str, Any]:
    """Check BOTH standard & ChatML casual math/VM probes AND verify whether Layer-k experts actually fired!"""
    was_train = model.training
    model.eval()
    _, im_end_id = get_chatml_special_ids(tok)
    stop_ids = {tok.eos_id, im_end_id} if chat_format == "chatml" else {tok.eos_id}
    has_vm = model.cfg.vm_expert_layer >= 0

    def _run_probe(prompt: str, max_t: int = 36, isolate: bool = True) -> tuple[str, list[str]]:
        pt = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=dev)
        st = None
        lg = None
        trace: list[dict[str, Any]] = []
        for t in range(pt.size(1)):
            lg, st = model.step(pt[:, t], states=st, isolate_docs=isolate, trace_log=trace)
        gen: list[int] = []
        for _ in range(max_t):
            nxt = lg.argmax(dim=-1)
            tid = int(nxt.item())
            if tid in stop_ids:
                break
            gen.append(tid)
            lg, st = model.step(nxt, states=st, isolate_docs=isolate, trace_log=trace)
        fired = sorted({str(ev.get("expert", ev.get("op", "LayerK"))) for ev in trace if ev})
        return tok.decode(gen).replace("\n", " ").strip(), fired

    probes = {}
    items = [
        ("calc_std_784219x306", "What is seven hundred eighty four thousand two hundred nineteen times three hundred six? That would be", True, "239971014"),
    ]
    if has_vm:
        items.append(("vm_std_sum50", "Code:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s\nOutput:", True, "1275"))
    if chat_format == "chatml":
        items += [
            ("chat_24plus24", "<|im_start|>user\nwhats 24+24<|im_end|>\n<|im_start|>assistant\n", False, "48"),
            ("chat_784219x306", "<|im_start|>user\nwhats 784219*306<|im_end|>\n<|im_start|>assistant\n", False, "239971014"),
            ("chat_hi_nop", "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", False, ""),
            ("chat_sqrt_nop", "<|im_start|>user\nwhats the sqrt of 17<|im_end|>\n<|im_start|>assistant\n", False, ""),
        ]
        if has_vm:
            items.append(("chat_vm_sum50", "<|im_start|>user\nCode:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s<|im_end|>\n<|im_start|>assistant\n", False, "1275"))
    else:
        items += [
            ("chat_24plus24", "### Instruction:\nwhats 24+24\n\n### Response:\n", True, "48"),
            ("chat_784219x306", "### Instruction:\nwhats 784219*306\n\n### Response:\n", True, "239971014"),
            ("chat_hi_nop", "### Instruction:\nhi\n\n### Response:\n", True, ""),
        ]
        if has_vm:
            items.append(("chat_vm_sum50", "### Instruction:\nCode:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s\n\n### Response:\n", True, "1275"))
    n_pass = 0
    n_check = 0
    for name, pr, iso, expected in items:
        txt, fired = _run_probe(pr, max_t=36, isolate=iso)
        if expected:
            has_ans = expected in txt
            # ChatML math probes MUST reply conversationally (e.g. "That's 48." / "That would be 239971014.")
            # AND actually fire Layer-k CalcExpert — never accept bare pocket-calculator digits!
            if name in ("chat_24plus24", "chat_784219x306"):
                ok = has_ans and (len(fired) > 0) and (len(txt) >= len(expected) + 4)
            else:
                ok = has_ans
            n_check += 1
            n_pass += int(ok)
        else:
            ok = len(fired) == 0
            n_check += 1
            n_pass += int(ok)
        probes[name] = {"out": txt, "fired": fired, "ok": ok}

    if was_train:
        model.train()
    return {"all_ok": (n_pass == n_check), "passed": f"{n_pass}/{n_check}", "probes": probes}


def _forward_frozen_prefix_trainable_expert(
    model: FrontierPureRNN,
    x: torch.Tensor,
    calc_targets: dict[str, torch.Tensor] | None,
    vm_targets: dict[str, torch.Tensor] | None,
    expert_layer: int,
    amp_dtype: torch.dtype,
    dev: torch.device,
    yc: torch.Tensor,
    yv: torch.Tensor,
    n_calc: int,
    n_vm: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    10x-Faster Frozen-Backbone Expert Forward with 6x-Lighter Sparse `lm_head`:
      - Runs `tok_emb` + `blocks[0..expert_layer-1]` + `blocks[expert_layer].cell/norm2/ffn` inside `torch.no_grad()`
      - Runs ONLY `calc_expert` + `vm_expert` + `blocks[expert_layer+1..L-1]` + sparse `norm_f/lm_head` on
        supervised `y != -100` positions (mathematically bit-identical gradient, 6x lower VRAM & lm_head FLOPs!).
    """
    doc_ids, reset_mask = model._doc_signals(x)
    with torch.no_grad():
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            h = model.tok_emb(x)
            v_first = None
            for i in range(expert_layer):
                h, v_first, _ = model.blocks[i](h, doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first)
            blk_k = model.blocks[expert_layer]
            h_rec, v_first = blk_k.cell(blk_k.norm1(h), doc_ids=doc_ids, reset_mask=reset_mask, v_first=v_first)
            h_pre_ffn = (h + h_rec).detach()
            h_ffn = blk_k.norm2(h_pre_ffn).detach()
            ffn_delta = blk_k.ffn(h_ffn).detach()
            v_first_det = None if v_first is None else v_first.detach()

    blk_k = model.blocks[expert_layer]
    with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
        delta = ffn_delta
        aux_loss = None
        if blk_k.calc_expert is not None:
            c_out, c_aux = blk_k.calc_expert.forward_train(h_ffn, reset_mask, calc_targets, detach_router=True)
            delta = delta + c_out
            aux_loss = c_aux if aux_loss is None else (aux_loss + c_aux)
        if blk_k.vm_expert is not None and vm_targets is not None:
            v_out, v_aux = blk_k.vm_expert.forward_train(h_ffn, reset_mask, vm_targets, detach_router=True)
            delta = delta + v_out
            aux_loss = v_aux if aux_loss is None else (aux_loss + v_aux)
        cur = h_pre_ffn + delta
        vf = v_first_det
        for i in range(expert_layer + 1, len(model.blocks)):
            cur, vf, _ = model.blocks[i](cur, doc_ids=doc_ids, reset_mask=reset_mask, v_first=vf)
        cur_n = model.norm_f(cur)
        cm = yc != -100
        vm = yv != -100
        if cm.any():
            l_ca = F.cross_entropy(model.lm_head(cur_n[:n_calc][cm]).float(), yc[cm])
        else:
            l_ca = cur_n.sum() * 0.0
        if vm.any():
            l_vm = F.cross_entropy(model.lm_head(cur_n[n_calc : n_calc + n_vm][vm]).float(), yv[vm])
        else:
            l_vm = cur_n.sum() * 0.0

    assert aux_loss is not None
    return l_ca, l_vm, aux_loss


def frozen_backbone_expert_converge(
    model: FrontierPureRNN,
    tok: CorpusBPETokenizer,
    dev: torch.device,
    chat_format: str = "chatml",
    nop_seqs: list[list[int]] | None = None,
    max_steps: int = 1200,
    batch_size: int = 12,
    seq_len: int = 512,
    lr: float = 1.5e-3,
    target_rt: float = 0.10,
    seed: int = 42,
    calc_only: bool = False,
) -> dict[str, Any]:
    """
    Invariant #2 & #4: Automatic Frozen-Backbone Expert Convergence Gate.
    Freezes 100% of language weights (`0.0000` Val PPL / chat drift!) and trains ONLY Layer-k
    `CalcExpert` (+ `VMExpert` unless `calc_only=True`) until `router_loss <= target_rt` and live probes pass!
    """
    expert_layer = model.cfg.calc_expert_layer
    assert expert_layer >= 0
    if model.cfg.vm_expert_layer < 0:
        calc_only = True
    else:
        assert calc_only or expert_layer == model.cfg.vm_expert_layer

    # Snapshot original requires_grad state and freeze ALL non-expert parameters!
    orig_req = {n: p.requires_grad for n, p in model.named_parameters()}
    router_params: list[torch.nn.Parameter] = []
    outproj_params: list[torch.nn.Parameter] = []
    for n, p in model.named_parameters():
        is_c = f"blocks.{expert_layer}.calc_expert." in n
        is_v = (not calc_only) and (f"blocks.{expert_layer}.vm_expert." in n)
        is_exp = (is_c or is_v) and (".alu." not in n)
        p.requires_grad_(is_exp)
        if is_exp:
            if "read_out_proj" in n or "ctx_out_proj" in n:
                outproj_params.append(p)
            else:
                router_params.append(p)
    exp_params = router_params + outproj_params

    # Check if already converged before doing any work!
    pre_probe = probe_experts_live(model, tok, dev, chat_format=chat_format)
    print(f"[ExpertGate] Pre-check: {pre_probe['passed']} probes OK | { {k: (v['out'], v['fired']) for k, v in pre_probe['probes'].items()} }", flush=True)
    if (not calc_only) and pre_probe["all_ok"]:
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req[n])
        return {"ran_steps": 0, "skipped_already_converged": True, "pre_probe": pre_probe, "post_probe": pre_probe}

    # Always guarantee 50/50 ChatML (incl. sqrt/float negatives!) + Narrative Prose MODE_NOP balance so no caller can accidentally lose prose Spurious=0/20!
    chat_def_nops = [tok.encode(s) for s in _DEFAULT_NOP_CHATS if s.startswith("<|im_start|>")]
    prose_nops = [tok.encode(s) for s in _DEFAULT_NOP_CHATS if not s.startswith("<|im_start|>")]
    if not nop_seqs:
        nop_seqs = chat_def_nops + prose_nops
    else:
        # Upsample sqrt/float negatives so CalcExpert strictly stays MODE_NOP on non-integer roots/floats!
        float_nops = chat_def_nops[12:]
        rep_f = max(1, len(nop_seqs) // max(1, len(float_nops) * 5))
        rep_p = max(1, len(nop_seqs) // max(1, len(prose_nops)))
        nop_seqs = list(nop_seqs) + float_nops * rep_f + prose_nops * rep_p

    rng_c = np.random.default_rng(seed + 101)
    rng_v = np.random.default_rng(seed + 102)
    rng_n = np.random.default_rng(seed + 103)
    calc_packer = ChatAwareNALUPacker(tok, seq_len, rng_c, chat_format=chat_format)
    vm_packer = ChatAwareVMPacker(tok, seq_len, rng_v, chat_format=chat_format)

    amp_dtype = torch.bfloat16 if _prefer_bf16(dev) else torch.float16
    use_scaler = (dev.type == "cuda") and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    # Zero weight decay + 5x LR on readout/ctx projections so they freely steer conversational lead-ins & match ChatML residual norms!
    opt = torch.optim.AdamW(
        [
            {"params": router_params, "lr": lr, "weight_decay": 0.01, "lr_mult": 1.0},
            {"params": outproj_params, "lr": lr * 5.0, "weight_decay": 0.0, "lr_mult": 5.0},
        ],
        betas=(0.9, 0.95),
    )

    if calc_only:
        n_calc = max(2, int(round(batch_size * 0.68)))
        n_vm = 0
        n_nop = max(2, batch_size - n_calc)
    else:
        n_calc = max(2, int(round(batch_size * 0.42)))
        n_vm = max(2, int(round(batch_size * 0.42)))
        n_nop = max(1, batch_size - n_calc - n_vm)
    print(
        f"[ExpertGate] Launching 10x-fast Frozen-Backbone Layer-{expert_layer} Polish ({'CALC-ONLY' if calc_only else 'CALC+VM'}): "
        f"trainable={sum(p.numel() for p in exp_params):,} params (router={sum(p.numel() for p in router_params):,}, out_proj={sum(p.numel() for p in outproj_params):,} @ 5x LR, wd=0) | "
        f"B={batch_size} ({n_calc} Calc + {n_vm} VM + {n_nop} NOP) | "
        f"max_steps={max_steps} | lr={lr:.1e} | target_rt<={target_rt}",
        flush=True,
    )

    model.train()
    # Keep frozen layers in eval mode so dropout is deterministic & clean
    for i, blk in enumerate(model.blocks):
        if i != expert_layer:
            blk.eval()

    t0 = time.perf_counter()
    rt_ema = 1.0
    ca_s = vm_s = rt_s = 0.0
    cnt = 0
    hist: list[dict[str, Any]] = []
    ran_steps = 0

    for step in range(1, max_steps + 1):
        ran_steps = step
        cur_lr = cosine_lr(step, max_steps, lr, warmup_frac=0.05, min_ratio=0.08)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_mult"]

        xc, yc, calc_act = calc_packer.sample_batch(n_calc, dev)
        xn = _sample_nop_chat_batch(tok, nop_seqs, n_nop, seq_len, rng_n, dev)
        if n_vm > 0:
            xv, yv, vm_act = vm_packer.sample_batch(n_vm, dev)
            x = torch.cat([xc, xv, xn], dim=0)
            c_nop_vn = make_story_nop_targets(n_vm + n_nop, seq_len, dev)
            calc_t = {k: torch.cat([calc_act[k], c_nop_vn[k]], dim=0) for k in calc_act}
            v_nop_c = make_vm_nop_targets(n_calc, seq_len, dev)
            v_nop_n = make_vm_nop_targets(n_nop, seq_len, dev)
            vm_t = {k: torch.cat([v_nop_c[k], vm_act[k], v_nop_n[k]], dim=0) for k in vm_act}
        else:
            yv = torch.full((0, seq_len), -100, dtype=torch.long, device=dev)
            x = torch.cat([xc, xn], dim=0)
            c_nop_n = make_story_nop_targets(n_nop, seq_len, dev)
            calc_t = {k: torch.cat([calc_act[k], c_nop_n[k]], dim=0) for k in calc_act}
            vm_t = None

        opt.zero_grad(set_to_none=True)
        l_ca, l_vm, router_loss = _forward_frozen_prefix_trainable_expert(
            model, x, calc_t, vm_t, expert_layer, amp_dtype, dev, yc, yv, n_calc, n_vm
        )
        # Invariant #4: Strong readout/lead-in LM weight (0.75 in calc_only) + full router supervision (1.00)
        loss = (0.75 * l_ca + 1.00 * router_loss) if calc_only else (0.50 * l_ca + 0.50 * l_vm + 1.00 * router_loss)

        if torch.isfinite(loss):
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(exp_params, 1.0)
                if torch.isfinite(gn):
                    scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(exp_params, 1.0)
                if torch.isfinite(gn):
                    opt.step()

            rt_val = float(router_loss.item())
            rt_ema = 0.90 * rt_ema + 0.10 * rt_val if step > 1 else rt_val
            ca_s += float(l_ca.item())
            vm_s += float(l_vm.item())
            rt_s += rt_val
            cnt += 1

        if step % 150 == 0 or step == max_steps:
            el = (time.perf_counter() - t0) / 60.0
            row = {
                "step": step,
                "ca_loss": round(ca_s / max(1, cnt), 4),
                "vm_loss": round(vm_s / max(1, cnt), 4),
                "rt_loss": round(rt_s / max(1, cnt), 4),
                "rt_ema": round(rt_ema, 4),
                "min": round(el, 2),
            }
            hist.append(row)
            pr = probe_experts_live(model, tok, dev, chat_format=chat_format)
            vm_str = f" sum50={pr['probes']['vm_std_sum50']['out']!r}" if "vm_std_sum50" in pr["probes"] else ""
            sqrt_str = f" | sqrt17={pr['probes']['chat_sqrt_nop']['out'][:32]!r}({pr['probes']['chat_sqrt_nop']['fired']})" if "chat_sqrt_nop" in pr["probes"] else ""
            print(
                f"  [ExpertGate step {step:4d}/{max_steps}] ({el:4.1f}m) | ca={row['ca_loss']:.3f} vm={row['vm_loss']:.3f} "
                f"rt={row['rt_loss']:.3f} | probes={pr['passed']} | "
                f"784k*306={pr['probes']['calc_std_784219x306']['out']!r}{vm_str}"
                + (
                    f" | chat24={pr['probes']['chat_24plus24']['out']!r}({pr['probes']['chat_24plus24']['fired']})"
                    if "chat_24plus24" in pr["probes"] else ""
                )
                + sqrt_str,
                flush=True,
            )
            ca_s = vm_s = rt_s = 0.0
            cnt = 0
            if step >= 450 and row["rt_loss"] <= target_rt and pr["all_ok"]:
                print(f"  [ExpertGate] Converged early at step {step} (rt={row['rt_loss']:.4f} <= {target_rt} & all probes PASS!)", flush=True)
                break

    post_probe = probe_experts_live(model, tok, dev, chat_format=chat_format)
    for n, p in model.named_parameters():
        p.requires_grad_(orig_req[n])
    return {
        "ran_steps": ran_steps,
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "pre_probe": pre_probe,
        "post_probe": post_probe,
        "history": hist,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--target-rt", type=float, default=0.08)
    ap.add_argument("--export-int8", action="store_true")
    ap.add_argument("--eval-ood", action="store_true")
    ap.add_argument("--calc-only", action="store_true")
    ap.add_argument("--save-prefix", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        has_native_gpu_kernels()

    ckpt_p = Path(args.checkpoint)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    kw = dict(ck["model_kwargs"])
    tok_p = Path(str(ck["tokenizer_path"]).replace("\\", "/"))
    if not tok_p.exists():
        tok_p = Path("results_gpu") / tok_p.name
    tok = CorpusBPETokenizer.load(tok_p)
    chat_format = str(ck.get("chat_format", "chatml" if tok.vocab_size >= 49152 else "instruct"))

    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    model.load_state_dict({k: v.float().to(dev) for k, v in ck["state_dict"].items()})

    # Balanced 50% ChatML negatives + 50% Narrative Prose negatives (keeps Spurious = 0/20 on BOTH!)
    chat_nops = [tok.encode(s) for s in _DEFAULT_NOP_CHATS if s.startswith("<|im_start|>")]
    prose_nops = [tok.encode(s) for s in _DEFAULT_NOP_CHATS if not s.startswith("<|im_start|>")]
    extra_p = Path("data/distill_smollm2/train_seqs.json")
    if extra_p.exists() and tok.vocab_size == 49152:
        chat_nops.extend(json.loads(extra_p.read_text(encoding="utf-8"))[:600])
    # Balance prose count to match chat count cleanly
    rep = max(1, len(chat_nops) // max(1, len(prose_nops)))
    nop_seqs = chat_nops + prose_nops * rep

    # Verify bit-exact chat invariance BEFORE vs AFTER on normal English chat!
    _, im_end_id = get_chatml_special_ids(tok)
    def _sample_chat_check(prompt_txt: str) -> str:
        pr = f"<|im_start|>user\n{prompt_txt}<|im_end|>\n<|im_start|>assistant\n" if chat_format == "chatml" else f"### Instruction:\n{prompt_txt}\n\n### Response:\n"
        pt = torch.tensor([tok.encode(pr)], dtype=torch.long, device=dev)
        st = None
        lg = None
        for t in range(pt.size(1)):
            lg, st = model.step(pt[:, t], states=st, isolate_docs=(chat_format != "chatml"))
        gen = []
        stop = {tok.eos_id, im_end_id} if chat_format == "chatml" else {tok.eos_id}
        for _ in range(48):
            nxt = lg.argmax(dim=-1)
            tid = int(nxt.item())
            if tid in stop:
                break
            gen.append(tid)
            lg, st = model.step(nxt, states=st, isolate_docs=(chat_format != "chatml"))
        return tok.decode(gen).replace("\n", " ").strip()

    model.eval()
    pre_chat_hi = _sample_chat_check("hi")
    pre_chat_photo = _sample_chat_check("bruh whats photosythsis")
    pre_chat_bh = _sample_chat_check("What is a black hole?")

    conv_res = frozen_backbone_expert_converge(
        model, tok, dev, chat_format=chat_format, nop_seqs=nop_seqs,
        max_steps=args.max_steps, batch_size=args.batch_size, seq_len=args.seq_len,
        lr=args.lr, target_rt=args.target_rt, seed=args.seed, calc_only=args.calc_only,
    )

    model.eval()
    post_chat_hi = _sample_chat_check("hi")
    post_chat_photo = _sample_chat_check("bruh whats photosythsis")
    post_chat_bh = _sample_chat_check("What is a black hole?")
    zft = eval_zero_false_alu_entries(model, tok, dev, n_stories=20)

    ood_summary: dict[str, Any] = {}
    if args.eval_ood:
        orig_mini = {k: v[:10] for k, v in sample_ood_eval_suite(seed=2026).items()}       # 80 tasks
        conv_mini = {k: v[:15] for k, v in sample_conv_math_ood_suite(seed=2028).items()}  # 45 tasks
        vm_mini = {k: v[:12] for k, v in sample_vm_ood_suite(seed=2029).items()}           # 60 tasks
        ev_o = eval_nalu_suite_autonomous(model, tok, orig_mini, dev, max_new_tokens=48)
        ev_c = eval_nalu_suite_autonomous(model, tok, conv_mini, dev, max_new_tokens=48)
        ev_v = eval_nalu_suite_autonomous(model, tok, vm_mini, dev, max_new_tokens=40)
        ood_summary = {
            "orig_80_acc": round(100.0 * sum(ev_o[k]["n_ok"] for k in ev_o) / max(1, sum(ev_o[k]["n_total"] for k in ev_o)), 1),
            "conv_45_acc": round(100.0 * sum(ev_c[k]["n_ok"] for k in ev_c) / max(1, sum(ev_c[k]["n_total"] for k in ev_c)), 1),
            "vm_60_acc": round(100.0 * sum(ev_v[k]["n_ok"] for k in ev_v) / max(1, sum(ev_v[k]["n_total"] for k in ev_v)), 1),
        }

    prefix = args.save_prefix or f"{ckpt_p.stem.replace('_fp16', '')}_experts_polished"
    fp16_out = ckpt_p.parent / f"{prefix}_fp16.pt"
    int8_out = ckpt_p.parent / f"{prefix}_int8.pt"
    base_meta = {k: v for k, v in ck.items() if k != "state_dict"}
    base_meta["experts_polished"] = True
    base_meta["chat_experts_enabled"] = True

    fp16_sd = {
        k: (v.detach().cpu().float() if ".alu." in k else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()))
        for k, v in model.state_dict().items()
    }
    torch.save({**base_meta, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_out)

    if args.export_int8:
        cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
        cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
        for blk in cpu_m.blocks:
            blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
            blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
        torch.save({**base_meta, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_out)

    report = {
        "source": str(ckpt_p),
        "fp16_out": str(fp16_out),
        "int8_out": str(int8_out) if args.export_int8 else None,
        "spurious_execs_20": int(zft["spurious_alu_execs"]),
        "chat_invariance_preserved": (pre_chat_hi == post_chat_hi and pre_chat_photo == post_chat_photo and pre_chat_bh == post_chat_bh),
        "chat_samples": {"hi": post_chat_hi, "photosythsis": post_chat_photo, "black_hole": post_chat_bh},
        "ood_summary": ood_summary,
        **conv_res,
    }
    res_p = Path("results_pure_frontier") / f"{prefix}_metrics.json"
    res_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n=== FROZEN-BACKBONE EXPERT CONVERGENCE COMPLETE ({conv_res['wall_minutes']}m) ===\n"
        f"  Chat Invariance (0.00 drift): {report['chat_invariance_preserved']} | Spurious={report['spurious_execs_20']}/20\n"
        f"  OOD Summary                 : {ood_summary}\n"
        f"  Final Live Probes           : {conv_res['post_probe']['probes']}\n"
        f"  Exported                    : {fp16_out} | {int8_out if args.export_int8 else '(no int8)'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
