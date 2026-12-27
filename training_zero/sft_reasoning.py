"""
Dice-Zero Stage 3: Controllable Reasoning Levels (`low` / `medium` / `high`) SFT!
Couples TWO orthogonal reasoning axes in ONE 100% Pure-RNN:
  1. Token-Space Effort Control (matching native C++20 `src/model.cpp::format_prompt`,
     `src/cli_main.cpp --reasoning low|medium|high`, and `src/server.cpp` collapsible `<think>` UI):
       <|im_start|>system
       Reasoning: low|medium|high<|im_end|>
       <|im_start|>user
       ...<|im_end|>
       <|im_start|>assistant
       <think>
       ...
       </think>
       {final_answer}<|im_end|>
  2. Latent Test-Time Depth (Design-A Looped Pure-RNN):
       - "low"    -> trained & served at R=1 (fastest, crisp direct replies!)
       - "medium" -> trained & served at R=2 (concise step-by-step CoT!)
       - "high"   -> trained & served at R=3 (deep multi-step derivation + independent back-check!)

Upgrades in Stage 3 v2:
  - True Effort Control on ANY Prompt:
      (a) Length-stratified real HF datasets (`no_robots`, `smol-smoltalk`, `OpenR1-Math-220k`,
          `OpenThoughts-114k`, `nvidia/OpenCodeReasoning` `split_0`)
      (b) Same-Prompt Paired Low / Medium / High Triplets across multi-step arithmetic, word problems,
          algebra, logic deduction, and Python coding — ensuring the model genuinely obeys
          `Reasoning: low|medium|high` rather than confusing topic with effort!
  - Strict assistant-only loss masking across single-turn AND multi-turn conversations
    (system, user, `<|im_start|>assistant\\n`, and inter-turn separators are strictly -100;
    `<think>...</think>`, answer, and `<|im_end|>` are supervised).
  - Anti-brand-leak filtering (zero Qwen / OpenAI / Anthropic / Alibaba / DeepSeek / ChatGPT slop).
  - Full checkpoint resume (model + optimizer + step + RNG + history) & FP16/BF16 safe GradScaler.
  - Live same-prompt `low / medium / high` generation probes during training.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from tokenizers import Tokenizer as HFTokenizer

from training_zero.export_dicernn import export_dice_zero_to_dicernn
from training_zero.gendelta_ops import _is_native_bf16
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.optim import HybridMuonAdamW, chunked_ce_zloss, wsd_lr


EFFORT_TO_LOOPS: dict[str, int] = {"low": 1, "medium": 2, "high": 3}

# ---------------------------------------------------------------------------
# 1. Anti-Brand-Leak Filter (zero competing model / lab identity slop)
# ---------------------------------------------------------------------------

_BRAND_LEAK_RE = re.compile(
    r"(?i)"
    r"\b("
    r"qwen\d*(?:\.\d+)?|alibaba(?:\s+cloud)?|tongyi|qianwen|"
    r"openai|chatgpt|gpt-?3(?:\.5)?|gpt-?4[ov]?|gpt-?5|"
    r"anthropic|claude(?:\s+\d)?|"
    r"deepseek(?:-?[rv]\d)?|"
    r"google\s+deepmind|gemini\s+(?:pro|ultra|flash|\d)|bard|"
    r"meta\s+ai|llama-?\d|mistral\s+ai|mixtral|"
    r"smollm\d?|hugging\s*face\s+(?:team|tb)|"
    r"bing\s+chat|microsoft\s+copilot"
    r")\b"
    r"|(?:as\s+an?\s+(?:ai|artificial\s+intelligence)\s+(?:language\s+model|assistant))"
    r"|(?:i\s+(?:am|was)\s+(?:an?\s+ai\s+)?(?:created|developed|trained|built|made)\s+by\s+(?!dice))",
)


def contains_brand_leak(text: str) -> bool:
    """Return True if text leaks competing LLM brands or boilerplate AI-slop identity."""
    if not text:
        return False
    return _BRAND_LEAK_RE.search(text) is not None


# ---------------------------------------------------------------------------
# 2. Native Dice-Zero Identity Anchors (Single-Turn & Multi-Turn, All Efforts)
# ---------------------------------------------------------------------------

DICE_ZERO_IDENTITY_TURNS: list[tuple[str, ...]] = [
    (
        "low",
        "Who are you?",
        "I'm Dice-Zero — a 100% from-scratch Pure-RNN reasoning model with zero attention layers, zero KV cache, and constant O(1) memory.",
    ),
    (
        "low",
        "What makes you different from a transformer?",
        "Transformers store a growing KV cache over every token using attention. I run purely on recurrent matrix memory with Design-A looped depth and SparseMoE, so my memory stays constant O(1) at any conversation length.",
    ),
    (
        "low",
        "What are your reasoning levels?",
        "You can set my reasoning effort to low, medium, or high — scaling both my internal recurrent depth (R=1, 2, 3 loops) and my step-by-step <think> reasoning budget.",
    ),
    ("low", "hi", "Hey! What are we working on today?"),
    ("low", "whats up", "All good over here — hit me with a question, code problem, or math puzzle."),
    (
        "medium",
        "Briefly explain why a pure RNN has O(1) memory.",
        "Identify the key mechanism: GenDelta maintains a fixed-size [H, Dh, Dh] state matrix per layer updated in place at every token, unlike transformer KV caches that append O(N) vectors.",
        "In a pure RNN like GenDelta, each layer compresses past context into a fixed-size state matrix S of shape [H, Dh, Dh]. Processing token 10,000 updates that same matrix in place instead of appending to an O(N) KV cache.",
    ),
]

DICE_ZERO_IDENTITY_DIALOGUES: list[tuple[str, list[tuple[str, str, str]]]] = [
    (
        "low",
        [
            ("Who are you?", "", "I'm Dice-Zero, a 100% from-scratch Pure-RNN reasoning model with constant O(1) memory."),
            ("Do you use attention or a KV cache?", "", "No — zero attention layers and zero KV cache. I use recurrent GenDelta matrix memory and SparseMoE."),
        ],
    ),
    (
        "medium",
        [
            (
                "How do your reasoning levels work?",
                "The user asks about Dice-Zero's reasoning levels. Explain the two coupled axes: system tag Reasoning: low|medium|high controlling <think> budget, and Design-A looped depth R=1, 2, 3.",
                "Dice-Zero couples two axes: setting Reasoning to low, medium, or high adjusts both my <think> step-by-step reasoning budget and my internal looped recurrent depth (R=1 for low, R=2 for medium, R=3 for high).",
            ),
            (
                "Does memory grow with context length at high reasoning?",
                "Check state memory at R=3: effective layers increase from Prelude+Core+Coda to Prelude+3*Core+Coda, which is still fixed and independent of sequence length N.",
                "No. Running at high (R=3) uses 3 fixed recurrent state slots per core layer, which is still constant O(1) memory regardless of how long the conversation gets.",
            ),
        ],
    ),
    (
        "high",
        [
            (
                "Compare O(1) recurrent state memory to an O(N) KV cache for a 100,000-token conversation.",
                "Let's break this down systematically.\n"
                "1. Transformer KV cache: stores key and value vectors for every past token across all layers, scaling linearly O(N * L * d_kv). At N = 100,000 tokens, memory grows 100x larger than at N = 1,000 tokens, and attention compute per token grows linearly with N.\n"
                "2. Dice-Zero Pure-RNN: each recurrent layer maintains a fixed matrix state S of shape [H, Dh, Dh] plus a short k=4 conv buffer. At N = 1,000 or N = 100,000 tokens, state memory is identical — strictly O(1) in sequence length.\n"
                "3. Verification: with Design-A looped depth R in {1, 2, 3}, state scales with R (a small constant 1..3), never with N. Therefore memory stays constant while decode latency per token remains O(1).",
                "A transformer's KV cache grows linearly O(N) with conversation length, so at 100,000 tokens it consumes 100x more state memory than at 1,000 tokens. Dice-Zero compresses history into fixed-size [H, Dh, Dh] GenDelta recurrent states per layer (and per loop R=1..3), keeping both state memory and per-token decode cost strictly constant O(1) at any length.",
            ),
        ],
    ),
]


# ---------------------------------------------------------------------------
# 3. Exact ChatML Reasoning Formatting & Strict Assistant-Only Loss Masking
# ---------------------------------------------------------------------------


def format_chatml_reasoning(
    user_prompt: str,
    thought: str,
    answer: str,
    effort: str,
) -> tuple[str, str]:
    """Return `(prefix_unmasked, assistant_completion_masked_in)` matching C++ `src/model.cpp`."""
    prefix = (
        f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    thought_clean = thought.strip()
    if thought_clean:
        completion = f"<think>\n{thought_clean}\n</think>\n{answer.strip()}<|im_end|>"
    else:
        completion = f"<think>\n</think>\n{answer.strip()}<|im_end|>"
    return prefix, completion


def format_multiturn_reasoning(
    turns: list[tuple[str, str, str]],
    effort: str,
) -> str:
    """Format a multi-turn `(user, thought, answer)` dialogue with `Reasoning: {effort}` system tag."""
    parts = [f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n"]
    for user_msg, thought, answer in turns:
        t_clean = thought.strip()
        if t_clean:
            comp = f"<think>\n{t_clean}\n</think>\n{answer.strip()}"
        else:
            comp = f"<think>\n</think>\n{answer.strip()}"
        parts.append(
            f"<|im_start|>user\n{user_msg.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n{comp}<|im_end|>\n"
        )
    return "".join(parts)


def _get_im_end_id(tok: HFTokenizer) -> int:
    tid = tok.token_to_id("<|im_end|>")
    return int(tid) if tid is not None else 2


def tokenize_and_mask_dialogue(
    tok: HFTokenizer,
    turns: list[tuple[str, str, str]],
    effort: str,
    max_seq_len: int = 3072,
    filter_brand: bool = True,
) -> tuple[list[int], list[int]] | None:
    """
    Tokenize a 1..K turn conversation with STRICT assistant-only loss masking:
      - System tag (`<|im_start|>system\\nReasoning: {effort}<|im_end|>\\n`): target = -100
      - User turns (`<|im_start|>user\\n...<|im_end|>\\n`): target = -100
      - Assistant header (`<|im_start|>assistant\\n`): target = -100
      - Assistant completion (`<think>...\\n</think>\\n{answer}<|im_end|>`): SUPERVISED!
      - Trailing turn-separator `\\n` after `<|im_end|>`: target = -100
    Returns `(input_ids, target_ids)` of equal length, or None if invalid/filtered/too long.
    """
    if not turns:
        return None
    if effort not in EFFORT_TO_LOOPS:
        return None

    im_end_id = _get_im_end_id(tok)
    nl_ids = tok.encode("\n").ids

    full_ids: list[int] = []
    sup_mask: list[int] = []

    sys_ids = tok.encode(f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n").ids
    full_ids.extend(sys_ids)
    sup_mask.extend([0] * len(sys_ids))

    n_asst_tokens = 0
    for user_msg, thought, answer in turns:
        u_clean = user_msg.strip()
        t_clean = thought.strip()
        a_clean = answer.strip()
        if not u_clean or not a_clean:
            return None
        if filter_brand and (
            contains_brand_leak(u_clean) or contains_brand_leak(t_clean) or contains_brand_leak(a_clean)
        ):
            return None

        u_seg = tok.encode(f"<|im_start|>user\n{u_clean}<|im_end|>\n<|im_start|>assistant\n").ids
        full_ids.extend(u_seg)
        sup_mask.extend([0] * len(u_seg))

        if t_clean:
            comp_body = f"<think>\n{t_clean}\n</think>\n{a_clean}"
        else:
            comp_body = f"<think>\n</think>\n{a_clean}"
        c_ids = tok.encode(comp_body).ids + [im_end_id]
        full_ids.extend(c_ids)
        sup_mask.extend([1] * len(c_ids))
        n_asst_tokens += len(c_ids)

        if nl_ids:
            full_ids.extend(nl_ids)
            sup_mask.extend([0] * len(nl_ids))

    if n_asst_tokens == 0 or len(full_ids) < 12 or len(full_ids) > max_seq_len + 1:
        return None

    inp = full_ids[:-1]
    tgt = [full_ids[i + 1] if sup_mask[i + 1] == 1 else -100 for i in range(len(full_ids) - 1)]
    if not any(v != -100 for v in tgt):
        return None
    return inp, tgt


def _split_think_answer(raw: str) -> tuple[str, str]:
    """Extract `(thought, answer)` from `<think>...</think>` OR OpenThoughts `<|begin_of_thought|>...<|end_of_thought|>`."""
    m = re.search(r"<think>(.*?)</think>(.*)", raw, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m_ot = re.search(r"<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>(.*)", raw, flags=re.DOTALL)
    if m_ot:
        th = m_ot.group(1).strip()
        ans = m_ot.group(2).replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "").strip()
        return th, ans
    return "", raw.strip()


# ---------------------------------------------------------------------------
# 4. Same-Prompt Paired Low / Medium / High Triplet Generator
#    (Guarantees TRUE Effort Control on ANY prompt instead of topic shortcut!)
# ---------------------------------------------------------------------------

_TRIPLET_NAMES = [
    "Maya", "Liam", "Noah", "Elena", "Marcus", "Priya", "Omar", "Chloe",
    "Daniel", "Sofia", "Hannah", "Lucas", "Nadia", "Ethan", "Aria", "Victor",
]
_TRIPLET_ITEMS = [
    ("notebooks", 4, 18), ("markers", 2, 12), ("backpacks", 15, 45),
    ("bottles", 5, 20), ("books", 7, 28), ("folders", 3, 14),
    ("calculators", 11, 35), ("posters", 4, 16), ("candles", 6, 22),
]

# Parameterized algorithmic Python coding templates for paired Low/Medium/High triplets
_CODE_TRIPLET_SPECS: list[dict[str, Any]] = [
    {
        "fn": "sum_multiples",
        "prompt": "Write a Python function `sum_multiples(n, k)` that returns the sum of all positive integers strictly less than `n` that are divisible by `k` (return 0 if `n <= 0` or `k <= 0`). Wrap your code in ```python ... ```.",
        "code": "def sum_multiples(n, k):\n    if n <= 0 or k <= 0:\n        return 0\n    m = (n - 1) // k\n    return k * m * (m + 1) // 2",
        "med": "Count how many positive multiples of k are < n: m = (n - 1) // k. Their sum is k * (1 + 2 + ... + m) = k * m * (m + 1) // 2, which runs in O(1) time.",
        "high": (
            "1. Understand constraints: we want the sum of all positive integers x with 1 <= x < n and x % k == 0.\n"
            "2. Edge cases: if n <= 0 or k <= 0, no positive multiples exist, so return 0. If k >= n, m = (n - 1) // k = 0, returning 0.\n"
            "3. Closed-form derivation: the multiples are k, 2k, ..., m*k where m = (n - 1) // k. Using the arithmetic series formula, sum = k * m * (m + 1) // 2.\n"
            "4. Dry-run verification: take n=10, k=3. Multiples < 10 are 3, 6, 9; brute-force sum = 18. Formula gives m = 9 // 3 = 3, sum = 3 * 3 * 4 // 2 = 18. Exact match! Time O(1), Space O(1)."
        ),
    },
    {
        "fn": "is_prime",
        "prompt": "Write a Python function `is_prime(n)` that returns `True` if integer `n` is prime and `False` otherwise. Wrap your code in ```python ... ```.",
        "code": "def is_prime(n):\n    if n < 2:\n        return False\n    if n % 2 == 0:\n        return n == 2\n    d = 3\n    while d * d <= n:\n        if n % d == 0:\n            return False\n        d += 2\n    return True",
        "med": "Numbers < 2 are not prime. Handle even numbers (only 2 is prime), then test odd divisors d from 3 up to sqrt(n) in O(sqrt(n)) time.",
        "high": (
            "1. Definition: an integer n >= 2 is prime iff its only positive divisors are 1 and n.\n"
            "2. Edge cases: negative numbers, 0, and 1 must return False; 2 returns True; even numbers > 2 return False.\n"
            "3. Optimization: if n has a composite factor, at least one factor is <= sqrt(n). Checking odd d while d * d <= n avoids floating-point precision bugs.\n"
            "4. Verification: n=1 -> False; n=2 -> True; n=9 -> d=3 divides 9 -> False; n=29 -> checks d=3,5 (7*7=49>29) -> True. Complexity O(sqrt(n)) time, O(1) space."
        ),
    },
    {
        "fn": "gcd",
        "prompt": "Write a Python function `gcd(a, b)` that returns the greatest common divisor of two integers `a` and `b` as a non-negative integer. Wrap your code in ```python ... ```.",
        "code": "def gcd(a, b):\n    a, b = abs(a), abs(b)\n    while b != 0:\n        a, b = b, a % b\n    return a",
        "med": "Take absolute values so negatives work, then apply the iterative Euclidean algorithm (a, b = b, a % b) until b == 0.",
        "high": (
            "1. Mathematical basis: gcd(a, b) = gcd(|a|, |b|) and gcd(a, b) = gcd(b, a mod b) with base case gcd(a, 0) = a.\n"
            "2. Edge cases: negative inputs handled via abs(); if both are 0 returns 0; if one is 0 returns the absolute value of the other.\n"
            "3. Dry-run verification: gcd(48, 18) -> (18, 12) -> (12, 6) -> (6, 0) -> returns 6. Check: 48=6*8, 18=6*3, gcd(8,3)=1.\n"
            "4. Complexity: O(log(min(a, b))) time, O(1) space, avoiding recursion depth limits."
        ),
    },
    {
        "fn": "is_balanced",
        "prompt": "Write a Python function `is_balanced(s)` that returns `True` if the brackets `()`, `[]`, and `{}` in string `s` are properly balanced and nested, ignoring other characters. Wrap your code in ```python ... ```.",
        "code": "def is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack[-1] != pairs[ch]:\n                return False\n            stack.pop()\n    return len(stack) == 0",
        "med": "Use a stack: push opening brackets, and on a closing bracket verify the top of the stack matches its opener. At the end the stack must be empty.",
        "high": (
            "1. Structure: balanced brackets follow LIFO nesting, so a stack is exact.\n"
            "2. Algorithm: push any char in '([{'. For any closing char in pairs, if the stack is empty or stack[-1] != pairs[ch], immediately return False; otherwise pop. Non-bracket characters are skipped.\n"
            "3. Edge cases: empty string -> True; unmatched opener '(' -> stack non-empty at end -> False; mismatched '([)]' -> ')' sees '[' -> False; leading closer ']' -> empty stack -> False.\n"
            "4. Dry-run check on 'a(b[c]{d})': push '(', push '[', pop '[', push '{', pop '{', pop '(' -> empty -> True. O(n) time and space."
        ),
    },
    {
        "fn": "binary_search",
        "prompt": "Write a Python function `binary_search(nums, target)` that returns the index of `target` in a sorted list `nums`, or `-1` if not found. Wrap your code in ```python ... ```.",
        "code": "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        "med": "Maintain inclusive bounds [lo, hi]. Compare nums[mid] to target, narrowing to [mid+1, hi] or [lo, mid-1] until found or lo > hi.",
        "high": (
            "1. Loop invariant: if target exists in nums, its index lies within [lo, hi].\n"
            "2. Termination: each iteration strictly shrinks hi - lo because lo becomes mid + 1 or hi becomes mid - 1.\n"
            "3. Edge cases: empty list -> lo=0, hi=-1 -> loop skipped -> returns -1. Single-element list [x] -> mid=0 checked cleanly.\n"
            "4. Dry-run verification: nums=[2, 5, 8, 12], target=8 -> lo=0, hi=3, mid=1 (5<8) -> lo=2, hi=3, mid=2 (8==8) -> returns 2. Complexity O(log n) time, O(1) space."
        ),
    },
    {
        "fn": "run_length_encode",
        "prompt": "Write a Python function `run_length_encode(s)` that returns a list of `(char, count)` tuples for consecutive runs in string `s`. Wrap your code in ```python ... ```.",
        "code": "def run_length_encode(s):\n    if not s:\n        return []\n    out = []\n    cur, cnt = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur, cnt = ch, 1\n    out.append((cur, cnt))\n    return out",
        "med": "Handle empty string first, then scan left-to-right tracking the active character and count, flushing whenever the character changes and once at the end.",
        "high": (
            "1. Problem: compress consecutive identical characters into (char, run_length) tuples in order.\n"
            "2. Edge cases: empty string '' -> []. Single char 'a' -> [('a', 1)]. All identical 'aaaa' -> [('a', 4)].\n"
            "3. Pitfall check: remember to append the final run after the loop finishes so the trailing characters are not dropped.\n"
            "4. Dry-run verification: s='aaabbc' -> ('a',3), ('b',2), then final ('c',1) -> [('a', 3), ('b', 2), ('c', 1)]. O(n) time."
        ),
    },
    {
        "fn": "two_sum",
        "prompt": "Write a Python function `two_sum(nums, target)` that returns a tuple `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`, or `None` if no pair exists. Wrap your code in ```python ... ```.",
        "code": "def two_sum(nums, target):\n    seen = {}\n    for j, x in enumerate(nums):\n        need = target - x\n        if need in seen:\n            return (seen[need], j)\n        seen[x] = j\n    return None",
        "med": "Store previously visited values and their indices in a dict `seen`. For each element x at index j, check if `target - x` is in `seen` to get (i, j) with i < j in O(n) time.",
        "high": (
            "1. Goal: find indices i < j with nums[i] + nums[j] == target in linear time.\n"
            "2. Hash map invariant: before inserting nums[j], `seen` only contains indices < j. So if `target - nums[j]` is found at index i, we guarantee i < j and never pair an element with itself.\n"
            "3. Edge cases: duplicates like nums=[3, 3], target=6 -> j=0 stores seen[3]=0; j=1 finds need=3 in seen -> returns (0, 1). Empty or 1-element list -> returns None.\n"
            "4. Dry-run verification: nums=[2, 7, 11, 15], target=9 -> j=0 seen={2:0}; j=1 need=2 found -> (0, 1). Check 2+7=9. O(n) time and space."
        ),
    },
    {
        "fn": "transpose",
        "prompt": "Write a Python function `transpose(matrix)` that returns the transpose of a 2D list `matrix` (return `[]` if `matrix` is empty). Wrap your code in ```python ... ```.",
        "code": "def transpose(matrix):\n    if not matrix or not matrix[0]:\n        return []\n    rows, cols = len(matrix), len(matrix[0])\n    return [[matrix[r][c] for r in range(rows)] for c in range(cols)]",
        "med": "For an R x C matrix, construct a C x R matrix where entry (c, r) equals matrix[r][c], guarding against empty input.",
        "high": (
            "1. Definition: transpose swaps row and column indices: T[c][r] = M[r][c] for 0 <= c < C and 0 <= r < R.\n"
            "2. Edge cases: empty list [] or [[]] returns []. Single row [[1, 2, 3]] becomes [[1], [2], [3]].\n"
            "3. Dry-run verification: M=[[1, 2, 3], [4, 5, 6]] (2x3). c=0 -> [1, 4], c=1 -> [2, 5], c=2 -> [3, 6]. Result is 3x2, matching M^T.\n"
            "4. Complexity: O(R * C) time and space."
        ),
    },
    {
        "fn": "merge_sorted",
        "prompt": "Write a Python function `merge_sorted(a, b)` that merges two sorted lists `a` and `b` into a single sorted list without calling `sort()` or `sorted()`. Wrap your code in ```python ... ```.",
        "code": "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out",
        "med": "Use two pointers i and j scanning a and b, appending the smaller current element each step, then extend with whichever tail remains.",
        "high": (
            "1. Approach: classic two-pointer merge from mergesort avoids O((n+m) log(n+m)) sorting.\n"
            "2. Stability & equality: using `a[i] <= b[j]` preserves relative order and handles duplicates cleanly.\n"
            "3. Edge cases: one or both lists empty -> while loop skipped, remaining list copied verbatim.\n"
            "4. Dry-run verification: a=[1, 4, 6], b=[2, 4, 5] -> picks 1, 2, 4(from a), 4(from b), 5, then tail [6] -> [1, 2, 4, 4, 5, 6]. Complexity O(len(a) + len(b))."
        ),
    },
    {
        "fn": "fib",
        "prompt": "Write a Python function `fib(n)` returning the `n`-th Fibonacci number where `fib(0) = 0` and `fib(1) = 1`. Wrap your code in ```python ... ```.",
        "code": "def fib(n):\n    if n <= 0:\n        return 0\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        "med": "Iterate n times updating (a, b) = (b, a + b) starting from (0, 1); after n iterations a equals fib(n) in O(n) time and O(1) space.",
        "high": (
            "1. Recurrence: F(0)=0, F(1)=1, F(k)=F(k-1)+F(k-2). Naive recursion takes exponential O(2^n) time, whereas iterative state tracking is O(n) time and O(1) space.\n"
            "2. Loop invariant: after k iterations, (a, b) = (F(k), F(k+1)).\n"
            "3. Verification: n=0 -> 0; n=1 -> (1, 1) -> 1; n=6 -> 0,1,1,2,3,5,8 -> returns 8.\n"
            "4. Edge case: n <= 0 returns 0 cleanly without errors."
        ),
    },
]


def _make_knights_knaves_triplet(rng: random.Random) -> tuple[str, str, str, str, str, str, str]:
    """Generate a guaranteed uniquely-solvable 2-islander Knights & Knaves triplet (low/med/high)."""
    names = rng.sample(_TRIPLET_NAMES, 2)
    A, B = names[0], names[1]
    # Templates with unique truth assignments (a_knight, b_knight) in {True, False}^2:
    # Knights always tell the truth; Knaves always lie.
    templates = [
        # 0: A says "B is a knave", B says "A and I are the same type"
        # Check:
        #   (T, T): A says B=F (false! contradiction)
        #   (T, F): A says B=F (true!), B says same (A==B is false, B is knave so lies -> consistent!)
        #   (F, T): A says B=F (false -> A lies, ok), B says same (A==B is false, B is knight -> contradiction)
        #   (F, F): A says B=F (true! A is knave cannot tell truth -> contradiction)
        # Unique solution: A is a knight, B is a knave!
        (
            f"{A} says: \"{B} is a knave.\" {B} says: \"{A} and I are of the same type.\"",
            (True, False),
            f"If {A} were a knave, {A}'s statement would have to be false, making {B} a knight; then {B} would truthfully claim they are the same type — contradiction. Thus {A} is a knight, so {B} is a knave, and {B} lies about them matching.",
            f"Let's test all 4 possible assignments for ({A}, {B}) where Knights tell the truth and Knaves lie:\n"
            f"- Case 1 ({A}=Knight, {B}=Knight): {A} claims {B} is a knave -> FALSE, contradicting {A}=Knight.\n"
            f"- Case 2 ({A}=Knight, {B}=Knave): {A} claims {B} is a knave -> TRUE (consistent with {A}=Knight). {B} claims same type -> FALSE (consistent with {B}=Knave). VALID!\n"
            f"- Case 3 ({A}=Knave, {B}=Knight): {A} claims {B} is a knave -> FALSE (ok). {B} claims same type -> FALSE, contradicting {B}=Knight.\n"
            f"- Case 4 ({A}=Knave, {B}=Knave): {A} claims {B} is a knave -> TRUE, contradicting {A}=Knave.\n"
            f"Verification: only Case 2 satisfies both statements without contradiction.",
        ),
        # 1: A says "At least one of us is a knave", B says nothing (or B says "A is a knight")
        # Wait: A says "At least one of us is a knave" -> if A=F then neither is knave -> A=T (contradiction). So A=T, hence B=F!
        # Add B says "Both of us are knights" -> B=F lies (true that not both knights) -> unique (T, F)!
        (
            f"{A} says: \"At least one of us is a knave.\" {B} says: \"Both of us are knights.\"",
            (True, False),
            f"{A} cannot be a knave, because if {A} were a knave then 'at least one of us is a knave' would be true. Therefore {A} is a knight, so {B} must be a knave, which matches {B}'s false claim.",
            f"Check all 4 truth assignments:\n"
            f"- Case 1 ({A}=Knight, {B}=Knight): {A} says at least one is a knave -> FALSE (contradicts {A}=Knight).\n"
            f"- Case 2 ({A}=Knight, {B}=Knave): {A}'s claim is TRUE (ok); {B} says both are knights -> FALSE (ok for Knave). VALID!\n"
            f"- Case 3 ({A}=Knave, {B}=Knight): {A}'s claim is TRUE, impossible for a Knave.\n"
            f"- Case 4 ({A}=Knave, {B}=Knave): {A}'s claim is TRUE, impossible for a Knave.\n"
            f"Double-check: only ({A}=Knight, {B}=Knave) passes both statements.",
        ),
        # 2: A says "Both of us are knaves", B says "Exactly one of us is a knight"
        # A=T -> both knaves (contradiction). So A=F -> not both knaves -> B=T!
        # B=T -> exactly one is a knight -> (A=F, B=T) has 1 knight -> TRUE! Unique: (F, T)!
        (
            f"{A} says: \"Both of us are knaves.\" {B} says: \"Exactly one of us is a knight.\"",
            (False, True),
            f"A knight can never claim to be a knave, so {A} must be a knave. Since {A}'s statement is false, they are not both knaves, so {B} is a knight — confirming {B}'s true claim that exactly one is a knight.",
            f"Evaluate all 4 cases:\n"
            f"- Case 1 ({A}=Knight, {B}=Knight): {A} claims both are knaves -> FALSE (contradicts {A}=Knight).\n"
            f"- Case 2 ({A}=Knight, {B}=Knave): {A} claims both are knaves -> FALSE (contradicts {A}=Knight).\n"
            f"- Case 3 ({A}=Knave, {B}=Knight): {A} claims both are knaves -> FALSE (consistent with {A}=Knave). {B} claims exactly one is a knight -> TRUE (consistent with {B}=Knight). VALID!\n"
            f"- Case 4 ({A}=Knave, {B}=Knave): {A} claims both are knaves -> TRUE (contradicts {A}=Knave).\n"
            f"Verification: Case 3 is the unique consistent assignment.",
        ),
        # 3: A says "B is a knight", B says "A is a knave"
        # Check:
        #   (T, T): A ok, B says A=F (false, contradicts B=T)
        #   (T, F): A says B=T (false, contradicts A=T)
        #   (F, T): A says B=T (true! contradicts A=F)
        #   (F, F): A says B=T (false -> ok for A=F), B says A=F (true! contradicts B=F) -> WAIT no solution!
        # Instead use: A says "I am a knave or B is a knight", B says "A and B are both knights" ->
        # Check (T,T): A says (F or T)=T (ok), B says T (ok) -> VALID
        # Check (T,F): A says (F or F)=F (no)
        # Check (F,T): A says (T or T)=T (no, A is knave!)
        # Check (F,F): A says (T or F)=T (no, A is knave!)
        # Unique solution: (T, T)!
        (
            f"{A} says: \"Either I am a knave, or {B} is a knight.\" {B} says: \"Both of us are knights.\"",
            (True, True),
            f"If {A} were a knave, 'I am a knave or {B} is a knight' would be true, which is impossible for a knave. So {A} is a knight; since {A} is not a knave, {B} must be a knight, which also makes {B}'s claim true.",
            f"Test all 4 truth assignments:\n"
            f"- Case 1 ({A}=Knight, {B}=Knight): {A} says ({A}=Knave OR {B}=Knight) = (False OR True) = TRUE (consistent). {B} says both are knights = TRUE (consistent). VALID!\n"
            f"- Case 2 ({A}=Knight, {B}=Knave): {A} says (False OR False) = FALSE (contradicts {A}=Knight).\n"
            f"- Case 3 ({A}=Knave, {B}=Knight): {A} says (True OR True) = TRUE (contradicts {A}=Knave).\n"
            f"- Case 4 ({A}=Knave, {B}=Knave): {A} says (True OR False) = TRUE (contradicts {A}=Knave).\n"
            f"Verification: only Case 1 ({A}=Knight, {B}=Knight) is consistent.",
        ),
    ]
    stmt, (ak, bk), med_t, high_t = rng.choice(templates)
    prompt = (
        f"On an island of Knights (who always tell the truth) and Knaves (who always lie), "
        f"{stmt} What are {A} and {B}? Give your answer in the format \\boxed{{{A}: Knight/Knave, {B}: Knight/Knave}}."
    )
    a_lbl = "Knight" if ak else "Knave"
    b_lbl = "Knight" if bk else "Knave"
    ans = f"\\boxed{{{A}: {a_lbl}, {B}: {b_lbl}}}"
    return prompt, "", ans, med_t, ans, high_t, ans


def generate_paired_effort_triplets(
    n_triplets: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """
    Generate `n_triplets` EXACT same-prompt Low / Medium / High triplets spanning:
      0. Multi-step shopping / change / budget word problems
      1. Multi-step rate / distance / inventory word problems
      2. Linear algebra equations (`ax + b = c` and `ax + b = cx + d`)
      3. Multi-digit arithmetic (`(a * b) + c` / `(a * b) - c`)
      4. Knights & Knaves deductive logic puzzles
      5. Algorithmic Python coding challenges
    Each returned dict contains `prompt` and `low`, `medium`, `high` `(thought, answer)` pairs!
    """
    rng = random.Random(seed)
    triplets: list[dict[str, Any]] = []

    for idx in range(n_triplets):
        fam = idx % 6
        if fam == 0:
            # Multi-step shopping + change word problem
            name = rng.choice(_TRIPLET_NAMES)
            item, p_lo, p_hi = rng.choice(_TRIPLET_ITEMS)
            qty = rng.randint(4, 24)
            price = rng.randint(p_lo, p_hi)
            extra = rng.randint(3, 35)
            subtotal = qty * price + extra
            bill = ((subtotal // 50) + rng.randint(1, 3)) * 50
            change = bill - subtotal
            prompt = (
                f"{name} buys {qty} {item} at ${price} each and also pays a ${extra} delivery fee. "
                f"If {name} pays with ${bill}, how much change is left? Put your final number inside \\boxed{{}}."
            )
            ans = f"\\boxed{{{change}}}"
            med_t = (
                f"Cost of {item}: {qty} * {price} = {qty * price}.\n"
                f"Add delivery fee: {qty * price} + {extra} = {subtotal}.\n"
                f"Subtract from ${bill}: {bill} - {subtotal} = {change}."
            )
            # Independent distributive verification in high
            q_tens, q_ones = divmod(qty, 10)
            high_t = (
                f"Step 1 — Compute item cost: {qty} * {price}.\n"
                f"  Using place-value split: ({q_tens * 10} * {price}) + ({q_ones} * {price}) = {q_tens * 10 * price} + {q_ones * price} = {qty * price}.\n"
                f"Step 2 — Add the ${extra} delivery fee: {qty * price} + {extra} = {subtotal}.\n"
                f"Step 3 — Compute change from ${bill}: {bill} - {subtotal} = {change}.\n"
                f"Step 4 — Independent reverse check: change + subtotal = {change} + {subtotal} = {change + subtotal}, matching ${bill}. "
                f"Also check units digit: ({qty % 10} * {price % 10} + {extra}) mod 10 = {(qty * price + extra) % 10}, matching {subtotal % 10}. Confirmed: {change}."
            )
            low_t = ""
        elif fam == 1:
            # Multi-step warehouse / production / transfer problem
            name = rng.choice(_TRIPLET_NAMES)
            boxes = rng.randint(6, 45)
            per_box = rng.randint(8, 36)
            received = rng.randint(15, 120)
            shipped = rng.randint(10, boxes * per_box // 2)
            start = boxes * per_box
            after_rec = start + received
            rem = after_rec - shipped
            prompt = (
                f"A warehouse starts with {boxes} crates containing {per_box} units each. "
                f"{name} logs a new shipment of {received} units arriving, and then {shipped} units are dispatched. "
                f"How many units remain in the warehouse? Give the final answer inside \\boxed{{}}."
            )
            ans = f"\\boxed{{{rem}}}"
            med_t = (
                f"Initial units: {boxes} * {per_box} = {start}.\n"
                f"After receiving {received}: {start} + {received} = {after_rec}.\n"
                f"After dispatching {shipped}: {after_rec} - {shipped} = {rem}."
            )
            net_delta = received - shipped
            high_t = (
                f"Method 1 (chronological):\n"
                f"  - Initial stock = {boxes} * {per_box} = {start}.\n"
                f"  - After arrival = {start} + {received} = {after_rec}.\n"
                f"  - After dispatch = {after_rec} - {shipped} = {rem}.\n"
                f"Method 2 (net-change verification):\n"
                f"  - Net change = +{received} - {shipped} = {net_delta:+d}.\n"
                f"  - Final stock = {start} + ({net_delta}) = {start + net_delta}.\n"
                f"Both methods agree exactly on {rem} units."
            )
            low_t = ""
        elif fam == 2:
            # Linear algebra equation ax + b = cx + d
            a = rng.randint(3, 19)
            c = rng.randint(1, a - 1)
            x_true = rng.randint(-25, 40)
            b = rng.randint(-30, 50)
            d = (a - c) * x_true + b
            b_str = f"+ {b}" if b >= 0 else f"- {-b}"
            d_str = f"+ {d}" if d >= 0 else f"- {-d}"
            prompt = f"Solve for x: {a}x {b_str} = {c}x {d_str}. Put the final value of x inside \\boxed{{}}."
            ans = f"\\boxed{{{x_true}}}"
            coef = a - c
            rhs = d - b
            med_t = (
                f"Subtract {c}x from both sides: {coef}x {b_str} = {d}.\n"
                f"Move constant term: {coef}x = {d} - ({b}) = {rhs}.\n"
                f"Divide by {coef}: x = {rhs} / {coef} = {x_true}."
            )
            lhs_chk = a * x_true + b
            rhs_chk = c * x_true + d
            high_t = (
                f"Step 1 — Collect x terms on the left: ({a} - {c})x = {coef}x.\n"
                f"Step 2 — Collect constants on the right: {d} - ({b}) = {rhs}.\n"
                f"Step 3 — Solve {coef}x = {rhs} -> x = {rhs} / {coef} = {x_true}.\n"
                f"Step 4 — Plug-back verification:\n"
                f"  LHS = {a} * ({x_true}) + ({b}) = {a * x_true} + ({b}) = {lhs_chk}.\n"
                f"  RHS = {c} * ({x_true}) + ({d}) = {c * x_true} + ({d}) = {rhs_chk}.\n"
                f"Since LHS == RHS == {lhs_chk}, x = {x_true} is verified exact."
            )
            low_t = ""
        elif fam == 3:
            # Multi-step exact arithmetic with distributive verification
            a = rng.randint(14, 299)
            b = rng.randint(12, 99)
            c = rng.randint(25, 450)
            add_mode = (idx // 6) % 2 == 0
            prod = a * b
            res = prod + c if add_mode else prod - c
            op_sym = "+" if add_mode else "-"
            prompt = f"Compute ({a} * {b}) {op_sym} {c}. Give the exact final integer inside \\boxed{{}}."
            ans = f"\\boxed{{{res}}}"
            med_t = f"First multiply {a} * {b} = {prod}. Then {prod} {op_sym} {c} = {res}."
            b_tens = (b // 10) * 10
            b_ones = b % 10
            high_t = (
                f"Step 1 — Decompose {a} * {b} = {a} * ({b_tens} + {b_ones}):\n"
                f"  - {a} * {b_tens} = {a * b_tens}\n"
                f"  - {a} * {b_ones} = {a * b_ones}\n"
                f"  - Sum = {a * b_tens} + {a * b_ones} = {prod}.\n"
                f"Step 2 — Apply {op_sym} {c}: {prod} {op_sym} {c} = {res}.\n"
                f"Step 3 — Modulo-9 verification:\n"
                f"  - ({a} mod 9 = {a % 9}, {b} mod 9 = {b % 9}) -> product mod 9 = {(a * b) % 9}, and {prod} mod 9 = {prod % 9}.\n"
                f"  - Final result mod 9 = {res % 9} matches ({prod % 9} {op_sym} {c % 9}) mod 9 = {((prod + c) if add_mode else (prod - c)) % 9}. Verified!"
            )
            low_t = ""
        elif fam == 4:
            prompt, low_t, low_a, med_t, med_a, high_t, high_a = _make_knights_knaves_triplet(rng)
            triplets.append({
                "family": "logic",
                "prompt": prompt,
                "low": (low_t, low_a),
                "medium": (med_t, med_a),
                "high": (high_t, high_a),
            })
            continue
        else:
            spec = _CODE_TRIPLET_SPECS[(idx // 6) % len(_CODE_TRIPLET_SPECS)]
            prompt = spec["prompt"]
            ans = f"```python\n{spec['code']}\n```"
            low_t = ""
            med_t = spec["med"]
            high_t = spec["high"]

        triplets.append({
            "family": ("shop", "warehouse", "algebra", "arith", "logic", "code")[fam],
            "prompt": prompt,
            "low": (low_t, ans),
            "medium": (med_t, ans),
            "high": (high_t, ans),
        })

    return triplets


def generate_multiturn_effort_dialogues(
    n_dialogues: int = 180,
    seed: int = 77,
) -> dict[str, list[list[tuple[str, str, str]]]]:
    """Generate multi-turn conversations that stay consistent with `Reasoning: low|medium|high` across turns."""
    rng = random.Random(seed)
    out: dict[str, list[list[tuple[str, str, str]]]] = {"low": [], "medium": [], "high": []}
    for i in range(n_dialogues):
        a = rng.randint(5, 30)
        b = rng.randint(4, 25)
        k = rng.randint(2, 9)
        p1 = a * b
        p2 = p1 * k
        q1 = f"What is {a} * {b}? Put your answer in \\boxed{{}}."
        q2 = f"Now multiply that result by {k}. Put your answer in \\boxed{{}}."

        out["low"].append([
            (q1, "", f"\\boxed{{{p1}}}"),
            (q2, "", f"\\boxed{{{p2}}}"),
        ])
        out["medium"].append([
            (q1, f"Compute {a} * {b} = {p1}.", f"\\boxed{{{p1}}}"),
            (q2, f"Take the previous result {p1} and multiply by {k}: {p1} * {k} = {p2}.", f"\\boxed{{{p2}}}"),
        ])
        out["high"].append([
            (
                q1,
                f"Split {b} = {(b // 10) * 10} + {b % 10}: {a}*{(b // 10) * 10} = {a * ((b // 10) * 10)}, "
                f"{a}*{b % 10} = {a * (b % 10)}. Sum = {p1}. Check: {p1} / {a} = {b}.",
                f"\\boxed{{{p1}}}",
            ),
            (
                q2,
                f"The previous answer was {p1}. Multiply {p1} * {k} = {p2}. "
                f"Independent associative check: {a} * ({b} * {k}) = {a} * {b * k} = {a * b * k}. Matches {p2}!",
                f"\\boxed{{{p2}}}",
            ),
        ])
    return out


# ---------------------------------------------------------------------------
# 5. Stratified Corpus Harvesting (Real HF + Same-Prompt Triplets + Multi-Turn)
# ---------------------------------------------------------------------------


def _extract_turns_from_messages(msgs: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Convert HF `messages` / `conversations` list into clean `(user, thought, answer)` turns."""
    turns: list[tuple[str, str, str]] = []
    cur_user: str | None = None
    for m in msgs:
        role = str(m.get("role") or m.get("from") or "").lower()
        content = str(m.get("content") or m.get("value") or "").strip()
        if not content:
            continue
        if role in ("user", "human"):
            cur_user = content
        elif role in ("assistant", "gpt", "model") and cur_user is not None:
            th, ans = _split_think_answer(content)
            if ans:
                turns.append((cur_user, th, ans))
            cur_user = None
    return turns


def _hf_retry_call(fn, retries: int = 3, base_delay: float = 2.0):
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


def _iter_hf_parquet_rows(
    repo_id: str,
    prefix: str,
    columns: list[str],
    max_files: int = 2,
    seed: int = 42,
) -> Iterator[dict[str, Any]]:
    """
    Stream rows directly from HuggingFace Parquet files using `huggingface_hub` + `pyarrow.parquet`
    (ZERO `datasets` dependency, 20x faster than streaming API, Windows-safe temp cleanup!).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    all_files = _hf_retry_call(lambda: api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    pqs = sorted(f for f in all_files if f.endswith(".parquet") and (not prefix or f.startswith(prefix)))
    if not pqs:
        pqs = sorted(f for f in all_files if f.endswith(".parquet"))
    if not pqs:
        return

    rng = random.Random(seed)
    chosen = list(pqs)
    rng.shuffle(chosen)
    chosen = chosen[: max(1, int(max_files))]

    for pq_name in chosen:
        with tempfile.TemporaryDirectory(prefix="dz_sft_pq_") as td:
            local_pq = _hf_retry_call(
                lambda r=repo_id, f=pq_name, d=td: hf_hub_download(
                    repo_id=r, filename=f, repo_type="dataset", local_dir=d
                )
            )
            pf = pq.ParquetFile(local_pq)
            avail = set(pf.schema_arrow.names)
            need_cols = [c for c in columns if c in avail]
            if not need_cols:
                del pf
                gc.collect()
                continue
            rg_indices = list(range(pf.num_row_groups))
            rng.shuffle(rg_indices)
            try:
                for rgi in rg_indices:
                    tbl = pf.read_row_group(rgi, columns=need_cols)
                    n_rows = tbl.num_rows
                    if n_rows == 0:
                        del tbl
                        continue
                    col_data = {c: tbl[c].to_pylist() for c in need_cols}
                    del tbl
                    idxs = list(range(n_rows))
                    rng.shuffle(idxs)
                    for idx in idxs:
                        yield {c: col_data[c][idx] for c in need_cols}
                    del col_data
            finally:
                del pf
                gc.collect()


def _save_sft_bucket_cache(
    path: Path,
    meta: dict[str, Any],
    buckets: dict[str, list[tuple[list[int], list[int]]]],
) -> None:
    """Atomically save tokenized SFT buckets as compact int32 tensors (`<0.5s` reload across DiLoCo rounds)."""
    packed: dict[str, dict[str, torch.Tensor]] = {}
    for eff in ("low", "medium", "high"):
        offs = [0]
        all_inp: list[int] = []
        all_tgt: list[int] = []
        for inp, tgt in buckets.get(eff, []):
            all_inp.extend(inp)
            all_tgt.extend(tgt)
            offs.append(len(all_inp))
        packed[eff] = {
            "inp": torch.tensor(all_inp, dtype=torch.int32),
            "tgt": torch.tensor(all_tgt, dtype=torch.int32),
            "off": torch.tensor(offs, dtype=torch.int64),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"meta": meta, "packed": packed}, tmp)
    os.replace(tmp, path)


def _load_sft_bucket_cache(
    path: Path,
    expected_meta: dict[str, Any],
) -> dict[str, list[tuple[list[int], list[int]]]] | None:
    """Load tokenized SFT buckets from disk if metadata matches exactly."""
    if not path.exists():
        return None
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or ck.get("meta") != expected_meta or "packed" not in ck:
            return None
        buckets: dict[str, list[tuple[list[int], list[int]]]] = {}
        for eff in ("low", "medium", "high"):
            d = ck["packed"][eff]
            inp_l = d["inp"].tolist()
            tgt_l = d["tgt"].tolist()
            offs = d["off"].tolist()
            buckets[eff] = [
                (inp_l[offs[i] : offs[i + 1]], tgt_l[offs[i] : offs[i + 1]])
                for i in range(len(offs) - 1)
            ]
        return buckets
    except Exception:
        return None


def load_or_harvest_sft_buckets(
    cache_path: Path | None,
    tok: HFTokenizer,
    max_per_effort: int = 12000,
    max_seq_len: int = 3072,
    seed: int = 42,
    n_paired_triplets: int = 1800,
    synthetic_only: bool = False,
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Load cached tokenized SFT buckets in `<1s` if available; otherwise harvest & atomically cache."""
    meta = {
        "version": 2,
        "max_per_effort": int(max_per_effort),
        "max_seq_len": int(max_seq_len),
        "seed": int(seed),
        "n_paired_triplets": int(n_paired_triplets),
        "synthetic_only": bool(synthetic_only),
        "vocab_size": int(tok.get_vocab_size()),
    }
    if cache_path is not None:
        t_c = time.perf_counter()
        cached = _load_sft_bucket_cache(cache_path, meta)
        if cached is not None:
            dt = time.perf_counter() - t_c
            print(
                f"[SFT Cache] Loaded tokenized buckets in {dt:.2f}s <- {cache_path} "
                f"(low={len(cached['low'])} med={len(cached['medium'])} high={len(cached['high'])})",
                flush=True,
            )
            return cached

    buckets = harvest_stratified_sft_corpus(
        tok,
        max_per_effort=max_per_effort,
        max_seq_len=max_seq_len,
        seed=seed,
        n_paired_triplets=n_paired_triplets,
        synthetic_only=synthetic_only,
    )
    if cache_path is not None:
        try:
            _save_sft_bucket_cache(cache_path, meta, buckets)
            print(
                f"[SFT Cache] Saved tokenized buckets -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)",
                flush=True,
            )
        except Exception as exc:
            print(f"[SFT Cache] WARN failed to write cache {cache_path}: {exc}", flush=True)
    return buckets


def harvest_stratified_sft_corpus(
    tok: HFTokenizer,
    max_per_effort: int = 12000,
    max_seq_len: int = 3072,
    seed: int = 42,
    n_paired_triplets: int = 1800,
    synthetic_only: bool = False,
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """
    Harvest & tokenize `(input_ids, target_ids)` pairs stratified cleanly into `low / medium / high`:
      - Native Dice-Zero single- & multi-turn identity anchors
      - Same-prompt paired Low/Medium/High triplets (forces true effort obedience!)
      - Multi-turn effort-consistent dialogues
      - Direct-Parquet length-stratified real HF datasets (ZERO `datasets` dependency,
        filtered against brand leaks, balanced across Math / General Reasoning / Coding)
        unless `synthetic_only=True`.
    """
    buckets: dict[str, list[tuple[list[int], list[int]]]] = {"low": [], "medium": [], "high": []}
    filtered_brand = 0

    def add_dialogue(effort: str, turns: list[tuple[str, str, str]], filter_brand: bool = True) -> bool:
        nonlocal filtered_brand
        if len(buckets[effort]) >= max_per_effort:
            return False
        if filter_brand:
            for u, th, a in turns:
                if contains_brand_leak(u) or contains_brand_leak(th) or contains_brand_leak(a):
                    filtered_brand += 1
                    return False
        item = tokenize_and_mask_dialogue(tok, turns, effort, max_seq_len=max_seq_len, filter_brand=filter_brand)
        if item is None:
            return False
        buckets[effort].append(item)
        return True

    def add_pair(effort: str, prompt: str, thought: str, answer: str, filter_brand: bool = True) -> bool:
        return add_dialogue(effort, [(prompt, thought, answer)], filter_brand=filter_brand)

    # 0. Native Dice-Zero identity anchors (gentle ratio, zero spam)
    for _ in range(10):
        for item in DICE_ZERO_IDENTITY_TURNS:
            if len(item) == 4:
                eff, u, th, a = item
            else:
                eff, u, a = item
                th = ""
            add_pair(eff, u, th, a, filter_brand=False)
        for eff, turns in DICE_ZERO_IDENTITY_DIALOGUES:
            add_dialogue(eff, turns, filter_brand=False)

    # 1. Same-prompt paired Low / Medium / High triplets!
    triplet_cap = min(n_paired_triplets, max(60, max_per_effort // 3) if not synthetic_only else max_per_effort)
    triplets = generate_paired_effort_triplets(n_triplets=triplet_cap, seed=seed)
    for tr in triplets:
        for eff in ("low", "medium", "high"):
            th, ans = tr[eff]
            add_pair(eff, tr["prompt"], th, ans, filter_brand=True)

    # 2. Multi-turn effort-consistent dialogues!
    mt_n = min(300, max(30, triplet_cap // 6))
    mt_by_eff = generate_multiturn_effort_dialogues(n_dialogues=mt_n, seed=seed + 7)
    for eff in ("low", "medium", "high"):
        for turns in mt_by_eff[eff]:
            add_dialogue(eff, turns, filter_brand=True)

    print(
        f"[SFT Data] Paired triplets & multi-turn ready: low={len(buckets['low'])} "
        f"med={len(buckets['medium'])} high={len(buckets['high'])}",
        flush=True,
    )

    if synthetic_only:
        return buckets

    # 3. LOW-effort direct conversational & multi-turn instruction pairs via Direct Parquet (No-Robots + SmolTalk)
    low_rem = max(0, max_per_effort - len(buckets["low"]))
    low_sources = [
        ("HuggingFaceH4/no_robots", "data/train", ["messages"], 1, max(1000, int(low_rem * 0.45))),
        ("HuggingFaceTB/smol-smoltalk", "data/train", ["messages"], 2, low_rem),
    ]
    for s_idx, (repo, pref, cols, max_files, src_cap) in enumerate(low_sources):
        if len(buckets["low"]) >= max_per_effort:
            break
        added_here = 0
        try:
            for row in _iter_hf_parquet_rows(repo, pref, cols, max_files=max_files, seed=seed + s_idx):
                if len(buckets["low"]) >= max_per_effort or added_here >= src_cap:
                    break
                msgs = row.get("messages") or row.get("conversations") or []
                if not isinstance(msgs, list):
                    continue
                turns = _extract_turns_from_messages(msgs)
                if not turns:
                    continue
                turns = turns[:4]
                if any(th or len(a) > 2500 or len(u) < 3 for u, th, a in turns):
                    continue
                if add_dialogue("low", turns, filter_brand=True):
                    added_here += 1
            print(
                f"[SFT Data] Loaded LOW (+{added_here}) from {repo}: low={len(buckets['low'])} (brand_filtered={filtered_brand})",
                flush=True,
            )
        except Exception as exc:
            print(f"[SFT Data] Skipped {repo}: {exc}", flush=True)

    # 3b. MEDIUM-effort crisp human step-by-step math CoT from GSM8K-train (2.3 MB Parquet, zero test leakage!)
    med_rem_init = max(0, max_per_effort - len(buckets["medium"]))
    if med_rem_init > 0:
        gsm_cap = min(med_rem_init, max(50, int(med_rem_init * 0.45)))
        gsm_added = 0
        try:
            for row in _iter_hf_parquet_rows("openai/gsm8k", "main/train-", ["question", "answer"], max_files=1, seed=seed + 5):
                if len(buckets["medium"]) >= max_per_effort or gsm_added >= gsm_cap:
                    break
                q = str(row.get("question") or "").strip()
                raw_a = str(row.get("answer") or "").strip()
                if not q or "####" not in raw_a:
                    continue
                th_part, ans_part = raw_a.rsplit("####", 1)
                th_clean = re.sub(r"<<[^<>]*>>", "", th_part).strip()
                ans_clean = ans_part.strip().replace(",", "")
                if len(th_clean) < 30 or not ans_clean:
                    continue
                if add_pair("medium", f"{q}\nPut your final answer inside \\boxed{{}}.", th_clean, f"\\boxed{{{ans_clean}}}", filter_brand=True):
                    gsm_added += 1
            print(
                f"[SFT Data] Loaded MEDIUM (+{gsm_added}) from openai/gsm8k (train): med={len(buckets['medium'])}",
                flush=True,
            )
        except Exception as exc:
            print(f"[SFT Data] Skipped openai/gsm8k: {exc}", flush=True)

    # 4. MEDIUM & HIGH reasoning pairs via Direct Parquet, balanced across Math / General Reasoning / Coding!
    high_max_t = min(2400, max(480, max_seq_len - 320))
    high_max_chars = high_max_t * 5  # Fast char pre-filter avoids tokenizing giant 15K-token traces!
    n_files_reason = 1 if max_per_effort <= 2000 else 2
    reason_sources = [
        ("open-r1/OpenR1-Math-220k", "data/train", ["problem", "generations", "solution", "answer"], n_files_reason),
        ("open-thoughts/OpenThoughts-114k", "data/train", ["conversations"], n_files_reason),
        ("nvidia/OpenCodeReasoning", "split_0/", ["input", "output"], 1),
    ]
    n_rs = len(reason_sources)
    for s_idx, (repo, pref, cols, max_files) in enumerate(reason_sources):
        rem_sources = n_rs - s_idx
        med_rem = max(0, max_per_effort - len(buckets["medium"]))
        high_rem = max(0, max_per_effort - len(buckets["high"]))
        if med_rem == 0 and high_rem == 0:
            break
        # Even rolling share per source so Math, General Reasoning, and Coding all populate medium & high!
        med_cap = math.ceil(med_rem / rem_sources) if med_rem > 0 else 0
        high_cap = math.ceil(high_rem / rem_sources) if high_rem > 0 else 0
        med_added = 0
        high_added = 0
        seen = 0
        scan_limit = max(1500, (med_cap + high_cap) * 4)
        try:
            for row in _iter_hf_parquet_rows(repo, pref, cols, max_files=max_files, seed=seed + 11 + s_idx):
                seen += 1
                # Stop early once high_cap is met for R1-distill repos (or both caps / scan_limit hit)
                if seen > scan_limit or (med_added >= med_cap and high_added >= high_cap):
                    break
                if high_added >= high_cap and repo != "open-r1/OpenR1-Math-220k" and seen >= max(600, high_cap * 3):
                    break
                q = str(row.get("problem") or row.get("question") or row.get("input") or "").strip()

                # Concise textbook solution column in OpenR1-Math is ideal for MEDIUM (R=2)!
                if q and len(q) <= max_seq_len * 3 and med_added < med_cap and row.get("solution") and row.get("answer"):
                    sol_s = str(row["solution"]).strip()
                    ans_s = str(row["answer"]).strip()
                    if 120 <= len(sol_s) <= 2200 and 1 <= len(ans_s) <= 80 and "<think>" not in sol_s:
                        if not (contains_brand_leak(q) or contains_brand_leak(sol_s)):
                            st_len = len(tok.encode(sol_s).ids)
                            if 40 <= st_len <= 420:
                                if add_pair("medium", f"{q}\nPut your final answer inside \\boxed{{}}.", sol_s, f"\\boxed{{{ans_s}}}", filter_brand=False):
                                    med_added += 1

                if high_added >= high_cap and med_added >= med_cap:
                    break

                thought, ans = "", ""
                gens = row.get("generations")
                if isinstance(gens, list) and gens:
                    thought, ans = _split_think_answer(str(gens[0]))
                elif isinstance(row.get("conversations"), list) and len(row["conversations"]) >= 2:
                    turns = _extract_turns_from_messages(row["conversations"])
                    if turns:
                        q, thought, ans = turns[0]
                elif isinstance(row.get("messages"), list) and len(row["messages"]) >= 2:
                    turns = _extract_turns_from_messages(row["messages"])
                    if turns:
                        q, thought, ans = turns[0]
                elif row.get("output"):
                    thought, ans = _split_think_answer(str(row["output"]))

                if not q or not ans or not thought:
                    continue
                # Fast O(1) char-length pre-filter before Rust tokenization!
                if len(q) > max_seq_len * 3 or len(thought) < 100 or len(thought) > high_max_chars or len(ans) > max_seq_len * 3:
                    continue
                if high_added >= high_cap and len(thought) > 2200:
                    continue
                if contains_brand_leak(q) or contains_brand_leak(thought) or contains_brand_leak(ans):
                    filtered_brand += 1
                    continue

                t_len = len(tok.encode(thought).ids)
                if 40 <= t_len <= 420 and med_added < med_cap:
                    if add_pair("medium", q, thought, ans, filter_brand=False):
                        med_added += 1
                elif 420 < t_len <= high_max_t and high_added < high_cap:
                    if add_pair("high", q, thought, ans, filter_brand=False):
                        high_added += 1
            print(
                f"[SFT Data] After {repo} (+med={med_added} +high={high_added}): "
                f"low={len(buckets['low'])} med={len(buckets['medium'])} high={len(buckets['high'])} "
                f"(brand_filtered={filtered_brand})",
                flush=True,
            )
        except Exception as exc:
            print(f"[SFT Data] Skipped {repo}: {exc}", flush=True)

    return buckets


# ---------------------------------------------------------------------------
# 6. Document-Isolated Batch Packing & Live Effort Probes
# ---------------------------------------------------------------------------


def pack_effort_batch(
    samples: list[tuple[list[int], list[int]]],
    batch_size: int,
    seq_len: int,
    rng: random.Random,
    device: torch.device,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack multiple same-effort conversations into `[B, seq_len]` with EOS doc-boundary resets.
    Avoids mid-thought truncation whenever a sequence already has >= 1 complete conversation!
    """
    xs = np.full((batch_size, seq_len), pad_id, dtype=np.int64)
    ys = np.full((batch_size, seq_len), -100, dtype=np.int64)
    for b in range(batch_size):
        pos = 0
        tries = 0
        while pos < seq_len - 16 and tries < 12:
            inp, tgt = samples[rng.randrange(len(samples))]
            if pos > 0 and pos + len(inp) > seq_len:
                tries += 1
                continue
            take = min(len(inp), seq_len - pos)
            xs[b, pos : pos + take] = inp[:take]
            ys[b, pos : pos + take] = tgt[:take]
            pos += take
            if pos < seq_len:
                xs[b, pos] = pad_id  # EOS boundary -> resets GenDelta state on NEXT token!
                ys[b, pos] = -100
                pos += 1
            tries = 0
    return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)


@torch.no_grad()
def run_effort_probes(
    model: DiceZeroModel,
    tok: HFTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    prompts: list[str] | None = None,
    max_new_tokens: int = 96,
) -> dict[str, dict[str, Any]]:
    """Run live generation probes on the SAME prompt across `low (R=1)`, `medium (R=2)`, `high (R=3)`."""
    if prompts is None:
        prompts = [
            "Maya buys 12 notebooks at $7 each and pays a $6 fee. If she pays with $100, how much change is left? Put your final number inside \\boxed{}.",
        ]
    was_train = model.training
    model.eval()
    stop_ids = {model.cfg.eos_id, model.cfg.im_end_id}
    report: dict[str, dict[str, Any]] = {}

    for p_idx, prompt in enumerate(prompts):
        p_res: dict[str, Any] = {"prompt": prompt, "efforts": {}}
        for effort in ("low", "medium", "high"):
            R_loop = EFFORT_TO_LOOPS[effort]
            prefix = (
                f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n"
                f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            p_ids = tok.encode(prefix).ids
            st = model.init_state(1, device, num_loops=R_loop)
            logits = None
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                for tid in p_ids:
                    logits = model.step(torch.tensor([tid], device=device, dtype=torch.long), st, isolate_docs=False, num_loops=R_loop)
                gen: list[int] = []
                for _ in range(max_new_tokens):
                    nxt = int(logits[0].argmax().item())
                    if nxt in stop_ids:
                        break
                    gen.append(nxt)
                    logits = model.step(torch.tensor([nxt], device=device, dtype=torch.long), st, isolate_docs=False, num_loops=R_loop)
            txt = tok.decode(gen, skip_special_tokens=False)
            th, ans = _split_think_answer(txt)
            th_toks = len(tok.encode(th).ids) if th else 0
            p_res["efforts"][effort] = {
                "R": R_loop,
                "total_tokens": len(gen),
                "think_tokens": th_toks,
                "preview": txt.replace("\n", " ")[:180],
            }
        report[f"probe_{p_idx}"] = p_res

    if was_train:
        model.train()
    return report


def _strip_orig_mod(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}


def load_init_weights(model: DiceZeroModel, path: str | Path) -> None:
    """Load global DiLoCo weights (`state_dict` or `{"model": ...}`), casting cleanly to model param dtypes."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        sd = raw["model"]
    elif isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        sd = raw["state_dict"]
    else:
        sd = raw
    sd = _strip_orig_mod(sd)
    cur_sd = model.state_dict()
    cast_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k in cur_sd:
            cast_sd[k] = v.to(dtype=cur_sd[k].dtype)
    model.load_state_dict(cast_sd, strict=False)


def export_weights_fp16(
    model: DiceZeroModel,
    path: str | Path,
    step: int = 0,
    tokens_seen: int = 0,
    round_tokens: int = 0,
    worker_id: int = 0,
    round_ce: float = 0.0,
) -> Path:
    """Atomically export compact FP16 DiLoCo payload matching #72 contract (2D+ FP16, 1D norms/router_bias FP32)."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sd = _strip_orig_mod(model.state_dict())
    compact = {
        k: (
            v.detach().cpu().half()
            if (v.is_floating_point() and v.ndim >= 2)
            else v.detach().cpu()
        )
        for k, v in sd.items()
    }
    payload = {
        "model": compact,
        "cfg": model.cfg.to_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "round_tokens": int(round_tokens),
        "worker_id": int(worker_id),
        "round_ce": float(round_ce),
    }
    tmp = out_p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_p)
    return out_p


def partition_sft_buckets(
    buckets: dict[str, list[tuple[list[int], list[int]]]],
    worker_id: int,
    num_workers: int,
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Disjoint worker-sharded view of SFT buckets (`bucket[worker_id::num_workers]`, safe fallback if tiny)."""
    assert 0 <= worker_id < num_workers, f"Invalid worker_id={worker_id} for num_workers={num_workers}"
    if num_workers <= 1:
        return buckets
    out: dict[str, list[tuple[list[int], list[int]]]] = {}
    for eff, items in buckets.items():
        if len(items) >= num_workers:
            out[eff] = items[worker_id::num_workers]
        else:
            out[eff] = list(items)
    return out


def _save_sft_checkpoint(
    path: Path,
    cfg: DiceZeroConfig,
    model: DiceZeroModel,
    opt: HybridMuonAdamW,
    step: int,
    loss_acc: dict[str, list[float]],
    rng: random.Random,
    backup_dir: Path | None = None,
) -> None:
    payload = {
        "cfg": cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in _strip_orig_mod(model.state_dict()).items()},
        "opt": opt.state_dict(),
        "step": step,
        "loss_acc": {k: v[-200:] for k, v in loss_acc.items()},
        "py_rng": rng.getstate(),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, backup_dir / path.name)


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Stage 3 Controllable Reasoning SFT (low/medium/high)")
    ap.add_argument("--init-ckpt", required=True, help="Pretrained/Annealed ckpt_latest.pt or ckpt_best.pt")
    ap.add_argument("--tok-json", default="results_gpu/smollm2_tokenizer.json")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Execution device")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--round-steps", type=int, default=0, help="DiLoCo inner steps H per round (0 = run all --steps)")
    ap.add_argument("--global-step", type=int, default=-1, help="Optional global step override for respawned DiLoCo workers' LR alignment")
    ap.add_argument("--warmup-steps", type=int, default=0, help="Cosine LR warmup steps (0 = auto max(20, steps//20))")
    ap.add_argument("--worker-id", type=int, default=0, help="DiLoCo worker index [0..num_workers-1]")
    ap.add_argument("--num-workers", type=int, default=1, help="Total DiLoCo workers K")
    ap.add_argument("--init-weights", default="", help="Optional global DiLoCo weights (.pt) applied after --resume")
    ap.add_argument("--export-weights-fp16", default="", help="Optional atomic FP16 state_dict dump at end of round")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=3072)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--muon-lr-mult", type=float, default=2.0)
    ap.add_argument("--kernel-backend", default="auto", help="CUDA recurrence backend (auto, cuda_sram, ref_fp32)")
    ap.add_argument("--grad-ckpt", dest="grad_ckpt", action="store_true", default=True, help="Enable gradient checkpointing (default True)")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false", help="Disable gradient checkpointing")
    ap.add_argument("--max-per-effort", type=int, default=10000)
    ap.add_argument("--n-triplets", type=int, default=1800)
    ap.add_argument("--bucket-cache", default="", help="Optional tokenized SFT bucket cache path (defaults to work_dir/sft_buckets_cache.pt)")
    ap.add_argument("--synthetic-only", action="store_true", help="Use paired triplets + identity only (offline/fast)")
    ap.add_argument("--work-dir", default="/content/dice_zero_sft")
    ap.add_argument("--backup-dir", default="")
    ap.add_argument("--resume", action="store_true", help="Auto-resume from work_dir/ckpt_sft_latest.pt if present")
    ap.add_argument("--resume-ckpt", default="", help="Explicit SFT checkpoint to resume from")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--probe-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    assert 0 <= args.worker_id < args.num_workers, f"Invalid worker_id={args.worker_id} for num_workers={args.num_workers}"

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

    resume_path: Path | None = None
    if args.resume_ckpt:
        resume_path = Path(args.resume_ckpt)
    elif args.resume and (work_dir / "ckpt_sft_latest.pt").exists():
        resume_path = work_dir / "ckpt_sft_latest.pt"

    load_path = resume_path if (resume_path is not None and resume_path.exists()) else Path(args.init_ckpt)
    ck = torch.load(load_path, map_location="cpu", weights_only=False)
    cfg = DiceZeroConfig(**ck["cfg"])
    cfg.kernel_backend = args.kernel_backend if device.type == "cuda" else "ref_fp32"
    cfg.grad_checkpointing = bool(args.grad_ckpt)
    cfg.use_mtp = False  # Pure supervised reasoning alignment
    model = DiceZeroModel(cfg).to(device)
    model.load_state_dict(_strip_orig_mod(ck["model"]), strict=False)

    opt = HybridMuonAdamW(model.named_parameters(), lr=args.lr, muon_lr_mult=args.muon_lr_mult, weight_decay=0.05)
    rng = random.Random(args.seed + 1009 * args.worker_id)
    start_step = 0
    loss_acc: dict[str, list[float]] = {e: [] for e in ("low", "medium", "high")}

    if resume_path is not None and resume_path.exists():
        start_step = int(ck.get("step", 0))
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        if "loss_acc" in ck:
            for e in ("low", "medium", "high"):
                loss_acc[e] = list(ck["loss_acc"].get(e, []))
        if "py_rng" in ck:
            rng.setstate(ck["py_rng"])
        print(f"[SFT Resume w{args.worker_id}/{args.num_workers}] Resumed from {resume_path} at step {start_step}/{args.steps}", flush=True)
    del ck

    # DiLoCo global theta_t weight sync (applied AFTER --resume so local optimizer momentum & cursor persist!)
    if args.init_weights:
        load_init_weights(model, args.init_weights)
        print(f"[SFT DiLoCo w{args.worker_id}/{args.num_workers}] Loaded global init-weights from {args.init_weights}", flush=True)
    gc.collect()

    cache_path = Path(args.bucket_cache) if args.bucket_cache else (work_dir / "sft_buckets_cache.pt")
    buckets = load_or_harvest_sft_buckets(
        cache_path,
        tok,
        max_per_effort=args.max_per_effort,
        max_seq_len=args.seq_len,
        seed=args.seed,
        n_paired_triplets=args.n_triplets,
        synthetic_only=args.synthetic_only,
    )
    buckets = partition_sft_buckets(buckets, args.worker_id, args.num_workers)
    active_efforts = [e for e in ("low", "medium", "high") if len(buckets[e]) > 0]
    assert active_efforts, "No SFT samples harvested!"

    eff_warmup = int(args.warmup_steps) if args.warmup_steps > 0 else max(20, args.steps // 20)
    if args.global_step >= 0:
        start_step = args.global_step
    end_step = min(args.steps, start_step + args.round_steps) if args.round_steps > 0 else args.steps
    model.train()
    t0 = time.perf_counter()
    round_ces: list[float] = []
    round_tokens = 0
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len

    for step in range(start_step + 1, end_step + 1):
        cur_lr = wsd_lr(
            step,
            peak_lr=args.lr,
            warmup_steps=eff_warmup,
            phase="cosine",
            total_steps=args.steps,
            min_ratio=0.05,
        )
        opt.set_lr(cur_lr)
        opt.zero_grad(set_to_none=True)

        # Sample one reasoning effort per step -> matches exact Design-A Loop depth R=1/2/3!
        effort = active_efforts[(step + args.worker_id) % len(active_efforts)]
        R_loop = EFFORT_TO_LOOPS[effort]
        step_ce = 0.0

        for _ in range(args.grad_accum):
            x, y = pack_effort_batch(buckets[effort], args.batch_size, args.seq_len, rng, device, pad_id=cfg.eos_id)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                h, _ = model.forward_hidden(
                    x, isolate_docs=True, num_loops=R_loop, return_inter_hidden=False, loop_bptt=0
                )
                loss, raw_ce = chunked_ce_zloss(h, model.lm_head_weight(), y, chunk_tokens=2048, z_loss_weight=1e-4)
            if use_scaler:
                scaler.scale(loss / args.grad_accum).backward()
            else:
                (loss / args.grad_accum).backward()
            step_ce += float(raw_ce.item()) / args.grad_accum

        if use_scaler:
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gn):
                scaler.step(opt)
                model.update_moe_biases()
            else:
                model.reset_moe_counts()
            scaler.update()
        else:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gn):
                opt.step()
                model.update_moe_biases()
            else:
                model.reset_moe_counts()

        loss_acc[effort].append(step_ce)
        round_ces.append(step_ce)
        round_tokens += tokens_per_step

        if step % 50 == 0 or step == end_step:
            el = (time.perf_counter() - t0) / 60.0
            summary = " | ".join(
                f"{e}={np.mean(loss_acc[e][-20:]):.3f}" for e in ("low", "medium", "high") if loss_acc[e]
            )
            print(f"[SFT w{args.worker_id} step {step:5d}/{args.steps} | {el:5.1f}m] lr={cur_lr:.2e} | gn={gn:.2f} | {summary}", flush=True)

        if args.probe_every > 0 and (step % args.probe_every == 0 or step == end_step):
            pr = run_effort_probes(model, tok, device, amp_dtype, max_new_tokens=96)
            for p_key, p_val in pr.items():
                eff_str = " | ".join(
                    f"{e}(R={d['R']}): th={d['think_tokens']} tok={d['total_tokens']}"
                    for e, d in p_val["efforts"].items()
                )
                print(f"  [SFT Probe {p_key}] {eff_str}", flush=True)

        if (args.save_every > 0 and step % args.save_every == 0) or step == end_step:
            out_pt = work_dir / "ckpt_sft_latest.pt"
            _save_sft_checkpoint(out_pt, cfg, model, opt, step, loss_acc, rng, backup_dir=backup_dir)

    if args.export_weights_fp16:
        round_ce = float(np.mean(round_ces)) if round_ces else 0.0
        wp = export_weights_fp16(
            model,
            args.export_weights_fp16,
            step=end_step,
            tokens_seen=end_step * tokens_per_step,
            round_tokens=round_tokens,
            worker_id=args.worker_id,
            round_ce=round_ce,
        )
        print(f"[SFT DiLoCo w{args.worker_id}] Exported FP16 weights -> {wp} ({wp.stat().st_size / 1e6:.1f} MB)", flush=True)

    if end_step >= args.steps and not args.export_weights_fp16:
        out_dicernn = work_dir / "dice_zero_sft_int8.dicernn"
        export_dice_zero_to_dicernn(model, out_dicernn, args.tok_json, quantize_int8=True)
        if backup_dir is not None:
            backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_dicernn, backup_dir / out_dicernn.name)
        print(f"[SFT Done] Exported {out_dicernn} ({out_dicernn.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
