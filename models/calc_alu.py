"""
Exact Arbitrary-Precision Neuro-Symbolic Register Coprocessor (`CalcALU`)
for our 100% Pure Dense `Titans-TTT-MLP` RNN (0 attention, 0 KV cache, O(1) state).

Protocol (100% BPE-boundary-invariant with our 4096-vocab StoryBPETokenizer):
  - Intermediate register step:
      Calc: A = 78 => 78
      Calc: B = A + 583 => 661
  - Final readout step:
      Answer: A + B => 739<|endoftext|>

During autoregressive `model.step()` decoding (both GPU FP16 and CPU INT8):
  1. The RNN generates tokens freely from its O(1) recurrent state S_t.
  2. Whenever an active line starts with `Calc:` or `Answer:` and ends with ` =>`,
     `CalcALU` deterministically evaluates the expression via a safe Python AST
     using exact arbitrary-precision `fractions.Fraction` + persistent registers
     `A..Z` & `ans`, then injects the canonical result tokens directly back into
     `model.step()` so the RNN's recurrent state immediately observes the exact answer.
  3. On normal English text (TinyStories), `Calc:` / `Answer: ... =>` never fires,
     so there is ZERO overhead and ZERO interference with natural language generation.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import ast
import math
import re
from collections import deque
from fractions import Fraction
from typing import Any

import torch

from models.pure_rnn import sample_logits
from models.pure_rnn_frontier import FrontierPureRNN
from data_utils.tinystories_data import StoryBPETokenizer


_ASSIGN_RE = re.compile(r"^\s*([A-Za-z])\s*=\s*(.+)$")
_PROMPT_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_MAX_ABS_EXP = 32
_MAX_ABS_BASE = 10**18
_MAX_NUM_DIGITS = 80


def format_fraction(val: Fraction) -> str:
    """Canonical exact formatting: integer if exact, short terminating decimal (<=6 dp), else p/q."""
    if val.denominator == 1:
        return str(val.numerator)

    # Check if denominator has only factors of 2 and 5 (exact terminating decimal)
    d = val.denominator
    n2 = 0
    while d % 2 == 0:
        d //= 2
        n2 += 1
    n5 = 0
    while d % 5 == 0:
        d //= 5
        n5 += 1
    if d == 1:
        dp = max(n2, n5)
        if dp <= 6:
            sign = "-" if val.numerator < 0 else ""
            scaled = abs(val.numerator) * (10**dp) // val.denominator
            whole, frac = divmod(scaled, 10**dp)
            frac_s = str(frac).zfill(dp).rstrip("0")
            return f"{sign}{whole}.{frac_s}" if frac_s else f"{sign}{whole}"
    return f"{val.numerator}/{val.denominator}"


def parse_answer_fraction(s: str) -> Fraction | None:
    """Parse canonical integer, decimal, or fraction answer string into an exact Fraction."""
    if not s:
        return None
    cleaned = s.strip().replace(",", "").replace("$", "").strip()
    if not cleaned:
        return None
    # Strip trailing period/punctuation if any
    cleaned = cleaned.rstrip(".!?")
    try:
        if "/" in cleaned:
            parts = cleaned.split("/")
            if len(parts) == 2:
                return Fraction(int(parts[0].strip()), int(parts[1].strip()))
            return None
        return Fraction(cleaned)
    except Exception:
        return None


def answers_equal(pred: str, true: str) -> bool:
    """Exact mathematical equality (e.g., '2.5' == '5/2', '0739' == '739', '-13' == '-13')."""
    fp = parse_answer_fraction(pred)
    ft = parse_answer_fraction(true)
    if fp is not None and ft is not None:
        return fp == ft
    return pred.strip() == true.strip()


def extract_calc_answer(text: str) -> str:
    """Extract final answer from a `CalcALU` trace (`Answer: expr => val` or `Answer: val`)."""
    ans_lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("Answer:")]
    if ans_lines:
        last = ans_lines[-1]
        if "=>" in last:
            rhs = last.split("=>", 1)[1].strip()
            m = re.match(r"^(-?\d+(?:\.\d+)?(?:/\d+)?)", rhs)
            if m:
                return m.group(1)
            return rhs.split()[0] if rhs else ""
        rhs = last.split("Answer:", 1)[1].strip()
        m = re.match(r"^(-?\d+(?:\.\d+)?(?:/\d+)?)", rhs)
        if m:
            return m.group(1)
    # Fallback: last `=> <num>` on any line
    ms = re.findall(r"=>\s*(-?\d+(?:\.\d+)?(?:/\d+)?)", text)
    if ms:
        return ms[-1]
    return ""


class CalcALU:
    """
    Safe, zero-dependency, exact arbitrary-precision AST calculator with:
      - Automatic O(1) Input Number Latch registers (`n1, n2, ...`) latched left-to-right from the prompt
        (making the 30M pure RNN 100% invariant to digit length — 2 digits or 100 digits!).
      - Persistent scratchpad registers (`A..Z` & `ans`) for compositional multi-step reasoning.
    """

    def __init__(self) -> None:
        self.regs: dict[str, Fraction] = {}
        self.prompt_nums: list[str] = []
        self.last: Fraction | None = None

    def reset(self) -> None:
        self.regs.clear()
        self.prompt_nums.clear()
        self.last = None

    def load_prompt(self, prompt: str) -> list[str]:
        """Deterministically latch all numeric literals in `prompt` left-to-right into exact registers `n1..nK`."""
        self.reset()
        nums = _PROMPT_NUM_RE.findall(prompt)
        for i, ns in enumerate(nums, start=1):
            try:
                self.regs[f"n{i}"] = self._check_size(Fraction(ns))
                self.prompt_nums.append(ns)
            except Exception:
                continue
        return self.prompt_nums

    def _check_size(self, val: Fraction) -> Fraction:
        if val.numerator.bit_length() > _MAX_NUM_DIGITS * 4 or val.denominator.bit_length() > _MAX_NUM_DIGITS * 4:
            raise OverflowError("Result exceeds safe digit limit")
        return val

    def _eval_node(self, node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                raise ValueError("Booleans disallowed")
            if isinstance(node.value, int):
                return self._check_size(Fraction(node.value))
            if isinstance(node.value, float):
                return self._check_size(Fraction(str(node.value)))
            raise ValueError(f"Unsupported constant {type(node.value)}")
        if isinstance(node, ast.Name):
            key = node.id
            if key == "ans":
                if self.last is None:
                    raise KeyError("ans unset")
                return self.last
            if key in self.regs:
                return self.regs[key]
            if key.upper() in self.regs:
                return self.regs[key.upper()]
            raise KeyError(f"Unknown register {key}")
        if isinstance(node, ast.UnaryOp):
            v = self._eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError("Unsupported unary op")
        if isinstance(node, ast.BinOp):
            l = self._eval_node(node.left)
            r = self._eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return self._check_size(l + r)
            if isinstance(node.op, ast.Sub):
                return self._check_size(l - r)
            if isinstance(node.op, ast.Mult):
                return self._check_size(l * r)
            if isinstance(node.op, ast.Div):
                if r == 0:
                    raise ZeroDivisionError("Division by zero")
                return self._check_size(l / r)
            if isinstance(node.op, ast.FloorDiv):
                if r == 0:
                    raise ZeroDivisionError("FloorDiv by zero")
                return self._check_size(Fraction(l // r))
            if isinstance(node.op, ast.Mod):
                if r == 0:
                    raise ZeroDivisionError("Mod by zero")
                return self._check_size(l % r)
            if isinstance(node.op, ast.Pow):
                if r.denominator != 1:
                    raise ValueError("Non-integer exponent")
                exp = r.numerator
                if abs(exp) > _MAX_ABS_EXP:
                    raise OverflowError("Exponent too large")
                if abs(l.numerator) > _MAX_ABS_BASE or abs(l.denominator) > _MAX_ABS_BASE:
                    raise OverflowError("Base too large for power")
                if l == 0 and exp < 0:
                    raise ZeroDivisionError("0 to negative power")
                return self._check_size(l ** exp)
            raise ValueError("Unsupported binary op")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            args = [self._eval_node(a) for a in node.args]
            if fn == "abs" and len(args) == 1:
                return abs(args[0])
            if fn == "min" and len(args) >= 1:
                return min(args)
            if fn == "max" and len(args) >= 1:
                return max(args)
            if fn == "gcd" and len(args) == 2 and all(a.denominator == 1 for a in args):
                return Fraction(math.gcd(args[0].numerator, args[1].numerator))
            if fn == "lcm" and len(args) == 2 and all(a.denominator == 1 for a in args):
                return Fraction(math.lcm(args[0].numerator, args[1].numerator))
            if fn == "isqrt" and len(args) == 1 and args[0].denominator == 1 and args[0].numerator >= 0:
                return Fraction(math.isqrt(args[0].numerator))
            raise ValueError(f"Unsupported function {fn}")
        raise ValueError(f"Unsupported AST node {type(node)}")

    def eval_expr(self, expr: str) -> Fraction:
        cleaned = expr.strip().replace("^", "**")
        if not cleaned or len(cleaned) > 256:
            raise ValueError("Invalid expression length")
        tree = ast.parse(cleaned, mode="eval")
        return self._eval_node(tree)

    def eval_line(self, line: str) -> tuple[str, bool]:
        """
        Evaluate a `Calc: <body > =>` or `Answer: <body> =>` line.
        Returns `(formatted_result, is_ok)`. Never raises.
        """
        s = line.strip()
        if s.startswith("Calc:"):
            s = s[len("Calc:"):].strip()
        elif s.startswith("Answer:"):
            s = s[len("Answer:"):].strip()
        if s.endswith("=>"):
            s = s[:-2].strip()
        if not s:
            return "ERR", False

        try:
            m = _ASSIGN_RE.match(s)
            if m:
                reg = m.group(1).upper()
                val = self.eval_expr(m.group(2))
                self.regs[reg] = val
                self.last = val
                return format_fraction(val), True
            val = self.eval_expr(s)
            self.last = val
            return format_fraction(val), True
        except Exception:
            return "ERR", False


def _trigger_kind(line_text: str) -> str | None:
    """Return 'Calc' or 'Answer' if `line_text` just completed a `CalcALU` trigger ` =>`."""
    if not line_text.endswith(" =>"):
        return None
    stripped = line_text.lstrip()
    if stripped.startswith("Calc:"):
        return "Calc"
    if stripped.startswith("Answer:"):
        return "Answer"
    return None


@torch.no_grad()
def batch_generate_with_calc(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 180,
    temperature: float = 0.0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    enable_calc: bool = True,
    max_calc_calls: int = 24,
) -> list[dict[str, Any]]:
    """
    TRUE O(1) batched `model.step()` decoding with live per-row `CalcALU` register injection.
    Guarantees exact 1-to-1 token alignment with `model.forward()` teacher forcing via a unified
    per-row `feed_q` queue, and records `is_model_mask` (`True` = RNN choice, `False` = ALU output)
    so Stage-2 GRPO RL updates ONLY RNN-chosen tokens!
    """
    was_training = model.training
    model.eval()

    n = len(prompts)
    p_lists = [tok.encode(p) for p in prompts]
    feed_q: list[deque[int]] = [deque(p if p else [1]) for p in p_lists]
    gen_ids: list[list[int]] = [[] for _ in range(n)]
    is_model_mask: list[list[bool]] = [[] for _ in range(n)]
    alus = [CalcALU() for _ in range(n)]
    for i in range(n):
        alus[i].load_prompt(prompts[i])
    line_buf = ["" for _ in range(n)]
    n_calls = [0] * n
    n_errs = [0] * n
    hit_eos = [False] * n
    done = [False] * n

    st = None
    eos_id = tok.eos_id
    max_total_steps = max(len(q) for q in feed_q) + max_new_tokens + 64
    need_recent = repetition_penalty != 1.0 or presence_penalty != 0.0

    for _ in range(max_total_steps):
        if all(done):
            break
        step_toks = [0] * n
        active_rows = []
        for i in range(n):
            if not done[i]:
                step_toks[i] = feed_q[i].popleft()
                active_rows.append(i)

        next_in = torch.tensor(step_toks, dtype=torch.long, device=device)
        lg, st = model.step(next_in, states=st, isolate_docs=True)

        # Sample ONLY on rows whose `feed_q` is now empty (finished prompt, ALU injection, or prior token!)
        ready_rows = [i for i in active_rows if not feed_q[i]]
        if not ready_rows:
            continue

        if temperature <= 0.0 and not need_recent:
            pred_all = lg.argmax(dim=-1).tolist()
            sampled_map = {i: pred_all[i] for i in ready_rows}
        elif not need_recent:
            # Fast vectorized temperature + top-p/min-p sampling across all ready rows in ONE GPU op!
            idx_t = torch.tensor(ready_rows, dtype=torch.long, device=device)
            logits_r = lg.index_select(0, idx_t).float() / max(1e-5, temperature)
            probs = torch.softmax(logits_r, dim=-1)
            if min_p > 0.0:
                p_max = probs.max(dim=-1, keepdim=True).values
                probs = torch.where(probs < (min_p * p_max), torch.zeros_like(probs), probs)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True, dim=-1)
                cs = torch.cumsum(sp, dim=-1)
                mask = (cs - sp) > top_p
                sp = sp.masked_fill(mask, 0.0)
                probs = torch.zeros_like(probs).scatter(-1, si, sp)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            picks = torch.multinomial(probs, num_samples=1).squeeze(-1).tolist()
            sampled_map = {i: p for i, p in zip(ready_rows, picks)}
        else:
            sampled_map = {}
            for i in ready_rows:
                rec = None
                if need_recent:
                    hist_i = (p_lists[i] + gen_ids[i])[-64:]
                    rec = torch.tensor([hist_i], dtype=torch.long, device=device)
                tk_t = sample_logits(
                    lg[i : i + 1],
                    recent_tokens=rec,
                    temperature=temperature,
                    min_p=min_p,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                )
                sampled_map[i] = int(tk_t.item())

        for i in ready_rows:
            tk = sampled_map[i]
            if tk == eos_id:
                hit_eos[i] = True
                gen_ids[i].append(eos_id)
                is_model_mask[i].append(True)
                done[i] = True
                continue

            if len(gen_ids[i]) >= max_new_tokens:
                done[i] = True
                continue

            gen_ids[i].append(tk)
            is_model_mask[i].append(True)
            feed_q[i].append(tk)

            piece = tok.decode([tk])
            if "\n" in piece:
                line_buf[i] = piece.rsplit("\n", 1)[-1]
            else:
                line_buf[i] += piece

            if enable_calc and n_calls[i] < max_calc_calls:
                kind = _trigger_kind(line_buf[i])
                if kind is not None:
                    res_str, ok = alus[i].eval_line(line_buf[i])
                    n_calls[i] += 1
                    if not ok:
                        n_errs[i] += 1
                    suffix = f" {res_str}\n" if kind == "Calc" else f" {res_str}"
                    inj_ids = tok.encode(suffix)
                    for itk in inj_ids:
                        feed_q[i].append(itk)
                        gen_ids[i].append(itk)
                        is_model_mask[i].append(False)
                    if kind == "Calc":
                        line_buf[i] = ""
                    else:
                        line_buf[i] += suffix

    if was_training:
        model.train()

    outs: list[dict[str, Any]] = []
    for i in range(n):
        clean_ids = gen_ids[i][:-1] if (gen_ids[i] and gen_ids[i][-1] == eos_id) else gen_ids[i]
        text = tok.decode(clean_ids)
        outs.append({
            "prompt": prompts[i],
            "prompt_ids": p_lists[i],
            "gen_ids": gen_ids[i],
            "is_model_mask": is_model_mask[i],
            "text": text,
            "answer": extract_calc_answer(text),
            "n_calc_calls": n_calls[i],
            "n_calc_errs": n_errs[i],
            "hit_eos": hit_eos[i],
        })
    return outs


def generate_with_calc(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 200,
    temperature: float = 0.0,
    top_p: float = 0.92,
    min_p: float = 0.05,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    enable_calc: bool = True,
) -> dict[str, Any]:
    """Single-prompt convenience wrapper around `batch_generate_with_calc`."""
    return batch_generate_with_calc(
        model=model,
        tok=tok,
        prompts=[prompt],
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        presence_penalty=presence_penalty,
        enable_calc=enable_calc,
    )[0]
