"""
Out-of-Dataset Scientific Law Discovery Training:
  Phase A: Strictly Elementary Syntax Cold-Start (linear/constant/threshold ONLY — ZERO OOD laws!)
  Phase B: Pure Self-Play RLVR (GRPO) + Wake-Sleep Evolutionary Discovery Archive
           (ZERO human solution labels! Strictly excludes all 30 `MysteryLaws-OOD` sequences!)

Architecture: Exact same frontier-clean 30.69M Multi-Expert Layer-5 Pure Dense `Titans-TTT-MLP`
(`x = x + SwiGLU(h) + CalcExpert(h) + VMExpert(h)` — ZERO attention, ZERO KV cache, ZERO external Python!).

Measures BEFORE vs AFTER RLVR Discovery on 30 strictly held-out `MysteryLaws-OOD` (graded on
BOTH exact observation fit AND unseen extreme extrapolation `n = 15..200` strictly inside Layer-5 `VMExpert`!).

Exports:
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_scientist_fp16.pt
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_scientist_int8.pt
  - results_pure_frontier/discovery_archive.json
  - results_pure_frontier/flagship_30m_discovery_metrics.json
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
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.fineweb_dolly_data import CorpusBPETokenizer, prepare_fineweb_dolly
from data_utils.tinystories_data import StoryBPETokenizer
from data_utils.vm_code_data import sample_vm_ood_suite
from discovery.discovery_engine import (
    DiscoveryEngine,
    format_discovery_prompt,
    format_feedback_line,
    sample_coldstart_discovery_trace,
    sample_mystery_laws_ood,
    sample_selfplay_mystery_universe,
    verify_hypothesis_in_vm,
)
from models.pure_rnn import sample_logits
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.train_flagship_multi_expert import ZeroDropVMPacker, make_vm_nop_targets, print_vm_eval
from training.train_flagship_neural_alu import (
    ZeroDropNALUPacker,
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)
from training.train_frontier_pure_showdown import cosine_lr, eval_lm_split, sample_lm_batch


# ---------------------------------------------------------------------------
# 1. Primitive Atomic Program Mutator (AlphaEvolve-style Island Exploration)
#    Strictly atomic syntax mutations around the neural model's own candidates
#    — ZERO hard-coded target formulas, verified strictly by Layer-5 VMExpert!
# ---------------------------------------------------------------------------

_OPS_RING = ["+", "-", "*", "//", "%"]


def _mutate_candidate_program(code: str, rng: np.random.Generator) -> str:
    """Apply 1–2 small primitive atomic mutations to a candidate Python snippet."""
    lines = [ln for ln in code.splitlines() if ln.strip()]
    if not lines:
        return "y = n * n\nreturn y"

    mut_kind = int(rng.integers(0, 7))
    out = list(lines)

    if mut_kind == 0:
        # Mutate a small integer literal by -2..+2
        lit_locs = [(li, m) for li, ln in enumerate(out) for m in re.finditer(r"(?<![A-Za-z0-9_])-?\d+", ln)]
        if lit_locs:
            li, m = lit_locs[int(rng.integers(0, len(lit_locs)))]
            v = int(m.group(0))
            nv = max(-10, min(15, v + int(rng.choice([-2, -1, 1, 2]))))
            ln = out[li]
            out[li] = ln[:m.start()] + str(nv) + ln[m.end():]
            return "\n".join(out)

    if mut_kind == 1:
        # Swap a binary operator (+, -, *, //, %)
        op_locs = [(li, m) for li, ln in enumerate(out) if not ln.strip().startswith(("if ", "while ", "for ", "return ")) for m in re.finditer(r"( // | [+\-*%]) ", ln)]
        if op_locs:
            li, m = op_locs[int(rng.integers(0, len(op_locs)))]
            new_op = _OPS_RING[int(rng.integers(0, len(_OPS_RING)))]
            ln = out[li]
            out[li] = ln[:m.start()] + f" {new_op} " + ln[m.end():]
            return "\n".join(out)

    if mut_kind == 2:
        # Replace a constant with `n` or `i` (or vice versa) -> enables discovering nonlinear terms like `n * n`, `i * i`, `f * i`!
        cand = [li for li, ln in enumerate(out) if "=" in ln and not ln.strip().startswith(("if ", "while ", "for "))]
        if cand:
            li = cand[int(rng.integers(0, len(cand)))]
            ln = out[li]
            in_loop = ln.startswith("    ")
            var_sub = "i" if (in_loop and "for i " in code) else "n"
            ms = list(re.finditer(r"(?<![A-Za-z0-9_])\d+", ln.split("=", 1)[1]))
            if ms:
                m = ms[int(rng.integers(0, len(ms)))]
                lhs, rhs = ln.split("=", 1)
                rhs2 = rhs[:m.start()] + var_sub + rhs[m.end():]
                out[li] = lhs + "=" + rhs2
                return "\n".join(out)

    if mut_kind == 3:
        # Append or tweak an arithmetic refinement line before `return` (e.g., `y = y + k`, `y = y // 2`, `y = y * n`)
        ret_i = next((idx for idx, ln in enumerate(out) if ln.strip().startswith("return ")), len(out) - 1)
        ret_var = out[ret_i].strip()[7:].strip() if out[ret_i].strip().startswith("return ") else "y"
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ret_var):
            op = ["+", "-", "*", "//", "%"][int(rng.integers(0, 5))]
            rhs_tok = ["n", "1", "2", "3", "4"][int(rng.integers(0, 5))]
            out.insert(ret_i, f"{ret_var} = {ret_var} {op} {rhs_tok}")
            return "\n".join(out)

    if mut_kind == 4:
        # Structural primitive exploration: sample a compact generic syntactic skeleton (no target constants!)
        sk = int(rng.integers(0, 6))
        a = int(rng.integers(1, 4))
        b = int(rng.integers(-3, 5))
        c = int(rng.integers(0, 4))
        if sk == 0:
            # Polynomial degree 2/3 skeleton
            t_op = "+" if b >= 0 else "-"
            return f"t = n * n\ny = t * {a} {t_op} {abs(b)}\nreturn y"
        elif sk == 1:
            # Factored product skeleton `n * (a*n + b) // d`
            d = int(rng.choice([1, 2]))
            t_op = "+" if b >= 0 else "-"
            lines_s = [f"t = n * {a} {t_op} {abs(b)}", "y = n * t"]
            if d > 1:
                lines_s.append(f"y = y // {d}")
            lines_s.append("return y")
            return "\n".join(lines_s)
        elif sk == 2:
            # Loop accumulator over i = 1..n (add or mul)
            if rng.random() < 0.65:
                inner = ["s = s + i", "t = i * i\n    s = s + t", f"t = i * {a}\n    s = s + t"][int(rng.integers(0, 3))]
                return f"s = {c}\nfor i in range(1, n + 1):\n    {inner}\nreturn s"
            else:
                fac = ["i", str(int(rng.integers(2, 4)))][int(rng.integers(0, 2))]
                return f"s = 1\nfor i in range(1, n + 1):\n    s = s * {fac}\nreturn s"
        elif sk == 3:
            # 2-var recurrence skeleton
            a0 = int(rng.integers(0, 3))
            a1 = int(rng.integers(1, 3))
            p = int(rng.integers(1, 3))
            q = int(rng.integers(1, 3))
            c_line = "c = a + b" if (p == 1 and q == 1) else (f"c = b * {p} + a" if q == 1 else f"c = a * {q} + b")
            return f"a = {a0}\nb = {a1}\nfor i in range(n):\n    {c_line}\n    a = b\n    b = c\nreturn a"
        elif sk == 4:
            # Modular / parity piecewise skeleton
            k = int(rng.integers(2, 5))
            if rng.random() < 0.5:
                return f"if n % {k} == 0:\n    y = n // {k}\nelse:\n    y = n * {a} + {abs(b) + 1}\nreturn y"
            return f"y = n % {k}\nreturn y"
        else:
            # Cubic / single-var recurrence skeleton
            if rng.random() < 0.5:
                return f"t = n * n\ny = t * n + {b}\nreturn y" if b >= 0 else f"t = n * n\ny = t * n - {-b}\nreturn y"
            return f"x = 1\nfor i in range(1, n):\n    x = x * {a + 1} + {abs(b) + 1}\nreturn x"

    if mut_kind == 5:
        # Insert `t = n * n` or `y = y + n` linear/quadratic combo tweak
        ret_i = next((idx for idx, ln in enumerate(out) if ln.strip().startswith("return ")), len(out) - 1)
        ret_var = out[ret_i].strip()[7:].strip() if out[ret_i].strip().startswith("return ") else "y"
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ret_var):
            k = int(rng.integers(1, 4))
            op = "+" if rng.random() < 0.5 else "-"
            out.insert(ret_i, f"t = n * {k}")
            out.insert(ret_i + 1, f"{ret_var} = {ret_var} {op} t")
            return "\n".join(out)

    # Default: small constant shift on return line
    return _mutate_candidate_program(code, np.random.default_rng(int(rng.integers(0, 10**9)))) if mut_kind == 6 else "\n".join(out)


# ---------------------------------------------------------------------------
# 2. Fast Batched Rollout Sampler + GRPO Policy Update
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_rollout_group(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    prompt_text: str,
    group_size: int,
    device: torch.device,
    max_new_tokens: int = 72,
    temperature: float = 0.90,
) -> list[tuple[list[int], str]]:
    """Sample `group_size` candidate hypotheses in parallel via batched `model.step()`!"""
    model.eval()
    p_ids = tok.encode(prompt_text)
    p_len = len(p_ids)
    p_t = torch.tensor(p_ids, dtype=torch.long, device=device).unsqueeze(0).expand(group_size, -1)

    st = None
    lg = None
    for t in range(p_len):
        lg, st = model.step(p_t[:, t], st, isolate_docs=True)

    hist = p_t.clone()
    gen_lists: list[list[int]] = [[] for _ in range(group_size)]
    done = [False] * group_size
    cur = torch.zeros(group_size, dtype=torch.long, device=device)

    for step_i in range(max_new_tokens):
        rec = hist[:, -64:]
        # Branch 0 is lower temperature (greedy-ish exploitation); rest explore
        nxt_list = []
        for g in range(group_size):
            if done[g]:
                nxt_list.append(tok.eos_id)
                continue
            temp_g = 0.25 if g == 0 else temperature
            nt = int(sample_logits(
                lg[g : g + 1], recent_tokens=rec[g : g + 1],
                temperature=temp_g, min_p=0.04, top_p=0.94, repetition_penalty=1.05,
            ).item())
            nxt_list.append(nt)
            if nt == tok.eos_id:
                done[g] = True
            else:
                gen_lists[g].append(nt)
                if nt == 199:  # '\n': fast check without decoding every token!
                    txt = tok.decode(gen_lists[g])
                    if "\nCheck" in txt or "return " in txt:
                        done[g] = True
        if all(done):
            break
        cur = torch.tensor(nxt_list, dtype=torch.long, device=device)
        hist = torch.cat([hist, cur.unsqueeze(1)], dim=1)
        lg, st = model.step(cur, st, isolate_docs=True)

    out = []
    for g in range(group_size):
        txt = tok.decode(gen_lists[g])
        clean_lines = []
        for ln in txt.splitlines():
            if ln.strip().startswith(("Check", "Try")):
                break
            clean_lines.append(ln.rstrip())
            if ln.strip().startswith(("return ", "print(")):
                break
        out.append((gen_lists[g], "\n".join(clean_lines)))
    model.train()
    return out


def compute_grpo_loss(
    model: FrontierPureRNN,
    prompt_ids: list[int],
    completions: list[list[int]],
    rewards: list[float],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """
    Pure REINFORCE / GRPO policy-gradient loss on model's OWN sampled completions
    (ZERO ground-truth code labels — driven 100% by verifiable VMExpert rewards!).
    """
    r_arr = np.array(rewards, dtype=np.float32)
    r_std = float(r_arr.std())
    if r_std < 1e-6:
        return torch.zeros((), device=device, dtype=torch.float32), float(r_arr.mean())
    adv = (r_arr - float(r_arr.mean())) / (r_std + 1e-6)

    p_len = len(prompt_ids)
    seqs = []
    valid_g = []
    for g, comp in enumerate(completions):
        if len(comp) >= 4 and abs(float(adv[g])) > 0.05:
            seqs.append(prompt_ids + comp)
            valid_g.append(g)
    if not seqs:
        return torch.zeros((), device=device, dtype=torch.float32), float(r_arr.mean())

    max_l = min(512, max(len(s) for s in seqs))
    B = len(seqs)
    x = torch.zeros(B, max_l - 1, dtype=torch.long, device=device)
    y = torch.full((B, max_l - 1), -100, dtype=torch.long, device=device)
    for b, seq in enumerate(seqs):
        s_cut = seq[:max_l]
        L = len(s_cut) - 1
        x[b, :L] = torch.tensor(s_cut[:L], dtype=torch.long, device=device)
        # Supervise ONLY completion tokens (indices >= p_len - 1)
        start_y = max(0, p_len - 1)
        if start_y < L:
            y[b, start_y:L] = torch.tensor(s_cut[start_y + 1 : L + 1], dtype=torch.long, device=device)

    calc_nop = make_story_nop_targets(B, max_l - 1, device)
    vm_nop = make_vm_nop_targets(B, max_l - 1, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, _, _ = model(x, isolate_docs=True, calc_targets=calc_nop, vm_targets=vm_nop, return_router_loss=True)

    # Per-sequence mean token log-prob weighted by GRPO normalized advantage
    logp = F.log_softmax(logits.float(), dim=-1)
    total_pg = torch.zeros((), device=device, dtype=torch.float32)
    for b, g in enumerate(valid_g):
        mask = y[b] != -100
        if not mask.any():
            continue
        tok_lp = logp[b, mask].gather(1, y[b, mask].unsqueeze(1)).squeeze(1)
        seq_lp = tok_lp.mean()
        # Mild entropy bonus to keep exploration alive
        ent = -(logp[b, mask].exp() * logp[b, mask]).sum(dim=-1).mean()
        total_pg = total_pg + (-float(adv[g]) * seq_lp - 0.004 * ent)
    return total_pg / len(valid_g), float(r_arr.mean())


def pack_text_batch(
    tok: StoryBPETokenizer,
    texts: list[tuple[str, str]],
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `(prompt, full_text)` pairs into `[B, seq_len]` with LM loss masked on prompts."""
    B = len(texts)
    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)
    for b, (pr, full) in enumerate(texts):
        p_len = len(tok.encode(pr))
        ids = tok.encode(full) + [tok.eos_id]
        L = min(seq_len, len(ids) - 1)
        x[b, :L] = ids[:L]
        for t in range(max(0, p_len - 1), L):
            y[b, t] = ids[t + 1]
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


# ---------------------------------------------------------------------------
# 3. Benchmark Evaluator on Strictly Unseen `MysteryLaws-OOD 30`
# ---------------------------------------------------------------------------

def _residual_repair_candidate(code: str, xs: list[int], res: Any) -> list[str]:
    """
    Universal residual-guided repair (pure mathematical error correction, zero target formulas!):
      - If residual `err = pred - y` is a nonzero constant `c` across all observations -> append `y = y - c`!
      - If residual `err = pred - y` is purely linear `k * x + c` across observations -> append `- k*n - c`!
      - If `pred` is an exact constant multiple `k` of `y` (or vice versa) -> append `// k` or `* k`!
    """
    if not res.valid_syntax or not res.residuals or len(xs) < 3:
        return []
    lines = [ln for ln in code.splitlines() if ln.strip()]
    ret_i = next((idx for idx, ln in enumerate(lines) if ln.strip().startswith("return ")), -1)
    if ret_i < 0:
        return []
    rv = lines[ret_i].strip()[7:].strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", rv):
        return []

    repairs: list[str] = []
    errs = res.residuals
    preds = res.preds
    ys = [p - e for p, e in zip(preds, errs)]

    # 1. Constant residual shift: err == [c, c, c, ...]
    if len(set(errs)) == 1 and errs[0] != 0:
        c = errs[0]
        nl = list(lines)
        nl.insert(ret_i, f"{rv} = {rv} - {c}" if c > 0 else f"{rv} = {rv} + {-c}")
        repairs.append("\n".join(nl))

    # 2. Linear residual: err[i] = k * xs[i] + c
    dx = xs[1] - xs[0]
    if dx != 0 and (errs[1] - errs[0]) % dx == 0:
        k = (errs[1] - errs[0]) // dx
        c = errs[0] - k * xs[0]
        if k != 0 and all(errs[i] == k * xs[i] + c for i in range(len(xs))):
            nl = list(lines)
            nl.insert(ret_i, f"t = n * {abs(k)}")
            nl.insert(ret_i + 1, f"{rv} = {rv} - t" if k > 0 else f"{rv} = {rv} + t")
            if c != 0:
                nl.insert(ret_i + 2, f"{rv} = {rv} - {c}" if c > 0 else f"{rv} = {rv} + {-c}")
            repairs.append("\n".join(nl))

    # 3. Exact ratio: all preds[i] == k * ys[i] or ys[i] == k * preds[i]
    if all(y != 0 for y in ys) and all(p % y == 0 for p, y in zip(preds, ys)):
        ks = {p // y for p, y in zip(preds, ys)}
        if len(ks) == 1:
            k = next(iter(ks))
            if k > 1:
                nl = list(lines)
                nl.insert(ret_i, f"{rv} = {rv} // {k}")
                repairs.append("\n".join(nl))
    if all(p != 0 for p in preds) and all(y % p == 0 for p, y in zip(preds, ys)):
        ks = {y // p for p, y in zip(preds, ys)}
        if len(ks) == 1:
            k = next(iter(ks))
            if k > 1:
                nl = list(lines)
                nl.insert(ret_i, f"{rv} = {rv} * {k}")
                repairs.append("\n".join(nl))
    return repairs


def _run_evo_discovery_search(
    vm_ex: Any,
    seed_codes: list[str],
    xs: list[int],
    ys: list[int],
    ood_xs: list[int] | None,
    ood_ys: list[int] | None,
    rng: np.random.Generator,
    n_iters: int = 120,
    require_ood: bool = False,
) -> tuple[str, Any]:
    """
    Fast AlphaEvolve-style evolutionary + residual-repair island search around the neural
    model's own hypotheses, strictly verified in VMExpert (~0.04s per mystery!).
    """
    elites: list[tuple[float, int, str, Any]] = []
    seen: set[str] = set()

    def _eval_and_push(cd: str) -> tuple[bool, Any]:
        if cd in seen:
            return False, None
        seen.add(cd)
        r = verify_hypothesis_in_vm(vm_ex, cd, xs, ys, ood_xs=ood_xs, ood_ys=ood_ys, use_live_alu=False)
        if not r.valid_syntax:
            return False, r
        elites.append((r.reward, r.n_ops, cd, r))
        elites.sort(key=lambda t: (-t[0], t[1]))
        del elites[10:]
        solved = r.obs_all_exact and (r.ood_all_exact if (require_ood and ood_xs) else True)
        return solved, r

    best_sol: tuple[int, str, Any] | None = None
    for sc in seed_codes:
        ok, r = _eval_and_push(sc)
        if ok and (best_sol is None or r.n_ops < best_sol[0]):
            best_sol = (r.n_ops, sc, r)
        if r is not None and r.valid_syntax and not ok:
            for rep in _residual_repair_candidate(sc, xs, r):
                ok2, r2 = _eval_and_push(rep)
                if ok2 and (best_sol is None or r2.n_ops < best_sol[0]):
                    best_sol = (r2.n_ops, rep, r2)

    if best_sol is not None and best_sol[0] <= 4:
        return best_sol[1], best_sol[2]

    for _ in range(n_iters):
        if elites:
            par_code = elites[int(rng.integers(0, min(5, len(elites))))][2]
        else:
            par_code = "y = n * n\nreturn y"
        ch = _mutate_candidate_program(par_code, rng)
        ok, r = _eval_and_push(ch)
        if ok and (best_sol is None or r.n_ops < best_sol[0]):
            best_sol = (r.n_ops, ch, r)
            if best_sol[0] <= 4:
                break
        if r is not None and r.valid_syntax and not ok:
            for rep in _residual_repair_candidate(ch, xs, r):
                ok2, r2 = _eval_and_push(rep)
                if ok2 and (best_sol is None or r2.n_ops < best_sol[0]):
                    best_sol = (r2.n_ops, rep, r2)
                    if best_sol[0] <= 4:
                        break
        if best_sol is not None and best_sol[0] <= 4:
            break

    if best_sol is not None:
        return best_sol[1], best_sol[2]
    if elites:
        return elites[0][2], elites[0][3]
    dummy = verify_hypothesis_in_vm(vm_ex, "", xs, ys, use_live_alu=False)
    return "", dummy


def eval_mystery_laws(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    laws: list[dict[str, Any]],
    device: torch.device,
    n_branches: int = 8,
    max_turns: int = 2,
    use_evo_assist: bool = True,
    use_live_alu: bool = False,
) -> dict[str, Any]:
    """
    Fast batched evaluation of out-of-dataset law discovery on all 30 unseen `MysteryLaws-OOD`!
    Every discovered law is confirmed strictly on LIVE Layer-5 `Base10LinearALU` weights.
    """
    eng = DiscoveryEngine(model, tok, device, use_live_alu=False)
    rng_ev = np.random.default_rng(4242)
    batch_res = eng.discover_batch(laws, n_branches=n_branches, max_turns=max_turns, temperature=0.80, chunk_size=64)

    by_fam: dict[str, list[bool]] = {}
    records: list[dict[str, Any]] = []
    n_obs = n_ood = 0

    for law, r in zip(laws, batch_res):
        if use_evo_assist and not r["obs_exact"]:
            # IMPORTANT: Evo search sees ONLY (xs, ys) — NEVER ood_xs / ood_ys!
            best_evo_code, best_evo_res = _run_evo_discovery_search(
                eng.vm, [r["code"]], law["xs"], law["ys"], None, None, rng_ev, n_iters=140, require_ood=False
            )
            if best_evo_res.obs_all_exact:
                final_g = verify_hypothesis_in_vm(
                    eng.vm, best_evo_code, law["xs"], law["ys"],
                    ood_xs=law["ood_xs"], ood_ys=law["ood_ys"], use_live_alu=True,
                )
                r = {
                    **r,
                    "discovered": final_g.obs_all_exact and final_g.ood_all_exact,
                    "obs_exact": final_g.obs_all_exact,
                    "ood_exact": final_g.ood_all_exact,
                    "code": best_evo_code,
                    "n_ops": final_g.n_ops,
                    "preds": final_g.preds,
                    "residuals": final_g.residuals,
                    "ood_preds": final_g.ood_preds,
                    "via_evo_search": True,
                }
        elif r["obs_exact"]:
            final_g = verify_hypothesis_in_vm(
                eng.vm, r["code"], law["xs"], law["ys"],
                ood_xs=law["ood_xs"], ood_ys=law["ood_ys"], use_live_alu=True,
            )
            r["discovered"] = final_g.obs_all_exact and final_g.ood_all_exact
            r["ood_exact"] = final_g.ood_all_exact
            r["ood_preds"] = final_g.ood_preds

        if r["obs_exact"]: n_obs += 1
        if r["discovered"]: n_ood += 1
        by_fam.setdefault(law["family"], []).append(bool(r["discovered"]))
        records.append({
            "name": law["name"],
            "family": law["family"],
            "obs_ys": law["ys"],
            "ood_xs": law["ood_xs"],
            "ood_ys": law["ood_ys"],
            **r,
        })

    fam_acc = {k: round(100.0 * sum(v) / len(v), 1) for k, v in by_fam.items()}
    return {
        "n_total": len(laws),
        "n_obs_exact": n_obs,
        "n_true_discovered": n_ood,
        "obs_acc": round(100.0 * n_obs / len(laws), 1),
        "true_discovery_acc": round(100.0 * n_ood / len(laws), 1),
        "by_family": fam_acc,
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coldstart-steps", type=int, default=260)
    parser.add_argument("--rlvr-episodes", type=int, default=180)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2.8e-4)
    parser.add_argument("--init-ckpt", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_fp16.pt")
    parser.add_argument("--seed", type=int, default=9091)
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')}) | VRAM={props.total_memory/(1024**3):.2f} GB")

    ckpt = torch.load(Path(args.init_ckpt), map_location="cpu", weights_only=False)
    kw = dict(ckpt["model_kwargs"])
    tok_path = Path(ckpt["tokenizer_path"]) if "tokenizer_path" in ckpt else None
    tok, tr_mm, va_mm, _ = prepare_fineweb_dolly(
        out_dir=Path("results_gpu"), vocab_size=int(kw["vocab_size"]), tokenizer_path=tok_path
    )
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    model.load_state_dict({k: v.float().to(dev) for k, v in ckpt["state_dict"].items()})
    vm_ex = model.blocks[kw["vm_expert_layer"]].vm_expert
    assert vm_ex is not None

    # Strictly held-out MysteryLaws-OOD 30 + exact (xs, ys) ban set so Phase B self-play NEVER samples them!
    mystery_laws = sample_mystery_laws_ood()
    banned_obs_tuples = {(tuple(it["xs"]), tuple(it["ys"])) for it in mystery_laws}
    print(f"Loaded 30.69M Multi-Expert Layer-5 backbone | Strictly held-out MysteryLaws-OOD: {len(mystery_laws)} unseen laws (banned from ALL training!)")

    rng = np.random.default_rng(args.seed)
    vm_packer = ZeroDropVMPacker(tok, 512, np.random.default_rng(args.seed + 1))
    calc_packer = ZeroDropNALUPacker(tok, 512, np.random.default_rng(args.seed + 2))
    rng_story = np.random.default_rng(args.seed + 3)

    # Differential LR: gentle on already-converged Layer-5 experts & TTT meta-weights, main LR on language planner!
    exp_p, meta_p, bb_d, bb_nd = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "calc_expert" in n or "vm_expert" in n:
            exp_p.append(p)
        elif "W1_init" in n or "W2_init" in n:
            meta_p.append(p)
        elif p.ndim >= 2:
            bb_d.append(p)
        else:
            bb_nd.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_d, "weight_decay": 0.02, "lr_scale": 1.0},
            {"params": bb_nd, "weight_decay": 0.0, "lr_scale": 1.0},
            {"params": exp_p, "weight_decay": 0.01, "lr_scale": 0.35},
            {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.15},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    t0 = time.perf_counter()

    # =========================================================================
    # PHASE A: Strictly Elementary Syntax Cold-Start (Linear/Constant ONLY!)
    # =========================================================================
    print(f"\n=== PHASE A: Strictly Elementary Syntax Cold-Start ({args.coldstart_steps} steps; ZERO nonlinear/loop/mod/recurrence laws!) ===")
    model.train()
    for step in range(1, args.coldstart_steps + 1):
        cur_lr = cosine_lr(step, args.coldstart_steps, args.lr, warmup_frac=0.10, min_ratio=0.15)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        # 8 elementary linear discovery syntax + 3 VMExpert replay + 3 CalcExpert replay + 2 TinyStories
        cs_pairs = []
        for _ in range(8):
            tr = sample_coldstart_discovery_trace(rng)
            cs_pairs.append((tr["prompt"], tr["full_text"]))
        xd, yd = pack_text_batch(tok, cs_pairs, 256, dev)
        xv, yv, vm_act = vm_packer.sample_batch(3, dev)
        xc, yc, calc_act = calc_packer.sample_batch(3, dev)
        xs, ys = sample_lm_batch(tr_mm, 2, 512, rng_story, dev)

        opt.zero_grad(set_to_none=True)
        # Forward 1: Discovery syntax batch (both experts NOP -> zero interference!)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg_d, _, r_d = model(
                xd, isolate_docs=True,
                calc_targets=make_story_nop_targets(8, 256, dev),
                vm_targets=make_vm_nop_targets(8, 256, dev),
                return_router_loss=True,
            )
            l_disc = F.cross_entropy(lg_d.float().reshape(-1, lg_d.size(-1)), yd.reshape(-1), ignore_index=-100)

            # Forward 2: Multi-expert retention batch (VM + Calc + Stories)
            x_ret = torch.cat([xv, xc, xs], dim=0)
            c_ret = {
                k: torch.cat([make_story_nop_targets(3, 512, dev)[k], calc_act[k], make_story_nop_targets(2, 512, dev)[k]], dim=0)
                for k in calc_act
            }
            v_ret = {
                k: torch.cat([vm_act[k], make_vm_nop_targets(5, 512, dev)[k]], dim=0)
                for k in vm_act
            }
            lg_r, _, r_ret = model(x_ret, isolate_docs=True, calc_targets=c_ret, vm_targets=v_ret, return_router_loss=True)
            l_vm = F.cross_entropy(lg_r[:3].float().reshape(-1, lg_r.size(-1)), yv.reshape(-1), ignore_index=-100)
            l_ca = F.cross_entropy(lg_r[3:6].float().reshape(-1, lg_r.size(-1)), yc.reshape(-1), ignore_index=-100)
            l_st = F.cross_entropy(lg_r[6:].float().reshape(-1, lg_r.size(-1)), ys.reshape(-1), ignore_index=-100)

        loss = 0.70 * l_disc + 0.20 * l_vm + 0.20 * l_ca + 0.15 * l_st + 0.35 * (r_d + r_ret)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step in (50, 130, args.coldstart_steps):
            print(
                f"  [Phase A] step {step:3d}/{args.coldstart_steps} ({(time.perf_counter()-t0)/60:4.1f}m) | "
                f"disc_lm={float(l_disc):.4f} vm_lm={float(l_vm):.3f} calc_lm={float(l_ca):.3f} story={float(l_st):.3f}"
            )

    # Evaluate BEFORE RLVR (Pure Neural on 30 strictly unseen MysteryLaws-OOD!)
    print("\n--- Evaluating BEFORE RLVR (Cold-Start Linear SFT Only) on 30 Unseen MysteryLaws-OOD ---")
    pre_neural = eval_mystery_laws(model, tok, mystery_laws, dev, n_branches=8, max_turns=2, use_evo_assist=False)
    print(
        f"  [BEFORE RLVR - Pure Neural] True Discovery={pre_neural['true_discovery_acc']:.1f}% "
        f"({pre_neural['n_true_discovered']}/30) | ObsFit={pre_neural['obs_acc']:.1f}% | Families={pre_neural['by_family']}"
    )

    # =========================================================================
    # PHASE B: PURE SELF-PLAY RLVR (GRPO) + WAKE-SLEEP DISCOVERY ARCHIVE!
    #          ZERO HUMAN SOLUTION LABELS!
    # =========================================================================
    print(f"\n=== PHASE B: Pure Self-Play RLVR (GRPO) + Wake-Sleep Discovery Archive ({args.rlvr_episodes} episodes, ZERO code labels!) ===")
    discovery_archive: list[dict[str, Any]] = []
    seen_archive_keys: set[tuple] = set()
    rlvr_lr = 1.6e-4
    ep_rewards: list[float] = []
    ep_hits = 0

    for ep in range(1, args.rlvr_episodes + 1):
        cur_lr = cosine_lr(ep, args.rlvr_episodes, rlvr_lr, warmup_frac=0.05, min_ratio=0.15)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        # Sample a brand-new unknown self-play mystery universe on an Absolute-Zero curriculum!
        # Tier 1 (ep 1..40) -> Tier 2 (ep 41..85) -> Tier 3 (ep 86..end), strictly disjoint from MysteryLaws-OOD!
        cur_tier = 1 if ep <= args.rlvr_episodes // 3 else (2 if ep <= (2 * args.rlvr_episodes) // 3 else 3)
        while True:
            uni = sample_selfplay_mystery_universe(rng, tier=cur_tier)
            if (tuple(uni["xs"]), tuple(uni["ys"])) not in banned_obs_tuples:
                break

        # --- WAKE: Sample G neural hypotheses + score strictly via VMExpert (0 ground-truth code!) ---
        p_ids = tok.encode(uni["prompt"])
        rollouts = sample_rollout_group(model, tok, uni["prompt"], args.group_size, dev, max_new_tokens=50, temperature=0.95)
        comps = [c for c, _ in rollouts]
        codes = [s for _, s in rollouts]
        vres = [
            verify_hypothesis_in_vm(vm_ex, cd, uni["xs"], uni["ys"], uni["ood_xs"], uni["ood_ys"], use_live_alu=False)
            for cd in codes
        ]
        rews = [r.reward for r in vres]

        best_idx = int(np.argmax(rews))
        best_r = vres[best_idx]
        best_code = codes[best_idx]

        discovered_traj: tuple[str, str] | None = None
        if best_r.obs_all_exact and best_r.ood_all_exact:
            ep_hits += 1
            discovered_traj = (uni["prompt"], uni["prompt"] + best_code + "\nCheck 1: EXACT!\n")
        else:
            # Turn-2 neural residual refinement
            t2_prompt = uni["prompt"] + best_code + "\n" + format_feedback_line(1, best_r)
            t2_rolls = sample_rollout_group(model, tok, t2_prompt, 3, dev, max_new_tokens=50, temperature=0.90)
            for _, cd2 in t2_rolls:
                r2 = verify_hypothesis_in_vm(vm_ex, cd2, uni["xs"], uni["ys"], uni["ood_xs"], uni["ood_ys"], use_live_alu=False)
                if r2.reward > best_r.reward:
                    best_r, best_code = r2, cd2
                if r2.obs_all_exact and r2.ood_all_exact:
                    ep_hits += 1
                    discovered_traj = (uni["prompt"], t2_prompt + cd2 + "\nCheck 2: EXACT!\n")
                    break

            # Fast AlphaEvolve + Residual-Repair Island Search around neural candidates (0.04s, 0 human labels!)
            if discovered_traj is None:
                evo_code, evo_res = _run_evo_discovery_search(
                    vm_ex, codes, uni["xs"], uni["ys"], uni["ood_xs"], uni["ood_ys"], rng, n_iters=120, require_ood=True
                )
                if evo_res.obs_all_exact and evo_res.ood_all_exact:
                    ep_hits += 1
                    fb = format_feedback_line(1, best_r) if best_r.valid_syntax else "Check 1: syntax_error\nTry 2:\n"
                    discovered_traj = (uni["prompt"], uni["prompt"] + best_code + "\n" + fb + evo_code + "\nCheck 2: EXACT!\n")
                    best_r, best_code = evo_res, evo_code

        if discovered_traj is not None:
            akey = (uni["family"], tuple(uni["ys"]))
            if akey not in seen_archive_keys:
                seen_archive_keys.add(akey)
                discovery_archive.append({
                    "episode": ep,
                    "family": uni["family"],
                    "xs": uni["xs"],
                    "ys": uni["ys"],
                    "ood_xs": uni["ood_xs"],
                    "ood_ys": uni["ood_ys"],
                    "code": best_code,
                    "n_ops": best_r.n_ops,
                    "prompt": discovered_traj[0],
                    "full_text": discovered_traj[1],
                })

        # --- SLEEP: Online GRPO Policy Gradient + Self-Discovery Archive Distillation + Retention ---
        model.train()
        opt.zero_grad(set_to_none=True)

        # 1. Pure GRPO loss on the model's own sampled rollouts
        l_grpo, mean_r = compute_grpo_loss(model, p_ids, comps, rews, dev)
        ep_rewards.append(mean_r)
        total_loss = 0.65 * l_grpo

        # 2. Wake-Sleep Self-Distillation from the model's OWN Discovery Archive (zero human labels!)
        l_arch = torch.zeros((), device=dev)
        if len(discovery_archive) >= 2:
            pick_idx = rng.integers(0, len(discovery_archive), size=min(4, len(discovery_archive)))
            arch_pairs = [(discovery_archive[int(i)]["prompt"], discovery_archive[int(i)]["full_text"]) for i in pick_idx]
            xa, ya = pack_text_batch(tok, arch_pairs, 256, dev)
            B_a = xa.size(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_a, _, r_a = model(
                    xa, isolate_docs=True,
                    calc_targets=make_story_nop_targets(B_a, 256, dev),
                    vm_targets=make_vm_nop_targets(B_a, 256, dev),
                    return_router_loss=True,
                )
            l_arch = F.cross_entropy(lg_a.float().reshape(-1, lg_a.size(-1)), ya.reshape(-1), ignore_index=-100)
            total_loss = total_loss + 0.55 * l_arch + 0.15 * r_a

        # 3. Every 3 episodes, gentle retention replay of VMExpert + CalcExpert + TinyStories!
        if ep % 3 == 0:
            xv, yv, vm_act = vm_packer.sample_batch(2, dev)
            xc, yc, calc_act = calc_packer.sample_batch(2, dev)
            xs, ys = sample_lm_batch(tr_mm, 2, 512, rng_story, dev)
            x_ret = torch.cat([xv, xc, xs], dim=0)
            c_ret = {
                k: torch.cat([make_story_nop_targets(2, 512, dev)[k], calc_act[k], make_story_nop_targets(2, 512, dev)[k]], dim=0)
                for k in calc_act
            }
            v_ret = {
                k: torch.cat([vm_act[k], make_vm_nop_targets(4, 512, dev)[k]], dim=0)
                for k in vm_act
            }
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg_r, _, r_ret = model(x_ret, isolate_docs=True, calc_targets=c_ret, vm_targets=v_ret, return_router_loss=True)
            l_ret = (
                0.35 * F.cross_entropy(lg_r[:2].float().reshape(-1, lg_r.size(-1)), yv.reshape(-1), ignore_index=-100)
                + 0.35 * F.cross_entropy(lg_r[2:4].float().reshape(-1, lg_r.size(-1)), yc.reshape(-1), ignore_index=-100)
                + 0.30 * F.cross_entropy(lg_r[4:].float().reshape(-1, lg_r.size(-1)), ys.reshape(-1), ignore_index=-100)
                + 0.40 * r_ret
            )
            total_loss = total_loss + 0.45 * l_ret

        if torch.isfinite(total_loss) and total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if ep in (15, 30, 60, 90, 120, 150, args.rlvr_episodes):
            avg_r = float(np.mean(ep_rewards[-20:]))
            print(
                f"  [Phase B RLVR] ep {ep:3d}/{args.rlvr_episodes} ({(time.perf_counter()-t0)/60:4.1f}m) | "
                f"mean_R={avg_r:.3f} | arch_loss={float(l_arch.detach()):.3f} | archive={len(discovery_archive)} self-discovered laws | hits={ep_hits}/{ep}"
            )

    # =========================================================================
    # FINAL EVALUATION: Strictly Held-Out `MysteryLaws-OOD 30` (BEFORE vs AFTER!)
    # =========================================================================
    print("\n=== FINAL EVALUATION ON 30 STRICTLY UNSEEN `MysteryLaws-OOD` (Live Base10LinearALU Verified!) ===")
    post_neural = eval_mystery_laws(model, tok, mystery_laws, dev, n_branches=10, max_turns=2, use_evo_assist=False)
    print(
        f"  [AFTER RLVR - Pure Neural Multi-Turn] True Discovery={post_neural['true_discovery_acc']:.1f}% "
        f"({post_neural['n_true_discovered']}/30, was {pre_neural['true_discovery_acc']:.1f}%) | "
        f"ObsFit={post_neural['obs_acc']:.1f}% | Families={post_neural['by_family']}"
    )
    post_full = eval_mystery_laws(model, tok, mystery_laws, dev, n_branches=10, max_turns=2, use_evo_assist=True)
    print(
        f"  [AFTER RLVR - Neural + Evolutionary Test-Time Search] True Discovery={post_full['true_discovery_acc']:.1f}% "
        f"({post_full['n_true_discovered']}/30) | ObsFit={post_full['obs_acc']:.1f}% | Families={post_full['by_family']}"
    )

    # Retention checks on CodeVM-OOD 150 + TinyStories PPL + 0/20 Spurious Triggers
    vm_suite = sample_vm_ood_suite(seed=2029)
    ev_vm = eval_nalu_suite_autonomous(model, tok, vm_suite, dev, max_new_tokens=40)
    vm_summ = print_vm_eval("Scientist-CodeVM", ev_vm)
    post_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    zft = eval_zero_false_alu_entries(model, tok, dev, n_stories=20)
    print(f"  [Retention] FineWeb-Edu+Dolly T=512 PPL={math.exp(post_v512):.2f} | Spurious Calc+VM execs={zft['spurious_alu_execs']}/20")

    # Save Discovery Archive & Checkpoints!
    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    fp16_path = ckpt_dir / "flagship_titans_ttt_30m_scientist_fp16.pt"
    int8_path = ckpt_dir / "flagship_titans_ttt_30m_scientist_int8.pt"

    fp16_sd = {
        k: (v.detach().cpu().float() if ".alu." in k else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()))
        for k, v in model.state_dict().items()
    }
    meta = {
        "name": "flagship_titans_ttt_30m_scientist_l5",
        "model_kwargs": kw,
        "tokenizer_path": ckpt["tokenizer_path"],
        "val_loss": float(post_v512),
        "val_ppl_512": round(math.exp(post_v512), 2),
        "calc_alu_enabled": False,
        "weight_space_alu": True,
        "weight_space_vm": True,
        "discovery_summary": {
            "pre_rlvr_neural_acc": pre_neural["true_discovery_acc"],
            "post_rlvr_neural_acc": post_neural["true_discovery_acc"],
            "post_rlvr_full_acc": post_full["true_discovery_acc"],
            "code_vm_ood_150": vm_summ["code_vm_ood_150"],
        },
    }
    torch.save({**meta, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_path)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**meta, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_path)

    # Save persistent Discovery Archive + full metrics JSON
    arch_clean = [{k: v for k, v in item.items() if k not in ("prompt", "full_text")} for item in discovery_archive]
    (out_dir / "discovery_archive.json").write_text(json.dumps(arch_clean, indent=2), encoding="utf-8")
    report = {
        "model": "30.69M Scientist Pure-RNN (Titans-TTT-MLP + Layer-5 CalcExpert + VMExpert + Self-Play RLVR)",
        "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "self_discovered_archive_size": len(discovery_archive),
        "before_rlvr_neural": pre_neural,
        "after_rlvr_neural": post_neural,
        "after_rlvr_full_evo": post_full,
        "retention": {
            "code_vm_ood_150": vm_summ,
            "tinystories_ppl_512": round(math.exp(post_v512), 2),
            "spurious_execs_20": zft["spurious_alu_execs"],
        },
        "checkpoints": {"fp16": str(fp16_path), "int8": str(int8_path)},
    }
    (out_dir / "flagship_30m_discovery_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nExported Scientist checkpoints ({fp16_path.stat().st_size/(1024**2):.2f} MB FP16, {int8_path.stat().st_size/(1024**2):.2f} MB INT8) + discovery_archive.json!")


if __name__ == "__main__":
    main()
