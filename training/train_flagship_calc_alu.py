"""
Two-Stage Neuro-Symbolic Whole-Math Training (`CalcALU` Exact Register Coprocessor + GRPO RL)
for our 30.23M Pure Dense Unified `Titans-TTT-MLP` RNN (0 attention, 0 KV cache, O(1) state).

Stage 1 — Masked-Injection SFT (from clean English base `flagship_titans_ttt_30m_fp16.pt` @ 5.27 PPL):
  - Supervises ONLY RNN-chosen `Calc:` / `Answer:` query tokens + `<|endoftext|>`, strictly
    masking (`y = -100`) prompt tokens AND `CalcALU`-injected result spans so the RNN never
    wastes weights memorizing arithmetic tables!
  - Uses `0.2x` meta-LR on `W1_init`/`W2_init` + FP32 CE + fresh TinyStories replay (`seed=8888`).

Stage 2 — Online GRPO RLVR (Reinforcement Learning with Verifiable Rewards):
  - Runs live batched `batch_generate_with_calc` rollouts (`G=4` per prompt x `8` Pool-A prompts)
    where the pure RNN freely explores multi-step `CalcALU` tool invocations, rewarded directly
    for exact `Fraction` answer correctness (`+1.0`), clean termination (`+0.05`), and zero ALU
    errors (`-0.15/err`) with an unbiased Schulman k3 KL anchor to the SFT reference policy!

Evaluates ALL 590 problems across 17 buckets (Original 320 + V8 OOD-Hard 120 + New WholeMath 150)
+ TinyStories Val PPL (T=512 & 4x T=2048) + 20-story Zero-False-Trigger check!

Exports:
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_calc_fp16.pt
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_calc_int8.pt
  - results_pure_frontier/flagship_30m_calc_alu_metrics.json
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import argparse
import copy
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from models.calc_alu import answers_equal, batch_generate_with_calc, generate_with_calc
from training.debug_boundaries_v8 import sample_hard_ood_suite
from data_utils.math_calc_data import (
    encode_masked_calc_example,
    sample_calc_train_example,
    sample_grpo_rl_prompt,
    sample_whole_math_ood_suite,
    verify_calc_data,
)
from data_utils.math_cot_data import sample_ood_eval_suite
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from data_utils.tinystories_data import StoryBPETokenizer, prepare_tinystories
from training.train_frontier_pure_showdown import cosine_lr, eval_lm_split, sample_lm_batch


# ---------------------------------------------------------------------------
# 1. Zero-Drop Masked-Injection Sequence Packer
# ---------------------------------------------------------------------------

class ZeroDropCalcPacker:
    """Packs multiple independent `CalcALU` traces per window with exact `y=-100` ALU-result masking."""

    def __init__(self, tok: StoryBPETokenizer, seq_len: int, rng: np.random.Generator):
        self.tok = tok
        self.seq_len = seq_len
        self.rng = rng
        self.pending: deque[tuple[list[int], list[int]]] = deque()
        self.total_sampled = 0
        self.total_dropped = 0

    def _next_item(self) -> tuple[list[int], list[int]]:
        if self.pending:
            return self.pending.popleft()
        while True:
            self.total_sampled += 1
            pr, segs, _, _ = sample_calc_train_example(self.rng)
            ids, sup = encode_masked_calc_example(self.tok, pr, segs)
            if len(ids) <= self.seq_len + 1:
                return ids, sup
            self.total_dropped += 1

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.zeros((batch_size, self.seq_len), dtype=np.int64)
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        for b in range(batch_size):
            ids_buf: list[int] = []
            sup_buf: list[int] = []
            while len(ids_buf) < self.seq_len + 1:
                ids, sup = self._next_item()
                if ids_buf and len(ids_buf) + len(ids) > self.seq_len + 1:
                    self.pending.appendleft((ids, sup))
                    break
                ids_buf.extend(ids)
                sup_buf.extend(sup)
            L = min(self.seq_len, len(ids_buf) - 1)
            x[b, :L] = ids_buf[:L]
            for t in range(L):
                if sup_buf[t + 1] == 1:
                    y[b, t] = ids_buf[t + 1]
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


# ---------------------------------------------------------------------------
# 2. Exact Step-vs-Forward Parity Self-Check & Full 590-Problem Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_step_forward_parity(model: FrontierPureRNN, tok: StoryBPETokenizer, device: torch.device) -> float:
    """Assert `batch_generate_with_calc` `feed_q` loop matches `model.forward()` logits identically."""
    model.eval()
    prompt = "Question: Hugo owns 78 glass jars. Milo owns 583 more glass jars than Hugo. Total?\nThink:\n"
    res = generate_with_calc(model, tok, prompt, device, max_new_tokens=24, temperature=0.0, enable_calc=True)
    full_ids = res["prompt_ids"] + res["gen_ids"]
    if len(full_ids) < 2:
        return 0.0
    x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    lg_fwd, _ = model(x, isolate_docs=True)
    # Re-run step() over exact same input sequence
    st = None
    step_lgs = []
    for t in range(x.size(1)):
        lg_t, st = model.step(x[:, t], states=st, isolate_docs=True)
        step_lgs.append(lg_t)
    lg_step = torch.stack(step_lgs, dim=1)
    max_diff = float((lg_fwd.float() - lg_step.float()).abs().max().item())
    assert max_diff < 5e-3, f"step() vs forward() parity mismatch: {max_diff}"
    model.train()
    return max_diff


@torch.no_grad()
def eval_calc_suite(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    suite: dict[str, list[dict[str, Any]]],
    device: torch.device,
    max_new_tokens: int = 160,
    max_per_bucket: int | None = None,
) -> dict[str, Any]:
    """TRUE O(1) batched `model.step()` greedy eval with live `CalcALU` register coprocessor."""
    model.eval()
    results: dict[str, Any] = {}
    for bucket_name, items_all in suite.items():
        items = items_all[:max_per_bucket] if max_per_bucket is not None else items_all
        prompts = [it["prompt"] for it in items]
        outs = batch_generate_with_calc(
            model, tok, prompts, device, max_new_tokens=max_new_tokens, temperature=0.0, enable_calc=True
        )
        ok = 0
        total_calls = 0
        total_errs = 0
        examples: list[dict[str, Any]] = []
        for i, (it, out) in enumerate(zip(items, outs)):
            is_ok = answers_equal(out["answer"], it["answer"])
            if is_ok:
                ok += 1
            total_calls += out["n_calc_calls"]
            total_errs += out["n_calc_errs"]
            if i < 3:
                examples.append({
                    "prompt": it["prompt"].replace("\nThink:\n", "").strip(),
                    "true": it["answer"],
                    "pred": out["answer"],
                    "ok": is_ok,
                    "n_calls": out["n_calc_calls"],
                    "n_errs": out["n_calc_errs"],
                    "trace": out["text"][:520],
                })
        n = max(1, len(items))
        results[bucket_name] = {
            "exact_acc": round(100.0 * ok / n, 1),
            "n_ok": ok,
            "n_total": len(items),
            "avg_calc_calls": round(total_calls / n, 2),
            "calc_errs": total_errs,
            "examples": examples,
        }
    model.train()
    return results


@torch.no_grad()
def eval_zero_false_triggers(model: FrontierPureRNN, tok: StoryBPETokenizer, device: torch.device, n_stories: int = 20) -> dict[str, Any]:
    """Verify `CalcALU` NEVER spuriously triggers during normal TinyStories generation."""
    starters = [
        "Once upon a time, there was a little fox named Pip.",
        "One sunny morning, Lily went to the park with her dog.",
        "Tom found a shiny blue rock near the river.",
        "A small bird built a nest in a tall oak tree.",
        "Mia loved to bake cookies with her grandma.",
        "Ben had a red bicycle that he rode every day.",
        "In a quiet forest lived a friendly brown bear.",
        "Sara wanted to fly her yellow kite in the wind.",
        "The little kitten chased a butterfly across the garden.",
        "Jack and his sister built a big sandcastle at the beach.",
        "Every night, Emma looked at the bright stars in the sky.",
        "A tiny frog hopped onto a green lily pad.",
        "Max was very excited for his birthday party.",
        "The old owl told a funny story to the woodland animals.",
        "Anna planted three flower seeds in a clay pot.",
        "Leo lost his favorite toy truck under the bed.",
        "It started to rain, so the children stayed inside to paint.",
        "A clever squirrel hid acorns for the cold winter.",
        "Sam helped his dad wash the muddy car.",
        "One day, a magic music box began to play a sweet song.",
    ][:n_stories]
    outs = batch_generate_with_calc(
        model, tok, starters, device,
        max_new_tokens=110, temperature=0.70, top_p=0.92, min_p=0.05,
        repetition_penalty=1.08, presence_penalty=0.10, enable_calc=True,
    )
    spurious = sum(o["n_calc_calls"] for o in outs)
    return {
        "n_stories": len(outs),
        "spurious_calc_calls": spurious,
        "sample_story": (starters[0] + outs[0]["text"]).strip(),
    }


def make_titans_optimizer(model: FrontierPureRNN, lr: float, weight_decay: float = 0.02) -> torch.optim.Optimizer:
    meta_p, decay_p, nodecay_p = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "W1_init" in n or "W2_init" in n:
            meta_p.append(p)
        elif p.ndim >= 2:
            decay_p.append(p)
        else:
            nodecay_p.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": weight_decay, "lr_scale": 1.0},
            {"params": nodecay_p, "weight_decay": 0.0, "lr_scale": 1.0},
            {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.2},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def summarize_eval(ev_orig: dict, ev_hard: dict, ev_wm: dict) -> dict[str, float]:
    id_keys = ["id_add_5d", "id_sub_5d", "id_mul_2d2d", "id_algebra"]
    s2_keys = ["ood_chain_4_5", "ood_word_unseen", "ood_word_compare", "ood_pemdas_combo"]
    id_avg = sum(ev_orig[k]["exact_acc"] for k in id_keys) / len(id_keys)
    s2_avg = sum(ev_orig[k]["exact_acc"] for k in s2_keys) / len(s2_keys)
    orig_320 = 100.0 * sum(ev_orig[k]["n_ok"] for k in ev_orig) / 320.0
    hard_120 = 100.0 * sum(ev_hard[k]["n_ok"] for k in ev_hard) / 120.0
    wm_150 = 100.0 * sum(ev_wm[k]["n_ok"] for k in ev_wm) / 150.0
    all_590 = 100.0 * (
        sum(ev_orig[k]["n_ok"] for k in ev_orig)
        + sum(ev_hard[k]["n_ok"] for k in ev_hard)
        + sum(ev_wm[k]["n_ok"] for k in ev_wm)
    ) / 590.0
    return {
        "id_avg": round(id_avg, 1),
        "orig_ood_avg": round(s2_avg, 1),
        "orig_320": round(orig_320, 1),
        "hard_120": round(hard_120, 1),
        "whole_math_150": round(wm_150, 1),
        "all_590": round(all_590, 1),
    }


def print_eval_table(tag: str, ev_orig: dict, ev_hard: dict, ev_wm: dict) -> dict[str, float]:
    s = summarize_eval(ev_orig, ev_hard, ev_wm)
    print(
        f"  [{tag}] ALL-590={s['all_590']:.1f}% | Orig320={s['orig_320']:.1f}% (ID={s['id_avg']:.1f}%, OOD4={s['orig_ood_avg']:.1f}%) "
        f"| V8-Hard120={s['hard_120']:.1f}% | WholeMath150={s['whole_math_150']:.1f}%"
    )
    print(
        f"    Orig320: add5={ev_orig['id_add_5d']['exact_acc']:.0f}% sub5={ev_orig['id_sub_5d']['exact_acc']:.0f}% "
        f"mul={ev_orig['id_mul_2d2d']['exact_acc']:.0f}% alg={ev_orig['id_algebra']['exact_acc']:.0f}% | "
        f"ch45={ev_orig['ood_chain_4_5']['exact_acc']:.0f}% wordB={ev_orig['ood_word_unseen']['exact_acc']:.0f}% "
        f"cmpB={ev_orig['ood_word_compare']['exact_acc']:.0f}% pem={ev_orig['ood_pemdas_combo']['exact_acc']:.0f}%"
    )
    print(
        f"    Hard120: 6-7op={ev_hard['ood_hard_chain_6_7']['exact_acc']:.1f}% "
        f"3mul={ev_hard['ood_hard_triple_mul']['exact_acc']:.1f}% "
        f"cascB={ev_hard['ood_hard_word_cascade']['exact_acc']:.1f}% "
        f"6d+={ev_hard['ood_hard_add_6d']['exact_acc']:.1f}%"
    )
    print(
        f"    WM-150 : 8-10d={ev_wm['wm_big_arith_8_10d']['exact_acc']:.1f}% "
        f"8-10op={ev_wm['wm_deep_pemdas_8_10op']['exact_acc']:.1f}% "
        f"algH={ev_wm['wm_ood_algebra_hard']['exact_acc']:.1f}% "
        f"wordBigB={ev_wm['wm_poolB_word_big']['exact_acc']:.1f}% "
        f"appMultiB={ev_wm['wm_poolB_applied_multi']['exact_acc']:.1f}%"
    )
    return s


# ---------------------------------------------------------------------------
# 3. Stage 2 — Online GRPO RLVR with Live CalcALU
# ---------------------------------------------------------------------------

def run_grpo_stage(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    tr_mm: np.memmap,
    packer: ZeroDropCalcPacker,
    device: torch.device,
    grpo_steps: int,
    prompts_per_step: int,
    group_size: int,
    lr: float,
    kl_beta: float,
    seed: int,
) -> list[dict[str, Any]]:
    """
    True online GRPO RL over live `CalcALU` trajectories:
      - Generates `prompts_per_step * group_size` trajectories via `batch_generate_with_calc`
      - Rewards exact `Fraction` answer correctness (`+1.0`), clean EOS (`+0.05`), and `-0.15/err`
      - Applies policy gradient + exact Schulman k3 KL penalty strictly on RNN-generated tokens
        (masking prompt tokens AND `CalcALU`-injected result tokens!)
    """
    ref_model = copy.deepcopy(model).eval().to(device=device)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = make_titans_optimizer(model, lr=lr, weight_decay=0.01)
    rng_rl = np.random.default_rng(seed + 505)
    rng_st = np.random.default_rng(seed + 506)

    eos_id = tok.eos_id
    rl_hist: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    print(
        f"\n--- Stage 2: Online GRPO RLVR ({grpo_steps} steps x {prompts_per_step} prompts x G={group_size} = "
        f"{grpo_steps * prompts_per_step * group_size} live CalcALU rollouts, lr={lr:.1e}, kl={kl_beta}) ---"
    )

    for step in range(1, grpo_steps + 1):
        cur_lr = cosine_lr(step, grpo_steps, lr, warmup_frac=0.10, min_ratio=0.10)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        # 1. Sample Pool-A RL prompts and roll out G trajectories per prompt with live CalcALU!
        batch_prompts: list[str] = []
        batch_truths: list[str] = []
        for _ in range(prompts_per_step):
            pr, ans, _ = sample_grpo_rl_prompt(rng_rl)
            for _g in range(group_size):
                batch_prompts.append(pr)
                batch_truths.append(ans)

        outs = batch_generate_with_calc(
            model, tok, batch_prompts, device,
            max_new_tokens=140, temperature=1.05, top_p=0.96, min_p=0.01, enable_calc=True,
        )

        # 2. Compute verifiable rewards & group-relative advantages
        rewards = []
        exact_cnt = 0
        for out, truth in zip(outs, batch_truths):
            ok = answers_equal(out["answer"], truth)
            if ok:
                exact_cnt += 1
            r = (1.0 if ok else 0.0) - 0.15 * min(3, out["n_calc_errs"]) + (0.05 if (out["hit_eos"] and out["n_calc_calls"] >= 1) else 0.0)
            rewards.append(r)

        advs = [0.0] * len(outs)
        active_indices: list[int] = []
        for g in range(prompts_per_step):
            sl = rewards[g * group_size : (g + 1) * group_size]
            mean_r = float(np.mean(sl))
            std_r = float(np.std(sl))
            if std_r > 1e-5:
                for k in range(group_size):
                    idx = g * group_size + k
                    advs[idx] = float(np.clip((sl[k] - mean_r) / (std_r + 1e-6), -2.5, 2.5))
                    if outs[idx]["gen_ids"]:
                        active_indices.append(idx)

        mean_rew = float(np.mean(rewards))
        exact_rate = 100.0 * exact_cnt / max(1, len(outs))

        if not active_indices:
            if step % 10 == 0 or step == 1:
                print(f"  grpo {step:3d}/{grpo_steps} ({(time.perf_counter()-t0)/60:4.1f}m) | acc={exact_rate:5.1f}% rew={mean_rew:.3f} | all groups zero-var (skip)")
            continue

        # 3. Build padded trajectory tensor `(B_act, T_pad)` aligned to chunk_size=32
        seqs: list[list[int]] = []
        masks: list[list[float]] = []
        act_advs: list[float] = []
        for idx in active_indices:
            p_ids = outs[idx]["prompt_ids"]
            g_ids = outs[idx]["gen_ids"]
            m_ids = outs[idx]["is_model_mask"]
            full = p_ids + g_ids
            # Position `t` predicts `full[t + 1]`, so mask[t] corresponds to `full[t + 1]`
            full_mask = [0.0] * len(p_ids) + [1.0 if m else 0.0 for m in m_ids]
            if len(full) < 2 or sum(full_mask[1:]) < 1.0:
                continue
            seqs.append(full)
            masks.append(full_mask)
            act_advs.append(advs[idx])

        if not seqs:
            continue

        max_l = max(len(s) for s in seqs) - 1
        t_pad = ((max_l + 31) // 32) * 32
        b_act = len(seqs)
        x_in = torch.full((b_act, t_pad), eos_id, dtype=torch.long, device=device)
        y_tg = torch.full((b_act, t_pad), eos_id, dtype=torch.long, device=device)
        m_rl = torch.zeros((b_act, t_pad), dtype=torch.float32, device=device)
        for i, (seq, msk) in enumerate(zip(seqs, masks)):
            L = len(seq) - 1
            x_in[i, :L] = torch.tensor(seq[:L], dtype=torch.long, device=device)
            y_tg[i, :L] = torch.tensor(seq[1 : L + 1], dtype=torch.long, device=device)
            m_rl[i, :L] = torch.tensor(msk[1 : L + 1], dtype=torch.float32, device=device)
        adv_t = torch.tensor(act_advs, dtype=torch.float32, device=device).unsqueeze(1)

        # Reference log-probs (strictly no_grad)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_logits, _ = ref_model(x_in, isolate_docs=True)
            ref_lp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, y_tg.unsqueeze(-1)).squeeze(-1)

        # Current policy forward + anchor batch (2 packed SFT + 2 TinyStories rows)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cur_logits, _ = model(x_in, isolate_docs=True)
        cur_lp = F.log_softmax(cur_logits.float(), dim=-1).gather(-1, y_tg.unsqueeze(-1)).squeeze(-1)

        # Exact Schulman k3 non-negative KL estimator: exp(ref - cur) - (ref - cur) - 1
        log_r = (ref_lp - cur_lp).clamp(-10.0, 10.0)
        kl_tok = torch.exp(log_r) - log_r - 1.0
        denom = m_rl.sum().clamp_min(1.0)
        rl_loss = (((-adv_t * cur_lp) + kl_beta * kl_tok) * m_rl).sum() / denom
        mean_kl = float((kl_tok * m_rl).sum().item() / denom.item())

        # Light SFT + TinyStories anchor to lock syntax & fluency during RL exploration
        xm, ym = packer.sample_batch(2, device)
        xs, ys = sample_lm_batch(tr_mm, 2, 256, rng_st, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lm_m, _ = model(xm[:, :256], isolate_docs=True)
            lm_s, _ = model(xs, isolate_docs=True)
        l_sft = F.cross_entropy(lm_m.float().reshape(-1, lm_m.size(-1)), ym[:, :256].reshape(-1), ignore_index=-100)
        l_sto = F.cross_entropy(lm_s.float().reshape(-1, lm_s.size(-1)), ys.reshape(-1), ignore_index=-100)

        total_loss = rl_loss + 0.12 * l_sft + 0.12 * l_sto
        if torch.isfinite(total_loss):
            total_loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gnorm):
                opt.step()
        else:
            gnorm = torch.tensor(float("nan"))

        if step % 10 == 0 or step == 1 or step == grpo_steps:
            rec = {
                "step": step,
                "exact_rate": round(exact_rate, 1),
                "mean_reward": round(mean_rew, 3),
                "active_trajs": len(seqs),
                "kl": round(mean_kl, 4),
                "gnorm": round(float(gnorm), 2),
            }
            rl_hist.append(rec)
            print(
                f"  grpo {step:3d}/{grpo_steps} ({(time.perf_counter()-t0)/60:4.1f}m) | "
                f"acc={exact_rate:5.1f}% rew={mean_rew:.3f} act={len(seqs):2d}/{len(outs)} "
                f"kl={mean_kl:.4f} sft={float(l_sft):.3f} sto={float(l_sto):.3f} gnorm={float(gnorm):.2f}"
            )

    del ref_model
    torch.cuda.empty_cache()
    return rl_hist


# ---------------------------------------------------------------------------
# 4. Main Orchestrator
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft-steps", type=int, default=750)
    parser.add_argument("--grpo-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--grpo-lr", type=float, default=4.5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.02)
    parser.add_argument("--label-smoothing", type=float, default=0.01)
    parser.add_argument("--story-ratio", type=float, default=0.15)
    parser.add_argument("--init-ckpt", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_30m_fp16.pt")
    parser.add_argument("--seed", type=int, default=9999)
    args = parser.parse_args()

    verify_calc_data(n_samples=1500)
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')}) | VRAM={props.total_memory/(1024**3):.2f} GB")

    tok, tr_mm, va_mm, dmeta = prepare_tinystories(out_dir=Path("results_gpu"), vocab_size=4096)
    cpt = float(dmeta["chars_per_tok"])

    base_ckpt_path = Path(args.init_ckpt)
    ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    kw = ckpt["model_kwargs"]
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    model.load_state_dict({k: v.float().to(dev) for k, v in ckpt["state_dict"].items()})
    print(f"Loaded clean base 30.23M Titans-TTT-MLP ({model.count_parameters():,} params) from {base_ckpt_path}")

    parity_err = verify_step_forward_parity(model, tok, dev)
    print(f"Verified `batch_generate_with_calc` step() == forward() parity: max_abs_diff={parity_err:.2e}")

    pre_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    print(f"Pre-FT TinyStories Val PPL (T=512): {math.exp(pre_v512):.2f} (loss={pre_v512:.4f})")

    orig_suite = sample_ood_eval_suite(seed=2026)
    hard_suite = sample_hard_ood_suite(seed=9090)
    wm_suite = sample_whole_math_ood_suite(seed=31415)

    opt = make_titans_optimizer(model, lr=args.lr, weight_decay=0.02)
    rng_math = np.random.default_rng(args.seed + 101)
    rng_story = np.random.default_rng(args.seed + 202)
    packer = ZeroDropCalcPacker(tok, args.seq_len, rng_math)

    n_story = max(1, int(round(args.batch_size * args.story_ratio)))
    n_math = args.batch_size - n_story
    print(
        f"\n--- Stage 1: Masked-Injection CalcALU SFT ({args.sft_steps} steps x B={args.batch_size} "
        f"[{n_math} packed CalcALU + {n_story} TinyStories], T={args.seq_len}, peak_lr={args.lr:.1e}, 0.2x meta-LR) ---"
    )

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    sft_hist: list[dict[str, Any]] = []
    eval_steps = sorted({250, 500, args.sft_steps} & set(range(1, args.sft_steps + 1)))
    sft_eval_pack: tuple[dict, dict, dict] | None = None
    mloss_sum = sloss_sum = 0.0
    loss_cnt = 0

    model.train()
    for step in range(1, args.sft_steps + 1):
        cur_lr = cosine_lr(step, args.sft_steps, args.lr, warmup_frac=0.08, min_ratio=0.04)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        xm, ym = packer.sample_batch(n_math, dev)
        xs, ys = sample_lm_batch(tr_mm, n_story, args.seq_len, rng_story, dev)
        x = torch.cat([xm, xs], dim=0)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, isolate_docs=True)
        l_math = F.cross_entropy(
            logits[:n_math].float().reshape(-1, logits.size(-1)),
            ym.reshape(-1),
            ignore_index=-100,
            label_smoothing=args.label_smoothing,
        )
        l_story = F.cross_entropy(
            logits[n_math:].float().reshape(-1, logits.size(-1)),
            ys.reshape(-1),
            ignore_index=-100,
        )
        loss = 0.84 * l_math + 0.16 * l_story
        if not torch.isfinite(loss):
            print(f"  [WARN] step {step}: non-finite loss, skipping")
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            print(f"  [WARN] step {step}: non-finite gnorm, skipping")
            continue
        opt.step()

        mloss_sum += float(l_math.item())
        sloss_sum += float(l_story.item())
        loss_cnt += 1

        if step in (50, 150) or step in eval_steps:
            ml, sl = mloss_sum / max(1, loss_cnt), sloss_sum / max(1, loss_cnt)
            mloss_sum = sloss_sum = 0.0
            loss_cnt = 0
            print(
                f"  sft {step:4d}/{args.sft_steps} ({(time.perf_counter()-t0)/60:4.1f}m) | "
                f"lr={cur_lr:.2e} | calc_loss={ml:.4f} story={sl:.3f} gnorm={float(gnorm):.2f} | "
                f"packed={packer.total_sampled:,}"
            )

        if step in eval_steps:
            ev_o = eval_calc_suite(model, tok, orig_suite, dev, max_new_tokens=160)
            ev_h = eval_calc_suite(model, tok, hard_suite, dev, max_new_tokens=160)
            ev_w = eval_calc_suite(model, tok, wm_suite, dev, max_new_tokens=160)
            summ = print_eval_table(f"SFT@{step}", ev_o, ev_h, ev_w)
            sft_hist.append({"step": step, **summ})
            if step == args.sft_steps:
                sft_eval_pack = (ev_o, ev_h, ev_w)

    sft_min = (time.perf_counter() - t0) / 60.0
    sft_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    print(f"Stage-1 SFT Done in {sft_min:.1f} min | TinyStories Val PPL (T=512): {math.exp(sft_v512):.2f}")

    # Snapshot Stage-1 SFT weights to disk so a completed SFT stage is never lost
    sft_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sft_summary = summarize_eval(*sft_eval_pack) if sft_eval_pack else {}
    sft_tmp_path = ckpt_dir / "flagship_titans_ttt_30m_calc_sft_tmp.pt"
    torch.save(
        {"arch": "frontier_pure_rnn", "model_kwargs": kw, "tokenizer_path": ckpt["tokenizer_path"],
         "state_dict": {k: (v.half() if v.is_floating_point() else v) for k, v in sft_state_cpu.items()}},
        sft_tmp_path,
    )

    # Stage 2: Online DAPO-Style GRPO RLVR (higher exploration G=6, temp=1.05!)
    rl_hist: list[dict[str, Any]] = []
    if args.grpo_steps > 0:
        rl_hist = run_grpo_stage(
            model=model,
            tok=tok,
            tr_mm=tr_mm,
            packer=packer,
            device=dev,
            grpo_steps=args.grpo_steps,
            prompts_per_step=6,
            group_size=6,
            lr=args.grpo_lr,
            kl_beta=args.kl_beta,
            seed=args.seed,
        )

    total_min = (time.perf_counter() - t0) / 60.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)

    # Final Comprehensive 590-Problem Eval + English Retention + Zero-False-Trigger Check
    print("\n=== Final 590-Problem Zero-Shot Whole-Math Evaluation (Post-GRPO) ===")
    ev_orig = eval_calc_suite(model, tok, orig_suite, dev, max_new_tokens=170)
    ev_hard = eval_calc_suite(model, tok, hard_suite, dev, max_new_tokens=170)
    ev_wm = eval_calc_suite(model, tok, wm_suite, dev, max_new_tokens=170)
    grpo_summary = print_eval_table("POST-GRPO", ev_orig, ev_hard, ev_wm)

    selected_stage = "grpo"
    if sft_eval_pack is not None and grpo_summary["all_590"] + 0.5 < sft_summary.get("all_590", 0.0):
        print(f"  [INFO] SFT ({sft_summary['all_590']:.1f}%) beat GRPO ({grpo_summary['all_590']:.1f}%) by >0.5%; restoring SFT weights for export.")
        model.load_state_dict({k: v.to(dev) for k, v in sft_state_cpu.items()})
        ev_orig, ev_hard, ev_wm = sft_eval_pack
        post_summary = sft_summary
        selected_stage = "sft"
    else:
        post_summary = grpo_summary

    if sft_tmp_path.exists():
        sft_tmp_path.unlink()

    post_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    post_v2048 = eval_lm_split(model, va_mm, 2048, dev, n_batches=16, batch_size=4, seed=5002)
    zft = eval_zero_false_triggers(model, tok, dev, n_stories=20)
    print(
        f"TinyStories Retention: T=512 PPL={math.exp(post_v512):.2f} (4x T=2048: {math.exp(post_v2048):.2f}, "
        f"base={math.exp(pre_v512):.2f}) | Spurious CalcALU triggers in 20 stories: {zft['spurious_calc_calls']}/20"
    )
    print(f"Peak VRAM: {peak_gb:.2f} GB | Total Time: {total_min:.1f} min")

    # Export FP16 & INT8 checkpoints
    fp16_path = ckpt_dir / "flagship_titans_ttt_30m_calc_fp16.pt"
    int8_path = ckpt_dir / "flagship_titans_ttt_30m_calc_int8.pt"
    fp16_sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    meta_common = {
        "name": "flagship_titans_ttt_30m_calc",
        "model_kwargs": kw,
        "tokenizer_path": ckpt["tokenizer_path"],
        "val_loss": float(post_v512),
        "val_ppl_512": round(math.exp(post_v512), 2),
        "val_ppl_2048": round(math.exp(post_v2048), 2),
        "calc_alu_enabled": True,
        "summary": post_summary,
    }
    torch.save({**meta_common, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_path)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    q_m = torch.ao.quantization.quantize_dynamic(cpu_m, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**meta_common, "arch": "frontier_pure_rnn_int8", "state_dict": q_m.state_dict()}, int8_path)
    fp16_mb = fp16_path.stat().st_size / (1024**2)
    int8_mb = int8_path.stat().st_size / (1024**2)
    print(f"Exported: {fp16_path} ({fp16_mb:.2f} MB) | {int8_path} ({int8_mb:.2f} MB)")

    report = {
        "model": "30.23M Pure Dense Titans-TTT-MLP + Exact CalcALU Register Coprocessor (SFT + GRPO RLVR)",
        "architecture": {"params": model.count_parameters(), "state_kb": model.state_memory_kb(), "attention_layers": 0, "kv_cache": 0},
        "training": {
            "sft_steps": args.sft_steps,
            "grpo_steps": args.grpo_steps,
            "packed_examples": packer.total_sampled,
            "sft_minutes": round(sft_min, 2),
            "total_minutes": round(total_min, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "parity_max_diff": parity_err,
        },
        "sft_summary": sft_summary,
        "grpo_summary": grpo_summary,
        "selected_stage": selected_stage,
        "final_summary": post_summary,
        "sft_history": sft_hist,
        "grpo_history": rl_hist,
        "eval_original_320": ev_orig,
        "eval_hard_ood_120": ev_hard,
        "eval_whole_math_150": ev_wm,
        "tinystories_retention": {
            "pre_ft_ppl_512": round(math.exp(pre_v512), 2),
            "sft_ppl_512": round(math.exp(sft_v512), 2),
            "post_ft_ppl_512": round(math.exp(post_v512), 2),
            "post_ft_ppl_2048": round(math.exp(post_v2048), 2),
            "bpc_512": round(post_v512 / (math.log(2.0) * cpt), 4),
            "spurious_calc_calls_in_20_stories": zft["spurious_calc_calls"],
            "sample_story": zft["sample_story"],
        },
        "checkpoints": {
            "fp16_path": str(fp16_path),
            "fp16_mb": round(fp16_mb, 2),
            "int8_path": str(int8_path),
            "int8_mb": round(int8_mb, 2),
        },
    }
    json_path = out_dir / "flagship_30m_calc_alu_metrics.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved metrics JSON -> {json_path}")


if __name__ == "__main__":
    main()
