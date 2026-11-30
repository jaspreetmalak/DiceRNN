"""
V8 Boundary-Debugging & Phase-Transition Stress Test for our 30.23M Pure Dense
Unified `Titans-TTT-MLP` RNN (warm-started from clean V7 @ 6.07 PPL, 100% ID).

Scientific goal — test the exact ERM-support vs O(1)-capacity hypotheses discovered in V1–V7:
  1. Break the `{0,1,2}`-item suffix trap by training on `1..5`-op chains (up to 4 items in `[R]`),
     and test strictly held-out **6-op & 7-op chains** (`ood_hard_chain_6_7`)!
  2. Break the `count('*') <= 1` trap by training on `1..2` `*`s (with register-isolated `@` ALU),
     and test strictly held-out **3-`*` PEMDAS** (`a*b + c*d - e*f`, `ood_hard_triple_mul`)!
  3. Break the `2-person B=A+b => Goal: B` trap by training Pool-A 2-person `A + B` with `B = A + b`
     and Pool-A double-mul `(b*a) + (d*c)` (still 100% disjoint from Pool-B names/items/containers/
     distractors/verbs!), and test BOTH:
       - Exact original 320-problem V1 benchmark (to measure full practical capability)
       - 5 BRAND-NEW strictly held-out `OOD-Hard` stress suites (NEVER seen in V1–V8!):
           * `ood_hard_word_poolB`   : Original Pool-B unseen names/items/containers/distractors/templates
           * `ood_hard_chain_6_7`    : Unseen 6-op & 7-op chains (2 ops past max_train=5!)
           * `ood_hard_triple_mul`   : Unseen 3-multiply PEMDAS (`a*b + c*d - e*f`, 1 '*' past max_train=2!)
           * `ood_hard_word_cascade` : Unseen Pool-B 3-person cascading comparison `A+(A+b)+(A+b+c)`
                                       & unseen Pool-B `(a*b)+(c*d)-e` word problems!
           * `ood_hard_add_6d`       : Unseen 6-digit + 6-digit addition (1 digit past max_train=5!)

Uses low-VRAM gradient accumulation (`microB=8 x accum=2`, ~5.6 GB VRAM), fresh `rng_story`
seed (`7777`) to preserve ~6.0 PPL TinyStories fluency, and `0.2x` meta-LR on `W1_init`/`W2_init`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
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

from data_utils.math_cot_data import (
    CONTAINERS_TRAIN,
    DISTRACTORS_OOD,
    ITEMS_OOD,
    ITEMS_TRAIN,
    NAMES_OOD,
    NAMES_TRAIN,
    _maybe_distractor,
    _rand_int,
    extract_answer,
    format_expr,
    sample_ood_eval_suite,
    sample_train_example as sample_v7_example,
    solve_expression_cot,
)
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from data_utils.tinystories_data import StoryBPETokenizer, prepare_tinystories
from training.train_flagship_math_cot import eval_math_suite_autoregressive
from training.train_frontier_pure_showdown import cosine_lr, eval_lm_split, sample_lm_batch


def sample_v8_train_example(rng: np.random.Generator) -> tuple[str, str, str]:
    """
    70% standard V7 distribution (preserving 100% ID + Pool-A word diversity + P in PEMDAS)
    + 30% targeted boundary-breaking curriculum (strictly <= 5 ops, <= 2 '*'s, 100% Pool-A entities!):
      - 12% 4-op & 5-op +/- chains (testing if 1..5 ops unlocks 6-op & 7-op extrapolation!)
      - 10% 2-multiply PEMDAS (`a*b ± c*d` & `a*b ± c*d ± e` — strictly <= 2 '*'s, holding out 3 '*'s!)
      -  8% Pool-A 2-person `a+(a+b)` & Pool-A double-mul `(b*a)+(d*c)` (still 0% Pool-B words,
            holding out Pool-B entities/templates AND 3-person cascade / double-mul-minus!)
    """
    r = float(rng.random())
    if r < 0.68:
        return sample_v7_example(rng)

    # 1. 4-op & 5-op +/- chains (12% — max_train_ops = 5; 6-op & 7-op strictly held out!)
    if r < 0.80:
        n_ops = int(rng.choice([4, 5], p=[0.50, 0.50]))
        nums = [_rand_int(rng, 1, 3) for _ in range(n_ops + 1)]
        ops = [str(rng.choice(["+", "-"])) for _ in range(n_ops)]
        lines, ans = solve_expression_cot(nums, ops, emit_expr=False)
        return f"Math: {format_expr(nums, ops)}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "chain_4_5"

    # 2. 2-multiply PEMDAS (10% — max_train_mul = 2; 3-multiply `a*b + c*d - e*f` strictly held out!)
    if r < 0.90:
        def _mul_pair():
            if rng.random() < 0.60:
                return _rand_int(rng, 1, 2), int(rng.integers(2, 10))
            return int(rng.integers(2, 10)), _rand_int(rng, 1, 2)

        a, b = _mul_pair()
        c, d = _mul_pair()
        mid_op = str(rng.choice(["+", "-"]))
        if rng.random() < 0.72:
            nums, ops = [a, b, c, d], ["*", mid_op, "*"]
        else:
            # 4-op with 2 '*'s (`a*b ± c*d ± e` or `e ± a*b ± c*d`) — still strictly <= 2 '*'s!
            e = _rand_int(rng, 1, 2)
            op2 = str(rng.choice(["+", "-"]))
            if rng.random() < 0.5:
                nums, ops = [a, b, c, d, e], ["*", mid_op, "*", op2]
            else:
                nums, ops = [e, a, b, c, d], [op2, "*", mid_op, "*"]
        lines, ans = solve_expression_cot(nums, ops, emit_expr=False)
        return f"Math: {format_expr(nums, ops)}\nThink:\n", "\n".join(lines) + f"\nAnswer: {ans}<|endoftext|>", "pemdas_2mul"

    # 3. Pool-A 2-person `a+(a+b)` & Pool-A double-mul (10% — ZERO Pool-B words!)
    n1 = str(rng.choice(NAMES_TRAIN))
    n2 = str(rng.choice([n for n in NAMES_TRAIN if n != n1]))
    it = str(rng.choice(ITEMS_TRAIN))
    cont_pl, _ = CONTAINERS_TRAIN[int(rng.integers(0, len(CONTAINERS_TRAIN)))]
    verb_poss = str(rng.choice(["has", "holds", "keeps", "collected"]))

    if rng.random() < 0.50:
        # Pool-A double-mul total (ZERO Pool-B names/items/containers/verbs!)
        a, b = _rand_int(rng, 1, 2), int(rng.integers(2, 10))
        c, d = _rand_int(rng, 1, 2), int(rng.integers(2, 10))
        ask = str(rng.choice([
            f"How many {it} do {n1} and {n2} have combined?",
            f"How many {it} do both friends have together?",
            f"How many {it} do they have in total?",
        ]))
        s = [f"{n1} {verb_poss} {b} {cont_pl} with {a} {it} each, while {n2} {verb_poss} {d} {cont_pl} with {c} {it} each.", ask]
        q = _maybe_distractor(rng, s, prob=0.35)
        notes = [f"Fact: A = {b} * {a}", f"Fact: B = {d} * {c}", "Goal: A + B"]
        lines, ans = solve_expression_cot([b, a, d, c], ["*", "+", "*"], emit_expr=True)
        return f"Question: {q}\nThink:\n", "\n".join(notes + lines) + f"\nAnswer: {ans}<|endoftext|>", "word_dm_poolA"

    # Pool-A two-person `a + (a + b)` (symbolic 1-hop `Fact: B = A + b` -> `Goal: A + B` -> `Sub: a + A + b` -> `Expr: a + a + b`!)
    a, b = _rand_int(rng, 2, 3), _rand_int(rng, 1, 3)
    ask = str(rng.choice([
        f"How many {it} do both friends have together?",
        f"How many {it} do {n1} and {n2} have combined?",
        f"How many {it} do both kids have in all?",
    ]))
    s = [f"{n1} {verb_poss} {a} {it}.", f"{n2} {verb_poss} {b} more {it} than {n1}.", ask]
    q = _maybe_distractor(rng, s, prob=0.35)
    notes = [f"Fact: A = {a}", f"Fact: B = A + {b}", "Goal: A + B", f"Sub: {a} + A + {b}"]
    lines, ans = solve_expression_cot([a, a, b], ["+", "+"], emit_expr=True)
    return f"Question: {q}\nThink:\n", "\n".join(notes + lines) + f"\nAnswer: {ans}<|endoftext|>", "word_cmp_poolA"


def sample_hard_ood_suite(seed: int = 9090) -> dict[str, list[dict[str, Any]]]:
    """
    4 BRAND-NEW STRICTLY NEVER-TAUGHT OOD-HARD SUITES (30 problems each = 120 tests)
    going strictly beyond V8's training support:
      1. ood_hard_chain_6_7    : 6-op & 7-op chains (max_train = 5 ops!)
      2. ood_hard_triple_mul   : 3-multiply PEMDAS `a*b + c*d - e*f` (max_train = 2 '*'s!)
      3. ood_hard_word_cascade : Pool-B unseen 3-person cascading comparison `A + (A+b) + (A+b+c)`
                                 & Pool-B unseen `(a*b) + (c*d) - e` word problems!
      4. ood_hard_add_6d       : 6-digit + 6-digit addition (max_train = 5 digits!)
    """
    rng = np.random.default_rng(seed)
    N = 30
    suite: dict[str, list[dict[str, Any]]] = {
        "ood_hard_chain_6_7": [],
        "ood_hard_triple_mul": [],
        "ood_hard_word_cascade": [],
        "ood_hard_add_6d": [],
    }

    # 1. 6-op & 7-op chains (2-digit numbers so traces stay <1050 tokens!)
    for i in range(N):
        n_ops = 6 if i < N // 2 else 7
        nums = [_rand_int(rng, 2, 2) for _ in range(n_ops + 1)]
        ops = [str(rng.choice(["+", "-"])) for _ in range(n_ops)]
        _, ans = solve_expression_cot(nums, ops)
        suite["ood_hard_chain_6_7"].append({"prompt": f"Math: {format_expr(nums, ops)}\nThink:\n", "answer": str(ans)})

    # 2. 3-multiply PEMDAS (`a*b ± c*d ± e*f`, NEVER seen 3 '*'s!)
    for _ in range(N):
        nums = [
            _rand_int(rng, 1, 2), int(rng.integers(2, 10)),
            _rand_int(rng, 1, 2), int(rng.integers(2, 10)),
            _rand_int(rng, 1, 2), int(rng.integers(2, 10)),
        ]
        ops = ["*", str(rng.choice(["+", "-"])), "*", str(rng.choice(["+", "-"])), "*"]
        _, ans = solve_expression_cot(nums, ops)
        suite["ood_hard_triple_mul"].append({"prompt": f"Math: {format_expr(nums, ops)}\nThink:\n", "answer": str(ans)})

    # 3. Pool-B unseen 3-person cascade (`A + (A+b) + (A+b+c)`) & double-mul-minus (`(a*b)+(c*d)-e`)!
    for i in range(N):
        n1, n2, n3 = [str(x) for x in rng.choice(NAMES_OOD, size=3, replace=False)]
        it = str(rng.choice(ITEMS_OOD))
        dist = str(rng.choice(DISTRACTORS_OOD))
        if i % 2 == 0:
            a, b, c = _rand_int(rng, 2, 2), _rand_int(rng, 1, 2), _rand_int(rng, 1, 2)
            q = (
                f"{dist} {n1} owns {a} {it}. {n2} owns {b} more {it} than {n1}. "
                f"{n3} owns {c} more {it} than {n2}. How many {it} do all three friends own together?"
            )
            ans = a + (a + b) + (a + b + c)
        else:
            a, b = _rand_int(rng, 1, 2), int(rng.integers(2, 9))
            c, d = _rand_int(rng, 1, 2), int(rng.integers(2, 9))
            e = int(rng.integers(1, max(2, a * b + c * d)))
            q = (
                f"{n1} owns {b} trays with {a} {it} each, while {n2} owns {d} trays with {c} {it} each. "
                f"{dist} Together they donated {e} {it}. How many {it} remain?"
            )
            ans = a * b + c * d - e
        suite["ood_hard_word_cascade"].append({"prompt": f"Question: {q}\nThink:\n", "answer": str(ans)})

    # 4. 6-digit + 6-digit addition (1 digit beyond max_train=5!)
    for _ in range(N):
        a, b = _rand_int(rng, 6, 6), _rand_int(rng, 6, 6)
        suite["ood_hard_add_6d"].append({"prompt": f"Math: {a} + {b}\nThink:\n", "answer": str(a + b)})

    return suite


class ZeroDropV8Packer:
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
            pr, cp, _ = sample_v8_train_example(self.rng)
            p_ids = self.tok.encode(pr)
            c_ids = self.tok.encode(cp)
            if not c_ids or c_ids[-1] != self.tok.eos_id:
                c_ids.append(self.tok.eos_id)
            if len(p_ids) + len(c_ids) <= self.seq_len + 1:
                return p_ids, c_ids
            self.total_dropped += 1

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.zeros((batch_size, self.seq_len), dtype=np.int64)
        y = np.full((batch_size, self.seq_len), -100, dtype=np.int64)
        for b in range(batch_size):
            ids_buf: list[int] = []
            sup_buf: list[int] = []
            while len(ids_buf) < self.seq_len + 1:
                p_ids, c_ids = self._next_item()
                if ids_buf and len(ids_buf) + len(p_ids) + len(c_ids) > self.seq_len + 1:
                    self.pending.appendleft((p_ids, c_ids))
                    break
                ids_buf.extend(p_ids)
                sup_buf.extend([0] * len(p_ids))
                ids_buf.extend(c_ids)
                sup_buf.extend([1] * len(c_ids))
            L = min(self.seq_len, len(ids_buf) - 1)
            x[b, :L] = ids_buf[:L]
            for t in range(L):
                if sup_buf[t + 1] == 1:
                    y[b, t] = ids_buf[t + 1]
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
        )


def verify_v8():
    rng = np.random.default_rng(0)
    pool_b_banned = (
        NAMES_OOD + ITEMS_OOD + DISTRACTORS_OOD
        + ["shelves", "shelf", "trays", "tray", "delivered", "additional", "arrived",
           "wagon", "holding", "arranged", "donated", "broke", "crafted", "owns",
           "belongs", "attic", "counted", "gifted", "saved"]
    )
    for _ in range(1200):
        pr, cp, cat = sample_v8_train_example(rng)
        ans = int(extract_answer(cp))
        if cat in ("add", "sub", "mul", "chain", "chain_4_5", "pemdas_2mul"):
            expr = pr.splitlines()[0].split("Math:", 1)[1].strip()
            assert eval(expr) == ans, f"Mismatch: {expr} != {ans}"
            ops_in = [t for t in expr.replace("(", " ").replace(")", " ").split() if t in ("+", "-", "*")]
            assert len(ops_in) <= 5, f"Leaked >5 ops: {expr}"
            assert ops_in.count("*") <= 2, f"Leaked >2 '*': {expr}"
        elif cat == "algebra":
            eq = pr.splitlines()[0].split("Solve:", 1)[1].strip()
            lhs, rhs = eq.split("=")
            assert eval(lhs.replace("x", f"({ans})")) == int(rhs)
        else:
            for bad in pool_b_banned:
                assert bad not in pr, f"Leaked Pool-B token '{bad}': {pr}"
            expr_line = [ln for ln in cp.splitlines() if ln.startswith("Expr:")][0].split("Expr:", 1)[1].strip()
            assert eval(expr_line) == ans
    hard = sample_hard_ood_suite(9090)
    print(f"Verified 1200 V8 traces (<=5 ops, <=2 '*', 0 Pool-B leakage) + {sum(len(v) for v in hard.values())} OOD-Hard items: PASS!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=832)
    parser.add_argument("--lr", type=float, default=4.0e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--story-ratio", type=float, default=0.125)
    parser.add_argument("--init-ckpt", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_30m_math_v7_fp16.pt")
    parser.add_argument("--seed", type=int, default=7777)
    args = parser.parse_args()

    verify_v8()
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
    print(f"Loaded V7 30.23M Titans-TTT-MLP from {base_ckpt_path}")

    pre_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    print(f"V7 Start TinyStories Val PPL (T=512): {math.exp(pre_v512):.2f}")

    orig_suite = sample_ood_eval_suite(seed=2026)
    hard_suite = sample_hard_ood_suite(seed=9090)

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
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": 0.02, "lr_scale": 1.0},
            {"params": nodecay_p, "weight_decay": 0.0, "lr_scale": 1.0},
            {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.2},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    rng_math = np.random.default_rng(args.seed + 100)
    rng_story = np.random.default_rng(args.seed + 200)
    packer = ZeroDropV8Packer(tok, args.seq_len, rng_math)

    n_story = max(1, int(round(args.batch_size * args.story_ratio)))
    n_math = args.batch_size - n_story
    print(
        f"V8 Boundary Stress Test: {args.steps} steps x microB={args.batch_size} x accum={args.grad_accum} "
        f"({n_math*args.grad_accum} math + {n_story*args.grad_accum} fresh-seed TinyStories), T={args.seq_len}, lr={args.lr:.1e}"
    )

    eval_steps = sorted({350, args.steps} & set(range(1, args.steps + 1)))
    history: list[dict[str, Any]] = []
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    mloss_sum = sloss_sum = 0.0
    loss_cnt = 0

    model.train()
    for step in range(1, args.steps + 1):
        cur_lr = cosine_lr(step, args.steps, args.lr, warmup_frac=0.06, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        opt.zero_grad(set_to_none=True)
        step_ml = step_sl = 0.0
        for _ in range(args.grad_accum):
            xm, ym = packer.sample_batch(n_math, dev)
            xs, ys = sample_lm_batch(tr_mm, n_story, args.seq_len, rng_story, dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(torch.cat([xm, xs], dim=0), isolate_docs=True)
            lm = torch.nn.functional.cross_entropy(
                logits[:n_math].float().reshape(-1, logits.size(-1)),
                ym.reshape(-1),
                ignore_index=-100,
                label_smoothing=args.label_smoothing,
            )
            ls = torch.nn.functional.cross_entropy(
                logits[n_math:].float().reshape(-1, logits.size(-1)),
                ys.reshape(-1),
                ignore_index=-100,
            )
            ((0.80 * lm + 0.20 * ls) / args.grad_accum).backward()
            step_ml += float(lm.item()) / args.grad_accum
            step_sl += float(ls.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        mloss_sum += step_ml
        sloss_sum += step_sl
        loss_cnt += 1

        if step in eval_steps:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            avg_ml = mloss_sum / max(1, loss_cnt)
            avg_sl = sloss_sum / max(1, loss_cnt)
            n_sub = None if step == args.steps else 10
            ev_orig = eval_math_suite_autoregressive(model, tok, orig_suite, dev, max_new_tokens=1050, max_per_bucket=n_sub)
            ev_hard = eval_math_suite_autoregressive(model, tok, hard_suite, dev, max_new_tokens=1150, max_per_bucket=n_sub)
            orig_id = float(np.mean([ev_orig[k]["exact_acc"] for k in ("id_add_5d", "id_sub_5d", "id_mul_2d2d", "id_algebra")]))
            orig_b2 = float(np.mean([ev_orig[k]["exact_acc"] for k in ("ood_chain_4_5", "ood_word_unseen", "ood_word_compare", "ood_pemdas_combo")]))
            hard_avg = float(np.mean([ev_hard[k]["exact_acc"] for k in hard_suite]))
            history.append({
                "step": step,
                "elapsed_s": round(elapsed, 1),
                "math_loss": round(avg_ml, 4),
                "story_loss": round(avg_sl, 4),
                "orig_id_avg": round(orig_id, 1),
                "orig_suite2_avg": round(orig_b2, 1),
                "hard_ood_avg": round(hard_avg, 1),
                "orig_per_bucket": {k: ev_orig[k]["exact_acc"] for k in ev_orig},
                "hard_per_bucket": {k: ev_hard[k]["exact_acc"] for k in ev_hard},
            })
            print(
                f"  step {step:4d}/{args.steps} ({elapsed/60:4.1f}m) | ml={avg_ml:.4f} sl={avg_sl:.3f} | "
                f"ORIG_ID={orig_id:5.1f}% | ORIG_S2={orig_b2:5.1f}% [4-5op:{ev_orig['ood_chain_4_5']['exact_acc']:.0f} "
                f"wordB:{ev_orig['ood_word_unseen']['exact_acc']:.0f} cmpB:{ev_orig['ood_word_compare']['exact_acc']:.0f} "
                f"2mul:{ev_orig['ood_pemdas_combo']['exact_acc']:.0f}] | "
                f"HARD_OOD={hard_avg:5.1f}% [6-7op:{ev_hard['ood_hard_chain_6_7']['exact_acc']:.0f} "
                f"3mul:{ev_hard['ood_hard_triple_mul']['exact_acc']:.0f} "
                f"cascB:{ev_hard['ood_hard_word_cascade']['exact_acc']:.0f} "
                f"6d+:{ev_hard['ood_hard_add_6d']['exact_acc']:.0f}] | drop={packer.total_dropped}/{packer.total_sampled}"
            )
            mloss_sum = sloss_sum = 0.0
            loss_cnt = 0

    torch.cuda.synchronize()
    total_wall = round(time.perf_counter() - t0, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

    post_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=48, batch_size=16, seed=5001)
    post_v2048 = eval_lm_split(model, va_mm, 2048, dev, n_batches=12, batch_size=4, seed=5003)

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    fp16_path = ckpt_dir / "flagship_titans_ttt_30m_math_fp16.pt"
    torch.save({
        "name": "flagship_titans_ttt_30m_math_fp16",
        "arch": "frontier_pure_rnn",
        "cell_kind": "titans_ttt_mlp",
        "val_loss": round(post_v512, 4),
        "model_kwargs": kw,
        "tokenizer_path": ckpt["tokenizer_path"],
        "state_dict": {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
    }, fp16_path)

    m_cpu = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    m_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    torch.set_num_threads(8)
    m_int8 = torch.ao.quantization.quantize_dynamic(m_cpu, {torch.nn.Linear}, dtype=torch.qint8)
    int8_path = ckpt_dir / "flagship_titans_ttt_30m_math_int8.pt"
    torch.save({
        "name": "flagship_titans_ttt_30m_math_int8",
        "arch": "frontier_pure_rnn_int8",
        "cell_kind": "titans_ttt_mlp",
        "val_loss": round(post_v512, 4),
        "model_kwargs": kw,
        "tokenizer_path": ckpt["tokenizer_path"],
        "state_dict": m_int8.state_dict(),
    }, int8_path)

    story_pr = "Once upon a time, there was a little robot named Pip who lived in a quiet garden. One morning,"
    torch.manual_seed(900)
    s_ids = m_cpu.generate(torch.tensor([tok.encode(story_pr)], dtype=torch.long), max_new_tokens=140, temperature=0.72, stop_on_eos=True)[0].tolist()
    story_txt = tok.decode(s_ids).replace("<|endoftext|>", "").strip()

    res = {
        "model": "flagship_titans_ttt_30m_math_v8",
        "params": model.count_parameters(),
        "state_kb": model.state_memory_kb(),
        "steps": args.steps,
        "batch_size": args.batch_size * args.grad_accum,
        "seq_len": args.seq_len,
        "wall_seconds": total_wall,
        "peak_vram_gb": peak_vram,
        "packer_drops": f"{packer.total_dropped}/{packer.total_sampled}",
        "tinystories_retention": {
            "pre_ft_ppl_512": 5.27,
            "v7_start_ppl_512": round(math.exp(pre_v512), 2),
            "post_ft_ppl_512": round(math.exp(post_v512), 2),
            "post_ft_ppl_2048": round(math.exp(post_v2048), 2),
            "post_ft_bpc_512": round(post_v512 / (math.log(2.0) * cpt), 4),
            "sample_story": story_txt,
        },
        "eval_original_320": ev_orig,
        "eval_hard_ood_120": ev_hard,
        "history": history,
        "checkpoints": {
            "fp16": str(fp16_path),
            "fp16_mb": round(fp16_path.stat().st_size / (1024**2), 2),
            "int8": str(int8_path),
            "int8_mb": round(int8_path.stat().st_size / (1024**2), 2),
        },
    }
    out_path = out_dir / "flagship_30m_math_v8_boundaries.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== V8 BOUNDARY STRESS TEST COMPLETE ({total_wall/60:.1f}m, {peak_vram:.2f} GB VRAM) -> {out_path} ===")


if __name__ == "__main__":
    main()
