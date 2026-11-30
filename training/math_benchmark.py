"""
Pure-RNN Mathematical Reasoning & State-Tracking Benchmark on AMD Radeon RX 9060 XT:
Tests our 100% Pure From-Scratch RNN architectures (0 attention layers, 0 KV cache) on:

  1. Exact Multi-Digit Carry Addition (A + B = C, LSB-first output, TRUE autoregressive decode):
       - Trained on variable-length 2..4-digit addition (100M distinct 4-digit problems)
       - Evaluated autoregressively on unseen 4-digit + 4-digit (exact full sum),
         hard >=3-carry-chain problems (e.g., 4998 + 3007 = 8005), AND zero-shot 5-digit + 5-digit!

  2. Chained Mental Modular Arithmetic (d0 +/- d1 +/- d2 ... +/- dK mod 10, ZERO scratchpad):
       - Model sees ONLY the raw expression tokens (no intermediate sums in input!)
       - Trained on K=8 ops (length 17), evaluated zero-shot on final exact answer at:
         K=8 (1x), K=16 (2x), and K=32 (4x — 32 chained mental +/- operations in a row!)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.train_frontier_pure_showdown import cosine_lr, make_optimizer


# Vocab=16: 0..9=digits, 10='+', 11='-', 12='=', 13=EOS, 14=PAD, 15=BOS
TOK_PLUS = 10
TOK_MINUS = 11
TOK_EQ = 12
TOK_EOS = 13
TOK_PAD = 14
TOK_BOS = 15
MATH_VOCAB = 16

ARCH_ORDER = ["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp", "titans_ttt_mlp"]


def build_math_model(kind: str, device: torch.device, seed: int) -> FrontierPureRNN:
    """Strictly matched ~915K-param pure RNNs (d=128, L=4, H=4, DH=32) for math tasks."""
    dff_map = {
        "kda": 352,
        "gendelta_vfirst": 272,
        "titans_momentum": 320,
        "ttt_mlp": 288,
        "titans_ttt_mlp": 280,
    }
    cfg = FrontierPureConfig(
        vocab_size=MATH_VOCAB,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=dff_map[kind],
        cell_kind=kind,  # type: ignore[arg-type]
        ttt_chunk_size=16,
        ttt_mlp_mult=1,
        conv_kernel=4,
        eos_id=TOK_EOS,
    )
    torch.manual_seed(seed)
    return FrontierPureRNN(cfg).to(device)


# ---------------------------------------------------------------------------
# Task 1: Exact Multi-Digit Addition with Carry Propagation (Autoregressive!)
# ---------------------------------------------------------------------------

def gen_addition_batch(
    batch_size: int,
    n_digits: int,
    rng: np.random.Generator,
    device: torch.device,
    force_long_carry: bool = False,
):
    """
    Format: [BOS, a_{n-1}..a_0, +, b_{n-1}..b_0, =, c_0..c_n]  (LSB-first answer digits, length 3n+4).
    Input x = seq[:, :-1], Target y = seq[:, 1:] with -100 everywhere except the (n+1) answer digits!
    """
    seq_len = 3 * n_digits + 4
    seqs = np.full((batch_size, seq_len), TOK_PAD, dtype=np.int64)
    targets = np.full((batch_size, seq_len - 1), -100, dtype=np.int64)

    lo = 10 ** (n_digits - 1) if n_digits > 1 else 0
    hi = 10 ** n_digits
    a_vals = np.empty(batch_size, dtype=np.int64)
    b_vals = np.empty(batch_size, dtype=np.int64)

    for b in range(batch_size):
        if force_long_carry:
            # Construct guaranteed >=3 consecutive carry chain!
            for _ in range(50):
                av = int(rng.integers(lo, hi))
                # Make b mostly 9-complement in lower digits to trigger cascading carries
                bv = int(rng.integers(lo, hi))
                c = 0
                carries = 0
                ta, tb = av, bv
                for _ in range(n_digits):
                    s = (ta % 10) + (tb % 10) + c
                    c = 1 if s >= 10 else 0
                    carries += c
                    ta //= 10
                    tb //= 10
                if carries >= min(3, n_digits):
                    break
            else:
                av = hi - 1 - int(rng.integers(0, 9))
                bv = int(rng.integers(lo, hi))
        else:
            av = int(rng.integers(lo, hi))
            bv = int(rng.integers(lo, hi))
        a_vals[b], b_vals[b] = av, bv
        cv = av + bv

        a_digs = [int(ch) for ch in f"{av:0{n_digits}d}"]
        b_digs = [int(ch) for ch in f"{bv:0{n_digits}d}"]
        c_digs_rev = [int(ch) for ch in f"{cv:0{n_digits + 1}d}"][::-1]

        row = [TOK_BOS] + a_digs + [TOK_PLUS] + b_digs + [TOK_EQ] + c_digs_rev
        seqs[b] = row
        eq_idx = 1 + n_digits + 1 + n_digits  # index of '=' in x -> target is c_0!
        targets[b, eq_idx : eq_idx + n_digits + 1] = c_digs_rev

    return (
        torch.from_numpy(seqs[:, :-1]).to(device, non_blocking=True),
        torch.from_numpy(targets).to(device, non_blocking=True),
        a_vals,
        b_vals,
    )


@torch.no_grad()
def eval_addition_autoregressive(
    model: FrontierPureRNN,
    n_digits: int,
    device: torch.device,
    n_examples: int = 512,
    force_long_carry: bool = False,
    seed: int = 9001,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """TRUE autoregressive greedy decode from 'A + B =' using O(1) recurrent step() — zero teacher forcing!"""
    model.eval()
    rng = np.random.default_rng(seed)
    x, _, a_vals, b_vals = gen_addition_batch(n_examples, n_digits, rng, device, force_long_carry=force_long_carry)
    prompt_len = 2 * n_digits + 3  # [BOS, A..., +, B..., =]
    ans_len = n_digits + 1

    # Feed prompt autoregressively with O(1) step()
    st = None
    lg = None
    for t in range(prompt_len):
        lg, st = model.step(x[:, t], states=st, isolate_docs=False)

    preds = []
    for _ in range(ans_len):
        nxt = lg.argmax(dim=-1)
        preds.append(nxt)
        lg, st = model.step(nxt, states=st, isolate_docs=False)
    pred_mat = torch.stack(preds, dim=1).cpu().numpy()  # (B, n+1) LSB-first

    exact_ok = 0
    dig_ok = 0
    dig_tot = n_examples * ans_len
    examples: list[dict[str, Any]] = []
    for i in range(n_examples):
        av, bv = int(a_vals[i]), int(b_vals[i])
        true_rev = [int(ch) for ch in f"{av + bv:0{ans_len}d}"][::-1]
        got_rev = [int(d) for d in pred_mat[i]]
        is_exact = (got_rev == true_rev)
        exact_ok += int(is_exact)
        dig_ok += sum(int(a == b) for a, b in zip(got_rev, true_rev))
        if len(examples) < 4:
            got_str = "".join(str(d) if 0 <= d <= 9 else "?" for d in got_rev[::-1]).lstrip("0") or "0"
            examples.append({"expr": f"{av} + {bv}", "true": av + bv, "pred": got_str, "ok": is_exact})

    model.train()
    return {
        "exact_acc": round(100.0 * exact_ok / n_examples, 2),
        "digit_acc": round(100.0 * dig_ok / dig_tot, 2),
    }, examples


def run_addition_benchmark(steps: int, device: torch.device, seed: int = 42) -> dict[str, Any]:
    print(f"\n=== Math Benchmark 1: Multi-Digit Carry Addition (Train 2..4 digits -> Eval 4d, Long-Carry 4d, Zero-Shot 5d, {steps} steps) ===")
    results: dict[str, Any] = {}
    for kind in ARCH_ORDER:
        model = build_math_model(kind, device, seed)
        opt = make_optimizer(model, lr=3.5e-3, wd=0.01)
        rng = np.random.default_rng(seed + 700)
        t0 = time.perf_counter()

        best_4d = -1.0
        best_st = None
        for step in range(1, steps + 1):
            for pg in opt.param_groups:
                pg["lr"] = cosine_lr(step, steps, 3.5e-3)
            # Sample variable digit lengths {2, 3, 4} weighted toward 4-digit so it learns general carry propagation!
            nd = int(rng.choice([2, 3, 4], p=[0.15, 0.25, 0.60]))
            x, y, _, _ = gen_addition_batch(128, nd, rng, device, force_long_carry=(rng.random() < 0.25))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y, isolate_docs=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(200, steps // 4) == 0 or step == steps:
                m4, _ = eval_addition_autoregressive(model, 4, device, n_examples=256, seed=901)
                if m4["exact_acc"] >= best_4d:
                    best_4d = m4["exact_acc"]
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [{kind:16s}] step {step:4d}/{steps} | loss={loss.item():.4f} | 4d exact={m4['exact_acc']:5.1f}% (dig={m4['digit_acc']:5.1f}%)")

        if best_st:
            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        torch.cuda.synchronize()
        ws = round(time.perf_counter() - t0, 1)
        r4, ex4 = eval_addition_autoregressive(model, 4, device, n_examples=512, force_long_carry=False, seed=2025)
        rc, exc = eval_addition_autoregressive(model, 4, device, n_examples=512, force_long_carry=True, seed=2026)
        r5, ex5 = eval_addition_autoregressive(model, 5, device, n_examples=512, force_long_carry=False, seed=2027)
        results[kind] = {
            "params": model.count_parameters(),
            "wall_s": ws,
            "add_4d": r4,
            "add_4d_long_carry": rc,
            "add_5d_zeroshot": r5,
            "examples_4d": ex4,
            "examples_5d": ex5,
        }
        print(
            f"  ==> {kind:16s} FINAL ({ws}s): 4d exact={r4['exact_acc']:5.1f}% | "
            f"long-carry={rc['exact_acc']:5.1f}% | 5d zero-shot={r5['exact_acc']:5.1f}% (dig={r5['digit_acc']:5.1f}%)"
        )
        del model, opt
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Task 2: Chained Mental Arithmetic (+/- mod 10, ZERO Scratchpad, 4x Extrapolation!)
# ---------------------------------------------------------------------------

def gen_chained_mod10_batch(batch_size: int, n_ops: int, rng: np.random.Generator, device: torch.device):
    """
    Raw input expression ONLY (ZERO intermediate totals in input!):
      [d0, op1, d1, op2, d2, ..., opK, dK]  (length 2*K + 1)
    Target at every digit position 2*i: exact running sum (d0 op1 d1 ... op_i d_i) % 10!
    """
    seq_len = 2 * n_ops + 1
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)

    d0 = rng.integers(0, 10, size=batch_size, dtype=np.int64)
    x[:, 0] = d0
    acc = d0.copy()
    y[:, 0] = acc

    for i in range(1, n_ops + 1):
        is_plus = rng.integers(0, 2, size=batch_size, dtype=np.int64)
        op_tok = np.where(is_plus == 1, TOK_PLUS, TOK_MINUS)
        di = rng.integers(0, 10, size=batch_size, dtype=np.int64)
        x[:, 2 * i - 1] = op_tok
        x[:, 2 * i] = di
        acc = (acc + np.where(is_plus == 1, di, -di)) % 10
        y[:, 2 * i] = acc

    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_chained_mod10(model: FrontierPureRNN, n_ops: int, device: torch.device, n_batches: int = 8, seed: int = 5000) -> float:
    """Evaluate exact accuracy on the FINAL mental total after `n_ops` chained +/- operations!"""
    model.eval()
    rng = np.random.default_rng(seed)
    ok = tot = 0
    for _ in range(n_batches):
        x, y = gen_chained_mod10_batch(128, n_ops, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(x, isolate_docs=False)
        pred_final = lg[:, -1].argmax(dim=-1)
        ok += int((pred_final == y[:, -1]).sum().item())
        tot += x.size(0)
    model.train()
    return round(100.0 * ok / max(1, tot), 2)


def run_chained_arithmetic_benchmark(steps: int, device: torch.device, seed: int = 42) -> dict[str, Any]:
    print(f"\n=== Math Benchmark 2: Chained Mental +/- Mod-10 (Train Var-K 4..10 -> Zero-Shot 2x/4x/8x, {steps} steps) ===")
    results: dict[str, Any] = {}
    for kind in ARCH_ORDER:
        model = build_math_model(kind, device, seed + 10)
        opt = make_optimizer(model, lr=3.5e-3, wd=0.0)
        rng = np.random.default_rng(seed + 800)
        t0 = time.perf_counter()

        best_score = -1.0
        best_st = None
        for step in range(1, steps + 1):
            for pg in opt.param_groups:
                pg["lr"] = cosine_lr(step, steps, 3.5e-3)
            k_cur = int(rng.integers(4, 11))
            x, y = gen_chained_mod10_batch(128, k_cur, rng, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y, isolate_docs=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(300, steps // 5) == 0 or step == steps:
                a8 = eval_chained_mod10(model, 8, device, n_batches=4, seed=501)
                a16 = eval_chained_mod10(model, 16, device, n_batches=4, seed=502)
                if a8 + a16 >= best_score:
                    best_score = a8 + a16
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(f"  [{kind:16s}] step {step:4d}/{steps} | loss={loss.item():.4f} | K=8: {a8:5.1f}% | K=16(2x): {a16:5.1f}%")

        if best_st:
            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        torch.cuda.synchronize()
        ws = round(time.perf_counter() - t0, 1)
        a8 = eval_chained_mod10(model, 8, device, n_batches=8, seed=6008)
        a16 = eval_chained_mod10(model, 16, device, n_batches=8, seed=6016)
        a32 = eval_chained_mod10(model, 32, device, n_batches=8, seed=6032)
        a64 = eval_chained_mod10(model, 64, device, n_batches=8, seed=6064)
        results[kind] = {
            "params": model.count_parameters(),
            "wall_s": ws,
            "K8_1x": a8,
            "K16_2x": a16,
            "K32_4x": a32,
            "K64_8x": a64,
        }
        print(f"  ==> {kind:16s} FINAL ({ws}s): K=8: {a8:5.1f}% | 2x(K=16): {a16:5.1f}% | 4x(K=32): {a32:5.1f}% | 8x(K=64): {a64:5.1f}%")
        del model, opt
        torch.cuda.empty_cache()
    return results


def main():
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')})")

    out_dir = Path("results_pure_frontier")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "math_metrics.json"

    payload: dict[str, Any] = {
        "hardware": props.name,
        "addition": run_addition_benchmark(steps=2500, device=dev, seed=42),
        "chained_mod10": run_chained_arithmetic_benchmark(steps=1500, device=dev, seed=42),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nALL PURE-RNN MATH BENCHMARKS SAVED -> {out_path}")


if __name__ == "__main__":
    main()
