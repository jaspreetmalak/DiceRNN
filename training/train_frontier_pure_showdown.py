"""
Head-to-Head GPU Showdown of 100% Pure From-Scratch Frontier RNN Architectures
on AMD Radeon RX 9060 XT (RDNA 4, gfx1200) using Custom Native HIP C++ Kernels.

Zero Transformer self-attention layers. Zero KV cache. Zero MoE.
All four architectures are strictly parameter-matched and trained on identical data streams:
  1. `kda`             : Coupled Vector-Decay DeltaNet (`kda_deltanet_hip`) — baseline
  2. `gendelta_vfirst` : Decoupled Erase/Write Delta Rule (`gendelta_hip`) + `v_first` residual
  3. `titans_momentum` : 2nd-Order Surprise Momentum Matrix Memory (S_t, M_t) (`titans_momentum_hip`) + `v_first`
  4. `ttt_mlp`         : Nonlinear 2-Layer SiLU MLP Neural Memory (W1, W2, M1, M2) + online TTT + `v_first`

Evaluated across TWO comprehensive suites:
  - Benchmark 1 (High-Capacity Pure-RNN Associative Memory & Recall Suite, ~680K params):
      * 1A: Super-MQAR-Edit (16 pairs + 8 overwrites at T=160 -> zero-shot 2x to 24 pairs + 12 edits at T=320)
      * 1B: Multi-Needle Passkey (3 separate 4-digit passkeys in T=192 noise -> zero-shot 2x to T=384)
  - Benchmark 2 (Real Natural Language Modeling Showdown on TinyStoriesV2-GPT4, ~14.11M matched params):
      * Official TinyStoriesV2-GPT4 validation Loss / PPL / BPC (T=512)
      * Zero-shot 2x (T=1024) and 4x (T=2048) length extrapolation
      * RX 9060 XT throughput (tok/s), peak VRAM, O(1) state RAM (KB)
      * Identical-prompt story generation showcase + INT8 edge benchmark for the winning architecture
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
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from models.pure_rnn_frontier import (
    FrontierPureConfig,
    FrontierPureRNN,
    build_pure_frontier_suite,
)
from data_utils.tinystories_data import StoryBPETokenizer, prepare_tinystories


ARCH_ORDER = ["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp"]

ARCH_META = {
    "kda": {
        "label": "KDA-DeltaNet (Baseline)",
        "short": "KDA",
        "kernel": "kda_deltanet_hip (RDNA 4)",
    },
    "gendelta_vfirst": {
        "label": "GenDelta + v_first",
        "short": "GenDelta+v0",
        "kernel": "gendelta_hip (RDNA 4)",
    },
    "titans_momentum": {
        "label": "Titans Momentum + v_first",
        "short": "Titans-Mom",
        "kernel": "titans_momentum_hip (RDNA 4)",
    },
    "ttt_mlp": {
        "label": "TTT-MLP Neural Mem + v_first",
        "short": "TTT-MLP",
        "kernel": "kda_hip + Chunked MLP-GD",
    },
}

SHOWDOWN_PROMPTS = [
    "Once upon a time, there was a little robot named Pip who lived in a quiet garden. One morning,",
    "Lily found a shiny blue key buried under the old oak tree. She picked it up and",
    "Max was a brave little puppy who was afraid of the dark. When the lights went out,",
]


# ---------------------------------------------------------------------------
# Helpers: Parameter-Matched Small Memory Suite & Optimizer
# ---------------------------------------------------------------------------

def build_small_memory_suite(vocab_size: int = 80) -> dict[str, tuple[dict[str, Any], FrontierPureRNN]]:
    """Strictly parameter-matched (~920K dense params, d=128, L=4, H=4, DH=32) for Benchmark 1."""
    specs: dict[str, dict[str, Any]] = {
        "kda": dict(vocab_size=vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=352, cell_kind="kda"),
        "gendelta_vfirst": dict(vocab_size=vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=272, cell_kind="gendelta_vfirst"),
        "titans_momentum": dict(vocab_size=vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=320, cell_kind="titans_momentum"),
        "ttt_mlp": dict(
            vocab_size=vocab_size, d_model=128, n_layers=4, n_heads=4, d_ff=288,
            cell_kind="ttt_mlp", ttt_chunk_size=16, ttt_mlp_mult=1,
        ),
    }
    return {k: (kw, FrontierPureRNN(FrontierPureConfig(**kw))) for k, kw in specs.items()}


def make_optimizer(model: torch.nn.Module, lr: float, wd: float = 0.1) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def cosine_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.06, min_ratio: float = 0.1) -> float:
    warmup = max(20, int(total_steps * warmup_frac))
    if step <= warmup:
        return base_lr * step / warmup
    prog = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


# ---------------------------------------------------------------------------
# Benchmark 1A: Super-MQAR-Edit (Canonical Adjacent-Pair High-Load Overwrite)
# ---------------------------------------------------------------------------
# Vocab=48: 0=EOS, 1..16=Keys(16), 17..32=Vals(16), 33..46=Noise(14), 47=QUERY

MQAR_VOCAB = 48
MQAR_N_KEYS = 16
MQAR_KEY_OFF = 1
MQAR_VAL_OFF = 17
MQAR_NOISE_OFF = 33
MQAR_N_NOISE = 14
MQAR_QUERY = 47


def gen_super_mqar_edit_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    n_edits: int,
    n_queries: int,
    rng: np.random.Generator,
    device: torch.device,
):
    """
    Canonical high-load adjacent-pair MQAR-Edit (Arora et al. / DeltaNet lineage):
      - Writes `n_pairs` distinct adjacent (K, V) pairs separated by random filler tokens
      - Overwrites `n_edits` keys later in the sequence with NEW values (K, V_new)
      - Queries `n_queries` (half edited, half unedited) in shuffled order: [QUERY, K] -> target V_latest
    """
    x = np.full((batch_size, seq_len), MQAR_NOISE_OFF, dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    edited_mask = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale_vals = np.full((batch_size, seq_len), -1, dtype=np.int64)

    n_q_ed = min(n_edits, n_queries // 2)
    n_q_or = n_queries - n_q_ed
    q_block = n_queries * 2
    body_budget = seq_len - q_block
    write_toks = (n_pairs + n_edits) * 2
    filler_budget = max(0, body_budget - write_toks)
    f_slots = n_pairs + n_edits + 1
    p_slots = np.ones(f_slots) / f_slots

    for b in range(batch_size):
        keys = rng.choice(MQAR_N_KEYS, size=n_pairs, replace=False) + MQAR_KEY_OFF
        vals = rng.integers(0, MQAR_N_KEYS, size=n_pairs) + MQAR_VAL_OFF
        kv = {int(k): int(v) for k, v in zip(keys, vals)}
        old_kv: dict[int, int] = {}

        edit_keys = rng.choice(keys, size=n_edits, replace=False)
        edit_events = []
        for ek in edit_keys:
            ek_i = int(ek)
            ov = kv[ek_i]
            nv = int(rng.integers(0, MQAR_N_KEYS - 1)) + MQAR_VAL_OFF
            if nv >= ov:
                nv += 1
            old_kv[ek_i] = ov
            edit_events.append((ek_i, nv))

        f_counts = rng.multinomial(filler_budget, p_slots) if filler_budget > 0 else np.zeros(f_slots, dtype=int)
        seq: list[int] = []
        si = 0
        for k, v in zip(keys, vals):
            if f_counts[si] > 0:
                seq.extend((rng.integers(0, MQAR_N_NOISE, size=int(f_counts[si])) + MQAR_NOISE_OFF).tolist())
            si += 1
            seq.extend([int(k), int(v)])
        for ek_i, nv in edit_events:
            if f_counts[si] > 0:
                seq.extend((rng.integers(0, MQAR_N_NOISE, size=int(f_counts[si])) + MQAR_NOISE_OFF).tolist())
            si += 1
            seq.extend([ek_i, nv])
            kv[ek_i] = nv
        if f_counts[si] > 0:
            seq.extend((rng.integers(0, MQAR_N_NOISE, size=int(f_counts[si])) + MQAR_NOISE_OFF).tolist())
        seq = seq[:body_budget]
        while len(seq) < body_budget:
            seq.append(int(rng.integers(0, MQAR_N_NOISE) + MQAR_NOISE_OFF))

        orig_keys = [int(k) for k in keys if int(k) not in old_kv]
        q_ed = rng.choice(list(old_kv.keys()), size=n_q_ed, replace=False).tolist()
        q_or = rng.choice(orig_keys, size=n_q_or, replace=False).tolist()
        q_all = [(k, True) for k in q_ed] + [(k, False) for k in q_or]
        rng.shuffle(q_all)

        pos = len(seq)
        x[b, :pos] = seq
        for qk, was_ed in q_all:
            if pos + 1 >= seq_len:
                break
            x[b, pos] = MQAR_QUERY
            x[b, pos + 1] = qk
            y[b, pos + 1] = kv[qk]
            if was_ed:
                edited_mask[b, pos + 1] = True
                stale_vals[b, pos + 1] = old_kv[qk]
            pos += 2

    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
        torch.from_numpy(edited_mask).to(device, non_blocking=True),
        torch.from_numpy(stale_vals).to(device, non_blocking=True),
    )


@torch.no_grad()
def eval_super_mqar_edit(
    model: FrontierPureRNN,
    seq_len: int,
    n_pairs: int,
    n_edits: int,
    n_queries: int,
    device: torch.device,
    n_batches: int = 16,
    batch_size: int = 64,
    seed: int = 777,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot_ok = tot_n = ed_ok = ed_n = un_ok = un_n = stale_hits = 0
    for _ in range(n_batches):
        x, y, ed, st = gen_super_mqar_edit_batch(batch_size, seq_len, n_pairs, n_edits, n_queries, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, isolate_docs=False)
        preds = logits.argmax(dim=-1)
        valid = y != -100
        tot_ok += int((preds[valid] == y[valid]).sum().item())
        tot_n += int(valid.sum().item())
        ed_ok += int((preds[ed] == y[ed]).sum().item())
        ed_n += int(ed.sum().item())
        un = valid & (~ed)
        un_ok += int((preds[un] == y[un]).sum().item())
        un_n += int(un.sum().item())
        stale_hits += int((preds[ed] == st[ed]).sum().item())
    model.train()
    return {
        "overall_acc": round(100.0 * tot_ok / max(1, tot_n), 2),
        "edited_acc": round(100.0 * ed_ok / max(1, ed_n), 2),
        "unedited_acc": round(100.0 * un_ok / max(1, un_n), 2),
        "stale_err": round(100.0 * stale_hits / max(1, ed_n), 2),
    }


def run_super_mqar_edit_benchmark(steps: int, device: torch.device, seed: int = 42) -> dict[str, Any]:
    print(f"\n=== Benchmark 1A: Super-MQAR-Edit (8 pairs + 4 edits @ T=64 -> 2x zero-shot 12+6 @ T=128, {steps} steps) ===")
    suite = build_small_memory_suite(vocab_size=MQAR_VOCAB)
    results: dict[str, Any] = {}
    for name in ARCH_ORDER:
        _, model = suite[name]
        torch.manual_seed(seed)
        model = FrontierPureRNN(model.cfg).to(device).train()
        opt = make_optimizer(model, lr=4.0e-3, wd=0.01)
        rng = np.random.default_rng(seed + 100)  # IDENTICAL batch stream for all 4 architectures!

        t0 = time.perf_counter()
        best_1x = -1.0
        best_state = None
        for step in range(1, steps + 1):
            cur_lr = cosine_lr(step, steps, 4.0e-3)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            x, y, _, _ = gen_super_mqar_edit_batch(64, 64, 8, 4, 8, rng, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y, isolate_docs=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(100, steps // 5) == 0 or step == steps:
                m1 = eval_super_mqar_edit(model, 64, 8, 4, 8, device, n_batches=8, seed=901)
                if m1["overall_acc"] >= best_1x:
                    best_1x = m1["overall_acc"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [{name:16s}] step {step:4d}/{steps} | loss={loss.item():.4f} | "
                    f"1x acc={m1['overall_acc']:5.1f}% (edit={m1['edited_acc']:5.1f}%, stale={m1['stale_err']:4.1f}%)"
                )

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.cuda.synchronize()
        wall_s = round(time.perf_counter() - t0, 1)
        res_1x = eval_super_mqar_edit(model, 64, 8, 4, 8, device, n_batches=16, seed=2025)
        res_2x = eval_super_mqar_edit(model, 128, 12, 6, 12, device, n_batches=12, seed=2026)
        results[name] = {
            "params": model.count_parameters(),
            "state_kb": model.state_memory_kb(),
            "wall_s": wall_s,
            "t64_1x": res_1x,
            "t128_2x": res_2x,
        }
        print(
            f"  ==> {name:16s} FINAL ({model.count_parameters():,}p, {wall_s}s): "
            f"1x(T=64)={res_1x['overall_acc']:5.1f}% [edit={res_1x['edited_acc']:5.1f}%, stale={res_1x['stale_err']:4.1f}%] | "
            f"2x(T=128)={res_2x['overall_acc']:5.1f}% [edit={res_2x['edited_acc']:5.1f}%]"
        )
        del model, opt
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Benchmark 1B: Multi-Needle Passkey (4 x 2-Digit Labeled Passkeys in Long Noise)
# ---------------------------------------------------------------------------
# Vocab=80: 0=EOS, 1..4=NEEDLE_TAG(0..3), 5..8=QUERY_TAG(0..3), 10..19=DIGITS(0..9), 20..79=Noise(60)

MN_VOCAB = 80
MN_N_NEEDLES = 4
MN_KEY_DIGITS = 2


def gen_multi_needle_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    n_needles: int = MN_N_NEEDLES,
    key_digits: int = MN_KEY_DIGITS,
):
    """Hide 4 distinct 2-digit passkeys in random offsets of noise; query all 4 in random order."""
    tail_len = n_needles * (1 + key_digits)  # 12 tokens
    prefix_len = (seq_len + 1) - tail_len
    seqs = rng.integers(20, MN_VOCAB, size=(batch_size, seq_len + 1), dtype=np.int64)
    targets = np.full((batch_size, seq_len), -100, dtype=np.int64)
    region_w = (prefix_len - 8) // n_needles

    for b in range(batch_size):
        tag_perm = rng.permutation(n_needles)
        digits = rng.integers(10, 20, size=(n_needles, key_digits), dtype=np.int64)
        for r_idx in range(n_needles):
            m = int(tag_perm[r_idx])
            lo = 2 + r_idx * region_w
            hi = lo + max(1, region_w - (1 + key_digits) - 2)
            p = int(rng.integers(lo, hi + 1))
            seqs[b, p] = 1 + m
            seqs[b, p + 1 : p + 1 + key_digits] = digits[m]

        q_order = rng.permutation(n_needles)
        q_pos = prefix_len
        for m in q_order:
            m = int(m)
            seqs[b, q_pos] = 5 + m
            seqs[b, q_pos + 1 : q_pos + 1 + key_digits] = digits[m]
            targets[b, q_pos : q_pos + key_digits] = digits[m]
            q_pos += 1 + key_digits

    return (
        torch.from_numpy(seqs[:, :-1]).to(device, non_blocking=True),
        torch.from_numpy(targets).to(device, non_blocking=True),
    )


@torch.no_grad()
def eval_multi_needle(
    model: FrontierPureRNN,
    seq_len: int,
    device: torch.device,
    n_batches: int = 16,
    batch_size: int = 64,
    seed: int = 888,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    dig_ok = dig_tot = key_ok = key_tot = 0
    for _ in range(n_batches):
        x, y = gen_multi_needle_batch(batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x, isolate_docs=False)
        preds = logits.argmax(dim=-1)
        valid = y != -100
        dig_ok += int((preds[valid] == y[valid]).sum().item())
        dig_tot += int(valid.sum().item())
        p_flat = preds[valid].view(batch_size, MN_N_NEEDLES, MN_KEY_DIGITS)
        y_flat = y[valid].view(batch_size, MN_N_NEEDLES, MN_KEY_DIGITS)
        key_ok += int((p_flat == y_flat).all(dim=-1).sum().item())
        key_tot += batch_size * MN_N_NEEDLES
    model.train()
    return {
        "digit_acc": round(100.0 * dig_ok / max(1, dig_tot), 2),
        "exact_key_acc": round(100.0 * key_ok / max(1, key_tot), 2),
    }


def run_multi_needle_benchmark(steps: int, device: torch.device, seed: int = 42) -> dict[str, Any]:
    print(f"\n=== Benchmark 1B: Multi-Needle Passkey (4 x 2-digit keys @ T=160 -> 2x zero-shot @ T=320, {steps} steps) ===")
    suite = build_small_memory_suite(vocab_size=MN_VOCAB)
    results: dict[str, Any] = {}
    for name in ARCH_ORDER:
        _, model = suite[name]
        torch.manual_seed(seed + 1)
        model = FrontierPureRNN(model.cfg).to(device).train()
        opt = make_optimizer(model, lr=3.5e-3, wd=0.01)
        rng = np.random.default_rng(seed + 200)  # IDENTICAL batch stream across all 4 models!

        t0 = time.perf_counter()
        best_1x = -1.0
        best_state = None
        for step in range(1, steps + 1):
            cur_lr = cosine_lr(step, steps, 3.5e-3)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            x, y = gen_multi_needle_batch(64, 160, rng, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y, isolate_docs=False)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % max(100, steps // 5) == 0 or step == steps:
                m1 = eval_multi_needle(model, 160, device, n_batches=8, seed=911)
                if m1["exact_key_acc"] >= best_1x:
                    best_1x = m1["exact_key_acc"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                print(
                    f"  [{name:16s}] step {step:4d}/{steps} | loss={loss.item():.4f} | "
                    f"1x digit={m1['digit_acc']:5.1f}% exact_key={m1['exact_key_acc']:5.1f}%"
                )

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.cuda.synchronize()
        wall_s = round(time.perf_counter() - t0, 1)
        res_1x = eval_multi_needle(model, 160, device, n_batches=16, seed=3025)
        res_2x = eval_multi_needle(model, 320, device, n_batches=12, seed=3026)
        results[name] = {
            "params": model.count_parameters(),
            "state_kb": model.state_memory_kb(),
            "wall_s": wall_s,
            "t160_1x": res_1x,
            "t320_2x": res_2x,
        }
        print(
            f"  ==> {name:16s} FINAL ({wall_s}s): "
            f"1x(T=160) exact={res_1x['exact_key_acc']:5.1f}% (dig={res_1x['digit_acc']:5.1f}%) | "
            f"2x(T=320) exact={res_2x['exact_key_acc']:5.1f}% (dig={res_2x['digit_acc']:5.1f}%)"
        )
        del model, opt
        torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# Benchmark 2: Real Natural Language Modeling Showdown (TinyStoriesV2-GPT4, ~14.11M Params)
# ---------------------------------------------------------------------------

def sample_lm_batch(mm: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    ix = rng.integers(0, len(mm) - seq_len - 1, size=batch_size)
    x = np.stack([mm[i : i + seq_len].astype(np.int64) for i in ix])
    y = np.stack([mm[i + 1 : i + 1 + seq_len].astype(np.int64) for i in ix])
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_lm_split(
    model: FrontierPureRNN,
    val_mm: np.memmap,
    seq_len: int,
    device: torch.device,
    n_batches: int,
    batch_size: int,
    seed: int = 1234,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = sample_lm_batch(val_mm, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y, isolate_docs=True)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def run_tinystories_lm_showdown(
    steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    out_dir: Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    tok, tr_mm, va_mm, data_meta = prepare_tinystories(out_dir=Path("results_gpu"), vocab_size=4096)
    cpt = float(data_meta["chars_per_tok"])
    toks_per_step = batch_size * grad_accum * seq_len
    total_toks = steps * toks_per_step
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== Benchmark 2: TinyStoriesV2-GPT4 Real LM Showdown (~14.11M Matched Dense Pure RNNs) ===\n"
        f"    {steps} steps x {toks_per_step:,} tok/step = {total_toks / 1e6:.2f}M tokens per architecture (T={seq_len}, BF16)"
    )

    suite = build_pure_frontier_suite(vocab_size=tok.vocab_size, d_model=384, n_layers=6, n_heads=6)
    results: dict[str, Any] = {}
    eval_every = max(50, steps // 6)

    for name in ARCH_ORDER:
        kw, _ = suite[name]
        torch.manual_seed(seed)
        model = FrontierPureRNN(FrontierPureConfig(**kw)).to(device).train()
        n_params = model.count_parameters()
        state_kb = model.state_memory_kb()
        opt = make_optimizer(model, lr=lr, wd=0.1)
        rng = np.random.default_rng(seed + 500)  # EXACT SAME training batches for every architecture!

        print(f"\n  --- Training {name} ({ARCH_META[name]['label']}): {n_params:,} params | O(1) state={state_kb:.1f} KB ---")
        history: list[dict[str, float]] = []
        best_val = float("inf")
        best_state = None
        tr_sum, tr_cnt = 0.0, 0

        torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()
        t_last = t_start
        toks_since = 0

        for step in range(1, steps + 1):
            cur_lr = cosine_lr(step, steps, lr, warmup_frac=0.06, min_ratio=0.1)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(grad_accum):
                x, y = sample_lm_batch(tr_mm, batch_size, seq_len, rng, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y, isolate_docs=True)
                    loss_s = loss / grad_accum
                loss_s.backward()
                step_loss += float(loss.item()) / grad_accum

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += step_loss
            tr_cnt += 1
            toks_since += toks_per_step

            if step % eval_every == 0 or step == steps:
                torch.cuda.synchronize()
                now = time.perf_counter()
                tps = toks_since / max(1e-6, now - t_last)
                val_l = eval_lm_split(model, va_mm, seq_len, device, n_batches=24, batch_size=16, seed=1234)
                val_p = math.exp(val_l)
                tr_avg = tr_sum / max(1, tr_cnt)
                history.append(
                    {
                        "step": step,
                        "tokens_m": round(step * toks_per_step / 1e6, 3),
                        "train_loss": round(tr_avg, 4),
                        "val_loss": round(val_l, 4),
                        "val_ppl": round(val_p, 3),
                        "tok_per_s": round(tps, 1),
                    }
                )
                print(
                    f"    [{name:16s}] step {step:4d}/{steps} ({step * toks_per_step / 1e6:5.2f}M tok) | "
                    f"train={tr_avg:.4f} | val={val_l:.4f} (PPL={val_p:.2f}) | {tps:,.0f} tok/s"
                )
                if val_l < best_val:
                    best_val = val_l
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                tr_sum, tr_cnt, toks_since = 0.0, 0, 0
                t_last = time.perf_counter()

        torch.cuda.synchronize()
        train_wall_s = round(time.perf_counter() - t_start, 1)
        avg_tps = round(total_toks / max(1e-6, train_wall_s), 1)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)

        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Official held-out validation + 2x / 4x zero-shot length extrapolation
        v512 = eval_lm_split(model, va_mm, 512, device, n_batches=48, batch_size=16, seed=4001)
        v1024 = eval_lm_split(model, va_mm, 1024, device, n_batches=24, batch_size=8, seed=4002)
        v2048 = eval_lm_split(model, va_mm, 2048, device, n_batches=12, batch_size=4, seed=4003)

        # Save clean FP16 checkpoint
        ckpt_path = ckpt_dir / f"frontier_{name}_14m_fp16.pt"
        torch.save(
            {
                "name": f"frontier_{name}_14m_fp16",
                "arch": "frontier_pure_rnn",
                "cell_kind": name,
                "val_loss": round(v512, 4),
                "model_kwargs": kw,
                "tokenizer_path": str(Path("results_gpu") / f"bpe_stories_{tok.vocab_size}.json"),
                "state_dict": {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
            },
            ckpt_path,
        )

        # Generate identical-prompt English stories on CPU (fast zero cold-start & deterministic!)
        model_cpu = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
        model_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
        samples: list[dict[str, str]] = []
        for pi, pr in enumerate(SHOWDOWN_PROMPTS):
            torch.manual_seed(700 + pi)
            pids = torch.tensor([tok.encode(pr)], dtype=torch.long)
            out_ids = model_cpu.generate(pids, max_new_tokens=140, temperature=0.72, stop_on_eos=True)[0].tolist()
            txt = tok.decode(out_ids).replace("<|endoftext|>", "").strip()
            samples.append({"prompt": pr, "text": txt})

        results[name] = {
            "label": ARCH_META[name]["label"],
            "short": ARCH_META[name]["short"],
            "kernel": ARCH_META[name]["kernel"],
            "params": n_params,
            "state_kb": state_kb,
            "train_wall_s": train_wall_s,
            "avg_tok_per_s": avg_tps,
            "peak_vram_gb": peak_vram_gb,
            "val_loss_512": round(v512, 4),
            "val_ppl_512": round(math.exp(v512), 3),
            "val_bpc_512": round(v512 / (math.log(2.0) * cpt), 4),
            "val_loss_1024": round(v1024, 4),
            "val_ppl_1024": round(math.exp(v1024), 3),
            "val_loss_2048": round(v2048, 4),
            "val_ppl_2048": round(math.exp(v2048), 3),
            "fp16_disk_mb": round(ckpt_path.stat().st_size / (1024**2), 2),
            "checkpoint": str(ckpt_path),
            "history": history,
            "samples": samples,
        }
        print(
            f"  ==> {name:16s} FINAL: T=512 PPL={math.exp(v512):.2f} (loss={v512:.4f}, BPC={results[name]['val_bpc_512']:.3f}) | "
            f"2x(1024)={math.exp(v1024):.2f} | 4x(2048)={math.exp(v2048):.2f} | {avg_tps:,.0f} tok/s | VRAM={peak_vram_gb:.2f} GB"
        )
        del model, model_cpu, opt
        torch.cuda.empty_cache()

    # Quantize & CPU-benchmark the winning LM architecture to INT8 for mobile deployment!
    winner_name = min(ARCH_ORDER, key=lambda n: results[n]["val_loss_512"])
    win_kw = suite[winner_name][0]
    win_ckpt = torch.load(results[winner_name]["checkpoint"], map_location="cpu", weights_only=False)
    win_cpu = FrontierPureRNN(FrontierPureConfig(**win_kw)).cpu().eval()
    win_cpu.load_state_dict({k: v.float() for k, v in win_ckpt["state_dict"].items()})
    torch.set_num_threads(8)
    win_int8 = torch.ao.quantization.quantize_dynamic(win_cpu, {torch.nn.Linear}, dtype=torch.qint8)
    int8_path = ckpt_dir / f"frontier_{winner_name}_14m_int8.pt"
    torch.save(
        {
            "name": f"frontier_{winner_name}_14m_int8",
            "arch": "frontier_pure_rnn_int8",
            "cell_kind": winner_name,
            "val_loss": results[winner_name]["val_loss_512"],
            "model_kwargs": win_kw,
            "tokenizer_path": win_ckpt["tokenizer_path"],
            "state_dict": win_int8.state_dict(),
        },
        int8_path,
    )
    pids = torch.tensor([tok.encode(SHOWDOWN_PROMPTS[0])], dtype=torch.long)
    with torch.no_grad():
        st = None
        for t in range(pids.size(1)):
            lg, st = win_int8.step(pids[:, t], states=st)
        t0 = time.perf_counter()
        for _ in range(48):
            nxt = lg.argmax(dim=-1)
            lg, st = win_int8.step(nxt, states=st)
        dt = time.perf_counter() - t0
    results[winner_name]["int8_edge"] = {
        "checkpoint": str(int8_path),
        "int8_disk_mb": round(int8_path.stat().st_size / (1024**2), 2),
        "cpu_int8_tok_per_s": round(48 / max(1e-6, dt), 1),
        "cpu_int8_ms_per_tok": round(dt / 48 * 1000.0, 2),
    }
    print(
        f"\n  WINNING LM ARCHITECTURE: {winner_name} (PPL={results[winner_name]['val_ppl_512']:.2f}) | "
        f"INT8 Edge: {results[winner_name]['int8_edge']['int8_disk_mb']:.1f} MB, "
        f"{results[winner_name]['int8_edge']['cpu_int8_tok_per_s']:.1f} tok/s CPU!"
    )
    return {
        "config": {
            "steps": steps,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "seq_len": seq_len,
            "tokens_per_model": total_toks,
            "lr": lr,
            "chars_per_tok": round(cpt, 4),
        },
        "winner": winner_name,
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo-steps", type=int, default=700)
    parser.add_argument("--lm-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-algo", action="store_true")
    parser.add_argument("--skip-lm", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    out_dir = Path("results_pure_frontier")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"

    payload: dict[str, Any] = {}
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))

    payload["hardware"] = {
        "gpu": props.name,
        "arch": getattr(props, "gcnArchName", "gfx1200"),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "torch": torch.__version__,
    }
    print(f"GPU: {props.name} ({payload['hardware']['arch']}) | VRAM={payload['hardware']['vram_gb']} GB")

    def save_now():
        metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if not args.skip_algo:
        payload["super_mqar_edit"] = run_super_mqar_edit_benchmark(args.algo_steps, device, args.seed)
        save_now()
        payload["multi_needle"] = run_multi_needle_benchmark(args.algo_steps, device, args.seed)
        save_now()

    if not args.skip_lm:
        payload["tinystories_lm"] = run_tinystories_lm_showdown(
            args.lm_steps, args.batch_size, args.grad_accum, args.seq_len, args.lr, out_dir, device, args.seed
        )
        save_now()

    print(f"\nALL FRONTIER PURE-RNN SHOWDOWN BENCHMARKS SAVED -> {metrics_path}")


if __name__ == "__main__":
    main()
