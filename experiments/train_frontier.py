"""
Frontier v2 Benchmark Suite:
  Experiment 1: MQAR-Edit (Multi-Query Associative Recall + In-Place Key Overwrite)
                Directly tests exact key-value memory and in-place erasure (Delta Rule vs Additive Decay vs Hybrid Attention).
  Experiment 2: BPE Subword Natural Language Modeling on Tiny Shakespeare (vocab=512, T=128)
                Compares res_gru_v2, softmax_state_v2, gated_deltanet, hybrid_3_1, and transformer_gqa_rope
                on val loss, normalized BPC, 2x/4x length extrapolation, repetition control, and sample quality.
  Experiment 3: O(1) vs Hybrid-3:1 vs O(T) Decoding Scaling across T=64..4096.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from bpe_tokenizer import BPETokenizer
from frontier_models import (
    FrontierConfig,
    FrontierLM,
    build_frontier_suite,
    count_parameters,
)


PROMPT_TEXT = "FIRST CITIZEN:\nBefore we proceed any further, "


# ---------------------------------------------------------------------------
# Experiment 1: MQAR-Edit (Associative Recall + In-Place Key Overwrite)
# ---------------------------------------------------------------------------

MQAR_VOCAB = 48
N_KEYS = 16          # 0..15
VAL_OFFSET = 16      # 16..31
NOISE_OFFSET = 32    # 32..45 (14 filler tokens)
N_NOISE = 14
TOK_QUERY = 46
TOK_PAD = 47


def generate_mqar_edit_batch(
    batch_size: int,
    seq_len: int,
    n_pairs: int,
    n_edits: int,
    n_queries: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Canonical adjacent-pair MQAR-Edit (Arora et al. / DeltaNet style) with in-place key overwrites:
      - Writes `n_pairs` distinct adjacent (key, val) pairs separated by filler tokens
      - Overwrites `n_edits` of those keys later in the sequence with NEW values (key, new_val)
      - Queries `n_queries` keys at the end: (QUERY, key) -> target = latest value(key)
    """
    x = np.full((batch_size, seq_len), TOK_PAD, dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    is_edited = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale_val = np.full((batch_size, seq_len), -1, dtype=np.int64)

    n_q_edited = min(n_edits, n_queries // 2)
    n_q_orig = n_queries - n_q_edited

    for b in range(batch_size):
        keys = rng.choice(N_KEYS, size=n_pairs, replace=False)
        vals = rng.integers(0, N_KEYS, size=n_pairs) + VAL_OFFSET
        kv = {int(k): int(v) for k, v in zip(keys, vals)}
        old_kv: dict[int, int] = {}

        edit_keys = rng.choice(keys, size=n_edits, replace=False)
        edit_events = []
        for ek in edit_keys:
            ek_i = int(ek)
            old_v = kv[ek_i]
            new_v = int(rng.integers(0, N_KEYS - 1)) + VAL_OFFSET
            if new_v >= old_v:
                new_v += 1
            old_kv[ek_i] = old_v
            edit_events.append((ek_i, new_v))

        # Each query takes 2 tokens: (QUERY, key) -> predict answer at key position
        query_block_len = n_queries * 2
        body_budget = seq_len - query_block_len
        write_tokens_needed = (n_pairs + n_edits) * 2
        filler_budget = max(0, body_budget - write_tokens_needed)

        seq: list[int] = []
        f_slots = n_pairs + n_edits + 1
        f_counts = rng.multinomial(filler_budget, np.ones(f_slots) / f_slots) if filler_budget > 0 else np.zeros(f_slots, dtype=int)

        slot_idx = 0
        for k, v in zip(keys, vals):
            seq.extend((rng.integers(0, N_NOISE, size=int(f_counts[slot_idx])) + NOISE_OFFSET).tolist())
            slot_idx += 1
            seq.extend([int(k), int(v)])

        for ek_i, new_v in edit_events:
            seq.extend((rng.integers(0, N_NOISE, size=int(f_counts[slot_idx])) + NOISE_OFFSET).tolist())
            slot_idx += 1
            seq.extend([ek_i, new_v])
            kv[ek_i] = new_v

        seq.extend((rng.integers(0, N_NOISE, size=int(f_counts[slot_idx])) + NOISE_OFFSET).tolist())
        seq = seq[:body_budget]
        while len(seq) < body_budget:
            seq.append(int(rng.integers(0, N_NOISE) + NOISE_OFFSET))

        orig_keys = [int(k) for k in keys if int(k) not in old_kv]
        q_ed = rng.choice(list(old_kv.keys()), size=n_q_edited, replace=False).tolist()
        q_or = rng.choice(orig_keys, size=n_q_orig, replace=False).tolist()
        q_all = [(k, True) for k in q_ed] + [(k, False) for k in q_or]
        rng.shuffle(q_all)

        pos = len(seq)
        x[b, :pos] = seq
        for qk, was_ed in q_all:
            if pos + 1 >= seq_len:
                break
            ans = kv[qk]
            x[b, pos] = TOK_QUERY
            x[b, pos + 1] = qk
            y[b, pos + 1] = ans
            if was_ed:
                is_edited[b, pos + 1] = True
                stale_val[b, pos + 1] = old_kv[qk]
            pos += 2

    return (
        torch.from_numpy(x),
        torch.from_numpy(y),
        torch.from_numpy(is_edited),
        torch.from_numpy(stale_val),
    )


@torch.no_grad()
def eval_mqar_edit(
    model: FrontierLM,
    seq_len: int,
    n_pairs: int,
    n_edits: int,
    n_queries: int,
    n_batches: int = 24,
    batch_size: int = 32,
    seed: int = 9999,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot_ok = tot_n = 0
    ed_ok = ed_n = stale_hits = 0
    or_ok = or_n = 0

    for _ in range(n_batches):
        x, y, is_ed, stale = generate_mqar_edit_batch(batch_size, seq_len, n_pairs, n_edits, n_queries, rng)
        logits, _ = model(x)
        preds = logits.argmax(dim=-1)

        mask = y != -100
        tot_ok += int((preds[mask] == y[mask]).sum().item())
        tot_n += int(mask.sum().item())

        ed_mask = mask & is_ed
        ed_ok += int((preds[ed_mask] == y[ed_mask]).sum().item())
        ed_n += int(ed_mask.sum().item())
        stale_hits += int((preds[ed_mask] == stale[ed_mask]).sum().item())

        or_mask = mask & (~is_ed)
        or_ok += int((preds[or_mask] == y[or_mask]).sum().item())
        or_n += int(or_mask.sum().item())

    model.train()
    return {
        "overall_acc": round(100.0 * tot_ok / max(1, tot_n), 2),
        "orig_acc": round(100.0 * or_ok / max(1, or_n), 2),
        "edited_acc": round(100.0 * ed_ok / max(1, ed_n), 2),
        "stale_err": round(100.0 * stale_hits / max(1, ed_n), 2),
    }


def run_mqar_worker(job: dict[str, Any]) -> dict[str, Any]:
    name = job["name"]
    cfg_kwargs = job["cfg_kwargs"]
    steps = job["steps"]
    threads = job["threads"]
    seed = job["seed"]

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)

    model = FrontierLM(FrontierConfig(**cfg_kwargs))
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)

    history = []
    t0 = time.perf_counter()
    eval_every = max(50, steps // 10)
    warmup = 40

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            lr = 4e-3 * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = 4e-4 + 0.5 * (4e-3 - 4e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y, _, _ = generate_mqar_edit_batch(48, seq_len=48, n_pairs=6, n_edits=3, n_queries=6, rng=rng)
        _, loss = model(x, y, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % eval_every == 0 or step == steps:
            m = eval_mqar_edit(model, seq_len=48, n_pairs=6, n_edits=3, n_queries=6, n_batches=16)
            history.append({"step": step, "loss": round(float(loss.item()), 4), **m})

    final_64 = eval_mqar_edit(model, seq_len=48, n_pairs=6, n_edits=3, n_queries=6, n_batches=32, seed=2026)
    extrap_128 = eval_mqar_edit(model, seq_len=96, n_pairs=6, n_edits=3, n_queries=6, n_batches=24, seed=2027)
    return {
        "name": name,
        "params": n_params,
        "seconds": round(time.perf_counter() - t0, 2),
        "eval_64": final_64,
        "extrap_128": extrap_128,
        "history": history,
    }


# ---------------------------------------------------------------------------
# Experiment 2: BPE Subword Language Modeling on Tiny Shakespeare
# ---------------------------------------------------------------------------

def sample_lm_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    ix = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix])
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def eval_lm_loss(model: FrontierLM, val_data: np.ndarray, seq_len: int, n_batches: int = 20, batch_size: int = 16, seed: int = 1234) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = sample_lm_batch(val_data, batch_size, seq_len, rng)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def rep_rate_chars(text: str, n: int = 16) -> float:
    if len(text) <= n:
        return 0.0
    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    return round(100.0 * (1.0 - len(set(grams)) / len(grams)), 2)


def run_bpe_lm_worker(job: dict[str, Any]) -> dict[str, Any]:
    name = job["name"]
    cfg_kwargs = job["cfg_kwargs"]
    data_path = Path(job["data_path"])
    tok_path = Path(job["tok_path"])
    ckpt_dir = Path(job["ckpt_dir"])
    steps = job["steps"]
    batch_size = job["batch_size"]
    seq_len = job["seq_len"]
    lr = job["lr"]
    threads = job["threads"]
    seed = job["seed"]

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)

    tok = BPETokenizer.train_or_load(data_path, tok_path, vocab_size=cfg_kwargs["vocab_size"])
    text = data_path.read_text(encoding="utf-8")
    all_ids = np.array(tok.encode(text), dtype=np.int64)
    chars_per_tok = len(text) / len(all_ids)
    n_train = int(0.9 * len(all_ids))
    train_data, val_data = all_ids[:n_train], all_ids[n_train:]

    model = FrontierLM(FrontierConfig(**cfg_kwargs))
    n_params = count_parameters(model)

    decay_p = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.08}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(seed)
    eval_every = max(50, steps // 10)
    warmup = max(30, steps // 15)
    min_lr = lr * 0.1

    history = []
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()
    tr_sum = 0.0
    tr_cnt = 0

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = sample_lm_batch(train_data, batch_size, seq_len, rng)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tr_sum += float(loss.item())
        tr_cnt += 1

        if step == 1 or step % eval_every == 0 or step == steps:
            vl = eval_lm_loss(model, val_data, seq_len=seq_len, n_batches=20, batch_size=16)
            history.append(
                {
                    "step": step,
                    "train_loss": round(tr_sum / max(1, tr_cnt), 4),
                    "val_loss": round(vl, 4),
                    "val_bpc": round(vl / (chars_per_tok * math.log(2)), 4),
                    "val_ppl": round(math.exp(min(vl, 20.0)), 3),
                }
            )
            tr_sum = 0.0
            tr_cnt = 0
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    extrap: dict[str, float] = {}
    extrap_bpc: dict[str, float] = {}
    for ev_T in [seq_len, seq_len * 2, seq_len * 4]:
        el = eval_lm_loss(model, val_data, seq_len=ev_T, n_batches=16, batch_size=8, seed=777)
        extrap[str(ev_T)] = round(el, 4)
        extrap_bpc[str(ev_T)] = round(el / (chars_per_tok * math.log(2)), 4)

    # Generate samples: (1) Frontier min-p + rep penalty, (2) raw greedy vs penalized greedy
    prompt_ids = torch.tensor([tok.encode(PROMPT_TEXT)], dtype=torch.long)

    torch.manual_seed(2026)
    s_frontier = tok.decode(
        model.generate(
            prompt_ids, max_new_tokens=160, temperature=0.8, min_p=0.05, top_p=0.95,
            repetition_penalty=1.12, presence_penalty=0.25,
        )[0].tolist()
    )
    torch.manual_seed(2026)
    s_greedy_raw = tok.decode(
        model.generate(
            prompt_ids, max_new_tokens=160, temperature=0.0, repetition_penalty=1.0, presence_penalty=0.0
        )[0].tolist()
    )
    torch.manual_seed(2026)
    s_greedy_pen = tok.decode(
        model.generate(
            prompt_ids, max_new_tokens=160, temperature=0.0, repetition_penalty=1.18, presence_penalty=0.35
        )[0].tolist()
    )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    torch.save(
        {
            "name": name,
            "arch": "frontier",
            "model_kwargs": cfg_kwargs,
            "tokenizer_path": str(tok_path),
            "val_loss": best_val,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    ev128 = extrap[str(seq_len)]
    return {
        "name": name,
        "params": n_params,
        "train_seconds": round(train_s, 2),
        "chars_per_tok": round(chars_per_tok, 4),
        "val_loss": ev128,
        "val_bpc": extrap_bpc[str(seq_len)],
        "val_ppl": round(math.exp(min(ev128, 20.0)), 3),
        "extrap_loss": extrap,
        "extrap_bpc": extrap_bpc,
        "rep_greedy_raw": rep_rate_chars(s_greedy_raw[len(PROMPT_TEXT) :]),
        "rep_greedy_pen": rep_rate_chars(s_greedy_pen[len(PROMPT_TEXT) :]),
        "rep_frontier_sample": rep_rate_chars(s_frontier[len(PROMPT_TEXT) :]),
        "sample": s_frontier,
        "history": history,
        "checkpoint": str(ckpt_path),
    }


# ---------------------------------------------------------------------------
# Experiment 3: O(1) vs Hybrid-3:1 vs O(T) Decoding Scaling
# ---------------------------------------------------------------------------

def state_num_floats(st: Any) -> int:
    if st is None:
        return 0
    if isinstance(st, torch.Tensor):
        return st.numel()
    if isinstance(st, dict):
        return sum(state_num_floats(v) for v in st.values())
    if isinstance(st, (list, tuple)):
        return sum(state_num_floats(v) for v in st)
    return 0


@torch.no_grad()
def benchmark_frontier_scaling(vocab_size: int = 512) -> dict[str, list[dict[str, float]]]:
    torch.set_num_threads(4)
    suite = build_frontier_suite(vocab_size=vocab_size, d_model=96, chunk_size=32)
    lengths = [64, 128, 256, 512, 1024, 2048, 4096]
    B = 8
    measure_steps = 16
    results: dict[str, list[dict[str, float]]] = {}

    for name, (_, model) in suite.items():
        model.eval()
        entries = []
        states = None
        tok = torch.ones(B, dtype=torch.long)
        cur_pos = 0
        for target_T in lengths:
            while cur_pos < target_T:
                _, states = model.step(tok, pos=cur_pos, states=states)
                cur_pos += 1
            t0 = time.perf_counter()
            for _ in range(measure_steps):
                _, states = model.step(tok, pos=cur_pos, states=states)
                cur_pos += 1
            dt_ms = (time.perf_counter() - t0) / measure_steps * 1000.0
            mem_kb = (state_num_floats(states) * 4.0 / 1024.0) / B
            entries.append({"context_len": target_T, "ms_per_step": round(dt_ms, 3), "state_kb": round(mem_kb, 2)})
        results[name] = entries
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/tiny_shakespeare.txt")
    parser.add_argument("--mqar-steps", type=int, default=1200)
    parser.add_argument("--lm-steps", type=int, default=900)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--only-mqar", action="store_true", help="Re-run only Experiment 1 (MQAR-Edit) and merge into existing metrics.json.")
    args = parser.parse_args()

    out_dir = Path("results_frontier")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "bpe_512.json"
    BPETokenizer.train_or_load(Path(args.data), tok_path, vocab_size=512)
    out_path = out_dir / "metrics.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    t_all = time.perf_counter()

    # --- Experiment 1: MQAR-Edit ---
    print(f"\n=== Experiment 1: MQAR-Edit Associative Recall & Key Overwrite ({args.mqar_steps} steps) ===")
    mqar_suite = build_frontier_suite(vocab_size=MQAR_VOCAB, d_model=64, chunk_size=16)
    mqar_jobs = [
        dict(name=n, cfg_kwargs=kw, steps=args.mqar_steps, threads=args.threads, seed=42)
        for n, (kw, _) in mqar_suite.items()
    ]
    mqar_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_mqar_worker, j): j["name"] for j in mqar_jobs}
        for fut in as_completed(futs):
            r = fut.result()
            mqar_results[r["name"]] = r
            e64, e128 = r["eval_64"], r["extrap_128"]
            print(
                f"  [MQAR] {r['name']:20s} | acc(48)={e64['overall_acc']:5.1f}% "
                f"(orig={e64['orig_acc']:5.1f}%, edit={e64['edited_acc']:5.1f}%, stale_err={e64['stale_err']:4.1f}%) | "
                f"extrap(96)={e128['overall_acc']:5.1f}% | {r['seconds']:.1f}s",
                flush=True,
            )

    order = list(mqar_suite.keys())
    if args.only_mqar and "bpe_lm" in existing and "scaling" in existing:
        existing["mqar"] = {n: mqar_results[n] for n in order}
        out_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(f"\nUpdated MQAR-Edit results in {out_path} in {time.perf_counter() - t_all:.1f}s!")
        return

    # --- Experiment 2: BPE Subword LM ---
    print(f"\n=== Experiment 2: BPE Subword Language Modeling ({args.lm_steps} steps, vocab=512, T=128) ===")
    lm_suite = build_frontier_suite(vocab_size=512, d_model=96, chunk_size=32)
    lm_jobs = [
        dict(
            name=n,
            cfg_kwargs=kw,
            data_path=args.data,
            tok_path=str(tok_path),
            ckpt_dir=str(out_dir / "checkpoints"),
            steps=args.lm_steps,
            batch_size=24,
            seq_len=128,
            lr=3e-3,
            threads=args.threads,
            seed=42,
        )
        for n, (kw, _) in lm_suite.items()
    ]
    lm_results: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_bpe_lm_worker, j): j["name"] for j in lm_jobs}
        for fut in as_completed(futs):
            r = fut.result()
            lm_results[r["name"]] = r
            print(
                f"  [BPE]  {r['name']:20s} | val={r['val_loss']:.4f} (BPC={r['val_bpc']:.3f}) | "
                f"extrap(256)={r['extrap_loss']['256']:.4f}, extrap(512)={r['extrap_loss']['512']:.4f} | "
                f"rep greedy {r['rep_greedy_raw']:.0f}%->{r['rep_greedy_pen']:.0f}% | {r['train_seconds']:.1f}s",
                flush=True,
            )

    # --- Experiment 3: Scaling Benchmark ---
    print("\n=== Experiment 3: Decoding Scaling (T=64..4096, batch=8) ===")
    scaling = benchmark_frontier_scaling(vocab_size=512)
    for n, arr in scaling.items():
        print(
            f"  [SCAL] {n:20s} | T=64: {arr[0]['ms_per_step']:.2f}ms ({arr[0]['state_kb']:.1f} KB) -> "
            f"T=4096: {arr[-1]['ms_per_step']:.2f}ms ({arr[-1]['state_kb']:.1f} KB)"
        )

    order = list(lm_suite.keys())
    payload = {
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "mqar": {n: mqar_results[n] for n in order},
        "bpe_lm": {n: lm_results[n] for n in order},
        "scaling": {n: scaling[n] for n in order},
    }
    out_path = out_dir / "metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved Frontier v2 results to {out_path} in {payload['total_wall_seconds']:.1f}s!")


if __name__ == "__main__":
    main()
