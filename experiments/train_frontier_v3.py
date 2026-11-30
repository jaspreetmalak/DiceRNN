"""
Frontier v3 Master Benchmark Suite:
  Experiment 1: Algorithmic State Tracking, Memory & Recall (3 Diagnostic Tasks):
    1A. Hard MQAR-Edit (8 bindings + 4 in-place overwrites -> 2x & 3x extrapolation)
    1B. Dihedral Group D_5 State Tracking (Mod-5 Sum + Sign-Flip -> 2x, 4x, 8x length generalization!)
    1C. Long-Context Passkey Needle-in-a-Haystack (4-digit passkey retrieval -> 2x extrapolation)
  Experiment 2: Official WikiText-2 Multi-Document Language Modeling (10.8 MB train / 1.1 MB valid / 1.25 MB test,
                BPE-2048, real <|eos|> article boundaries, ~1.6M active / ~2.55M total MoE params):
    - transformer_gqa_rope     (Modern dense GQA+RoPE+QK-Norm+SwiGLU baseline)
    - deltanet_v2_scalar       (v2 Scalar-decay Gated DeltaNet)
    - kda_deltanet_dense       (v3 Vector-decay KDA DeltaNet, dense SwiGLU)
    - kda_deltanet_moe_mtp     (v3 Frontier Pure RNN: KDA + DeepSeek MoE + MTP t+2)
    - frontier_hybrid_moe_mtp  (v3 Frontier 3:1 Hybrid: 3 KDA + 1 GQA-RoPE + DeepSeek MoE + MTP t+2)
    Evaluates val/test PPL & BPC, 2x/4x extrapolation, MoE load-balance entropy,
    lossless MTP self-speculative acceptance rate, and repetition control.
  Experiment 3: True O(T) Linear Training Scaling (T=128..4096) & Decoding Scaling (T=64..8192).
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

from frontier_v3 import (
    FrontierV3Config,
    FrontierV3LM,
    build_v3_wikitext_suite,
    count_v3_params,
)
from wikitext_data import prepare_wikitext2_arrays


# ---------------------------------------------------------------------------
# Experiment 1A: Hard MQAR-Edit (8 bindings + 4 overwrites -> T=64, 128, 192)
# ---------------------------------------------------------------------------

def gen_hard_mqar(batch_size: int, seq_len: int, n_pairs: int, n_edits: int, n_queries: int, rng: np.random.Generator):
    # vocab=50: keys 1..16, vals 17..32, noise 33..47, query=48, pad=49 (0 reserved for unused eos)
    N_KEYS = 16
    VAL_OFF = 17
    NOISE_OFF = 33
    N_NOISE = 15
    TOK_Q = 48
    TOK_PAD = 49

    x = np.full((batch_size, seq_len), TOK_PAD, dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    is_ed = np.zeros((batch_size, seq_len), dtype=np.bool_)
    stale = np.full((batch_size, seq_len), -1, dtype=np.int64)

    n_q_ed = min(n_edits, n_queries // 2)
    n_q_or = n_queries - n_q_ed

    for b in range(batch_size):
        keys = rng.choice(np.arange(1, 1 + N_KEYS), size=n_pairs, replace=False)
        vals = rng.integers(0, N_KEYS, size=n_pairs) + VAL_OFF
        kv = {int(k): int(v) for k, v in zip(keys, vals)}
        old_kv: dict[int, int] = {}

        edit_keys = rng.choice(keys, size=n_edits, replace=False)
        edits = []
        for ek in edit_keys:
            ek_i = int(ek)
            ov = kv[ek_i]
            nv = int(rng.integers(0, N_KEYS - 1)) + VAL_OFF
            if nv >= ov:
                nv += 1
            old_kv[ek_i] = ov
            edits.append((ek_i, nv))

        q_len = n_queries * 2
        body_budget = seq_len - q_len
        w_toks = (n_pairs + n_edits) * 2
        f_budget = max(0, body_budget - w_toks)
        slots = n_pairs + n_edits + 1
        fc = rng.multinomial(f_budget, np.ones(slots) / slots) if f_budget > 0 else np.zeros(slots, dtype=int)

        seq: list[int] = []
        si = 0
        for k, v in zip(keys, vals):
            seq.extend((rng.integers(0, N_NOISE, size=int(fc[si])) + NOISE_OFF).tolist())
            si += 1
            seq.extend([int(k), int(v)])
        for ek_i, nv in edits:
            seq.extend((rng.integers(0, N_NOISE, size=int(fc[si])) + NOISE_OFF).tolist())
            si += 1
            seq.extend([ek_i, nv])
            kv[ek_i] = nv
        seq.extend((rng.integers(0, N_NOISE, size=int(fc[si])) + NOISE_OFF).tolist())
        seq = seq[:body_budget]
        while len(seq) < body_budget:
            seq.append(int(rng.integers(0, N_NOISE) + NOISE_OFF))

        orig_keys = [int(k) for k in keys if int(k) not in old_kv]
        q_all = [(k, True) for k in rng.choice(list(old_kv.keys()), size=n_q_ed, replace=False).tolist()]
        q_all += [(k, False) for k in rng.choice(orig_keys, size=n_q_or, replace=False).tolist()]
        rng.shuffle(q_all)

        pos = len(seq)
        x[b, :pos] = seq
        for qk, was_ed in q_all:
            if pos + 1 >= seq_len:
                break
            x[b, pos] = TOK_Q
            x[b, pos + 1] = qk
            y[b, pos + 1] = kv[qk]
            if was_ed:
                is_ed[b, pos + 1] = True
                stale[b, pos + 1] = old_kv[qk]
            pos += 2

    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(is_ed), torch.from_numpy(stale)


@torch.no_grad()
def eval_hard_mqar(model: FrontierV3LM, seq_len: int, n_batches: int = 24, seed: int = 1001) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tot_ok = tot_n = ed_ok = ed_n = st_err = 0
    for _ in range(n_batches):
        x, y, is_ed, stale = gen_hard_mqar(32, seq_len, n_pairs=8, n_edits=4, n_queries=8, rng=rng)
        lg, _ = model(x, isolate_docs=False)
        preds = lg.argmax(dim=-1)
        m = y != -100
        tot_ok += int((preds[m] == y[m]).sum().item())
        tot_n += int(m.sum().item())
        em = m & is_ed
        ed_ok += int((preds[em] == y[em]).sum().item())
        ed_n += int(em.sum().item())
        st_err += int((preds[em] == stale[em]).sum().item())
    model.train()
    return {
        "overall": round(100.0 * tot_ok / max(1, tot_n), 2),
        "edited": round(100.0 * ed_ok / max(1, ed_n), 2),
        "stale_err": round(100.0 * st_err / max(1, ed_n), 2),
    }


# ---------------------------------------------------------------------------
# Experiment 1B: Dihedral Group D_5 State Tracking (Mod-5 Sum + Sign-Flip)
# ---------------------------------------------------------------------------

def gen_d5_state_tracking(batch_size: int, seq_len: int, rng: np.random.Generator):
    """
    Non-Abelian Dihedral group D_5 state tracking (Chomsky NC^1 benchmark!):
      - Tokens 1..5 represent operations: +0, +1, +2, +3, +4 (mod 5)
      - Token 6 represents FLIP: state -> (-state) % 5  (non-commutative reflection!)
      - Target at every step t is the exact group state in {1..5} representing {0..4}.
    """
    ops = rng.integers(1, 7, size=(batch_size, seq_len), dtype=np.int64)  # 1..6
    y = np.zeros((batch_size, seq_len), dtype=np.int64)
    st = np.zeros(batch_size, dtype=np.int64)
    for t in range(seq_len):
        op = ops[:, t]
        is_flip = op == 6
        st = np.where(is_flip, (-st) % 5, (st + (op - 1)) % 5)
        y[:, t] = st + 1  # labels in 1..5
    return torch.from_numpy(ops), torch.from_numpy(y)


@torch.no_grad()
def eval_d5(model: FrontierV3LM, seq_len: int, n_batches: int = 20, seed: int = 2002) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    ok = tot = 0
    for _ in range(n_batches):
        x, y = gen_d5_state_tracking(32, seq_len, rng)
        lg, _ = model(x, isolate_docs=False)
        preds = lg.argmax(dim=-1)
        # Measure accuracy on the final quarter of the sequence (true long-horizon tracking!)
        tail = max(1, seq_len // 4)
        ok += int((preds[:, -tail:] == y[:, -tail:]).sum().item())
        tot += int(preds[:, -tail:].numel())
    model.train()
    return round(100.0 * ok / max(1, tot), 2)


# ---------------------------------------------------------------------------
# Experiment 1C: Long-Context Verbatim Passkey Retrieval (Needle-in-a-Haystack)
# ---------------------------------------------------------------------------

def gen_passkey_batch(batch_size: int, seq_len: int, key_len: int, rng: np.random.Generator):
    """
    Hide a random `key_len`-digit passkey [TOK_MARK, d1, d2, d3, d4] at a random position
    inside a haystack of filler tokens, then retrieve it verbatim at the end:
      ..., TOK_RET, d1, d2, d3 -> targets d1, d2, d3, d4 (autoregressive exact copy!).
    Vocab=40: digits 1..10, noise 11..36, TOK_MARK=37, TOK_RET=38, PAD=39.
    """
    TOK_MARK = 37
    TOK_RET = 38
    x = rng.integers(11, 37, size=(batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)

    q_start = seq_len - key_len - 1
    max_insert = q_start - key_len - 2
    for b in range(batch_size):
        digits = rng.integers(1, 11, size=key_len)
        ins = int(rng.integers(1, max(2, max_insert)))
        x[b, ins] = TOK_MARK
        x[b, ins + 1 : ins + 1 + key_len] = digits
        # Autoregressive retrieval prompt at tail:
        # x[q_start] = TOK_RET -> y[q_start] = d0
        # x[q_start+1] = d0    -> y[q_start+1] = d1 ...
        x[b, q_start] = TOK_RET
        x[b, q_start + 1 : q_start + key_len] = digits[:-1]
        y[b, q_start : q_start + key_len] = digits

    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def eval_passkey(model: FrontierV3LM, seq_len: int, key_len: int = 4, n_batches: int = 24, seed: int = 3003) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    tok_ok = tok_n = exact_ok = exact_n = 0
    for _ in range(n_batches):
        x, y = gen_passkey_batch(32, seq_len, key_len, rng)
        lg, _ = model(x, isolate_docs=False)
        preds = lg.argmax(dim=-1)
        m = y != -100
        tok_ok += int((preds[m] == y[m]).sum().item())
        tok_n += int(m.sum().item())
        # Exact all-4-digits match per sequence
        for b in range(x.size(0)):
            bm = m[b]
            exact_ok += int(torch.equal(preds[b, bm], y[b, bm]))
            exact_n += 1
    model.train()
    return {
        "digit_acc": round(100.0 * tok_ok / max(1, tok_n), 2),
        "exact_match": round(100.0 * exact_ok / max(1, exact_n), 2),
    }


def make_algo_model(kind: str, vocab_size: int) -> FrontierV3LM:
    block_map = {
        "transformer_gqa_rope": ("gqa_rope", "gqa_rope", "gqa_rope", "gqa_rope"),
        "deltanet_v2_scalar": ("deltanet_scalar", "deltanet_scalar", "deltanet_scalar", "deltanet_scalar"),
        "kda_deltanet": ("kda", "kda", "kda", "kda"),
        "frontier_hybrid_3_1": ("kda", "kda", "gqa_rope", "kda"),
    }
    cfg = FrontierV3Config(
        vocab_size=vocab_size,
        d_model=64,
        n_heads=4,
        n_kv_heads=1,
        block_types=block_map[kind],
        chunk_size=16,
        use_moe=False,
        d_ff_dense=128,
        use_mtp=False,
        dropout=0.0,
    )
    return FrontierV3LM(cfg)


def run_algo_worker(job: dict[str, Any]) -> dict[str, Any]:
    task = job["task"]
    kind = job["kind"]
    steps = job["steps"]
    threads = job["threads"]
    seed = job["seed"]

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    vocab_map = {"mqar": 50, "d5": 10, "passkey": 40}
    model = make_algo_model(kind, vocab_map[task])
    lr_max = 4e-3 if task != "d5" else 5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = 40
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        lr = lr_max * step / warmup if step <= warmup else (lr_max * 0.1 + 0.5 * lr_max * 0.9 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = lr

        if task == "mqar":
            x, y, _, _ = gen_hard_mqar(48, seq_len=64, n_pairs=8, n_edits=4, n_queries=8, rng=rng)
        elif task == "d5":
            x, y = gen_d5_state_tracking(48, seq_len=32, rng=rng)
        else:
            x, y = gen_passkey_batch(48, seq_len=96, key_len=4, rng=rng)

        _, loss = model(x, y, ignore_index=-100, isolate_docs=False)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    dt = round(time.perf_counter() - t0, 2)
    if task == "mqar":
        metrics = {
            "T64": eval_hard_mqar(model, 64),
            "T128": eval_hard_mqar(model, 128),
            "T192": eval_hard_mqar(model, 192),
        }
    elif task == "d5":
        metrics = {
            "T32": eval_d5(model, 32),
            "T64": eval_d5(model, 64),
            "T128": eval_d5(model, 128),
            "T256": eval_d5(model, 256),
        }
    else:
        metrics = {
            "T96": eval_passkey(model, 96),
            "T192": eval_passkey(model, 192),
        }
    return {"task": task, "kind": kind, "seconds": dt, "metrics": metrics}


# ---------------------------------------------------------------------------
# Experiment 2: Official WikiText-2 Multi-Document Language Modeling
# ---------------------------------------------------------------------------

WIKI_PROMPT = "= Architecture =\nThe building was constructed in 1912 and became"


def sample_wiki_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    ix = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix])
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def eval_wiki_loss(model: FrontierV3LM, data: np.ndarray, seq_len: int, n_batches: int = 24, batch_size: int = 16, seed: int = 4242) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = sample_wiki_batch(data, batch_size, seq_len, rng)
        _, loss = model(x, y, isolate_docs=True)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def rep_rate(text: str, n: int = 18) -> float:
    if len(text) <= n:
        return 0.0
    g = [text[i : i + n] for i in range(len(text) - n + 1)]
    return round(100.0 * (1.0 - len(set(g)) / len(g)), 2)


def run_wiki_worker(job: dict[str, Any]) -> dict[str, Any]:
    name = job["name"]
    cfg_kwargs = job["cfg_kwargs"]
    steps = job["steps"]
    batch_size = job["batch_size"]
    seq_len = job["seq_len"]
    lr = job["lr"]
    threads = job["threads"]
    seed = job["seed"]
    ckpt_dir = Path(job["ckpt_dir"])

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)

    tok, arrays, meta = prepare_wikitext2_arrays(vocab_size=cfg_kwargs["vocab_size"])
    train_data, valid_data, test_data = arrays["train"], arrays["valid"], arrays["test"]
    cpt = meta["valid_chars_per_tok"]

    model = FrontierV3LM(FrontierV3Config(**cfg_kwargs))
    p_counts = count_v3_params(model)

    decay_p = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(seed)
    eval_every = max(50, steps // 10)
    warmup = max(40, steps // 15)
    min_lr = lr * 0.1

    history = []
    best_val = float("inf")
    best_state = None
    tr_sum = 0.0
    tr_cnt = 0
    t0 = time.perf_counter()

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        x, y = sample_wiki_batch(train_data, batch_size, seq_len, rng)
        _, loss = model(x, y, isolate_docs=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tr_sum += float(loss.item())
        tr_cnt += 1

        if step == 1 or step % eval_every == 0 or step == steps:
            vl = eval_wiki_loss(model, valid_data, seq_len=seq_len, n_batches=20, batch_size=16)
            history.append(
                {
                    "step": step,
                    "train_loss": round(tr_sum / max(1, tr_cnt), 4),
                    "val_loss": round(vl, 4),
                    "val_bpc": round(vl / (cpt * math.log(2)), 4),
                    "val_ppl": round(math.exp(min(vl, 20.0)), 2),
                    "moe_entropy": model.moe_entropy(),
                }
            )
            tr_sum = 0.0
            tr_cnt = 0
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_s = round(time.perf_counter() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate on official valid (T=128, 256, 512) and held-out test (T=128)
    extrap_loss: dict[str, float] = {}
    extrap_bpc: dict[str, float] = {}
    for ev_T in [seq_len, seq_len * 2, seq_len * 4]:
        el = eval_wiki_loss(model, valid_data, seq_len=ev_T, n_batches=16, batch_size=8, seed=888)
        extrap_loss[str(ev_T)] = round(el, 4)
        extrap_bpc[str(ev_T)] = round(el / (cpt * math.log(2)), 4)

    test_loss = eval_wiki_loss(model, test_data, seq_len=seq_len, n_batches=24, batch_size=16, seed=999)
    test_bpc = round(test_loss / (meta["test_chars_per_tok"] * math.log(2)), 4)

    # Samples & repetition audit
    prompt_ids = torch.tensor([tok.encode(WIKI_PROMPT)], dtype=torch.long)
    torch.manual_seed(2026)
    s_front = tok.decode(
        model.generate(
            prompt_ids, max_new_tokens=140, temperature=0.8, min_p=0.05, top_p=0.95,
            repetition_penalty=1.12, presence_penalty=0.25,
        )[0].tolist()
    )
    torch.manual_seed(2026)
    s_g_raw = tok.decode(
        model.generate(prompt_ids, max_new_tokens=140, temperature=0.0, repetition_penalty=1.0, presence_penalty=0.0)[0].tolist()
    )
    torch.manual_seed(2026)
    s_g_pen = tok.decode(
        model.generate(prompt_ids, max_new_tokens=140, temperature=0.0, repetition_penalty=1.18, presence_penalty=0.35)[0].tolist()
    )

    # MTP Self-Speculative Decoding acceptance benchmark (averaged over 4 real WikiText validation prompts!)
    mtp_stats = None
    if model.mtp_head is not None:
        acc_rates = []
        tok_per_step = []
        for p_i in range(4):
            seg = valid_data[p_i * 300 : p_i * 300 + 24]
            pid = torch.tensor([seg.tolist()], dtype=torch.long)
            g_std = model.generate(pid, max_new_tokens=48, temperature=0.0, repetition_penalty=1.0, presence_penalty=0.0)
            g_spec, st = model.generate_speculative_greedy(pid, max_new_tokens=48)
            assert torch.equal(g_std, g_spec), f"MTP speculative mismatch on {name}!"
            acc_rates.append(st["acceptance_rate_pct"])
            tok_per_step.append(st["expected_tokens_per_verify_step"])
        mtp_stats = {
            "acceptance_rate_pct": round(float(np.mean(acc_rates)), 2),
            "tokens_per_verify_step": round(float(np.mean(tok_per_step)), 3),
            "bit_exact_verified": True,
        }

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    torch.save(
        {
            "name": name,
            "arch": "frontier_v3",
            "model_kwargs": cfg_kwargs,
            "tokenizer_path": str(Path("results_v3") / f"bpe_wiki_{cfg_kwargs['vocab_size']}.json"),
            "val_loss": extrap_loss[str(seq_len)],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    v128 = extrap_loss[str(seq_len)]
    return {
        "name": name,
        "params": p_counts,
        "train_seconds": train_s,
        "val_loss": v128,
        "val_bpc": extrap_bpc[str(seq_len)],
        "val_ppl": round(math.exp(min(v128, 20.0)), 2),
        "test_loss": round(test_loss, 4),
        "test_bpc": test_bpc,
        "test_ppl": round(math.exp(min(test_loss, 20.0)), 2),
        "extrap_loss": extrap_loss,
        "extrap_bpc": extrap_bpc,
        "moe_entropy": model.moe_entropy(),
        "mtp_speculative": mtp_stats,
        "rep_greedy_raw": rep_rate(s_g_raw[len(WIKI_PROMPT) :]),
        "rep_greedy_pen": rep_rate(s_g_pen[len(WIKI_PROMPT) :]),
        "rep_frontier_sample": rep_rate(s_front[len(WIKI_PROMPT) :]),
        "sample": s_front,
        "history": history,
        "checkpoint": str(ckpt_path),
    }


# ---------------------------------------------------------------------------
# Experiment 3: O(T) Linear Training Scaling & O(1)/Hybrid Decoding Scaling
# ---------------------------------------------------------------------------

def state_floats(st: Any) -> int:
    if st is None:
        return 0
    if isinstance(st, torch.Tensor):
        return st.numel() if st.is_floating_point() else 0
    if isinstance(st, dict):
        return sum(state_floats(v) for v in st.values())
    if isinstance(st, (list, tuple)):
        return sum(state_floats(v) for v in st)
    return 0


def benchmark_v3_scaling(vocab_size: int = 2048) -> dict[str, Any]:
    torch.set_num_threads(4)
    suite = build_v3_wikitext_suite(vocab_size=vocab_size, d_model=160, eos_id=0)
    models_to_bench = ["kda_deltanet_moe_mtp", "frontier_hybrid_moe_mtp", "transformer_gqa_rope"]

    # 3A. Training Forward+Backward Scaling across T = 128..4096 (B=1)
    train_lengths = [128, 256, 512, 1024, 2048, 4096]
    train_scaling: dict[str, list[dict[str, float]]] = {}
    for name in models_to_bench:
        _, m = suite[name]
        m.train()
        rows = []
        for T in train_lengths:
            x = torch.randint(1, vocab_size, (1, T))
            y = torch.randint(1, vocab_size, (1, T))
            # warmup
            _, l = m(x, y, isolate_docs=False)
            l.backward()
            m.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            iters = 2 if T >= 2048 else 3
            for _ in range(iters):
                _, l = m(x, y, isolate_docs=False)
                l.backward()
                m.zero_grad(set_to_none=True)
            dt_ms = (time.perf_counter() - t0) / iters * 1000.0
            rows.append({"seq_len": T, "ms_per_step": round(dt_ms, 2), "us_per_token": round(dt_ms * 1000.0 / T, 2)})
        train_scaling[name] = rows

    # 3B. Autoregressive Decoding Scaling across T = 64..8192 (B=4)
    dec_lengths = [64, 256, 1024, 2048, 4096, 8192]
    B = 4
    dec_scaling: dict[str, list[dict[str, float]]] = {}
    with torch.no_grad():
        for name in models_to_bench:
            _, m = suite[name]
            m.eval()
            rows = []
            st = None
            tok = torch.ones(B, dtype=torch.long)
            cur = 0
            for target_T in dec_lengths:
                while cur < target_T:
                    _, st = m.step(tok, pos=cur, states=st, isolate_docs=False)
                    cur += 1
                t0 = time.perf_counter()
                n_m = 12
                for _ in range(n_m):
                    _, st = m.step(tok, pos=cur, states=st, isolate_docs=False)
                    cur += 1
                dt_ms = (time.perf_counter() - t0) / n_m * 1000.0
                mem_kb = (state_floats(st) * 4.0 / 1024.0) / B
                rows.append({"context_len": target_T, "ms_per_step": round(dt_ms, 3), "state_kb": round(mem_kb, 2)})
            dec_scaling[name] = rows

    return {"train_scaling": train_scaling, "decode_scaling": dec_scaling}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki-steps", type=int, default=1400)
    parser.add_argument("--wiki-batch", type=int, default=16)
    parser.add_argument("--wiki-seq", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-algo", action="store_true")
    parser.add_argument("--skip-wiki", action="store_true")
    parser.add_argument("--skip-scaling", action="store_true")
    args = parser.parse_args()

    out_dir = Path("results_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    t_all = time.perf_counter()

    # Prepare WikiText-2 BPE-2048 dataset upfront
    tok, _, wiki_meta = prepare_wikitext2_arrays(vocab_size=2048)
    payload["wiki_meta"] = wiki_meta
    print(
        f"WikiText-2 BPE-2048 ready: train={int(wiki_meta['train_tokens']):,} tok "
        f"({int(wiki_meta['train_articles'])} articles, {wiki_meta['train_chars_per_tok']:.2f} chars/tok), "
        f"valid={int(wiki_meta['valid_tokens']):,} tok, test={int(wiki_meta['test_tokens']):,} tok"
    )

    # --- Experiment 1: 3-Task Algorithmic Suite ---
    if not args.skip_algo:
        print("\n=== Experiment 1: Algorithmic State Tracking, Overwrite & Passkey Suite ===")
        algo_kinds = ["transformer_gqa_rope", "deltanet_v2_scalar", "kda_deltanet", "frontier_hybrid_3_1"]
        algo_jobs = []
        for task, steps in [("mqar", 1200), ("d5", 800), ("passkey", 800)]:
            for kind in algo_kinds:
                algo_jobs.append(dict(task=task, kind=kind, steps=steps, threads=args.threads, seed=42))

        algo_res: dict[str, dict[str, Any]] = {"mqar": {}, "d5": {}, "passkey": {}}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_algo_worker, j): (j["task"], j["kind"]) for j in algo_jobs}
            for fut in as_completed(futs):
                r = fut.result()
                algo_res[r["task"]][r["kind"]] = r
                print(f"  [ALGO:{r['task']:7s}] {r['kind']:22s} | {r['metrics']} | {r['seconds']:.1f}s", flush=True)
        payload["algo"] = {t: {k: algo_res[t][k] for k in algo_kinds} for t in ["mqar", "d5", "passkey"]}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # --- Experiment 2: Official WikiText-2 BPE-2048 LM ---
    if not args.skip_wiki:
        print(f"\n=== Experiment 2: Official WikiText-2 Multi-Document LM ({args.wiki_steps} steps, B={args.wiki_batch}, T={args.wiki_seq}) ===")
        wiki_suite = build_v3_wikitext_suite(vocab_size=2048, d_model=160, eos_id=0)
        wiki_jobs = [
            dict(
                name=n,
                cfg_kwargs=kw,
                steps=args.wiki_steps,
                batch_size=args.wiki_batch,
                seq_len=args.wiki_seq,
                lr=2.5e-3,
                threads=args.threads,
                seed=42,
                ckpt_dir=str(out_dir / "checkpoints"),
            )
            for n, (kw, _) in wiki_suite.items()
        ]
        wiki_res: dict[str, Any] = {}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_wiki_worker, j): j["name"] for j in wiki_jobs}
            for fut in as_completed(futs):
                r = fut.result()
                wiki_res[r["name"]] = r
                mtp_s = f" | MTP_acc={r['mtp_speculative']['acceptance_rate_pct']:.1f}%" if r["mtp_speculative"] else ""
                moe_s = f" | MoE_ent={r['moe_entropy']:.3f}" if r["moe_entropy"] is not None else ""
                print(
                    f"  [WIKI] {r['name']:24s} | val_PPL={r['val_ppl']:6.2f} (BPC={r['val_bpc']:.3f}) | "
                    f"test_PPL={r['test_ppl']:6.2f} | extrap512={r['extrap_loss']['512']:.3f}{moe_s}{mtp_s} | {r['train_seconds']:.1f}s",
                    flush=True,
                )
        payload["wiki"] = {n: wiki_res[n] for n in wiki_suite.keys()}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # --- Experiment 3: O(T) Train & O(1)/Hybrid Decode Scaling ---
    if not args.skip_scaling:
        print("\n=== Experiment 3: O(T) Linear Training (T=128..4096) & Decoding Scaling (T=64..8192) ===")
        scaling = benchmark_v3_scaling(vocab_size=2048)
        for n, rows in scaling["train_scaling"].items():
            print(
                f"  [TRAIN] {n:24s} | T=128: {rows[0]['ms_per_step']:6.1f}ms ({rows[0]['us_per_token']:.0f}us/tok) -> "
                f"T=4096: {rows[-1]['ms_per_step']:7.1f}ms ({rows[-1]['us_per_token']:.0f}us/tok)"
            )
        for n, rows in scaling["decode_scaling"].items():
            print(
                f"  [DECOD] {n:24s} | T=64: {rows[0]['ms_per_step']:5.2f}ms ({rows[0]['state_kb']:6.1f} KB) -> "
                f"T=8192: {rows[-1]['ms_per_step']:6.2f}ms ({rows[-1]['state_kb']:7.1f} KB)"
            )
        payload["scaling"] = scaling
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    payload["total_wall_seconds"] = round(time.perf_counter() - t_all, 2)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete Frontier v3 benchmark suite to {out_path} in {payload['total_wall_seconds']:.1f}s!")


if __name__ == "__main__":
    main()
