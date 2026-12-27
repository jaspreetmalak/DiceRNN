"""
Dice-Zero Immutable Pure-RNN R&D Ablation & MQAR Harness (0.00 CU Local RX 9060 XT).

Enforces AGENTS.md R&D discipline:
  Every architecture / kernel / optimizer / curriculum hypothesis is judged on the
  EXACT SAME immutable cached training shard & held-out 5-domain validation shards:
    1. 5-Domain Held-Out Val NLL & PPL (FineWeb-Edu, Cosmopedia, FineMath, OpenCoder, Pre-AI Code)
    2. True Design-A Loop Scaling (R=1 -> R=2 -> R=3 -> R=4, tracking R2->R3 collapse!)
    3. MQAR (Multi-Query Associative Recall) exact retrieval accuracy (kv=32 and kv=64!)
    4. Real GPU tok/s, peak VRAM, nan_skips, and bit-exact `forward == step` parity!

Zero Colab Compute Units spent; all shards cached under D:/DiceZero/rnd_cache/.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training_zero.data_stream import (
    DOMAIN_REPOS,
    STAGE_MIX,
    MultiDomainPrefetchLoader,
    build_or_load_val_shards,
)
from training_zero.gendelta_ops import _is_native_bf16, resolve_backend
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.optim import HybridMuonAdamW, chunked_ce_zloss, wsd_lr


# ---------------------------------------------------------------------------
# 1. Immutable Cached Training Shard Builder (exact same tokens for every run)
# ---------------------------------------------------------------------------

def build_or_load_rnd_train_shard(
    tok_json: str | Path,
    cache_dir: str | Path,
    stage: str = "foundation",
    n_tokens: int = 16_777_216,
    seed: int = 2026,
) -> np.ndarray:
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    p = cdir / f"rnd_train_{stage}_{n_tokens // 1_000_000}m_s{seed}.npy"
    if p.exists():
        arr = np.load(p)
        if len(arr) >= n_tokens:
            return arr[:n_tokens]

    print(f"[RND Cache] Building immutable {n_tokens/1e6:.2f}M-tok train shard (stage={stage}) -> {p} ...", flush=True)
    t0 = time.perf_counter()
    # Build directly via MultiDomainPrefetchLoader (disjoint from val_shards[-1]!)
    chunk_tok = 4_000_000
    parts: list[np.ndarray] = []
    got = 0
    loader = MultiDomainPrefetchLoader(
        tokenizer_json=tok_json,
        stage=stage,
        batch_size=8,
        seq_len=1024,
        eos_id=0,
        seed=seed,
        shard_tokens=chunk_tok,
        async_prefetch=False,
    )
    try:
        while got < n_tokens:
            loader._build_next_shard()
            sh = loader._cur_shard
            assert sh is not None
            flat = sh.reshape(-1).astype(np.uint16, copy=True)
            parts.append(flat)
            got += len(flat)
            print(f"[RND Cache]   collected {got/1e6:.2f}M / {n_tokens/1e6:.2f}M tokens ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        loader.close()

    arr = np.concatenate(parts)[:n_tokens].astype(np.uint16, copy=False)
    tmp = p.with_suffix(".npy.tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, p)
    print(f"[RND Cache] Saved {p} ({arr.nbytes/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!", flush=True)
    return arr


# ---------------------------------------------------------------------------
# 2. Exact 5-Domain Val Eval + R=1..4 Loop Scaling
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_5dom(
    model: DiceZeroModel,
    val_shards: dict[str, np.ndarray],
    seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_loops: int = 3,
    batches_per_domain: int = 8,
    batch_size: int = 4,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    all_nlls: list[float] = []
    stride = batch_size * (seq_len + 1)

    for dom, arr in val_shards.items():
        tot_nll = 0.0
        cnt = 0
        for b_idx in range(batches_per_domain):
            off = b_idx * stride
            if off + stride > len(arr):
                break
            chunk = arr[off : off + stride].astype(np.int64).reshape(batch_size, seq_len + 1)
            x = torch.from_numpy(chunk[:, :-1]).to(device)
            y = torch.from_numpy(chunk[:, 1:]).to(device)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                h, _ = model.forward_hidden(x, isolate_docs=True, num_loops=num_loops, return_inter_hidden=False)
                _, raw_ce = chunked_ce_zloss(h, model.lm_head_weight(), y, chunk_tokens=2048, z_loss_weight=0.0)
            tot_nll += float(raw_ce.item())
            cnt += 1
        mean_nll = tot_nll / max(1, cnt)
        results[f"{dom}_nll"] = round(mean_nll, 4)
        results[dom] = round(math.exp(min(20.0, mean_nll)), 3)
        all_nlls.append(mean_nll)

    avg_nll = float(np.mean(all_nlls)) if all_nlls else 20.0
    results["avg_nll"] = round(avg_nll, 4)
    results["avg_ppl"] = round(math.exp(min(20.0, avg_nll)), 3)
    model.train()
    return results


@torch.no_grad()
def evaluate_loop_scaling(
    model: DiceZeroModel,
    val_shards: dict[str, np.ndarray],
    seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    batches_per_domain: int = 6,
    batch_size: int = 4,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in (1, 2, 3, 4):
        res = evaluate_5dom(
            model, val_shards, seq_len, device, amp_dtype,
            num_loops=r, batches_per_domain=batches_per_domain, batch_size=batch_size,
        )
        out[f"R{r}_nll"] = res["avg_nll"]
        out[f"R{r}_ppl"] = res["avg_ppl"]
    out["gain_R1_R2_ppl"] = round(out["R1_ppl"] - out["R2_ppl"], 3)
    out["gain_R2_R3_ppl"] = round(out["R2_ppl"] - out["R3_ppl"], 3)
    out["gain_R1_R3_ppl"] = round(out["R1_ppl"] - out["R3_ppl"], 3)
    out["gain_R1_R3_nll"] = round(out["R1_nll"] - out["R3_nll"], 4)
    return out


# ---------------------------------------------------------------------------
# 3. Bit-Exact `forward == step` Parity Gate (R=1..4, incl. EOS resets!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def check_forward_step_parity(cfg: DiceZeroConfig) -> dict[str, Any]:
    """Verify bit-exact parity between parallel forward() and O(1) recurrent step() on CPU FP32."""
    p_cfg = DiceZeroConfig(**cfg.to_dict())
    p_cfg.vocab_size = 256
    p_cfg.d_model = min(cfg.d_model, 256)
    dh = cfg.d_model // cfg.n_heads
    if p_cfg.d_model % dh != 0:
        p_cfg.d_model = dh * 2
    p_cfg.n_heads = p_cfg.d_model // dh
    p_cfg.n_layers = min(cfg.n_layers, 6)
    p_cfg.loop_prelude_layers = 1
    p_cfg.loop_coda_layers = 1
    p_cfg.d_ff = min(cfg.d_ff, 256)
    p_cfg.moe_shared_d_ff = min(cfg.moe_shared_d_ff, 128)
    p_cfg.moe_routed_d_ff = min(cfg.moe_routed_d_ff, 64)
    p_cfg.moe_num_experts = min(cfg.moe_num_experts, 4) if cfg.moe_num_experts >= 2 else 0
    p_cfg.kernel_backend = "ref_fp32"
    p_cfg.grad_checkpointing = False

    torch.manual_seed(777)
    m = DiceZeroModel(p_cfg).eval()
    B, T = 2, 20
    x = torch.randint(1, 256, (B, T))
    x[0, 6] = p_cfg.eos_id
    x[0, 7] = p_cfg.eos_id
    x[1, 13] = p_cfg.eos_id

    max_diffs: dict[str, float] = {}
    loops_to_check = (1, 2, 3, 4) if m.is_looped else (1,)
    for r in loops_to_check:
        logits_par = m.forward(x, isolate_docs=True, num_loops=r)
        st = m.init_state(B, x.device, num_loops=r)
        step_outs = [m.step(x[:, t], st, isolate_docs=True, num_loops=r) for t in range(T)]
        logits_rec = torch.stack(step_outs, dim=1)
        diff = float((logits_par - logits_rec).abs().max().item())
        max_diffs[f"R{r}"] = diff
    worst = max(max_diffs.values())
    return {"pass": worst < 1e-4, "worst_max_abs": worst, "per_loop": max_diffs}


# ---------------------------------------------------------------------------
# 4. MQAR (Multi-Query Associative Recall) Exact Memory Diagnostic
# ---------------------------------------------------------------------------

def _make_mqar_batch(
    batch_size: int,
    kv_pairs: int,
    seq_len: int,
    vocab_size: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Standard Zoology MQAR:
      Prefix:  [k_1, v_1, k_2, v_2, ..., k_P, v_P]  (keys in [1..K_max], vals in [K_max+1..vocab-1])
      Body:    filler / noise tokens interleaved with query keys k_i -> target = v_i
    Targets are -100 everywhere EXCEPT immediately after each query key k_i!
    """
    k_lo, k_hi = 4, vocab_size // 2
    v_lo, v_hi = vocab_size // 2, vocab_size
    pad_tok = 3
    n_queries = min(kv_pairs, max(8, (seq_len - 2 * kv_pairs) // 4))

    inp = np.full((batch_size, seq_len), pad_tok, dtype=np.int64)
    tgt = np.full((batch_size, seq_len), -100, dtype=np.int64)

    for b in range(batch_size):
        keys = rng.choice(np.arange(k_lo, k_hi), size=kv_pairs, replace=False)
        vals = rng.integers(v_lo, v_hi, size=kv_pairs)
        for i in range(kv_pairs):
            inp[b, 2 * i] = keys[i]
            inp[b, 2 * i + 1] = vals[i]

        # Place queries randomly in the remainder [2*kv_pairs .. seq_len-2]
        q_order = rng.permutation(kv_pairs)[:n_queries]
        avail_slots = np.arange(2 * kv_pairs, seq_len - 1, 2)
        q_pos = np.sort(rng.choice(avail_slots, size=min(len(q_order), len(avail_slots)), replace=False))
        for qi, pos in zip(q_order, q_pos):
            inp[b, pos] = keys[qi]
            tgt[b, pos] = vals[qi]
            inp[b, pos + 1] = vals[qi]

    return torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device)


def run_mqar_benchmark(
    base_cfg: DiceZeroConfig,
    device: torch.device,
    amp_dtype: torch.dtype,
    kv_pairs: int = 32,
    seq_len: int = 256,
    steps: int = 600,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    seed: int = 123,
    vocab_size: int = 256,
    mq_d: int = 256,
) -> dict[str, float]:
    """Fast, parameter-matched MQAR probe (identical d_model across Dh=64 vs Dh=128!) testing associative recall."""
    dh = base_cfg.d_model // base_cfg.n_heads
    mq_d = max(mq_d, dh * 2)  # Fixed d_model=256: Dh=64 -> H=4 (16K state), Dh=128 -> H=2 (32K state, SAME params!)
    mq_cfg = DiceZeroConfig(**base_cfg.to_dict())
    mq_cfg.vocab_size = vocab_size
    mq_cfg.d_model = mq_d
    mq_cfg.n_heads = mq_d // dh
    mq_cfg.n_layers = 4
    mq_cfg.loop_iters = base_cfg.loop_iters
    mq_cfg.loop_prelude_layers = 1
    mq_cfg.loop_coda_layers = 1
    mq_cfg.moe_num_experts = 0
    mq_cfg.d_ff = mq_d * 2
    mq_cfg.use_mtp = False
    mq_cfg.grad_checkpointing = False
    mq_cfg.kernel_backend = "cuda_sram" if device.type == "cuda" else "ref_fp32"

    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed + 99999)

    model = DiceZeroModel(mq_cfg).to(device)
    opt = HybridMuonAdamW(model.named_parameters(), lr=lr, muon_lr_mult=3.0, weight_decay=0.01, muon_mup_scale=True)

    model.train()
    r_choices = [1, 2, 3] if model.is_looped else [1]
    py_rng = random.Random(seed)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        # Cosine LR with 25-step warmup
        if step <= 25:
            cur_lr = lr * (step / 25.0)
        else:
            prog = (step - 25) / max(1, steps - 25)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(cur_lr)

        x, y = _make_mqar_batch(batch_size, kv_pairs, seq_len, mq_cfg.vocab_size, np_rng, device)
        opt.zero_grad(set_to_none=True)
        R = py_rng.choice(r_choices)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(x, isolate_docs=False, num_loops=R)
            loss = F.cross_entropy(logits.view(-1, mq_cfg.vocab_size), y.view(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    eval_res: dict[str, float] = {
        "mqar_wall_s": round(time.perf_counter() - t0, 1),
        "mqar_d": mq_d,
        "mqar_dh": dh,
        "mqar_h": mq_cfg.n_heads,
    }
    # Fixed held-out eval batches (identical across all ablations!)
    eval_batches = [_make_mqar_batch(32, kv_pairs, seq_len, mq_cfg.vocab_size, eval_rng, device) for _ in range(8)]
    with torch.no_grad():
        for r in ((1, 2, 3) if model.is_looped else (1,)):
            corr = 0
            tot = 0
            tot_loss = 0.0
            for x, y in eval_batches:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(x, isolate_docs=False, num_loops=r)
                    tot_loss += float(F.cross_entropy(logits.view(-1, mq_cfg.vocab_size), y.view(-1), ignore_index=-100).item())
                preds = logits.argmax(dim=-1)
                mask = y != -100
                corr += int((preds[mask] == y[mask]).sum().item())
                tot += int(mask.sum().item())
            eval_res[f"acc_R{r}"] = round(100.0 * corr / max(1, tot), 2)
            eval_res[f"loss_R{r}"] = round(tot_loss / len(eval_batches), 3)

    del model, opt, eval_batches
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return eval_res


# ---------------------------------------------------------------------------
# 5. Main Controlled LM Training & Evaluation Runner
# ---------------------------------------------------------------------------

def run_lm_ablation(
    name: str,
    cfg: DiceZeroConfig,
    train_arr: np.ndarray,
    val_shards: dict[str, np.ndarray],
    device: torch.device,
    amp_dtype: torch.dtype,
    steps: int = 400,
    max_wall_s: float = 0.0,
    batch_size: int = 8,
    grad_accum: int = 2,
    seq_len: int = 1024,
    lr: float = 8e-4,
    muon_lr_mult: float = 3.0,
    muon_mup_scale: bool = False,
    cautious_wd: bool = False,
    polar_express: bool = False,
    normuon: bool = False,
    emb_lr_mult: float = 1.0,
    warmup_steps: int = 40,
    weight_decay: float = 0.05,
    seed: int = 42,
    r_probs: tuple[float, float, float] = (0.25, 0.35, 0.40),
    skip_mqar: bool = False,
    mqar_kv: int = 64,
    mqar_steps: int = 250,
) -> dict[str, Any]:
    print("\n" + "=" * 80, flush=True)
    print(f" R&D ABLATION: {name}", flush=True)
    print("=" * 80, flush=True)

    # 1. Parity Gate FIRST (catches any recurrence bug before wasting GPU seconds!)
    parity = check_forward_step_parity(cfg)
    print(f"[Parity] pass={parity['pass']} worst={parity['worst_max_abs']:.2e} {parity['per_loop']}", flush=True)
    if not parity["pass"]:
        raise RuntimeError(f"Ablation {name} FAILED forward==step parity: {parity}")

    # 2. Build model & optimizer deterministically
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = DiceZeroModel(cfg).to(device)
    pc = model.param_counts(num_loops=3)
    pc1 = model.param_counts(num_loops=1)
    dh = cfg.d_model // cfg.n_heads
    print(
        f"[Model] total={pc['total']/1e6:.2f}M | active R1/R3={pc1['active']/1e6:.1f}/{pc['active']/1e6:.1f}M "
        f"| mtp={pc['mtp']/1e6:.2f}M | d={cfg.d_model} L={cfg.n_layers} H={cfg.n_heads} Dh={dh} "
        f"| moe={cfg.moe_num_experts}E | loop={cfg.loop_inject_mode} bptt={cfg.loop_bptt} sup={cfg.loop_deep_sup} "
        f"| state_R3={model.state_memory_mb(3):.2f}MB",
        flush=True,
    )

    opt = HybridMuonAdamW(
        model.named_parameters(),
        lr=lr,
        muon_lr_mult=muon_lr_mult,
        weight_decay=weight_decay,
        muon_mup_scale=muon_mup_scale,
        cautious_wd=cautious_wd,
        polar_express=polar_express,
        normuon=normuon,
        emb_lr_mult=emb_lr_mult,
    )

    # Deterministic slice over cached train_arr
    toks_per_mb = batch_size * seq_len
    toks_per_step = toks_per_mb * grad_accum
    stride_mb = batch_size * (seq_len + 1)
    max_mb = (len(train_arr) // stride_mb)

    # Weighted stochastic loop sampler matching exact probabilities
    r_pool: list[int] = []
    for r_val, prob in zip((1, 2, 3), r_probs):
        r_pool.extend([r_val] * max(0, int(round(prob * 100))))
    if not r_pool:
        r_pool = [3]
    rng_loop = random.Random(seed + 77)

    model.train()
    mb_cursor = 0
    inv_ga = 1.0 / float(grad_accum)
    nan_skips = 0
    tokens_seen = 0
    steps_done = 0
    t_start = time.perf_counter()
    t_log = t_start
    ce_acc = 0.0
    log_cnt = 0

    for step in range(1, steps + 1):
        if max_wall_s > 0.0 and step > 10 and (time.perf_counter() - t_start) >= max_wall_s:
            break

        # Cosine WSD schedule across fixed steps (or estimated steps if wall-clock capped)
        cur_lr = wsd_lr(
            step=step,
            peak_lr=lr,
            warmup_steps=warmup_steps,
            phase="cosine",
            total_steps=steps,
            min_ratio=0.10,
        )
        opt.set_lr(cur_lr)
        opt.zero_grad(set_to_none=True)

        R_loop = rng_loop.choice(r_pool) if model.is_looped else 1
        step_ce_t = torch.zeros((), device=device, dtype=torch.float32)

        for _ in range(grad_accum):
            off = (mb_cursor % max_mb) * stride_mb
            mb_cursor += 1
            chunk = train_arr[off : off + stride_mb].astype(np.int64).reshape(batch_size, seq_len + 1)
            x = torch.from_numpy(chunk[:, :-1]).to(device, non_blocking=True)
            y = torch.from_numpy(chunk[:, 1:]).to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                h, inter = model.forward_hidden(
                    x,
                    isolate_docs=True,
                    num_loops=R_loop,
                    return_inter_hidden=(R_loop > 1 and cfg.loop_deep_sup > 0.0),
                )
                l_main, raw_ce = chunked_ce_zloss(
                    h, model.lm_head_weight(), y,
                    chunk_tokens=2048, z_loss_weight=1e-4,
                )
                loss = l_main
                if inter:
                    w_inter = cfg.loop_deep_sup / float(len(inter))
                    for hi in inter:
                        li, _ = chunked_ce_zloss(
                            hi, model.lm_head_weight(), y,
                            chunk_tokens=2048, z_loss_weight=1e-4,
                        )
                        loss = loss + w_inter * li
                if cfg.use_mtp and cfg.mtp_weight > 0.0:
                    mtp_loss = model.compute_mtp_loss(h, x, y, chunk_tokens=2048) if hasattr(model, "compute_mtp_loss") else None
                    if mtp_loss is not None:
                        loss = loss + mtp_loss
                    elif model.mtp_head is not None and x.size(1) > 1:
                        h_mtp = model.mtp_head(h[:, :-1, :], model.tok_emb(x[:, 1:]))
                        y_mtp = y[:, 1:].masked_fill((x[:, :-1] == cfg.eos_id) | (x[:, 1:] == cfg.eos_id), -100)
                        l_mtp, _ = chunked_ce_zloss(
                            h_mtp, model.lm_head_weight(), y_mtp,
                            chunk_tokens=2048, z_loss_weight=1e-4,
                        )
                        loss = loss + cfg.mtp_weight * l_mtp

            (loss * inv_ga).backward()
            step_ce_t.add_(raw_ce.detach())

        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gn):
            opt.step()
            model.update_moe_biases()
        else:
            nan_skips += 1
            model.reset_moe_counts()

        steps_done = step
        tokens_seen += toks_per_step
        ce_acc += float(step_ce_t.item()) * inv_ga
        log_cnt += 1

        if step % max(1, steps // 5) == 0 or step == 1 or step == steps:
            now = time.perf_counter()
            tps = (log_cnt * toks_per_step) / max(1e-6, now - t_log)
            print(
                f"  [step {step:4d}/{steps} | {tokens_seen/1e6:5.2f}M tok | {now-t_start:5.1f}s] "
                f"ce={ce_acc/log_cnt:.4f} gn={gn:.2f} lr={cur_lr:.2e} R={R_loop} {tps:6.0f} tok/s nan={nan_skips}",
                flush=True,
            )
            ce_acc = 0.0
            log_cnt = 0
            t_log = now

    train_wall_s = time.perf_counter() - t_start
    avg_tok_s = tokens_seen / max(1e-6, train_wall_s)
    peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0

    # 3. Immutable 5-Domain Val NLL + R=1..4 Loop Scaling
    val_5dom = evaluate_5dom(model, val_shards, seq_len, device, amp_dtype, num_loops=3, batches_per_domain=8, batch_size=4)
    loop_ev = evaluate_loop_scaling(model, val_shards, seq_len, device, amp_dtype, batches_per_domain=6, batch_size=4)
    print(
        f"[VAL 5-DOM] avg_NLL={val_5dom['avg_nll']:.4f} (PPL={val_5dom['avg_ppl']:.2f}) | "
        f"FW={val_5dom.get('fineweb_edu',0):.2f} Cosmo={val_5dom.get('cosmopedia',0):.2f} "
        f"Math={val_5dom.get('finemath',0):.2f} Code={val_5dom.get('code',0):.2f} PreAI={val_5dom.get('pre_ai_code',0):.2f}",
        flush=True,
    )
    print(
        f"[LOOPS] R1={loop_ev['R1_ppl']:.2f} -> R2={loop_ev['R2_ppl']:.2f} (d={loop_ev['gain_R1_R2_ppl']:+.2f}) "
        f"-> R3={loop_ev['R3_ppl']:.2f} (d={loop_ev['gain_R2_R3_ppl']:+.2f}) -> R4={loop_ev['R4_ppl']:.2f} "
        f"| total R1->R3={loop_ev['gain_R1_R3_ppl']:+.2f} PPL ({loop_ev['gain_R1_R3_nll']:+.4f} NLL)",
        flush=True,
    )

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. MQAR Associative Recall Probe
    mqar_res: dict[str, float] = {}
    if not skip_mqar:
        mqar_res = run_mqar_benchmark(
            cfg, device, amp_dtype,
            kv_pairs=mqar_kv, seq_len=max(256, mqar_kv * 6),
            steps=mqar_steps, batch_size=16, lr=1.5e-3, seed=seed + 100,
        )
        print(f"[MQAR kv={mqar_kv}] {mqar_res}", flush=True)

    return {
        "name": name,
        "cfg": cfg.to_dict(),
        "params_total_M": round(pc["total"] / 1e6, 2),
        "params_active_R3_M": round(pc["active"] / 1e6, 2),
        "steps_done": steps_done,
        "tokens_seen_M": round(tokens_seen / 1e6, 3),
        "train_wall_s": round(train_wall_s, 1),
        "tok_per_s": round(avg_tok_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "nan_skips": nan_skips,
        "parity": parity,
        "val_5dom": val_5dom,
        "loop_scaling": loop_ev,
        "mqar": mqar_res,
    }


def make_ablation_cfg(
    scale: str = "rnd_small",
    **overrides: Any,
) -> DiceZeroConfig:
    if scale == "rnd_small":
        base: dict[str, Any] = dict(
            vocab_size=49152,
            d_model=512,
            n_layers=8,
            n_heads=8,              # Dh = 64 baseline
            d_ff=1536,              # Dense equivalent active FFN (~1s@768 + 2*384)
            moe_num_experts=16,
            moe_top_k=2,
            moe_shared_d_ff=768,
            moe_routed_d_ff=384,
            loop_iters=3,
            loop_prelude_layers=2,
            loop_coda_layers=2,
            loop_inject_mode="gated",
            loop_bptt=2,
            loop_deep_sup=0.15,
            use_mtp=True,
            mtp_weight=0.25,
            kernel_backend="cuda_sram",
            grad_checkpointing=True,
        )
    elif scale == "xxs_350m":
        base = dict(
            vocab_size=49152,
            d_model=768,
            n_layers=12,
            n_heads=12,             # Dh = 64 baseline
            d_ff=2048,              # Dense equivalent active FFN (1s@1024 + 2*512)
            moe_num_experts=16,
            moe_top_k=2,
            moe_shared_d_ff=1024,
            moe_routed_d_ff=512,
            loop_iters=3,
            loop_prelude_layers=2,
            loop_coda_layers=2,
            loop_inject_mode="gated",
            loop_bptt=2,
            loop_deep_sup=0.15,
            use_mtp=True,
            mtp_weight=0.25,
            kernel_backend="cuda_sram",
            grad_checkpointing=True,
        )
    else:
        raise ValueError(f"Unknown scale: {scale}")

    base.update(overrides)
    return DiceZeroConfig(**base)


def main() -> None:
    ap = argparse.ArgumentParser(description="Dice-Zero Immutable Pure-RNN R&D Ablation Harness")
    ap.add_argument("--exp", required=True, help="Experiment preset name or comma-separated list")
    ap.add_argument("--scale", default="rnd_small", choices=["rnd_small", "xxs_350m"])
    ap.add_argument("--stage", default="foundation", help="Training data mix stage")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max-wall-s", type=float, default=0.0, help="Optional fixed wall-clock cap (seconds)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--muon-lr-mult", type=float, default=3.0)
    ap.add_argument("--warmup-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mqar-only", action="store_true", help="Run standalone MQAR benchmark only (skip LM training)")
    ap.add_argument("--skip-mqar", action="store_true")
    ap.add_argument("--mqar-kv", type=int, default=64)
    ap.add_argument("--mqar-steps", type=int, default=250)
    ap.add_argument("--tok-json", default="results_gpu/smollm2_tokenizer.json")
    ap.add_argument("--val-dir", default="D:/DiceZero/val_shards")
    ap.add_argument("--cache-dir", default="D:/DiceZero/rnd_cache")
    ap.add_argument("--out-json", default="D:/DiceZero/rnd_cache/ablation_results.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and _is_native_bf16()) else (
        torch.float16 if device.type == "cuda" else torch.float32
    )
    print(f"[RND Harness] device={device} ({torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'}) amp={amp_dtype}", flush=True)

    val_shards = build_or_load_val_shards(args.tok_json, args.val_dir, tokens_per_domain=131072, eos_id=0)
    train_cache_by_stage: dict[str, np.ndarray] = {}

    def get_train(st: str) -> np.ndarray:
        if st not in train_cache_by_stage:
            need = max(16_777_216, args.steps * args.batch_size * args.grad_accum * (args.seq_len + 1) + 65536)
            train_cache_by_stage[st] = build_or_load_rnd_train_shard(
                args.tok_json, args.cache_dir, stage=st, n_tokens=need, seed=2026
            )
        return train_cache_by_stage[st]

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    if out_path.exists():
        try:
            all_results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            all_results = []

    exp_list = [e.strip() for e in args.exp.split(",") if e.strip()]
    for exp_name in exp_list:
        cfg_ov: dict[str, Any] = {}
        stage_use = args.stage
        lr_use = args.lr
        muon_mult_use = args.muon_lr_mult
        muon_mup_use = False
        cwd_use = False
        pe_use = False
        normuon_use = False
        emb_mult_use = 1.0
        r_probs = (0.25, 0.35, 0.40)

        if exp_name == "v1_baseline":
            pass
        elif exp_name == "h1_loop_fullbptt_nosup":
            # Break loop fixed-point collapse: full BPTT (0) + remove pass-1 deep_sup drag
            cfg_ov = dict(loop_bptt=0, loop_deep_sup=0.0)
        elif exp_name == "h1_loop_adapter":
            cfg_ov = dict(loop_inject_mode="adapter", loop_bptt=0, loop_deep_sup=0.0)
        elif exp_name == "h1_loop_residual":
            cfg_ov = dict(loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0)
        elif exp_name == "h1_loop_adaln":
            cfg_ov = dict(loop_inject_mode="residual_adaln", loop_bptt=0, loop_deep_sup=0.0)
        elif exp_name == "h1_deep_r_gated":
            cfg_ov = dict(loop_inject_mode="gated", loop_bptt=0, loop_deep_sup=0.0)
            r_probs = (0.10, 0.20, 0.70)
        elif exp_name == "h1_deep_r_residual":
            cfg_ov = dict(loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0)
            r_probs = (0.10, 0.20, 0.70)
        elif exp_name == "h1_deep_r_adapter":
            cfg_ov = dict(loop_inject_mode="adapter", loop_bptt=0, loop_deep_sup=0.0)
            r_probs = (0.10, 0.20, 0.70)
        elif exp_name == "h2_dh128":
            n_h = (512 if args.scale == "rnd_small" else 768) // 128
            cfg_ov = dict(n_heads=n_h)
        elif exp_name == "h2_dh128_multiscale":
            n_h = (512 if args.scale == "rnd_small" else 768) // 128
            cfg_ov = dict(n_heads=n_h, multiscale_gamma_init=True)
        elif exp_name == "h2_multiscale_only":
            cfg_ov = dict(multiscale_gamma_init=True)
        elif exp_name == "h3_dense":
            cfg_ov = dict(moe_num_experts=0)
        elif exp_name == "h3_moe4_heavy":
            if args.scale == "rnd_small":
                cfg_ov = dict(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1024, moe_routed_d_ff=512)
            else:
                cfg_ov = dict(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512)
        elif exp_name == "h3_moe4_top2":
            if args.scale == "rnd_small":
                cfg_ov = dict(moe_num_experts=4, moe_top_k=2, moe_shared_d_ff=768, moe_routed_d_ff=384)
            else:
                cfg_ov = dict(moe_num_experts=4, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512)
        elif exp_name == "h4_mtp4":
            cfg_ov = dict(mtp_depth=3, mtp_weight=0.30)
        elif exp_name == "h4_mup_muon":
            muon_mup_use = True
        elif exp_name == "h4_hot_muon":
            lr_use = 1.4e-3
            muon_mult_use = 3.0
        elif exp_name == "h4_mup_hot_muon":
            muon_mup_use = True
            lr_use = 1.4e-3
        elif exp_name == "h5_dense_data":
            stage_use = "dense_v2"
        elif exp_name == "v2_combined":
            n_h = (512 if args.scale == "rnd_small" else 768) // 128
            cfg_ov = dict(
                n_heads=n_h,
                multiscale_gamma_init=True,
                moe_num_experts=0,
                loop_inject_mode="residual",
                loop_bptt=0,
                loop_deep_sup=0.0,
                mtp_depth=1,
                mtp_weight=0.25,
            )
            r_probs = (0.10, 0.20, 0.70)
            muon_mup_use = True
            lr_use = 1.4e-3
            stage_use = "dense_v2"
        elif exp_name in ("v2_win_16e_found", "v2_win_4e_found", "v2_win_dense_found", "v2_win_16e_dense_v2", "v2_win_4e_dense_v2", "v2_win_dense_v2"):
            n_h = (512 if args.scale == "rnd_small" else 768) // 128
            cfg_ov = dict(
                n_heads=n_h,
                multiscale_gamma_init=True,
                loop_inject_mode="residual",
                loop_bptt=0,
                loop_deep_sup=0.0,
                mtp_depth=1,
                mtp_weight=0.25,
            )
            if "_4e_" in exp_name:
                if args.scale == "rnd_small":
                    cfg_ov.update(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1024, moe_routed_d_ff=512)
                else:
                    cfg_ov.update(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512)
            elif "_dense_" in exp_name:
                cfg_ov.update(moe_num_experts=0)
            r_probs = (0.10, 0.20, 0.70)
            muon_mup_use = True
            lr_use = 1.4e-3
            stage_use = "dense_v2" if exp_name.endswith("dense_v2") else "foundation"
        elif exp_name.startswith("v3_"):
            # All v3 frontier ablations sit on top of the verified v2_4e chassis (78.3M, 5.9K tok/s)
            # so every delta is 100% isolated against v3_base_v2_4e!
            n_h = (512 if args.scale == "rnd_small" else 768) // 128
            cfg_ov = dict(
                n_heads=n_h,
                multiscale_gamma_init=True,
                loop_inject_mode="residual",
                loop_bptt=0,
                loop_deep_sup=0.0,
                mtp_depth=1,
                mtp_weight=0.25,
            )
            if args.scale == "rnd_small":
                cfg_ov.update(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1024, moe_routed_d_ff=512)
            else:
                cfg_ov.update(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512)
            r_probs = (0.10, 0.20, 0.70)
            muon_mup_use = True
            lr_use = 1.4e-3
            stage_use = args.stage

            if exp_name == "v3_base_v2_4e":
                pass
            elif exp_name == "v3_h1_mhc2":
                cfg_ov.update(mhc_streams=2)
            elif exp_name == "v3_h1_mhc4":
                cfg_ov.update(mhc_streams=4)
            elif exp_name == "v3_h2_loop_film":
                cfg_ov.update(loop_block_film=True)
            elif exp_name == "v3_h3_ttt_mlp":
                cfg_ov.update(ttt_chunk_size=32, ttt_mlp_mult=1)
            elif exp_name == "v3_h4_shiftk_only":
                cfg_ov.update(shift_k_init=True)
            elif exp_name == "v3_h4_multilag":
                cfg_ov.update(shift_k_mode="multilag")
            elif exp_name == "v3_h4_conv8_shiftk":
                cfg_ov.update(conv_kernel=8, shift_k_init=True)
            elif exp_name == "v3_h5_relu2_qkb":
                cfg_ov.update(ffn_act="relu2", use_qk_bonus=True)
            elif exp_name == "v3_h6_lr20_cwd":
                lr_use = 2.0e-3
                cwd_use = True
            elif exp_name == "v3_h6_lr26_cwd":
                lr_use = 2.6e-3
                cwd_use = True
            elif exp_name == "v3_fast_ttt64":
                cfg_ov.update(ttt_chunk_size=64, ttt_mlp_mult=1)
            elif exp_name == "v3_win_combo":
                cfg_ov.update(shift_k_mode="multilag")
                lr_use = 2.2e-3
                cwd_use = True
            elif exp_name == "v3_win_combo_ttt64":
                cfg_ov.update(shift_k_mode="multilag", ttt_chunk_size=64, ttt_mlp_mult=1)
                lr_use = 2.2e-3
                cwd_use = True
            elif exp_name == "v3_x1_multilag0123":
                cfg_ov.update(shift_k_mode="multilag_full")
                lr_use = 2.2e-3
                cwd_use = True
            elif exp_name == "v3_x2_multilag_qkb":
                cfg_ov.update(shift_k_mode="multilag", use_qk_bonus=True)
                lr_use = 2.2e-3
                cwd_use = True
            elif exp_name == "v3_x3_multilag_lr26":
                cfg_ov.update(shift_k_mode="multilag")
                lr_use = 2.6e-3
                cwd_use = True
            elif exp_name in (
                "v3_final_4e_found", "v3_final_4e_noqkb_found",
                "v3_final_16e_found", "v3_final_4e_dense_v2", "v3_final_16e_dense_v2",
            ):
                cfg_ov.update(
                    shift_k_mode="multilag",
                    use_qk_bonus=("noqkb" not in exp_name),
                )
                if "_16e_" in exp_name:
                    if args.scale == "rnd_small":
                        cfg_ov.update(moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=768, moe_routed_d_ff=384)
                    else:
                        cfg_ov.update(moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512)
                lr_use = 2.6e-3
                cwd_use = True
                stage_use = "dense_v2" if exp_name.endswith("dense_v2") else "foundation"
            else:
                raise ValueError(f"Unknown v3 experiment: {exp_name}")
        elif exp_name.startswith("v4_"):
            # All v4 frontier ablations sit on top of the verified v3_final_4e chassis (78.3M, 5.75K tok/s)
            # so every single delta is 100% isolated against v4_base_v3_4e!
            n_h = (512 if args.scale == "rnd_small" else 768) // 128
            cfg_ov = dict(
                n_heads=n_h,
                multiscale_gamma_init=True,
                shift_k_mode="multilag",
                use_qk_bonus=True,
                loop_inject_mode="residual",
                loop_bptt=0,
                loop_deep_sup=0.0,
                mtp_depth=1,
                mtp_weight=0.25,
            )
            if args.scale == "rnd_small":
                cfg_ov.update(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1024, moe_routed_d_ff=512)
            else:
                cfg_ov.update(moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512)
            r_probs = (0.10, 0.20, 0.70)
            muon_mup_use = True
            cwd_use = True
            lr_use = 2.6e-3
            stage_use = args.stage

            if exp_name == "v4_base_v3_4e":
                pass
            elif exp_name == "v4_h1_linear_qka":
                cfg_ov.update(conv_act="linear_qka")
            elif exp_name == "v4_h1_linear_all":
                cfg_ov.update(conv_act="linear_all")
            elif exp_name == "v4_h1_sig_gate":
                cfg_ov.update(out_gate="sigmoid")
            elif exp_name == "v4_h1_per_head_norm":
                cfg_ov.update(per_head_norm=True)
            elif exp_name == "v4_h2_rope_state":
                cfg_ov.update(use_rope_state=True, rope_state_mode="interleaved")
            elif exp_name == "v4_h2_rope_all":
                cfg_ov.update(use_rope_state=True, rope_state_mode="all")
            elif exp_name == "v4_h3_depth_loop":
                cfg_ov.update(depth_attn_res="loop")
            elif exp_name == "v4_h3_depth_kimi":
                cfg_ov.update(depth_attn_res="kimi")
            elif exp_name == "v4_h4_polar_express":
                pe_use = True
            elif exp_name == "v4_h4_normuon":
                normuon_use = True
            elif exp_name == "v4_h4_normuon_pe":
                pe_use = True
                normuon_use = True
            elif exp_name == "v4_h4_emb2x":
                emb_mult_use = 2.0
            elif exp_name == "v4_h4_emb3x":
                emb_mult_use = 3.0
            elif exp_name == "v4_h5_lact64":
                cfg_ov.update(ttt_mode="lact_core", ttt_chunk_size=64, ttt_mlp_mult=1)
            elif exp_name == "v4_h5_lact128":
                cfg_ov.update(ttt_mode="lact_core", ttt_chunk_size=128, ttt_mlp_mult=1)
            elif exp_name == "v4_c1_sig_phn":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True)
            elif exp_name == "v4_c2_sig_phn_dloop":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True, depth_attn_res="loop")
            elif exp_name == "v4_c3_sig_phn_nm_emb2":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True)
                normuon_use = True
                emb_mult_use = 2.0
            elif exp_name == "v4_c4_all5_emb2":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True, depth_attn_res="loop")
                normuon_use = True
                emb_mult_use = 2.0
            elif exp_name == "v4_c5_all5_emb3":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True, depth_attn_res="loop")
                normuon_use = True
                emb_mult_use = 3.0
            elif exp_name == "v4_c6_sig_phn_nm_emb3_lr32":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True)
                normuon_use = True
                emb_mult_use = 3.0
                lr_use = 3.2e-3
            elif exp_name == "v4_t1_sig_nm_emb2":
                cfg_ov.update(out_gate="sigmoid")
                normuon_use = True
                emb_mult_use = 2.0
            elif exp_name == "v4_t2_sig_phn_nowd_nm_emb2":
                cfg_ov.update(out_gate="sigmoid", per_head_norm=True)
                normuon_use = True
                emb_mult_use = 2.0
            elif exp_name == "v4_t3_sig_nm_emb16":
                cfg_ov.update(out_gate="sigmoid")
                normuon_use = True
                emb_mult_use = 1.6
            elif exp_name in (
                "v4_final_4e_found", "v4_final_4e_nophn_found",
                "v4_final_16e_found", "v4_final_4e_dense_v2", "v4_final_16e_dense_v2",
            ):
                cfg_ov.update(
                    out_gate="sigmoid",
                    per_head_norm=("_nophn_" not in exp_name),
                )
                if "_16e_" in exp_name:
                    if args.scale == "rnd_small":
                        cfg_ov.update(moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=768, moe_routed_d_ff=384)
                    else:
                        cfg_ov.update(moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512)
                normuon_use = True
                emb_mult_use = 2.0
                lr_use = 2.6e-3
                stage_use = "dense_v2" if exp_name.endswith("dense_v2") else "foundation"
            else:
                raise ValueError(f"Unknown v4 experiment: {exp_name}")
        else:
            raise ValueError(f"Unknown experiment: {exp_name}")

        cfg = make_ablation_cfg(args.scale, **cfg_ov)
        if args.mqar_only:
            parity = check_forward_step_parity(cfg)
            print(f"\n[MQAR-ONLY {exp_name}] parity={parity['pass']} ({parity['worst_max_abs']:.2e})", flush=True)
            mq32 = run_mqar_benchmark(cfg, device, amp_dtype, kv_pairs=32, seq_len=256, steps=args.mqar_steps, batch_size=16, lr=1.5e-3, seed=args.seed + 100)
            mq64 = run_mqar_benchmark(cfg, device, amp_dtype, kv_pairs=64, seq_len=384, steps=args.mqar_steps, batch_size=16, lr=1.5e-3, seed=args.seed + 200)
            print(f"  kv=32 (T=256): {mq32}", flush=True)
            print(f"  kv=64 (T=384): {mq64}", flush=True)
            all_results.append({"name": f"mqar:{exp_name}", "parity": parity, "mqar_32": mq32, "mqar_64": mq64})
            tmp = out_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            os.replace(tmp, out_path)
            continue

        res = run_lm_ablation(
            name=f"{args.scale}:{exp_name}",
            cfg=cfg,
            train_arr=get_train(stage_use),
            val_shards=val_shards,
            device=device,
            amp_dtype=amp_dtype,
            steps=args.steps,
            max_wall_s=args.max_wall_s,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=lr_use,
            muon_lr_mult=muon_mult_use,
            muon_mup_scale=muon_mup_use,
            cautious_wd=cwd_use,
            polar_express=pe_use,
            normuon=normuon_use,
            emb_lr_mult=emb_mult_use,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
            r_probs=r_probs,
            skip_mqar=args.skip_mqar,
            mqar_kv=args.mqar_kv,
            mqar_steps=args.mqar_steps,
        )
        all_results.append(res)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)

    if args.mqar_only:
        print("\n================ MQAR SUMMARY ================", flush=True)
        print(f"{'Experiment':28s} | {'Dh':>3s} | {'kv32 R1/R2/R3':>21s} | {'kv64 R1/R2/R3':>21s}", flush=True)
        for r in all_results:
            if "mqar_32" not in r:
                continue
            m32, m64 = r["mqar_32"], r["mqar_64"]
            print(
                f"{r['name']:28s} | {int(m32['mqar_dh']):3d} | "
                f"{m32.get('acc_R1',0):5.1f}/{m32.get('acc_R2',0):5.1f}/{m32.get('acc_R3',0):5.1f}% | "
                f"{m64.get('acc_R1',0):5.1f}/{m64.get('acc_R2',0):5.1f}/{m64.get('acc_R3',0):5.1f}%",
                flush=True,
            )
        return

    print("\n================ R&D ABLATION SUMMARY TABLE ================", flush=True)
    print(f"{'Experiment':32s} | {'Params':>6s} | {'tok/s':>6s} | {'ValNLL':>6s} | {'ValPPL':>6s} | {'PreAI':>6s} | {'Math':>6s} | {'R1->R3':>7s} | {'R2->R3':>7s} | {'MQAR':>6s}", flush=True)
    for r in all_results:
        v = r["val_5dom"]
        lp = r["loop_scaling"]
        mq = r.get("mqar", {})
        mq_acc = mq.get("acc_R3", mq.get("acc_R1", -1.0))
        print(
            f"{r['name']:32s} | {r['params_total_M']:5.1f}M | {r['tok_per_s']:6.0f} | "
            f"{v['avg_nll']:6.4f} | {v['avg_ppl']:6.2f} | {v.get('pre_ai_code',0):6.2f} | {v.get('finemath',0):6.2f} | "
            f"{lp['gain_R1_R3_ppl']:+7.2f} | {lp['gain_R2_R3_ppl']:+7.2f} | {mq_acc:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
