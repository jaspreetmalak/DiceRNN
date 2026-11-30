"""
Evaluate our Unified Flagship Super-Cell (`titans_ttt_mlp`: Titans 2nd-Order Surprise Momentum
+ Fused Custom RDNA 4 `ttt_mlp_hip` Nonlinear 2-Layer SiLU MLP Memory + Dynamic Router + v_first)
on the EXACT SAME seeds, batch streams, and parameter budgets as the 4 existing architectures
in `results_pure_frontier/metrics.json`:
  - Benchmark 1A: Super-MQAR-Edit (8+4 @ T=64 -> 2x zero-shot 12+6 @ T=128, 1000 steps)
  - Benchmark 1B: 4-Needle Passkey (4 x 2-digit @ T=160 -> 2x zero-shot @ T=320, 1000 steps)
  - Benchmark 2 : TinyStoriesV2-GPT4 Real LM (14.12M params, 8.19M tokens, T=512 -> 2x/4x extrap + INT8 edge)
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

import numpy as np
import torch

from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN, build_pure_frontier_suite
from data_utils.tinystories_data import prepare_tinystories
from training.train_frontier_pure_showdown import (
    MN_VOCAB,
    MQAR_VOCAB,
    SHOWDOWN_PROMPTS,
    cosine_lr,
    eval_lm_split,
    eval_multi_needle,
    eval_super_mqar_edit,
    gen_multi_needle_batch,
    gen_super_mqar_edit_batch,
    make_optimizer,
    sample_lm_batch,
)


def main():
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')}) | VRAM={props.total_memory/(1024**3):.2f} GB")

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 1A. Super-MQAR-Edit (EXACT seed=42, batch rng=142, 1000 steps)
    # ------------------------------------------------------------------
    print("\n=== Benchmark 1A: Super-MQAR-Edit — `titans_ttt_mlp` (1000 steps) ===")
    cfg_a = FrontierPureConfig(
        vocab_size=MQAR_VOCAB, d_model=128, n_layers=4, n_heads=4, d_ff=280,
        cell_kind="titans_ttt_mlp", ttt_chunk_size=16, ttt_mlp_mult=1,
    )
    torch.manual_seed(42)
    m = FrontierPureRNN(cfg_a).to(dev).train()
    opt = make_optimizer(m, 4.0e-3, 0.01)
    rng = np.random.default_rng(142)
    t0 = time.perf_counter()
    best_1x, best_st = -1.0, None
    for step in range(1, 1001):
        for pg in opt.param_groups:
            pg["lr"] = cosine_lr(step, 1000, 4.0e-3)
        x, y, _, _ = gen_super_mqar_edit_batch(64, 64, 8, 4, 8, rng, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = m(x, y, isolate_docs=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            m1 = eval_super_mqar_edit(m, 64, 8, 4, 8, dev, n_batches=8, seed=901)
            if m1["overall_acc"] >= best_1x:
                best_1x = m1["overall_acc"]
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            print(f"  [titans_ttt_mlp] step {step:4d}/1000 | loss={loss.item():.4f} | 1x={m1['overall_acc']:5.1f}% (edit={m1['edited_acc']:5.1f}%, stale={m1['stale_err']:4.1f}%)")
    if best_st:
        m.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
    torch.cuda.synchronize()
    ws = round(time.perf_counter() - t0, 1)
    r1 = eval_super_mqar_edit(m, 64, 8, 4, 8, dev, n_batches=16, seed=2025)
    r2 = eval_super_mqar_edit(m, 128, 12, 6, 12, dev, n_batches=12, seed=2026)
    data["super_mqar_edit"]["titans_ttt_mlp"] = {
        "params": m.count_parameters(), "state_kb": m.state_memory_kb(), "wall_s": ws, "t64_1x": r1, "t128_2x": r2,
    }
    print(f"  ==> MQAR titans_ttt_mlp FINAL ({m.count_parameters():,}p, {ws}s): 1x={r1['overall_acc']}% [edit={r1['edited_acc']}%, stale={r1['stale_err']}%] | 2x={r2['overall_acc']}% [edit={r2['edited_acc']}%]")
    metrics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    del m, opt
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 1B. Multi-Needle Passkey (EXACT seed=43, batch rng=242, 1000 steps)
    # ------------------------------------------------------------------
    print("\n=== Benchmark 1B: 4-Needle Passkey — `titans_ttt_mlp` (1000 steps) ===")
    cfg_b = FrontierPureConfig(
        vocab_size=MN_VOCAB, d_model=128, n_layers=4, n_heads=4, d_ff=280,
        cell_kind="titans_ttt_mlp", ttt_chunk_size=16, ttt_mlp_mult=1,
    )
    torch.manual_seed(43)
    m = FrontierPureRNN(cfg_b).to(dev).train()
    opt = make_optimizer(m, 3.5e-3, 0.01)
    rng = np.random.default_rng(242)
    t0 = time.perf_counter()
    best_1x, best_st = -1.0, None
    for step in range(1, 1001):
        for pg in opt.param_groups:
            pg["lr"] = cosine_lr(step, 1000, 3.5e-3)
        x, y = gen_multi_needle_batch(64, 160, rng, dev)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = m(x, y, isolate_docs=False)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step % 200 == 0:
            m1 = eval_multi_needle(m, 160, dev, n_batches=8, seed=911)
            if m1["exact_key_acc"] >= best_1x:
                best_1x = m1["exact_key_acc"]
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            print(f"  [titans_ttt_mlp] step {step:4d}/1000 | loss={loss.item():.4f} | 1x dig={m1['digit_acc']:5.1f}% exact={m1['exact_key_acc']:5.1f}%")
    if best_st:
        m.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
    torch.cuda.synchronize()
    ws = round(time.perf_counter() - t0, 1)
    r1 = eval_multi_needle(m, 160, dev, n_batches=16, seed=3025)
    r2 = eval_multi_needle(m, 320, dev, n_batches=12, seed=3026)
    data["multi_needle"]["titans_ttt_mlp"] = {
        "params": m.count_parameters(), "state_kb": m.state_memory_kb(), "wall_s": ws, "t160_1x": r1, "t320_2x": r2,
    }
    print(f"  ==> NEEDLE titans_ttt_mlp FINAL ({ws}s): 1x exact={r1['exact_key_acc']}% (dig={r1['digit_acc']}%) | 2x exact={r2['exact_key_acc']}% (dig={r2['digit_acc']}%)")
    metrics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    del m, opt
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. TinyStoriesV2-GPT4 Real LM (EXACT seed=42, batch rng=542, 500 steps = 8.19M tok)
    # ------------------------------------------------------------------
    print("\n=== Benchmark 2: TinyStoriesV2-GPT4 14.12M LM — `titans_ttt_mlp` (500 steps, 8.19M tok) ===")
    tok, tr_mm, va_mm, dmeta = prepare_tinystories(out_dir=Path("results_gpu"), vocab_size=4096)
    cpt = float(dmeta["chars_per_tok"])
    kw = build_pure_frontier_suite(vocab_size=tok.vocab_size, d_model=384, n_layers=6, n_heads=6)["titans_ttt_mlp"][0]
    torch.manual_seed(42)
    m = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev).train()
    n_params = m.count_parameters()
    state_kb = m.state_memory_kb()
    opt = make_optimizer(m, lr=1.5e-3, wd=0.1)
    rng = np.random.default_rng(542)

    steps, batch_size, grad_accum, seq_len = 500, 16, 2, 512
    toks_per_step = batch_size * grad_accum * seq_len
    total_toks = steps * toks_per_step
    eval_every = max(50, steps // 6)
    print(f"  Model: {n_params:,} params | O(1) state={state_kb:.1f} KB")

    history = []
    best_val, best_st = float("inf"), None
    tr_sum, tr_cnt = 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    t_start = t_last = time.perf_counter()
    toks_since = 0

    for step in range(1, steps + 1):
        cur_lr = cosine_lr(step, steps, 1.5e-3, warmup_frac=0.06, min_ratio=0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for _ in range(grad_accum):
            x, y = sample_lm_batch(tr_mm, batch_size, seq_len, rng, dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = m(x, y, isolate_docs=True)
                (loss / grad_accum).backward()
            sl += float(loss.item()) / grad_accum
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        tr_sum += sl
        tr_cnt += 1
        toks_since += toks_per_step

        if step % eval_every == 0 or step == steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            tps = toks_since / max(1e-6, now - t_last)
            vl = eval_lm_split(m, va_mm, seq_len, dev, n_batches=24, batch_size=16, seed=1234)
            vp = math.exp(vl)
            ta = tr_sum / max(1, tr_cnt)
            history.append({
                "step": step, "tokens_m": round(step * toks_per_step / 1e6, 3),
                "train_loss": round(ta, 4), "val_loss": round(vl, 4),
                "val_ppl": round(vp, 3), "tok_per_s": round(tps, 1),
            })
            print(f"    [titans_ttt_mlp ] step {step:4d}/{steps} ({step*toks_per_step/1e6:5.2f}M tok) | train={ta:.4f} | val={vl:.4f} (PPL={vp:.2f}) | {tps:,.0f} tok/s")
            if vl < best_val:
                best_val = vl
                best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            tr_sum, tr_cnt, toks_since = 0.0, 0, 0
            t_last = time.perf_counter()

    torch.cuda.synchronize()
    wall_s = round(time.perf_counter() - t_start, 1)
    avg_tps = round(total_toks / max(1e-6, wall_s), 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    if best_st:
        m.load_state_dict({k: v.to(dev) for k, v in best_st.items()})

    v512 = eval_lm_split(m, va_mm, 512, dev, n_batches=48, batch_size=16, seed=4001)
    v1024 = eval_lm_split(m, va_mm, 1024, dev, n_batches=24, batch_size=8, seed=4002)
    v2048 = eval_lm_split(m, va_mm, 2048, dev, n_batches=12, batch_size=4, seed=4003)

    ckpt_fp16 = ckpt_dir / "frontier_titans_ttt_mlp_14m_fp16.pt"
    torch.save({
        "name": "frontier_titans_ttt_mlp_14m_fp16",
        "arch": "frontier_pure_rnn",
        "cell_kind": "titans_ttt_mlp",
        "val_loss": round(v512, 4),
        "model_kwargs": kw,
        "tokenizer_path": str(Path("results_gpu") / f"bpe_stories_{tok.vocab_size}.json"),
        "state_dict": {k: v.detach().cpu().half() for k, v in m.state_dict().items()},
    }, ckpt_fp16)

    # Stories + INT8 CPU mobile export & benchmark
    m_cpu = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    m_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in m.state_dict().items()})
    samples = []
    for pi, pr in enumerate(SHOWDOWN_PROMPTS):
        torch.manual_seed(700 + pi)
        pids = torch.tensor([tok.encode(pr)], dtype=torch.long)
        oids = m_cpu.generate(pids, max_new_tokens=140, temperature=0.72, stop_on_eos=True)[0].tolist()
        samples.append({"prompt": pr, "text": tok.decode(oids).replace("<|endoftext|>", "").strip()})

    torch.set_num_threads(8)
    m_int8 = torch.ao.quantization.quantize_dynamic(m_cpu, {torch.nn.Linear}, dtype=torch.qint8)
    ckpt_int8 = ckpt_dir / "frontier_titans_ttt_mlp_14m_int8.pt"
    torch.save({
        "name": "frontier_titans_ttt_mlp_14m_int8",
        "arch": "frontier_pure_rnn_int8",
        "cell_kind": "titans_ttt_mlp",
        "val_loss": round(v512, 4),
        "model_kwargs": kw,
        "tokenizer_path": str(Path("results_gpu") / f"bpe_stories_{tok.vocab_size}.json"),
        "state_dict": m_int8.state_dict(),
    }, ckpt_int8)

    pids = torch.tensor([tok.encode(SHOWDOWN_PROMPTS[0])], dtype=torch.long)
    with torch.no_grad():
        st = None
        for t in range(pids.size(1)):
            lg, st = m_int8.step(pids[:, t], states=st)
        t0 = time.perf_counter()
        for _ in range(48):
            lg, st = m_int8.step(lg.argmax(dim=-1), states=st)
        dt = time.perf_counter() - t0

    data["tinystories_lm"]["models"]["titans_ttt_mlp"] = {
        "label": "Titans-TTT-MLP (Unified Super-Cell)",
        "short": "Titans-TTT",
        "kernel": "titans_hip + ttt_mlp_hip (RDNA 4)",
        "params": n_params,
        "state_kb": state_kb,
        "train_wall_s": wall_s,
        "avg_tok_per_s": avg_tps,
        "peak_vram_gb": peak_vram,
        "val_loss_512": round(v512, 4),
        "val_ppl_512": round(math.exp(v512), 3),
        "val_bpc_512": round(v512 / (math.log(2.0) * cpt), 4),
        "val_loss_1024": round(v1024, 4),
        "val_ppl_1024": round(math.exp(v1024), 3),
        "val_loss_2048": round(v2048, 4),
        "val_ppl_2048": round(math.exp(v2048), 3),
        "fp16_disk_mb": round(ckpt_fp16.stat().st_size / (1024**2), 2),
        "checkpoint": str(ckpt_fp16),
        "int8_edge": {
            "checkpoint": str(ckpt_int8),
            "int8_disk_mb": round(ckpt_int8.stat().st_size / (1024**2), 2),
            "cpu_int8_tok_per_s": round(48 / max(1e-6, dt), 1),
            "cpu_int8_ms_per_tok": round(dt / 48 * 1000.0, 2),
        },
        "history": history,
        "samples": samples,
    }
    all_models = data["tinystories_lm"]["models"]
    data["tinystories_lm"]["winner"] = min(all_models.keys(), key=lambda k: all_models[k]["val_loss_512"])
    metrics_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(
        f"  ==> titans_ttt_mlp FINAL: T=512 PPL={math.exp(v512):.2f} (BPC={v512/(math.log(2)*cpt):.3f}) | "
        f"2x={math.exp(v1024):.2f} | 4x={math.exp(v2048):.2f} | {avg_tps:,.0f} tok/s | VRAM={peak_vram:.2f} GB | "
        f"INT8={round(48/max(1e-6,dt),1)} tok/s CPU!"
    )


if __name__ == "__main__":
    main()
