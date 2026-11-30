"""
Train a Fair-Sized (~30.3M Param) 100% Pure From-Scratch Dense KDA-DeltaNet RNN
on TinyStoriesV2-GPT4 using Custom Native AMD RDNA 4 (gfx1200) HIP C++ GPU Kernels!

Zero Transformer attention layers. Zero KV cache. Zero MoE bloat.
Pure dense mobile-ready weights + flat 1.05 MB O(1) recurrent state forever.

Also runs:
  1. Exact GPU forward() <-> O(1) recurrent step() verification (< 1e-4) + 0.00 cross-story isolation check
  2. Official TinyStoriesV2-GPT4 validation PPL/BPC + 2x (T=1024) & 4x (T=2048) zero-shot length extrapolation
  3. Mobile INT8 quantized export + CPU edge decoding benchmark (tokens/sec & RAM footprint)
  4. Multi-prompt complete English story showcase!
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

from models.pure_rnn import PureKDARNN, PureRNNConfig
from data_utils.tinystories_data import StoryBPETokenizer, prepare_tinystories


STORY_PROMPTS = [
    "Once upon a time, there was a little robot named Pip who lived in a quiet garden. One morning,",
    "Lily found a shiny blue key buried under the old oak tree. She picked it up and",
    "Max was a brave little puppy who was afraid of the dark. When the lights went out,",
    "A clever squirrel wanted to share her acorns with the winter birds, so she decided to",
]


def sample_batch(mm: np.memmap, batch_size: int, seq_len: int, rng: np.random.Generator, device: torch.device):
    ix = rng.integers(0, len(mm) - seq_len - 1, size=batch_size)
    x = np.stack([mm[i : i + seq_len].astype(np.int64) for i in ix])
    y = np.stack([mm[i + 1 : i + 1 + seq_len].astype(np.int64) for i in ix])
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def eval_split(
    model: PureKDARNN,
    val_mm: np.memmap,
    seq_len: int,
    device: torch.device,
    n_batches: int = 32,
    batch_size: int = 16,
    seed: int = 1234,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = sample_batch(val_mm, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y, isolate_docs=True)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def verify_pure_rnn_exactness(cfg: PureRNNConfig, device: torch.device):
    """Verify exact equivalence between custom RDNA 4 HIP forward() and O(1) step(), plus 0.00 cross-doc leak."""
    small_cfg = PureRNNConfig(
        vocab_size=cfg.vocab_size, d_model=128, n_layers=2, n_heads=2, d_ff=256, conv_kernel=4, eos_id=0
    )
    m = PureKDARNN(small_cfg).to(device).eval()
    idx = torch.randint(1, cfg.vocab_size, (2, 47), device=device)
    idx[0, 15] = 0
    idx[1, 29] = 0
    par, _ = m(idx, isolate_docs=True)
    st = None
    outs = []
    for t in range(47):
        lg, st = m.step(idx[:, t], states=st, isolate_docs=True)
        outs.append(lg)
    rec = torch.stack(outs, dim=1)
    diff = (par - rec).abs().max().item()
    assert diff < 1e-4, f"PureKDARNN forward vs step mismatch: {diff}"

    # Cross-doc leak check
    idx2 = idx.clone()
    idx2[0, :15] = torch.randint(1, cfg.vocab_size, (15,), device=device)
    par2, _ = m(idx2, isolate_docs=True)
    leak = (par[0, 16:] - par2[0, 16:]).abs().max().item()
    assert leak == 0.0, f"PureKDARNN cross-story leak: {leak}"
    print(f"PureKDARNN GPU HIP Verification: PASS (fwd<->step={diff:.2e}, Doc0->Doc1 leak={leak:.2e})")


def benchmark_mobile_cpu_and_int8(model_gpu: PureKDARNN, tok: StoryBPETokenizer, out_dir: Path, val_loss: float) -> dict[str, Any]:
    """Export FP16 + INT8 quantized mobile checkpoints and benchmark CPU edge decoding."""
    model_cpu = PureKDARNN(model_gpu.cfg).cpu().eval()
    model_cpu.load_state_dict({k: v.detach().cpu().float() for k, v in model_gpu.state_dict().items()})

    # Save clean FP16 checkpoint with val_loss metadata
    fp16_path = out_dir / "pure_kda_30m_fp16.pt"
    torch.save(
        {
            "name": "pure_kda_30m_fp16",
            "arch": "pure_kda_rnn",
            "val_loss": round(float(val_loss), 4),
            "model_kwargs": model_gpu.cfg.__dict__,
            "tokenizer_path": str(out_dir / f"bpe_stories_{model_gpu.cfg.vocab_size}.json"),
            "state_dict": {k: v.half() for k, v in model_cpu.state_dict().items()},
        },
        fp16_path,
    )

    # Dynamic INT8 quantization for mobile/edge CPU deployment (full self-describing checkpoint!)
    torch.set_num_threads(8)
    q_model = torch.ao.quantization.quantize_dynamic(model_cpu, {torch.nn.Linear}, dtype=torch.qint8)
    int8_path = out_dir / "pure_kda_30m_int8.pt"
    torch.save(
        {
            "name": "pure_kda_30m_int8",
            "arch": "pure_kda_rnn_int8",
            "val_loss": round(float(val_loss), 4),
            "model_kwargs": model_gpu.cfg.__dict__,
            "tokenizer_path": str(out_dir / f"bpe_stories_{model_gpu.cfg.vocab_size}.json"),
            "state_dict": q_model.state_dict(),
        },
        int8_path,
    )

    # Benchmark CPU decoding speed (FP32 vs INT8) at 64 generated tokens
    prompt_ids = torch.tensor([tok.encode(STORY_PROMPTS[0])], dtype=torch.long)
    def bench_dec(m, n_toks=48):
        with torch.no_grad():
            st = None
            for t in range(prompt_ids.size(1)):
                lg, st = m.step(prompt_ids[:, t], states=st)
            t0 = time.perf_counter()
            for _ in range(n_toks):
                nxt = lg.argmax(dim=-1)
                lg, st = m.step(nxt, states=st)
            dt = time.perf_counter() - t0
            return round(n_toks / dt, 1), round(dt / n_toks * 1000.0, 2)

    fp32_tps, fp32_ms = bench_dec(model_cpu)
    int8_tps, int8_ms = bench_dec(q_model)

    return {
        "fp16_disk_mb": round(fp16_path.stat().st_size / (1024**2), 2),
        "int8_disk_mb": round(int8_path.stat().st_size / (1024**2), 2),
        "state_ram_kb": model_gpu.state_memory_kb(),
        "cpu_fp32_tok_per_s": fp32_tps,
        "cpu_fp32_ms_per_tok": fp32_ms,
        "cpu_int8_tok_per_s": int8_tps,
        "cpu_int8_ms_per_tok": int8_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1344)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')}) | VRAM={props.total_memory/(1024**3):.2f} GB")

    out_dir = Path("results_gpu")
    tok, tr_mm, va_mm, data_meta = prepare_tinystories(out_dir=out_dir, vocab_size=4096)
    print(
        f"Dataset TinyStoriesV2-GPT4: train={int(data_meta['train_tokens']):,} tok, "
        f"valid={int(data_meta['valid_tokens']):,} tok ({data_meta['chars_per_tok']:.2f} chars/tok)"
    )

    cfg = PureRNNConfig(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        conv_kernel=4,
        eos_id=tok.eos_id,
    )
    verify_pure_rnn_exactness(cfg, device)

    torch.manual_seed(args.seed)
    model = PureKDARNN(cfg).to(device)
    n_params = model.count_parameters()
    toks_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_tokens = args.steps * toks_per_step
    print(
        f"Model PureKDARNN (100% Pure Dense RNN, 0 attention layers): "
        f"{n_params:,} params | O(1) state={model.state_memory_kb():.1f} KB"
    )
    print(
        f"Training: {args.steps} steps x {toks_per_step:,} tok/step = {total_tokens/1e6:.2f}M tokens "
        f"(B={args.batch_size}x{args.grad_accum}, T={args.seq_len}, BF16 + Custom RDNA 4 HIP Kernels)"
    )

    decay_p = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_p = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(args.seed)
    warmup = max(50, args.steps // 20)
    min_lr = args.lr * 0.1
    eval_every = max(100, args.steps // 10)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_state = None
    tr_loss_sum = 0.0
    tr_loss_cnt = 0

    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    t_last = t_start
    toks_since = 0

    model.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            cur_lr = args.lr * step / warmup
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            cur_lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = sample_batch(tr_mm, args.batch_size, args.seq_len, rng, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y, isolate_docs=True)
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            step_loss += float(loss.item()) / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        tr_loss_sum += step_loss
        tr_loss_cnt += 1
        toks_since += toks_per_step

        if step in (1, 25, 50) or step % eval_every == 0 or step == args.steps:
            torch.cuda.synchronize()
            now = time.perf_counter()
            tps = toks_since / max(1e-6, now - t_last)
            vl = eval_split(model, va_mm, seq_len=args.seq_len, device=device, n_batches=24, batch_size=args.batch_size)
            tr_avg = tr_loss_sum / max(1, tr_loss_cnt)
            bpc = vl / (data_meta["chars_per_tok"] * math.log(2))
            ppl = math.exp(min(vl, 20.0))
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            rec = {
                "step": step,
                "tokens_m": round(step * toks_per_step / 1e6, 2),
                "train_loss": round(tr_avg, 4),
                "val_loss": round(vl, 4),
                "val_ppl": round(ppl, 2),
                "val_bpc": round(bpc, 4),
                "tok_per_s": round(tps, 0),
                "elapsed_s": round(now - t_start, 1),
            }
            history.append(rec)
            print(
                f"  step {step:4d}/{args.steps} ({rec['tokens_m']:5.2f}M tok) | "
                f"tr={tr_avg:.4f} val={vl:.4f} (PPL={ppl:5.2f}, BPC={bpc:.3f}) | "
                f"{tps:,.0f} tok/s | peak VRAM={vram_gb:.2f} GB | {now - t_start:.0f}s",
                flush=True,
            )
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            tr_loss_sum = 0.0
            tr_loss_cnt = 0
            toks_since = 0
            t_last = time.perf_counter()

    total_train_s = round(time.perf_counter() - t_start, 1)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Full validation + 2x (T=1024) & 4x (T=2048) zero-shot length extrapolation!
    print("\nEvaluating 1x (T=512), 2x (T=1024), and 4x (T=2048) zero-shot length extrapolation...")
    extrap = {}
    for ev_T, ev_B in [(512, 16), (1024, 8), (2048, 4)]:
        el = eval_split(model, va_mm, seq_len=ev_T, device=device, n_batches=20, batch_size=ev_B, seed=999)
        extrap[str(ev_T)] = {
            "loss": round(el, 4),
            "ppl": round(math.exp(min(el, 20.0)), 2),
            "bpc": round(el / (data_meta["chars_per_tok"] * math.log(2)), 4),
        }
        print(f"  T={ev_T:4d}: val_loss={el:.4f} | PPL={extrap[str(ev_T)]['ppl']:.2f} | BPC={extrap[str(ev_T)]['bpc']:.4f}")

    # Generate complete stories using exact O(1) recurrent step() on RX 9060 XT
    print("\nGenerating stories with exact O(1) recurrent decoding (1.05 MB state)...")
    samples = []
    for idx_p, prompt in enumerate(STORY_PROMPTS):
        torch.manual_seed(100 + idx_p)
        pids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        out_ids = model.generate(
            pids, max_new_tokens=220, temperature=0.75, min_p=0.05, top_p=0.92,
            repetition_penalty=1.10, presence_penalty=0.15, stop_on_eos=True,
        )[0].tolist()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n_gen = len(out_ids) - pids.size(1)
        txt = tok.decode(out_ids).replace("<|endoftext|>", "").strip()
        samples.append({"prompt": prompt, "text": txt, "gen_tokens": n_gen, "gpu_tok_per_s": round(n_gen / max(1e-6, dt), 1)})
        print(f"\n--- Story {idx_p + 1} ({n_gen} tok @ {n_gen/max(1e-6,dt):.0f} tok/s on RX 9060 XT) ---")
        print(txt[:420])

    # Export FP16 & INT8 mobile checkpoints and benchmark CPU edge speed
    print("\nExporting mobile FP16 & INT8 checkpoints and benchmarking CPU edge decoding...")
    mobile = benchmark_mobile_cpu_and_int8(model, tok, out_dir, val_loss=extrap["512"]["loss"])
    print(f"  Mobile footprint: FP16={mobile['fp16_disk_mb']} MB | INT8={mobile['int8_disk_mb']} MB | State={mobile['state_ram_kb']} KB")
    print(f"  CPU edge decode : FP32={mobile['cpu_fp32_tok_per_s']} tok/s | INT8={mobile['cpu_int8_tok_per_s']} tok/s")

    payload = {
        "gpu": f"{props.name} ({getattr(props, 'gcnArchName', 'gfx1200')})",
        "vram_total_gb": round(props.total_memory / (1024**3), 2),
        "peak_train_vram_gb": peak_vram_gb,
        "params": n_params,
        "config": cfg.__dict__,
        "dataset": data_meta,
        "train_steps": args.steps,
        "total_tokens_trained": total_tokens,
        "total_train_seconds": total_train_s,
        "avg_train_tok_per_s": round(total_tokens / max(1.0, total_train_s), 0),
        "extrapolation": extrap,
        "mobile": mobile,
        "history": history,
        "samples": samples,
    }
    metrics_path = out_dir / "metrics_30m.json"
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved complete 30M Pure RNN GPU training results to {metrics_path}!")


if __name__ == "__main__":
    main()
