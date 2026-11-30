"""
Train, ablate, and benchmark Transformer-style RNNs vs Vanilla RNNs and Causal Transformer
on natural language generation (Tiny Shakespeare).

Experiments:
  Suite A: 6 parameter-matched (~315K params) core architectures
           (vanilla_rnn, vanilla_gru, res_gru, wkv_softmax_rnn, softmax_state_rnn, transformer)
  Suite B: 6 targeted ablations isolating Residual Stream, LayerNorm, Positional Encoding
           (sinusoidal vs learned vs none), and Internal Softmax Normalization
  Suite C: Autoregressive generation latency & state-memory scaling across T = 64..2048
           (proving O(1)/token RNN inference vs O(T)/token Transformer KV-cache inference)

Runs models in parallel across CPU worker processes for fast wall-clock execution.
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

from generate import CharTokenizer
from models import (
    build_ablation_suite,
    build_model_suite,
    count_parameters,
    instantiate_model,
)


PROMPT_TEXT = "FIRST CITIZEN:\nBefore we proceed any further, "


def load_corpus(data_path: Path) -> tuple[CharTokenizer, np.ndarray, np.ndarray]:
    text = data_path.read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    n_train = int(0.9 * len(data))
    return tok, data[:n_train], data[n_train:]


def sample_batch(data: np.ndarray, batch_size: int, seq_len: int, rng: np.random.Generator):
    ix = rng.integers(0, len(data) - seq_len - 1, size=batch_size)
    x = np.stack([data[i : i + seq_len] for i in ix])
    y = np.stack([data[i + 1 : i + 1 + seq_len] for i in ix])
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    val_data: np.ndarray,
    seq_len: int,
    n_batches: int = 24,
    batch_size: int = 16,
    seed: int = 1234,
) -> float:
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = sample_batch(val_data, batch_size, seq_len, rng)
        _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def train_one_model(job: dict[str, Any]) -> dict[str, Any]:
    """Worker function: trains one model, evaluates extrapolation, generates samples, saves checkpoint."""
    name: str = job["name"]
    group: str = job["group"]
    arch: str = job["arch"]
    model_kwargs: dict[str, Any] = job["model_kwargs"]
    data_path = Path(job["data_path"])
    ckpt_dir = Path(job["ckpt_dir"])
    steps: int = job["steps"]
    batch_size: int = job["batch_size"]
    seq_len: int = job["seq_len"]
    lr: float = job["lr"]
    threads: int = job["threads"]
    seed: int = job["seed"]

    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)

    tok, train_data, val_data = load_corpus(data_path)
    model = instantiate_model(arch, model_kwargs)
    n_params = count_parameters(model)

    # Separate weight decay: apply to 2D weights, not biases/LayerNorm/1D params
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.08},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    rng = np.random.default_rng(seed)
    eval_interval = max(50, steps // 10)
    warmup_steps = max(30, steps // 15)
    min_lr = lr * 0.1

    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    best_val = float("inf")
    best_state = None
    running_train_loss = 0.0
    running_count = 0

    model.train()
    for step in range(1, steps + 1):
        # Linear warmup + cosine decay
        if step <= warmup_steps:
            cur_lr = lr * step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        x, y = sample_batch(train_data, batch_size, seq_len, rng)
        _, loss = model(x, y)
        if not torch.isfinite(loss):
            history.append({"step": step, "train_loss": float("nan"), "val_loss": float("nan")})
            break

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        running_train_loss += float(loss.item())
        running_count += 1

        if step == 1 or step % eval_interval == 0 or step == steps:
            val_loss = evaluate_loss(model, val_data, seq_len=seq_len, n_batches=20, batch_size=16)
            tr_loss = running_train_loss / max(1, running_count)
            running_train_loss = 0.0
            running_count = 0
            history.append(
                {
                    "step": step,
                    "train_loss": round(tr_loss, 4),
                    "val_loss": round(val_loss, 4),
                    "val_bpc": round(val_loss / math.log(2), 4),
                    "val_ppl": round(math.exp(min(val_loss, 20.0)), 3),
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                }
            )
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_seconds = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)

    # Evaluate in-distribution (T=128) and length extrapolation (T=256, T=512)
    extrapolation: dict[str, float] = {}
    for eval_T in [seq_len, seq_len * 2, seq_len * 4]:
        try:
            eloss = evaluate_loss(model, val_data, seq_len=eval_T, n_batches=16, batch_size=8, seed=999)
            extrapolation[str(eval_T)] = round(eloss, 4)
        except Exception:
            extrapolation[str(eval_T)] = float("nan")

    # Generate natural language sample from identical prompt & seed
    torch.manual_seed(2026)
    prompt_ids = torch.tensor([tok.encode(PROMPT_TEXT)], dtype=torch.long)
    sample_ids = model.generate(
        prompt_ids, max_new_tokens=260, temperature=0.8, top_k=40, top_p=0.95
    )[0].tolist()
    sample_text = tok.decode(sample_ids)

    # Save checkpoint
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    torch.save(
        {
            "name": name,
            "group": group,
            "arch": arch,
            "model_kwargs": model_kwargs,
            "chars": tok.chars,
            "val_loss": best_val,
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    final_val = extrapolation.get(str(seq_len), best_val)
    pe_scale = None
    if hasattr(model, "pos_enc") and model.pos_enc is not None and hasattr(model.pos_enc, "scale"):
        pe_scale = round(float(model.pos_enc.scale.detach().item()), 5)
    return {
        "name": name,
        "group": group,
        "params": n_params,
        "pe_scale": pe_scale,
        "train_seconds": round(train_seconds, 2),
        "best_val_loss": round(best_val, 4),
        "eval_val_loss": round(final_val, 4),
        "val_bpc": round(final_val / math.log(2), 4),
        "val_ppl": round(math.exp(min(final_val, 20.0)), 3),
        "extrapolation": extrapolation,
        "history": history,
        "sample": sample_text,
        "checkpoint": str(ckpt_path),
    }


def state_num_floats(state: Any) -> int:
    if state is None:
        return 0
    if isinstance(state, torch.Tensor):
        return state.numel()
    if isinstance(state, dict):
        return sum(state_num_floats(v) for v in state.values())
    if isinstance(state, (list, tuple)):
        return sum(state_num_floats(v) for v in state)
    return 0


@torch.no_grad()
def benchmark_inference_scaling(vocab_size: int = 65) -> dict[str, list[dict[str, float]]]:
    """
    Measure per-step autoregressive decoding latency (ms/step, batch=8) and per-sequence
    recurrent/KV state memory (KB) across context lengths T = 64..4096.
    Demonstrates O(1) constant cost per token for all RNNs vs O(T) growing cost for Transformer!
    """
    torch.set_num_threads(4)
    core = build_model_suite(vocab_size=vocab_size, max_seq_len=4096)
    models_to_bench = ["res_gru", "wkv_softmax_rnn", "softmax_state_rnn", "transformer"]
    lengths = [64, 128, 256, 512, 1024, 2048, 4096]
    batch_size = 8
    measure_steps = 16
    results: dict[str, list[dict[str, float]]] = {}

    for name in models_to_bench:
        arch, _, model = core[name]
        model.eval()
        entries = []
        state = None
        tok = torch.ones(batch_size, dtype=torch.long)
        cur_pos = 0

        for target_T in lengths:
            while cur_pos < target_T:
                _, state = model.step(tok, pos=cur_pos, states=state)
                cur_pos += 1

            t0 = time.perf_counter()
            for _ in range(measure_steps):
                _, state = model.step(tok, pos=cur_pos, states=state)
                cur_pos += 1
            dt_ms = (time.perf_counter() - t0) / measure_steps * 1000.0
            mem_kb_per_seq = (state_num_floats(state) * 4.0 / 1024.0) / batch_size
            entries.append(
                {
                    "context_len": target_T,
                    "ms_per_token": round(dt_ms, 3),
                    "state_kb": round(mem_kb_per_seq, 2),
                }
            )
        results[name] = entries
    return results


def main():
    parser = argparse.ArgumentParser(description="Train and benchmark Transformer-style RNNs.")
    parser.add_argument("--data", type=str, default="data/tiny_shakespeare.txt")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--only", type=str, default="", help="Comma-separated model names to run (merges into existing metrics.json).")
    parser.add_argument("--skip-scaling", action="store_true", help="Reuse existing inference_scaling from metrics.json.")
    args = parser.parse_args()

    data_path = Path(args.data)
    results_dir = Path("results")
    ckpt_dir = results_dir / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)

    tok, train_data, val_data = load_corpus(data_path)
    print(f"Loaded {data_path}: {len(train_data):,} train chars, {len(val_data):,} val chars, vocab={tok.vocab_size}")

    core = build_model_suite(vocab_size=tok.vocab_size, max_seq_len=args.seq_len)
    abls = build_ablation_suite(vocab_size=tok.vocab_size, max_seq_len=args.seq_len)

    jobs: list[dict[str, Any]] = []
    for name, (arch, kwargs, _) in core.items():
        jobs.append(
            dict(
                name=name,
                group="core",
                arch=arch,
                model_kwargs=kwargs,
                data_path=str(data_path),
                ckpt_dir=str(ckpt_dir),
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                lr=args.lr,
                threads=args.threads_per_worker,
                seed=args.seed,
            )
        )
    for name, (arch, kwargs, _) in abls.items():
        jobs.append(
            dict(
                name=name,
                group="ablation",
                arch=arch,
                model_kwargs=kwargs,
                data_path=str(data_path),
                ckpt_dir=str(ckpt_dir),
                steps=args.steps,
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                lr=args.lr,
                threads=args.threads_per_worker,
                seed=args.seed,
            )
        )

    ordered_names = [j["name"] for j in jobs]
    out_path = results_dir / "metrics.json"
    existing_payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    completed: dict[str, dict[str, Any]] = dict(existing_payload.get("models", {}))

    if args.only.strip():
        only_set = {s.strip() for s in args.only.split(",") if s.strip()}
        run_jobs = [j for j in jobs if j["name"] in only_set]
    else:
        run_jobs = jobs

    print(
        f"Launching {len(run_jobs)} training runs ({args.steps} steps, B={args.batch_size}, T={args.seq_len}) "
        f"across {args.workers} parallel workers ({args.threads_per_worker} threads each)..."
    )
    t_all = time.perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(train_one_model, j): j["name"] for j in run_jobs}
        for fut in as_completed(futs):
            res = fut.result()
            completed[res["name"]] = res
            ext = res["extrapolation"]
            ps = f" pe_s={res['pe_scale']:.4f}" if res.get("pe_scale") is not None else ""
            print(
                f"  [DONE] {res['name']:20s} | params={res['params']:>7,d} | "
                f"val_loss(128)={res['eval_val_loss']:.4f} (BPC={res['val_bpc']:.3f}, PPL={res['val_ppl']:.2f}) | "
                f"extrap(256)={ext.get('256', float('nan')):.4f}, extrap(512)={ext.get('512', float('nan')):.4f}{ps} | "
                f"{res['train_seconds']:.1f}s",
                flush=True,
            )

    if args.skip_scaling and "inference_scaling" in existing_payload:
        inference_scaling = existing_payload["inference_scaling"]
        print("\nReused existing inference_scaling benchmark from metrics.json.")
    else:
        print("\nRunning O(1) vs O(T) inference scaling benchmark (T=64..2048)...")
        inference_scaling = benchmark_inference_scaling(vocab_size=tok.vocab_size)
        for name, entries in inference_scaling.items():
            first, last = entries[0], entries[-1]
            print(
                f"  {name:20s}: T=64 -> {first['ms_per_token']:.3f} ms/tok ({first['state_kb']:.1f} KB) | "
                f"T=2048 -> {last['ms_per_token']:.3f} ms/tok ({last['state_kb']:.1f} KB)"
            )

    payload = {
        "config": {
            "dataset": str(data_path),
            "vocab_size": tok.vocab_size,
            "train_chars": int(len(train_data)),
            "val_chars": int(len(val_data)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "lr": args.lr,
            "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        },
        "models": {n: completed[n] for n in ordered_names if n in completed},
        "inference_scaling": inference_scaling,
    }

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nAll results saved to {out_path} in {payload['config']['total_wall_seconds']:.1f}s!")


if __name__ == "__main__":
    main()
