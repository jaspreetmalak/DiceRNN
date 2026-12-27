"""
Dice-Zero Stage 1 (Foundation WSD Plateau) & Stage 2 (Annealing + T=4096 1-sqrt Cooldown) Pretrainer.
Features:
  - 100% From-Scratch Pure-RNN (0 Attention, 0 KV Cache, O(1) State)
  - Stochastic Design-A Looped Depth (R in {1, 2, 3} -> Reasoning Levels Low / Medium / High!)
    + Ouro Intermediate Loop Supervision + Huginn TBPTT
  - DeepSeek-V3 Fine-Grained SparseMoE (aux-loss-free bias balancing, torch._grouped_mm)
  - Multi-Token Prediction (MTP-2) + HybridMuonAdamW + WSD (open-ended stable plateau / 1-sqrt cooldown)
  - Rolling Google Drive checkpoint save + exact full-state resume (model, optimizer, step, tokens, history)
  - Live per-domain validation PPL (FineWeb-Edu, Cosmopedia, FineMath, Code) + R=1/2/3 depth scaling audit!
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from training_zero.data_stream import MultiDomainPrefetchLoader, build_or_load_val_shards
from training_zero.export_dicernn import export_dice_zero_to_dicernn
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.optim import HybridMuonAdamW, chunked_ce_zloss, wsd_lr


# Preset architectures (all Dh=64 exact, SmolLM2 49,152 digit-safe vocab, Design-A Looped R=1/2/3)
PRESETS: dict[str, dict[str, Any]] = {
    "mini_200m": dict(
        d_model=640, n_layers=10, n_heads=10,
        moe_num_experts=12, moe_top_k=2, moe_shared_d_ff=896, moe_routed_d_ff=448,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
    ),
    "xxs_350m": dict(
        d_model=768, n_layers=12, n_heads=12,
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
    ),
    "xs_650m": dict(
        d_model=1024, n_layers=12, n_heads=16,
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1408, moe_routed_d_ff=704,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
    ),
    "s_1b": dict(
        d_model=1280, n_layers=12, n_heads=20,
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1792, moe_routed_d_ff=896,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
    ),
    "m_1_5b": dict(
        d_model=1536, n_layers=12, n_heads=24,
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=2048, moe_routed_d_ff=1024,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
    ),
    "l_2_1b": dict(
        d_model=1536, n_layers=14, n_heads=24,
        moe_num_experts=20, moe_top_k=2, moe_shared_d_ff=2048, moe_routed_d_ff=1024,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2, loop_bptt=2,
    ),
    # --- Pure-RNN v2 R&D Promoted Presets (Dh=128, multiscale gamma+beta=1.0, residual deep-R loop, full BPTT!) ---
    "xxs_350m_v2": dict(
        d_model=768, n_layers=12, n_heads=6,   # Dh = 128 exact (4x larger O(1) matrix state!)
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, mtp_depth=1,
    ),
    "xxs_220m_v2_4e": dict(
        d_model=768, n_layers=12, n_heads=6,   # Dh = 128 + 4E heavy-shared MoE (+27% faster, 4x tok/expert!)
        moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, mtp_depth=1,
    ),
    "xxs_180m_v2_dense": dict(
        d_model=768, n_layers=12, n_heads=6,   # Dh = 128 + Dense SwiGLU (+46% faster, compact binary!)
        d_ff=2048, moe_num_experts=0,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, mtp_depth=1,
    ),
    "s_1b_v2": dict(
        d_model=1280, n_layers=12, n_heads=10, # Dh = 128 exact + Spectral MuP Muon LR transfer!
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1792, moe_routed_d_ff=896,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, mtp_depth=1,
    ),
    # --- Pure-RNN v3 Frontier Promoted Presets (+ multi-lag induction heads + RWKV-7 r_k bonus + CWD!) ---
    "xxs_350m_v3": dict(
        d_model=768, n_layers=12, n_heads=6,   # Dh=128 + multilag [0,1,1,2,2,2] + r_k + residual deep-R
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True, mtp_depth=1,
    ),
    "xxs_220m_v3_4e": dict(
        d_model=768, n_layers=12, n_heads=6,   # Fastest MoE sweet spot: 4E heavy-shared + full v3 stack!
        moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True, mtp_depth=1,
    ),
    "xxs_180m_v3_dense": dict(
        d_model=768, n_layers=12, n_heads=6,   # Compact dense + full v3 stack!
        d_ff=2048, moe_num_experts=0,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True, mtp_depth=1,
    ),
    "s_1b_v3": dict(
        d_model=1280, n_layers=12, n_heads=10, # 1B flagship Pure-RNN v3 (Spectral MuP + CWD transfers lr!)
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1792, moe_routed_d_ff=896,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True, mtp_depth=1,
    ),
    # --- Pure-RNN v4 Frontier Promoted Presets (+ bounded sigmoid output gate + NorMuon + 2x emb LR!) ---
    "xxs_350m_v4": dict(
        d_model=768, n_layers=12, n_heads=6,   # Full v4 stack: 0 extra params, 1-bit C++20 flag!
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1024, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True,
        out_gate="sigmoid", mtp_depth=1,
    ),
    "xxs_220m_v4_4e": dict(
        d_model=768, n_layers=12, n_heads=6,   # Best Pure-RNN v4 MoE sweet spot (-59.9% PPL vs v1!)
        moe_num_experts=4, moe_top_k=1, moe_shared_d_ff=1536, moe_routed_d_ff=512,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True,
        out_gate="sigmoid", mtp_depth=1,
    ),
    "xxs_180m_v4_dense": dict(
        d_model=768, n_layers=12, n_heads=6,   # Compact dense + full Pure-RNN v4 stack!
        d_ff=2048, moe_num_experts=0,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True,
        out_gate="sigmoid", mtp_depth=1,
    ),
    "s_1b_v4": dict(
        d_model=1280, n_layers=12, n_heads=10, # 1B flagship Pure-RNN v4 (NorMuon + Spectral MuP + CWD + emb2x!)
        moe_num_experts=16, moe_top_k=2, moe_shared_d_ff=1792, moe_routed_d_ff=896,
        loop_iters=3, loop_prelude_layers=2, loop_coda_layers=2,
        loop_inject_mode="residual", loop_bptt=0, loop_deep_sup=0.0,
        multiscale_gamma_init=True, shift_k_mode="multilag", use_qk_bonus=True,
        out_gate="sigmoid", mtp_depth=1,
    ),
}


@torch.no_grad()
def evaluate_domains(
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
        results[dom] = round(math.exp(min(20.0, mean_nll)), 3)
        all_nlls.append(mean_nll)

    avg_nll = float(np.mean(all_nlls)) if all_nlls else 20.0
    results["avg_ppl"] = round(math.exp(min(20.0, avg_nll)), 3)
    results["avg_nll"] = round(avg_nll, 4)
    model.train()
    return results


@torch.no_grad()
def eval_loop_scaling(
    model: DiceZeroModel,
    val_shards: dict[str, np.ndarray],
    seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> dict[str, float]:
    """Verify monotonic Low (R=1) -> Medium (R=2) -> High (R=3) -> OOD (R=4) test-time depth scaling."""
    out = {}
    for r in (1, 2, 3, 4):
        res = evaluate_domains(model, val_shards, seq_len, device, amp_dtype, num_loops=r, batches_per_domain=4, batch_size=2)
        out[f"R{r}_ppl"] = res["avg_ppl"]
    return out


def _clean_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip any torch.compile `_orig_mod.` prefix so checkpoints stay 100% portable."""
    return {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in sd.items()}


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst_tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, dst_tmp)
    os.replace(dst_tmp, dst)


def save_checkpoint(
    path: Path,
    model: DiceZeroModel,
    opt: HybridMuonAdamW,
    step: int,
    tokens_seen: int,
    docs_consumed: int,
    best_ppl: float,
    history: list[dict[str, Any]],
    backup_dir: Path | None = None,
    scaler: torch.amp.GradScaler | None = None,
    rng_loop_state: Any = None,
    file_cursors: dict[str, int] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload: dict[str, Any] = {
        "cfg": model.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in _clean_state_dict(model.state_dict()).items()},
        "optimizer": opt.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "docs_consumed": docs_consumed,
        "best_ppl": best_ppl,
        "history": history,
    }
    if scaler is not None and scaler.is_enabled():
        payload["scaler"] = scaler.state_dict()
    if rng_loop_state is not None:
        payload["rng_loop_state"] = rng_loop_state
    if file_cursors:
        payload["file_cursors"] = dict(file_cursors)
    torch.save(payload, tmp)
    os.replace(tmp, path)
    if backup_dir is not None:
        _atomic_copy(path, backup_dir / path.name)
        print(f"  [Backup] Synced {path.name} -> {backup_dir / path.name}", flush=True)


def export_weights_fp16(
    model: DiceZeroModel,
    out_path: Path,
    step: int,
    tokens_seen: int,
    worker_id: int = 0,
    round_ce: float = 0.0,
    round_tokens: int = 0,
) -> Path:
    """Atomic compact FP16 weight dump for DiLoCo rounds (2D/3D weights FP16; tiny 1D norms/router_bias FP32)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    compact_sd: dict[str, torch.Tensor] = {}
    for k, v in _clean_state_dict(model.state_dict()).items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim >= 2:
            compact_sd[k] = t.to(torch.float16)
        else:
            compact_sd[k] = t.to(torch.float32) if t.is_floating_point() else t
    payload = {
        "model": compact_sd,
        "cfg": model.cfg.to_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "round_tokens": int(round_tokens),
        "worker_id": int(worker_id),
        "round_ce": float(round_ce),
    }
    torch.save(payload, tmp)
    os.replace(tmp, out_path)
    print(f"[DiLoCo] Exported FP16 weights ({out_path.stat().st_size/1e6:.1f} MB) -> {out_path}", flush=True)
    return out_path


def load_init_weights(model: DiceZeroModel, weights_path: Path) -> None:
    """Overlay global DiLoCo theta_t weights onto model in-place (preserving FP32 params & optimizer state links)."""
    ck = torch.load(weights_path, map_location="cpu", weights_only=False)
    raw_sd = ck["model"] if (isinstance(ck, dict) and "model" in ck and isinstance(ck["model"], dict)) else ck
    sd = _clean_state_dict(raw_sd)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Allow ONLY training-only mtp_head keys to be absent if loading an eval-only weight dump
    bad_missing = [k for k in missing if not (k.startswith("mtp_head.") or k.startswith("mtp_extra_heads."))]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"Incompatible --init-weights {weights_path}: missing={bad_missing[:8]}, unexpected={unexpected[:8]}"
        )
    if missing:
        print(f"[DiLoCo] Loaded --init-weights ({len(sd)} tensors; kept local mtp_head={len(missing)} keys) <- {weights_path}", flush=True)
    else:
        print(f"[DiLoCo] Loaded --init-weights ({len(sd)} tensors, exact strict match) <- {weights_path}", flush=True)


def export_snapshot(
    model: DiceZeroModel,
    out_path: Path,
    tok_json: str,
    backup_dir: Path | None = None,
    latest_link: Path | None = None,
) -> Path:
    was_training = model.training
    model.eval()
    try:
        export_dice_zero_to_dicernn(model, out_path, tok_json, quantize_int8=True)
        print(f"[Export] Exported INT8 .dicernn ({out_path.stat().st_size/1e6:.1f} MB) -> {out_path}", flush=True)
        if latest_link is not None and latest_link != out_path:
            _atomic_copy(out_path, latest_link)
        if backup_dir is not None:
            _atomic_copy(out_path, backup_dir / out_path.name)
            if latest_link is not None:
                _atomic_copy(out_path, backup_dir / latest_link.name)
    finally:
        if was_training:
            model.train()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero From-Scratch Pure-RNN Pretrainer")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="s_1b")
    ap.add_argument("--stage", choices=["foundation", "anneal", "dense_v2"], default="foundation")
    ap.add_argument("--phase", choices=["stable", "decay", "cosine"], default="stable")
    ap.add_argument("--steps", type=int, default=2000, help="Target global step to stop at")
    ap.add_argument("--total-steps", type=int, default=0, help="Global schedule total steps (defaults to --steps)")
    ap.add_argument("--round-steps", type=int, default=0, help="DiLoCo inner steps H to run this invocation (0=run to --steps)")
    ap.add_argument("--global-step", type=int, default=-1, help="Optional global step anchor for respawned DiLoCo workers")
    ap.add_argument("--worker-id", type=int, default=0, help="DiLoCo worker rank [0..num_workers-1]")
    ap.add_argument("--num-workers", type=int, default=1, help="Total concurrent DiLoCo workers")
    ap.add_argument("--init-weights", default="", help="Optional global theta_t weights .pt overlaid before training")
    ap.add_argument("--export-weights-fp16", default="", help="Optional atomic FP16 state_dict output path at end of round")
    ap.add_argument("--warmup-steps", type=int, default=400)
    ap.add_argument("--decay-start-step", type=int, default=0)
    ap.add_argument("--decay-steps", type=int, default=0, help="WSD decay steps (0=auto: sched_total_steps - decay_start_step)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    ap.add_argument("--muon-lr-mult", type=float, default=3.0)
    ap.add_argument("--muon-mup", action="store_true", default=None, help="Use Spectral MuP Muon scaling (auto-enabled on *_v2*/*_v3*/*_v4* presets)")
    ap.add_argument("--no-muon-mup", dest="muon_mup", action="store_false")
    ap.add_argument("--cautious-wd", action="store_true", default=None, help="Use Cautious Weight Decay (auto-enabled on *_v3*/*_v4* presets)")
    ap.add_argument("--no-cautious-wd", dest="cautious_wd", action="store_false")
    ap.add_argument("--normuon", action="store_true", default=None, help="Use NorMuon row-wise variance normalization (auto-enabled on *_v4* presets)")
    ap.add_argument("--no-normuon", dest="normuon", action="store_false")
    ap.add_argument("--emb-lr-mult", type=float, default=-1.0, help="Independent AdamW LR mult for tok_emb/lm_head (-1=auto: 2.0 on *_v4*, 1.0 otherwise)")
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--hard-alpha", type=float, default=0.10)
    ap.add_argument("--mtp-weight", type=float, default=0.25)
    ap.add_argument("--loop-deep-sup", type=float, default=-1.0, help="Ouro intermediate loop sup (-1=preset default: 0.0 for v2, 0.15 for v1)")
    ap.add_argument("--loop-bptt", type=int, default=-1, help="Huginn TBPTT depth (-1=preset default, 0=full BPTT)")
    ap.add_argument("--loop-r-probs", default="", help="Optional comma-separated R=1,2,3 sampling probs (empty=auto: 0.10,0.20,0.70 for v2 residual; 0.25,0.35,0.40 for v1)")
    ap.add_argument("--chunk-tokens", type=int, default=2048)
    ap.add_argument("--kernel-backend", default="auto", choices=["auto", "fla_dplr", "cuda_sram", "ref_fp32"])
    ap.add_argument("--grad-ckpt", action="store_true", default=True)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--compile", action="store_true", default=False, help="Compile DiceZero blocks via in-place torch.compile")
    ap.add_argument("--compile-mode", default="default", choices=["default", "reduce-overhead", "max-autotune-no-cudagraphs"])
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--export-every", type=int, default=0, help="Periodic INT8 .dicernn snapshot interval (0=off)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--tok-json", default="results_gpu/smollm2_tokenizer.json")
    ap.add_argument("--work-dir", default="/content/dice_zero_run")
    ap.add_argument("--backup-dir", default="", help="Optional Google Drive backup directory")
    ap.add_argument("--resume", default="", help="Path to ckpt_latest.pt (auto-detected in backup-dir/work-dir if empty)")
    ap.add_argument("--export-dicernn", action="store_true", help="Export INT8 .dicernn at end of run")
    ap.add_argument("--shard-tokens", type=int, default=8000000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)) else torch.float16
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(args.backup_dir) if args.backup_dir else None

    # Auto-detect latest checkpoint for seamless multi-session Colab resume!
    resume_path: Path | None = Path(args.resume) if args.resume else None
    if resume_path is None:
        for cand in [
            (backup_dir / "ckpt_latest.pt") if backup_dir else None,
            work_dir / "ckpt_latest.pt",
        ]:
            if cand is not None and cand.exists():
                resume_path = cand
                break

    start_step = 0
    tokens_seen = 0
    docs_consumed = 0
    best_ppl = float("inf")
    history: list[dict[str, Any]] = []
    saved_scaler_state: dict[str, Any] | None = None
    saved_rng_loop_state: Any = None
    saved_file_cursors: dict[str, int] | None = None

    use_muon_mup = ("_v2" in args.preset or "_v3" in args.preset or "_v4" in args.preset) if args.muon_mup is None else bool(args.muon_mup)
    use_cwd = ("_v3" in args.preset or "_v4" in args.preset) if args.cautious_wd is None else bool(args.cautious_wd)
    use_normuon = ("_v4" in args.preset) if args.normuon is None else bool(args.normuon)
    use_emb_lr_mult = (2.0 if "_v4" in args.preset else 1.0) if args.emb_lr_mult < 0.0 else float(args.emb_lr_mult)
    if resume_path is not None and resume_path.exists():
        print(f"[Resume] Loading checkpoint: {resume_path}", flush=True)
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        cfg_dict = dict(ck["cfg"])
        cfg_dict["kernel_backend"] = args.kernel_backend
        cfg_dict["grad_checkpointing"] = args.grad_ckpt
        cfg_dict["mtp_weight"] = args.mtp_weight
        if args.loop_deep_sup >= 0.0:
            cfg_dict["loop_deep_sup"] = args.loop_deep_sup
        if args.loop_bptt >= 0:
            cfg_dict["loop_bptt"] = args.loop_bptt
        cfg = DiceZeroConfig(**cfg_dict)
        if args.muon_mup is None and cfg.loop_inject_mode == "residual":
            use_muon_mup = True
        if args.cautious_wd is None and (cfg.use_qk_bonus or cfg.shift_k_mode != "none"):
            use_cwd = True
        if args.normuon is None and cfg.out_gate == "sigmoid":
            use_normuon = True
        if args.emb_lr_mult < 0.0 and cfg.out_gate == "sigmoid":
            use_emb_lr_mult = 2.0
        model = DiceZeroModel(cfg).to(device)
        model.load_state_dict(_clean_state_dict(ck["model"]), strict=True)
        opt = HybridMuonAdamW(
            model.named_parameters(), lr=args.lr, muon_lr_mult=args.muon_lr_mult,
            weight_decay=args.wd, muon_mup_scale=use_muon_mup, cautious_wd=use_cwd,
            normuon=use_normuon, emb_lr_mult=use_emb_lr_mult,
        )
        try:
            opt.load_state_dict(ck["optimizer"])
        except Exception as exc:
            print(f"[Resume] WARN could not restore optimizer state ({exc}); starting fresh optimizer.", flush=True)
        start_step = int(ck.get("step", 0))
        tokens_seen = int(ck.get("tokens_seen", 0))
        docs_consumed = int(ck.get("docs_consumed", 0))
        best_ppl = float(ck.get("best_ppl", float("inf")))
        history = list(ck.get("history", []))
        saved_scaler_state = ck.get("scaler")
        saved_rng_loop_state = ck.get("rng_loop_state")
        saved_file_cursors = ck.get("file_cursors")
        del ck
        gc.collect()
    else:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        pkw = dict(PRESETS[args.preset])
        pkw.update(
            kernel_backend=args.kernel_backend,
            grad_checkpointing=args.grad_ckpt,
            mtp_weight=args.mtp_weight,
        )
        if args.loop_deep_sup >= 0.0:
            pkw["loop_deep_sup"] = args.loop_deep_sup
        if args.loop_bptt >= 0:
            pkw["loop_bptt"] = args.loop_bptt
        cfg = DiceZeroConfig(**pkw)
        model = DiceZeroModel(cfg).to(device)
        opt = HybridMuonAdamW(
            model.named_parameters(), lr=args.lr, muon_lr_mult=args.muon_lr_mult,
            weight_decay=args.wd, muon_mup_scale=use_muon_mup, cautious_wd=use_cwd,
            normuon=use_normuon, emb_lr_mult=use_emb_lr_mult,
        )

    if args.init_weights:
        iw_path = Path(args.init_weights)
        assert iw_path.exists(), f"Missing --init-weights file: {iw_path}"
        load_init_weights(model, iw_path)

    if args.global_step >= 0:
        start_step = int(args.global_step)

    sched_total_steps = args.total_steps if args.total_steps > 0 else args.steps
    end_step = (start_step + args.round_steps) if args.round_steps > 0 else args.steps

    if args.compile:
        print(f"[Compile] Compiling {len(model.blocks)} DiceZero blocks in-place (mode={args.compile_mode})...", flush=True)
        model.compile_blocks(mode=args.compile_mode, dynamic=False)

    c1 = model.param_counts(1)
    c2 = model.param_counts(2)
    c3 = model.param_counts(3)
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum
    gpu_str = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    worker_tag = f" | W{args.worker_id}/{args.num_workers}" if args.num_workers > 1 else ""
    print(
        f"==============================================================================\n"
        f" Dice-Zero 100% From-Scratch Pure-RNN ({args.preset} | stage={args.stage} | phase={args.phase}{worker_tag})\n"
        f" Hardware : {gpu_str} | AMP={amp_dtype} | grad_ckpt={cfg.grad_checkpointing} | compile={args.compile}\n"
        f" Params   : Total={c1['total']/1e6:.1f}M | Active R1/R2/R3={c1['active']/1e6:.0f}/{c2['active']/1e6:.0f}/{c3['active']/1e6:.0f}M | MTP={c1['mtp']/1e6:.1f}M\n"
        f" O(1) Mem : R1={model.state_memory_mb(1):.2f} MB | R2={model.state_memory_mb(2):.2f} MB | R3={model.state_memory_mb(3):.2f} MB\n"
        f" Schedule : Step {start_step} -> {end_step} (sched_tot={sched_total_steps}) | B={args.batch_size}xT={args.seq_len}xGA={args.grad_accum} = {toks_per_step:,} tok/step\n"
        f" Tokens   : Seen={tokens_seen/1e6:.2f}M -> Target={(tokens_seen + max(0, end_step - start_step) * toks_per_step)/1e6:.2f}M\n"
        f"==============================================================================",
        flush=True,
    )

    val_shards: dict[str, np.ndarray] = {}
    if args.eval_every > 0:
        val_cache = (backup_dir / "val_shards") if backup_dir else (work_dir / "val_shards")
        val_shards = build_or_load_val_shards(args.tok_json, val_cache, tokens_per_domain=131072, eos_id=cfg.eos_id)

    loader_sig = inspect.signature(MultiDomainPrefetchLoader.__init__).parameters
    loader_kwargs: dict[str, Any] = dict(
        tokenizer_json=args.tok_json,
        stage=args.stage,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        eos_id=cfg.eos_id,
        seed=args.seed + args.worker_id * 10007 + start_step,
        skip_docs=docs_consumed,
        shard_tokens=args.shard_tokens,
    )
    if "worker_id" in loader_sig and "num_workers" in loader_sig:
        loader_kwargs["worker_id"] = args.worker_id
        loader_kwargs["num_workers"] = args.num_workers
    if saved_file_cursors and "file_cursors" in loader_sig:
        loader_kwargs["file_cursors"] = saved_file_cursors
    loader = MultiDomainPrefetchLoader(**loader_kwargs)

    # FP16 GradScaler starts at 4096.0 (not 65536.0 > FP16 max 65504!) so Step 1 has nan=0!
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler, init_scale=4096.0, growth_interval=1000)
    if use_scaler and saved_scaler_state is not None:
        try:
            scaler.load_state_dict(saved_scaler_state)
        except Exception:
            pass
    rng_loop = random.Random(args.seed + args.worker_id * 1009 + start_step + 77)
    if saved_rng_loop_state is not None:
        try:
            rng_loop.setstate(saved_rng_loop_state)
        except Exception:
            pass
    # Stochastic loop distribution:
    #   v2 residual deep-R default: 10% R=1, 20% R=2, 70% R=3 (breaks R2->R3 collapse!)
    #   v1 legacy default         : 25% R=1, 35% R=2, 40% R=3
    if args.loop_r_probs.strip():
        rp = [float(v) for v in args.loop_r_probs.split(",")]
        assert len(rp) == 3, "--loop-r-probs requires 3 comma-separated values for R=1,2,3"
    elif cfg.loop_inject_mode == "residual" and cfg.loop_bptt == 0:
        rp = [0.10, 0.20, 0.70]
    else:
        rp = [0.25, 0.35, 0.40]
    r_choices = [1] * max(0, int(round(rp[0] * 100))) + [2] * max(0, int(round(rp[1] * 100))) + [3] * max(0, int(round(rp[2] * 100)))
    if not r_choices:
        r_choices = [3]

    def _current_docs_consumed() -> int:
        return int(getattr(loader, "total_shards_consumed", docs_consumed + loader.docs_consumed))

    def _current_file_cursors() -> dict[str, int] | None:
        fc = getattr(loader, "file_cursors", None) or getattr(loader, "_file_cursors", None)
        return dict(fc) if isinstance(fc, dict) else None

    model.train()
    t_run = time.perf_counter()
    t_log = t_run
    ce_acc = mtp_acc = 0.0
    log_cnt = 0
    round_ce_sum = 0.0
    round_ce_cnt = 0
    round_tokens_seen = 0
    nan_skips = 0
    inv_ga = 1.0 / float(args.grad_accum)
    eff_decay_steps = args.decay_steps if args.decay_steps > 0 else max(1, sched_total_steps - args.decay_start_step)
    last_step = start_step

    try:
        for step in range(start_step + 1, end_step + 1):
            last_step = step
            cur_lr = wsd_lr(
                step=step,
                peak_lr=args.lr,
                warmup_steps=args.warmup_steps,
                phase=args.phase,
                total_steps=sched_total_steps,
                decay_start_step=args.decay_start_step,
                decay_steps=eff_decay_steps,
                min_ratio=0.05,
            )
            opt.set_lr(cur_lr)
            opt.zero_grad(set_to_none=True)

            R_loop = rng_loop.choice(r_choices) if model.is_looped else 1
            # Zero mid-step CPU-GPU syncs: accumulate CE & MTP losses as GPU scalars across grad_accum!
            step_ce_t = torch.zeros((), device=device, dtype=torch.float32)
            step_mtp_t = torch.zeros((), device=device, dtype=torch.float32)

            for _ in range(args.grad_accum):
                x, y = loader.next_batch(device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    h, inter = model.forward_hidden(
                        x,
                        isolate_docs=True,
                        num_loops=R_loop,
                        return_inter_hidden=(R_loop > 1 and cfg.loop_deep_sup > 0.0),
                    )
                    l_main, raw_ce = chunked_ce_zloss(
                        h, model.lm_head_weight(), y,
                        chunk_tokens=args.chunk_tokens, z_loss_weight=1e-4, hard_token_alpha=args.hard_alpha,
                    )
                    loss = l_main
                    if inter:
                        w_inter = cfg.loop_deep_sup / float(len(inter))
                        for hi in inter:
                            li, _ = chunked_ce_zloss(
                                hi, model.lm_head_weight(), y,
                                chunk_tokens=args.chunk_tokens, z_loss_weight=1e-4,
                            )
                            loss = loss + w_inter * li
                    if model.mtp_head is not None and cfg.mtp_weight > 0.0 and x.size(1) > 1:
                        h_mtp = model.mtp_head(h[:, :-1, :], model.tok_emb(x[:, 1:]))
                        # Strictly mask MTP-2 targets across EOS document boundaries (zero cross-doc leak!)
                        y_mtp = y[:, 1:].masked_fill((x[:, :-1] == cfg.eos_id) | (x[:, 1:] == cfg.eos_id), -100)
                        l_mtp, raw_mtp = chunked_ce_zloss(
                            h_mtp, model.lm_head_weight(), y_mtp,
                            chunk_tokens=args.chunk_tokens, z_loss_weight=1e-4,
                        )
                        loss = loss + cfg.mtp_weight * l_mtp
                        step_mtp_t.add_(raw_mtp.detach())

                scaled_loss = loss * inv_ga
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                step_ce_t.add_(raw_ce.detach())

            step_applied = False
            if use_scaler:
                scaler.unscale_(opt)
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if math.isfinite(gn):
                    scaler.step(opt)
                    step_applied = True
                else:
                    nan_skips += 1
                scaler.update()
            else:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if math.isfinite(gn):
                    opt.step()
                    step_applied = True
                else:
                    nan_skips += 1

            if step_applied:
                bias_stats = model.update_moe_biases()
            else:
                model.reset_moe_counts()
                bias_stats = {"router_bias_min": 0.0, "router_bias_max": 0.0}

            tokens_seen += toks_per_step
            round_tokens_seen += toks_per_step
            step_ce_val = float(step_ce_t.item()) * inv_ga
            ce_acc += step_ce_val
            round_ce_sum += step_ce_val
            round_ce_cnt += 1
            mtp_acc += float(step_mtp_t.item()) * inv_ga
            log_cnt += 1

            if step % args.log_every == 0 or step == start_step + 1 or step == end_step:
                now = time.perf_counter()
                dt = max(1e-6, now - t_log)
                tps = (log_cnt * toks_per_step) / dt
                avg_ce = ce_acc / max(1, log_cnt)
                avg_mtp = mtp_acc / max(1, log_cnt)
                el_min = (now - t_run) / 60.0
                print(
                    f"[step {step:6d}/{end_step} | {tokens_seen/1e6:8.2f}M tok | {el_min:5.1f}m] "
                    f"ce={avg_ce:.4f} (ppl={math.exp(min(20.0, avg_ce)):7.2f}) | mtp={avg_mtp:.3f} | "
                    f"gn={gn:.2f} | lr={cur_lr:.2e} | R={R_loop} | {tps:7.0f} tok/s | "
                    f"moe_b=[{bias_stats['router_bias_min']:+.2f},{bias_stats['router_bias_max']:+.2f}] | nan={nan_skips}",
                    flush=True,
                )
                ce_acc = mtp_acc = 0.0
                log_cnt = 0
                t_log = now

            if args.eval_every > 0 and (step % args.eval_every == 0 or (args.round_steps == 0 and step == end_step)):
                ev = evaluate_domains(model, val_shards, min(args.seq_len, 2048), device, amp_dtype, num_loops=3)
                loop_ev = eval_loop_scaling(model, val_shards, min(args.seq_len, 2048), device, amp_dtype)
                row = {
                    "step": step,
                    "tokens_M": round(tokens_seen / 1e6, 2),
                    "lr": cur_lr,
                    "val": ev,
                    "loop_scaling": loop_ev,
                    "moe_bias": bias_stats,
                    "nan_skips": nan_skips,
                    "wall_min": round((time.perf_counter() - t_run) / 60.0, 2),
                }
                history.append(row)
                print(
                    f"  >>> [VAL step {step}] avg_PPL={ev['avg_ppl']:.2f} "
                    f"(FW={ev.get('fineweb_edu',0):.2f} Cosmo={ev.get('cosmopedia',0):.2f} "
                    f"Math={ev.get('finemath',0):.2f} Code={ev.get('code',0):.2f}) | "
                    f"Loop R1={loop_ev['R1_ppl']:.2f} -> R2={loop_ev['R2_ppl']:.2f} -> R3={loop_ev['R3_ppl']:.2f} -> R4={loop_ev['R4_ppl']:.2f}",
                    flush=True,
                )
                # Write live metrics JSON atomically
                mpath = work_dir / "metrics.json"
                mtmp = mpath.with_suffix(".json.tmp")
                mtmp.write_text(json.dumps({"cfg": cfg.to_dict(), "history": history}, indent=2), encoding="utf-8")
                os.replace(mtmp, mpath)
                if backup_dir is not None:
                    _atomic_copy(mpath, backup_dir / "metrics.json")

                if ev["avg_ppl"] < best_ppl:
                    best_ppl = ev["avg_ppl"]
                    save_checkpoint(
                        work_dir / "ckpt_best.pt", model, opt, step, tokens_seen,
                        _current_docs_consumed(), best_ppl, history, backup_dir=backup_dir,
                        scaler=scaler, rng_loop_state=rng_loop.getstate(), file_cursors=_current_file_cursors(),
                    )

            if (args.save_every > 0 and step % args.save_every == 0) or step == end_step:
                save_checkpoint(
                    work_dir / "ckpt_latest.pt", model, opt, step, tokens_seen,
                    _current_docs_consumed(), best_ppl, history, backup_dir=backup_dir,
                    scaler=scaler, rng_loop_state=rng_loop.getstate(), file_cursors=_current_file_cursors(),
                )

            if args.export_every > 0 and (step % args.export_every == 0) and step < end_step:
                export_snapshot(
                    model,
                    work_dir / f"dice_zero_{args.preset}_step{step}_int8.dicernn",
                    args.tok_json,
                    backup_dir=backup_dir,
                    latest_link=work_dir / f"dice_zero_{args.preset}_latest_int8.dicernn",
                )

        if args.export_weights_fp16:
            export_weights_fp16(
                model,
                Path(args.export_weights_fp16),
                step=last_step,
                tokens_seen=tokens_seen,
                worker_id=args.worker_id,
                round_ce=(round_ce_sum / max(1, round_ce_cnt)),
                round_tokens=round_tokens_seen,
            )

        if args.export_dicernn:
            export_snapshot(
                model,
                work_dir / f"dice_zero_{args.preset}_step{last_step}_int8.dicernn",
                args.tok_json,
                backup_dir=backup_dir,
                latest_link=work_dir / f"dice_zero_{args.preset}_latest_int8.dicernn",
            )
    finally:
        loader.close()


if __name__ == "__main__":
    main()
