"""
Unified Step-0 Native Multi-Expert + Verified Swarm-Free Pretrain RSI Trainer
on FineWeb-Edu + Databricks Dolly 15k (`32.8M` Pure Dense `Titans-TTT-MLP`).

Architecture (Native from Step 0 — ZERO attention, ZERO KV cache, ZERO external tools, ZERO swarm):
  Block 5: `x = x + SwiGLU(h) + CalcExpert(h) + VMExpert(h)`
  Runs all 6 custom C++ kernels natively on BOTH AMD ROCm (HIPRTC) AND NVIDIA CUDA (NVRTC — Colab A100/L4/T4)!

3-Phase Fluent Scaling Curriculum (Single Run from Step 0):
  - Phase 1 (0..65% steps — Language-First Foundation):
      75% FineWeb-Edu+Dolly | 12.5% CalcExpert | 12.5% VMExpert
      Full 1.0x LM gradient weight + gentle router ramp (`0.05 -> 0.15`) + `0.2x` TTT meta-LR
      so language fluency scales cleanly without router interference!
  - Phase 2 (65..88% steps — Multi-Expert + Swarm-Free Pretrain RSI):
      Activates live single-model Pretrain RSI cycles (exact Layer-5 VM execution + OOD verification).
  - Phase 3 (88..100% steps — Conversational Dolly-15k + Expert Precision Annealing):
      Draws 50% of LM stream directly from clean Databricks Dolly 15k instruction-response pairs
      alongside FineWeb-Edu replay + sharpened CalcExpert + VMExpert + RSI precision annealing!

Exports:
  - results_pure_frontier/checkpoints/<save_prefix>_fp16.pt  (keeping Layer-5 `.alu.` exact FP32)
  - results_pure_frontier/checkpoints/<save_prefix>_int8.pt  (CPU mobile INT8 ~48 MB)
  - results_pure_frontier/<save_prefix>_metrics.json
  - results_pure_frontier/pretrain_rsi_buffer.json
  - Optional crash-proof live sync to `--backup-dir` (e.g. Google Drive) every `--save-every` steps!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.clean_textbook_data import prepare_clean_textbook_corpus
from data_utils.dice_metacog_data import get_dice_identity_token_seqs
from data_utils.fineweb_dolly_data import prepare_fineweb_dolly
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import sample_conv_math_ood_suite, verify_nalu_data
from data_utils.vm_code_data import sample_vm_ood_suite, verify_vm_data
from discovery.pretrain_rsi import PretrainRSIEngine, eval_mystery_laws_swarm_free
from hip_kernels import has_native_gpu_kernels
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.sparse_moe import count_active_parameters, update_moe_load_balance
from training.antidoom_ftpo import (
    eval_doom_loops_greedy,
    ftpo_step_cached,
    harvest_antidoom_pairs,
    load_corpus_prompts,
)
from training.expert_convergence import (
    ChatAwareNALUPacker,
    ChatAwareVMPacker,
    compute_expert_batch_counts,
    frozen_backbone_expert_converge,
)
from training.optim_stack import MTPHead, build_muon_or_adamw_optimizer, chunked_linear_ce_zloss, wsd_lr
from training.train_flagship_multi_expert import ZeroDropVMPacker, make_vm_nop_targets, print_vm_eval
from training.train_flagship_neural_alu import (
    ZeroDropNALUPacker,
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)
from training.train_frontier_pure_showdown import cosine_lr, sample_lm_batch


LIVE_PREVIEW_PROMPTS = [
    ("Dolly", "### Instruction:\nExplain how photosynthesis works in simple terms.\n\n### Response:\n", 0.65, 56),
    ("Calc", "What is seven hundred eighty four times three hundred six? That would be", 0.0, 20),
    ("CodeVM", "Code:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s\nOutput:", 0.0, 16),
]


def _prefer_bf16(device: torch.device) -> bool:
    """Use BF16 only on GPUs with native hardware BF16 (ROCm RDNA4 / NVIDIA Ampere+); use FP16+GradScaler on Turing T4."""
    if device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None):
        return bool(torch.cuda.is_bf16_supported())
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return torch.cuda.get_device_capability(device)[0] >= 8


@torch.no_grad()
def eval_lm_split_safe(
    model: FrontierPureRNN,
    val_mm: np.memmap,
    seq_len: int,
    device: torch.device,
    n_batches: int,
    batch_size: int,
    seed: int = 1234,
    num_loops: int | None = None,
) -> float:
    """Evaluate LM validation loss cleanly without risking a runaway mid-training VM loop."""
    model.eval()
    rng = np.random.default_rng(seed)
    amp_dtype = torch.bfloat16 if _prefer_bf16(device) else torch.float16
    losses: list[float] = []
    for _ in range(n_batches):
        x, y = sample_lm_batch(val_mm, batch_size, seq_len, rng, device)
        c_nop = make_story_nop_targets(batch_size, seq_len, device)
        v_nop = make_vm_nop_targets(batch_size, seq_len, device)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, _ = model(x, isolate_docs=True, calc_targets=c_nop, vm_targets=v_nop, num_loops=num_loops)
        l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        losses.append(float(l.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def print_live_preview(model: FrontierPureRNN, tok: Any, device: torch.device) -> None:
    """Print quick live Dolly chat + CalcExpert + VMExpert outputs during scaling."""
    model.eval()
    for tag, prompt, temp, max_toks in LIVE_PREVIEW_PROMPTS:
        p_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out_ids = model.generate(
            p_ids,
            max_new_tokens=max_toks,
            temperature=temp,
            min_p=0.05,
            top_p=0.90,
            repetition_penalty=1.12 if temp > 0 else 1.0,
            presence_penalty=0.15 if temp > 0 else 0.0,
            stop_on_eos=True,
        )[0, p_ids.size(1) :].tolist()
        gen = tok.decode([i for i in out_ids if i != tok.eos_id]).replace("\n", " ").strip()
        print(f"    [Preview:{tag}] {gen[:160]}")
    model.train()


def pack_rsi_pairs(tok: Any, pairs: list[tuple[str, str]], seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `(prompt, full_text)` RSI / Probe-Repair trajectories under a strict `### Program Law:` domain header."""
    B = len(pairs)
    x = np.zeros((B, seq_len), dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)
    hdr = "### Program Law:\n"
    for b, (pr, ft) in enumerate(pairs):
        pr_h = pr if pr.startswith("### Program Law:") else (hdr + pr)
        ft_h = ft if ft.startswith("### Program Law:") else (hdr + ft)
        p_len = len(tok.encode(pr_h))
        ids = tok.encode(ft_h) + [tok.eos_id]
        L = min(seq_len, len(ids) - 1)
        x[b, :L] = ids[:L]
        for t in range(L):
            if t + 1 >= p_len:
                y[b, t] = ids[t + 1]
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


def _atomic_copy_to_backup(files: list[Path], backup_dir: str) -> None:
    if not backup_dir:
        return
    bdir = Path(backup_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    for src in files:
        if not src.exists():
            continue
        dst = bdir / src.name
        tmp = bdir / f".{src.name}.tmp"
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def _export_fp16_state_dict(model: FrontierPureRNN) -> dict[str, torch.Tensor]:
    """Export FP16 weights while keeping Layer-5 `.alu.` exact FP32."""
    return {
        k: (
            v.detach().cpu().float()
            if (".alu." in k)
            else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        )
        for k, v in model.state_dict().items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000, help="Total optimizer steps.")
    parser.add_argument("--batch-size", type=int, default=16, help="Microbatch size per forward/backward.")
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation microsteps per optimizer update.")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--corpus", type=str, default="clean_textbook", choices=["clean_textbook", "fineweb_dolly"])
    parser.add_argument("--fineweb-mb", type=float, default=180.0, help="Corpus train text size in MB (e.g. 180 local, 600-1200 Colab).")
    parser.add_argument("--expert-layer", type=int, default=-1, help="Block index for CalcExpert+VMExpert (-1 => 5 unlooped, or Coda n_layers-1 when looped).")
    parser.add_argument("--cell-kind", type=str, default="titans_ttt_mlp", choices=["kda", "gendelta_vfirst", "titans_momentum", "ttt_mlp", "titans_ttt_mlp"])
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--d-ff", type=int, default=1136)
    parser.add_argument("--loop-iters", type=int, default=1, help="Design-A Looped Pure-RNN depth passes R over core (1=unlooped, e.g. 3 or 4=looped).")
    parser.add_argument("--loop-prelude", type=int, default=-1, help="Prelude layers before looped core (-1 => 2 when looped else 0).")
    parser.add_argument("--loop-coda", type=int, default=-1, help="Coda layers after looped core (-1 => 2 when looped else 0).")
    parser.add_argument("--loop-bptt", type=int, default=-1, help="Truncated BPTT depth loops (-1 => min(2, loop_iters) when looped else 0; 0=full BPTT).")
    parser.add_argument("--loop-inject-mode", type=str, default="gated", choices=["gated", "adapter", "none"])
    parser.add_argument("--loop-stochastic", action="store_true", help="Sample R ~ Uniform(max(1, loop_iters-1), loop_iters+1) during training for test-time loop scaling.")
    parser.add_argument("--loop-deep-sup", type=float, default=0.0, help="Ouro-style auxiliary CE weight on intermediate loop logits (e.g. 0.15).")
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"], help="adamw | muon (HybridMuonAdamW: 5-step NS5 orthogonalized 2D momentum).")
    parser.add_argument("--muon-lr-mult", type=float, default=3.0, help="Muon LR multiplier over base --lr (Kimi-K2 RMS-matched, typical 2.5-4.0).")
    parser.add_argument("--mtp-weight", type=float, default=0.0, help="DeepSeek-V3 2-token Multi-Token Prediction loss weight (e.g. 0.25; 0=off).")
    parser.add_argument("--chunked-ce", action="store_true", help="Memory-efficient chunked linear CE + z-loss (4x-8x lower logit VRAM).")
    parser.add_argument("--chunked-wy", action="store_true", help="Tensor-Core Chunked WY GenDelta scan (for cell_kind=gendelta_vfirst).")
    parser.add_argument("--wy-chunk-size", type=int, default=16, help="Chunk size C for chunked_gendelta_wy (16 or 32).")
    parser.add_argument("--moe-experts", type=int, default=0, help="DeepSeek-V3 routed SwiGLU experts per block (e.g. 8; 0=dense).")
    parser.add_argument("--moe-top-k", type=int, default=2, help="Active routed experts per token.")
    parser.add_argument("--moe-shared-dff", type=int, default=0, help="Shared expert FFN width (0=auto ~40% of d_ff).")
    parser.add_argument("--moe-routed-dff", type=int, default=0, help="Per-routed-expert FFN width (0=auto iso-FLOP).")
    parser.add_argument("--moe-bias-gamma", type=float, default=0.001, help="DeepSeek-V3 aux-loss-free router bias update rate.")
    parser.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "wsd"], help="cosine | wsd (Warmup-Stable-Decay 1-sqrt cooldown).")
    parser.add_argument("--wsd-decay-frac", type=float, default=0.20, help="Cooldown fraction for --lr-schedule wsd.")
    parser.add_argument("--hard-token-alpha", type=float, default=0.0, help="Optional label-free hard-token surprisal focus weight in chunked CE (e.g. 0.25; 0=off).")
    parser.add_argument("--compile", type=str, default="none", choices=["none", "ffn", "blocks"], help="In-place torch.compile mode preserving state_dict keys (ffn | blocks).")
    parser.add_argument("--lr", type=float, default=5.0e-4, help="Peak LR (5.0e-4 + long_stable proven un-explodable on long docs).")
    parser.add_argument("--gate-mode", type=str, default="long_stable", choices=["long_stable", "legacy"])
    parser.add_argument("--no-detach-router", action="store_true", help="Allow Layer-5 router_loss gradients into shared Layers 0-5 (ablation).")
    parser.add_argument("--rsi-every", type=int, default=250, help="Run a swarm-free Pretrain RSI cycle every N steps in Phase 2/3.")
    parser.add_argument("--rsi-conjectures", type=int, default=6)
    parser.add_argument("--no-rsi", action="store_true", help="Disable live Pretrain RSI self-play cycles (ablation mode).")
    parser.add_argument("--no-antidoom-p3", action="store_true", help="Disable Native Phase-3 Online Antidoom FTPO (default ON).")
    parser.add_argument("--antidoom-every", type=int, default=250, help="Harvest greedy doom-loop pairs every N steps in Phase 3.")
    parser.add_argument("--antidoom-weight", type=float, default=0.15, help="Weight of cached-ref FTPO loss mixed in Phase 3.")
    parser.add_argument("--no-expert-converge", action="store_true", help="Skip automatic frozen-backbone expert convergence gate at end of pretraining.")
    parser.add_argument("--save-every", type=int, default=1000, help="Save rolling resume checkpoint every N steps (Colab-safe).")
    parser.add_argument("--eval-every", type=int, default=0, help="Validation eval interval (0 = auto ~8 checkpoints).")
    parser.add_argument("--resume", type=str, default="", help="Optional path to a rolling checkpoint to resume training.")
    parser.add_argument("--backup-dir", type=str, default="", help="Optional Google Drive / persistent backup folder synced on every save.")
    parser.add_argument("--save-prefix", type=str, default="flagship_titans_ttt_32m_unified_fineweb_dolly")
    parser.add_argument("--skip-final-heavy-eval", action="store_true", help="Skip 320+150+30 autonomous suite for fast smoke runs.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assert args.batch_size >= 8, "Batch size must be >= 8 for unified multi-expert pretraining."
    assert args.grad_accum >= 1

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
        props = torch.cuda.get_device_properties(0)
        backend = f"ROCm HIP ({getattr(props, 'gcnArchName', 'gfx')})" if getattr(torch.version, "hip", None) else "NVIDIA CUDA"
        print(f"GPU: {props.name} [{backend}] | VRAM={props.total_memory/(1024**3):.2f} GB | BF16={torch.cuda.is_bf16_supported()}")
        has_native_gpu_kernels()
    else:
        print("Device: CPU")

    if args.corpus == "clean_textbook":
        tok, tr_mm, va_mm, dmeta = prepare_clean_textbook_corpus(
            out_dir=Path("results_gpu"), vocab_size=args.vocab_size, scale_mb=args.fineweb_mb
        )
    else:
        tok, tr_mm, va_mm, dmeta = prepare_fineweb_dolly(
            out_dir=Path("results_gpu"), vocab_size=args.vocab_size, fineweb_train_mb=args.fineweb_mb
        )
    fw_va_mm = dmeta["fineweb_valid_mm"]
    dl_tr_mm = dmeta["dolly_train_mm"]
    dl_va_mm = dmeta["dolly_valid_mm"]
    cpt = float(dmeta["chars_per_tok"])
    verify_nalu_data(tok, n_samples=200)
    verify_vm_data(tok, n_samples=200)

    is_looped = int(args.loop_iters) > 1
    if is_looped:
        loop_prelude = args.loop_prelude if args.loop_prelude >= 0 else (2 if args.n_layers >= 7 else 1)
        loop_coda = args.loop_coda if args.loop_coda >= 0 else (2 if args.n_layers >= 7 else 1)
        loop_bptt = args.loop_bptt if args.loop_bptt >= 0 else (min(2, args.loop_iters) if args.loop_iters > 2 else 0)
        expert_layer = (
            args.expert_layer
            if args.expert_layer >= 0
            else (args.n_layers - 2 if loop_coda >= 2 else args.n_layers - 1)
        )
    else:
        loop_prelude = 0
        loop_coda = 0
        loop_bptt = 0
        expert_layer = args.expert_layer if args.expert_layer >= 0 else min(5, args.n_layers - 1)

    kw = dict(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        cell_kind=args.cell_kind,
        ttt_chunk_size=32,
        ttt_mlp_mult=1,
        conv_kernel=4,
        eos_id=tok.eos_id,
        calc_expert_layer=expert_layer,
        vm_expert_layer=expert_layer,
        calc_digits=24,
        vm_max_cycles=2048,
        stable_gates=True,
        gate_mode=args.gate_mode,
        detach_router_input=(not args.no_detach_router),
        loop_iters=args.loop_iters,
        loop_prelude_layers=loop_prelude,
        loop_coda_layers=loop_coda,
        loop_bptt_iters=loop_bptt,
        loop_inject_mode=args.loop_inject_mode,
        use_chunked_wy=bool(args.chunked_wy),
        wy_chunk_size=int(args.wy_chunk_size),
        moe_num_experts=int(args.moe_experts),
        moe_top_k=int(args.moe_top_k),
        moe_shared_d_ff=int(args.moe_shared_dff),
        moe_routed_d_ff=int(args.moe_routed_dff),
    )
    torch.manual_seed(args.seed)
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev).train()
    vm_ex = model.blocks[expert_layer].vm_expert
    assert vm_ex is not None
    mtp_head = (
        MTPHead(args.d_model, args.d_ff, rms_norm_eps=1e-6).to(dev).train()
        if args.mtp_weight > 0.0
        else None
    )
    all_train_params = list(model.parameters()) + (list(mtp_head.parameters()) if mtp_head is not None else [])

    n_params = sum(p.numel() for p in model.parameters())
    train_params, active_params = count_active_parameters(model)
    state_kb = model.state_memory_kb()
    toks_per_micro = args.batch_size * args.seq_len
    toks_per_step = toks_per_micro * args.grad_accum
    total_toks = args.steps * toks_per_step
    amp_dtype = torch.bfloat16 if _prefer_bf16(dev) else torch.float16
    use_scaler = (dev.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    prose_lbl = "Prose" if args.corpus == "clean_textbook" else "FW"
    chat_lbl = "Chat" if args.corpus == "clean_textbook" else "Dolly"
    loop_banner = (
        f"  Loop-A : R={args.loop_iters}x Core ({loop_prelude}P + {args.loop_iters}x{args.n_layers - loop_prelude - loop_coda}K + {loop_coda}C = "
        f"{model.effective_layers_for()} eff layers!) | inject={args.loop_inject_mode} | bptt={loop_bptt} | "
        f"stochastic={args.loop_stochastic} | deep_sup={args.loop_deep_sup}\n"
        if is_looped else ""
    )
    moe_banner = (
        f"  MoE-V3 : 1 shared + {args.moe_experts} routed (top-{args.moe_top_k}) | "
        f"active={active_params/1e6:.2f}M / total={train_params/1e6:.2f}M ({train_params/max(1,active_params):.2f}x capacity!)\n"
        if args.moe_experts >= 2 else ""
    )
    print(
        f"Unified Step-0 Native Multi-Expert Flagship (`{args.cell_kind}` + Layer-{expert_layer} CalcExpert + VMExpert)\n"
        f"{loop_banner}"
        f"{moe_banner}"
        f"  Optim  : {args.optimizer.upper()} (muon_mult={args.muon_lr_mult}x) | sched={args.lr_schedule} | MTP={args.mtp_weight} | "
        f"chunked_ce={args.chunked_ce or (mtp_head is not None)} (hard_a={args.hard_token_alpha}) | compile={args.compile}\n"
        f"  Corpus : {dmeta.get('corpus', args.corpus)} ({args.fineweb_mb:.0f} MB, {prose_lbl}={dmeta['fineweb_train_tokens']/1e6:.1f}M + "
        f"{chat_lbl}={dmeta['dolly_train_tokens']/1e6:.1f}M tok) | vocab={tok.vocab_size:,} ({cpt:.2f} chars/tok)\n"
        f"  Params : {n_params:,} total ({train_params:,} trainable, {active_params:,} active/tok) | O(1) state: {state_kb/1024:.2f} MB | AMP: {amp_dtype}\n"
        f"  Fixes  : gate_mode={args.gate_mode} | detach_router={not args.no_detach_router} | sparse_experts=1/16 | "
        f"Pretrain RSI: {'ON (<=3.1% domain-tagged, Phase 2/3)' if not args.no_rsi else 'OFF'}\n"
        f"  Budget : {args.steps:,} steps x ({args.batch_size}x{args.grad_accum}x{args.seq_len} = {toks_per_step:,} tok/step) "
        f"= {total_toks/1e6:.1f}M tokens | lr={args.lr:.1e}"
    )

    if args.compile != "none" and dev.type == "cuda":
        if hasattr(torch, "_dynamo"):
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
        for blk in model.blocks:
            blk.ffn.compile(dynamic=True)
            if args.compile == "blocks":
                blk.cell.compile()
        if mtp_head is not None:
            mtp_head.compile()
        print(f"  [Compile] In-place torch.compile enabled (mode={args.compile}, dynamic_ffn=True, cache_size_limit=64, state_dict keys preserved).")

    router_lr_scale = 2.5 if (not args.no_detach_router) else 1.0
    opt = build_muon_or_adamw_optimizer(
        model,
        extra_modules=([mtp_head] if mtp_head is not None else ()),
        optimizer_kind=args.optimizer,
        lr=args.lr,
        muon_lr_mult=args.muon_lr_mult,
        router_lr_scale=router_lr_scale,
    )

    rng_lm = np.random.default_rng(args.seed + 1)
    rng_dl = np.random.default_rng(args.seed + 11)
    rng_calc = np.random.default_rng(args.seed + 2)
    rng_vm = np.random.default_rng(args.seed + 3)
    rng_rsi = np.random.default_rng(args.seed + 4)
    rng_ad = np.random.default_rng(args.seed + 5)

    calc_packer = ChatAwareNALUPacker(tok, args.seq_len, rng_calc, chat_format="instruct")
    vm_packer = ChatAwareVMPacker(tok, args.seq_len, rng_vm, chat_format="instruct")
    dice_id_seqs = get_dice_identity_token_seqs(tok, chat_format="instruct")
    dice_id_flat = np.array([tid for s in dice_id_seqs for tid in s], dtype=np.int64)
    base_n_calc, base_n_vm = compute_expert_batch_counts(
        args.steps, args.batch_size, args.grad_accum, args.seq_len, target_tokens_per_expert=6_000_000, max_share=0.125
    )

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rsi_engine = PretrainRSIEngine(save_path=out_dir / "pretrain_rsi_buffer.json")

    ad_tr_prompts: list[str] = []
    ad_va_prompts: list[str] = []
    antidoom_pool: list[dict[str, Any]] = []
    antidoom_log: list[dict[str, Any]] = []
    if not args.no_antidoom_p3:
        ad_tr_prompts, ad_va_prompts = load_corpus_prompts(
            args.corpus, n_train=96, n_val=32, seed=args.seed, scale_mb=args.fineweb_mb
        )

    p1_end = int(0.65 * args.steps)
    p2_end = int(0.88 * args.steps)
    rsi_start = max(120, p1_end)

    if args.eval_every > 0:
        eval_steps = sorted(set(range(args.eval_every, args.steps + 1, args.eval_every)) | {min(100, args.steps), args.steps})
    else:
        stride = max(100, args.steps // 8)
        eval_steps = sorted(set(range(stride, args.steps + 1, stride)) | {min(100, args.steps), p1_end, p2_end, args.steps})
    eval_steps = [s for s in eval_steps if 1 <= s <= args.steps]
    preview_steps = {args.steps // 4, args.steps // 2, p2_end, args.steps}
    log_every = max(50, min(250, args.steps // 20))

    history: list[dict[str, Any]] = []
    rsi_log: list[dict[str, Any]] = []
    best_val_ppl = float("inf")
    best_ckpt_p = ckpt_dir / f"{args.save_prefix}_best.pt"
    lr_mult = 1.0
    n_rollbacks = 0
    start_step = 0

    if args.resume and Path(args.resume).exists():
        rck = torch.load(Path(args.resume), map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float().to(dev) for k, v in rck["state_dict"].items()})
        if "opt_state" in rck:
            opt.load_state_dict(rck["opt_state"])
        if use_scaler and "scaler_state" in rck and rck["scaler_state"] is not None:
            scaler.load_state_dict(rck["scaler_state"])
        start_step = int(rck.get("step", 0))
        best_val_ppl = float(rck.get("best_val_ppl", float("inf")))
        history = list(rck.get("history", []))
        rsi_log = list(rck.get("rsi_log", []))
        print(f"Resumed cleanly from {args.resume} at step {start_step:,}/{args.steps:,} (best_val_ppl={best_val_ppl:.2f})!")

    lm_s = ca_s = vm_s = rs_s = rt_s = 0.0
    cnt = 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = t_last = time.perf_counter()
    toks_since = 0

    for step in range(start_step + 1, args.steps + 1):
        if args.lr_schedule == "wsd":
            cur_lr = wsd_lr(step, args.steps, args.lr, warmup_frac=0.06, decay_frac=float(args.wsd_decay_frac), min_ratio=0.05) * lr_mult
        else:
            cur_lr = cosine_lr(step, args.steps, args.lr, warmup_frac=0.06, min_ratio=0.05) * lr_mult
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        # Periodic Swarm-Free Verified Pretrain RSI Cycle (Phase 2 & 3, once language is fluent!)
        if (not args.no_rsi) and step >= rsi_start and ((step - rsi_start) % args.rsi_every == 0):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            diff = 2 if step >= p2_end else 1
            r_out = rsi_engine.run_rsi_cycle(
                model, tok, vm_ex, dev, rng_rsi,
                n_conjectures=args.rsi_conjectures, max_turns=3, difficulty=diff,
            )
            rsi_log.append({"step": step, **r_out, **rsi_engine.stats})
            print(
                f"  [Pretrain RSI @ step {step:,}] +{r_out['added']} verified laws "
                f"(self_solved={r_out['self_solved']}, compressed={r_out['compressed']}, "
                f"buffer={r_out['buffer_size']} unique laws, ZERO swarm!)"
            )
            model.train()

        # Periodic Native Phase-3 Online Antidoom FTPO Harvest (cached ref_logits -> 0 extra GPU VRAM!)
        if (
            (not args.no_antidoom_p3)
            and ad_tr_prompts
            and step > p2_end
            and ((step - (p2_end + 1)) % max(1, args.antidoom_every) == 0)
        ):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            new_ad = harvest_antidoom_pairs(
                model, tok, ad_tr_prompts, dev, max_new_tokens=96, cache_ref_logits=True
            )
            if new_ad:
                antidoom_pool = (antidoom_pool + new_ad)[-256:]
            antidoom_log.append({"step": step, "harvested": len(new_ad), "pool_size": len(antidoom_pool)})
            print(
                f"  [Pretrain Antidoom @ step {step:,}] +{len(new_ad)} greedy loop triggers "
                f"(cached ref_logits, pool={len(antidoom_pool)}, 0 extra VRAM!)"
            )
            model.train()

        # 3-Phase Native V2 Batch Split (All 4 Ablation Fixes + Fixed Expert Token Floor!)
        B = args.batch_size
        if step <= p1_end:
            phase = 1
            n_calc = base_n_calc
            n_vm = base_n_vm
            n_rsi = 0
            n_lm = B - n_calc - n_vm
            n_dl = 0
        elif step <= p2_end:
            phase = 2
            n_calc = base_n_calc
            n_vm = base_n_vm
            n_rsi = (max(1, B // 16) if (not args.no_rsi and (step % 2 == 0)) else 0)  # <=3.1% micro-budget RSI!
            n_lm = B - n_calc - n_vm - n_rsi
            n_dl = 0
        else:
            phase = 3
            n_calc = max(2, B // 8)        # 2/16 Calc + 2/16 VM precision sharpening
            n_vm = max(2, B // 8)
            n_rsi = (max(1, B // 16) if (not args.no_rsi and (step % 2 == 0)) else 0)  # <=3.1% micro-budget RSI!
            n_lm = B - n_calc - n_vm - n_rsi
            n_dl = max(1, n_lm // 2)       # 50% pure SmolTalk / Dolly conversational annealing!

        opt.zero_grad(set_to_none=True)
        step_valid = True
        m_acc = torch.zeros(5, device=dev, dtype=torch.float32)

        for _ in range(args.grad_accum):
            if n_dl > 0:
                xfw, yfw = sample_lm_batch(tr_mm, n_lm - n_dl, args.seq_len, rng_lm, dev)
                xdl, ydl = sample_lm_batch(dl_tr_mm, n_dl, args.seq_len, rng_dl, dev)
                # Inject native Dice identity dialogues (~1 slot every 4 Phase-3 steps) so every pretrain knows it's Dice!
                if step % 4 == 0 and len(dice_id_flat) > args.seq_len + 1:
                    st_d = int(rng_dl.integers(0, len(dice_id_flat) - args.seq_len - 1))
                    chunk_d = torch.from_numpy(dice_id_flat[st_d : st_d + args.seq_len + 1]).to(dev)
                    xdl[0] = chunk_d[:-1]
                    ydl[0] = chunk_d[1:]
                xl = torch.cat([xfw, xdl], dim=0)
                yl = torch.cat([yfw, ydl], dim=0)
            else:
                xl, yl = sample_lm_batch(tr_mm, n_lm, args.seq_len, rng_lm, dev)

            xc, yc, calc_act = calc_packer.sample_batch(n_calc, dev)
            xv, yv, vm_act = vm_packer.sample_batch(n_vm, dev)

            if n_rsi > 0:
                rsi_pairs = rsi_engine.sample_training_pairs(n_rsi, rng_rsi, vm_ex)
                xr, yr = pack_rsi_pairs(tok, rsi_pairs, args.seq_len, dev)
                x = torch.cat([xl, xc, xv, xr], dim=0)
            else:
                xr = yr = None
                x = torch.cat([xl, xc, xv], dim=0)

            # Strict mutual-exclusion Layer-5 routing targets across all active streams
            c_nop_l = make_story_nop_targets(n_lm, args.seq_len, dev)
            c_nop_vr = make_story_nop_targets(n_vm + n_rsi, args.seq_len, dev)
            calc_t = {k: torch.cat([c_nop_l[k], calc_act[k], c_nop_vr[k]], dim=0) for k in calc_act}

            v_nop_lc = make_vm_nop_targets(n_lm + n_calc, args.seq_len, dev)
            if n_rsi > 0:
                v_nop_r = make_vm_nop_targets(n_rsi, args.seq_len, dev)
                vm_t = {k: torch.cat([v_nop_lc[k], vm_act[k], v_nop_r[k]], dim=0) for k in vm_act}
            else:
                vm_t = {k: torch.cat([v_nop_lc[k], vm_act[k]], dim=0) for k in vm_act}

            cur_loops = None
            if is_looped and args.loop_stochastic:
                r_nom = int(args.loop_iters)
                choices_r = list(range(1, r_nom + 2))
                # Emphasize nominal R and R+/-1 while giving R=1 a 10% floor so Coda handles all depths cleanly
                probs_r = np.array(
                    [0.10 if r < r_nom - 1 else (0.40 if r == r_nom else 0.25) for r in choices_r],
                    dtype=np.float64,
                )
                probs_r = probs_r / probs_r.sum()
                cur_loops = int(rng_lm.choice(choices_r, p=probs_r))
            want_deep_sup = bool(is_looped and args.loop_deep_sup > 0.0)
            use_fast_hidden = bool(args.chunked_ce or (mtp_head is not None))

            i1 = n_lm
            i2 = i1 + n_calc
            i3 = i2 + n_vm
            if use_fast_hidden:
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    h_final, h_norm, router_loss, loop_h_list = model(
                        x, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t,
                        return_router_loss=True, num_loops=cur_loops,
                        return_loop_logits=want_deep_sup, return_hidden=True,
                    )
                    lm_w = model.lm_head.weight
                    l_lm, z_loss = chunked_linear_ce_zloss(
                        h_norm[:i1], lm_w, yl, ignore_index=-100, z_loss_weight=1.0e-4,
                        hard_token_alpha=float(args.hard_token_alpha),
                    )
                    if want_deep_sup and len(loop_h_list) > 1:
                        ds_terms = [
                            chunked_linear_ce_zloss(hr[:i1], lm_w, yl, ignore_index=-100, z_loss_weight=0.0)[0]
                            for hr in loop_h_list[:-1]
                            if hr.requires_grad
                        ]
                        if ds_terms:
                            l_lm = l_lm + float(args.loop_deep_sup) * (sum(ds_terms) / float(len(ds_terms)))
                    if mtp_head is not None:
                        l_mtp = mtp_head.compute_loss(h_final[:i1], yl, model.tok_emb, lm_w, eos_id=tok.eos_id)
                        l_lm = l_lm + float(args.mtp_weight) * l_mtp
                    l_ca, _ = chunked_linear_ce_zloss(h_norm[i1:i2], lm_w, yc, ignore_index=-100, z_loss_weight=0.0)
                    l_vm, _ = chunked_linear_ce_zloss(h_norm[i2:i3], lm_w, yv, ignore_index=-100, z_loss_weight=0.0)
                    if n_rsi > 0 and yr is not None:
                        l_rs, _ = chunked_linear_ce_zloss(h_norm[i3:], lm_w, yr, ignore_index=-100, z_loss_weight=0.0)
                    else:
                        l_rs = torch.zeros((), device=dev, dtype=torch.float32)
                logits = lm_lg = None
                loop_lg_list = loop_h_list
                del h_final, h_norm
            else:
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    if want_deep_sup:
                        logits, _, router_loss, loop_lg_list = model(
                            x, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t,
                            return_router_loss=True, num_loops=cur_loops, return_loop_logits=True,
                        )
                    else:
                        logits, _, router_loss = model(
                            x, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t,
                            return_router_loss=True, num_loops=cur_loops,
                        )
                        loop_lg_list = []

                V = logits.size(-1)
                lm_lg = logits[:i1].float().reshape(-1, V)
                l_lm = F.cross_entropy(lm_lg, yl.reshape(-1), ignore_index=-100)
                # Ouro-style deep supervision on active intermediate loop outputs (respects truncated BPTT!)
                if want_deep_sup and len(loop_lg_list) > 1:
                    ds_terms = [
                        F.cross_entropy(lg_r[:i1].float().reshape(-1, V), yl.reshape(-1), ignore_index=-100)
                        for lg_r in loop_lg_list[:-1]
                        if lg_r.requires_grad
                    ]
                    if ds_terms:
                        l_lm = l_lm + float(args.loop_deep_sup) * (sum(ds_terms) / float(len(ds_terms)))
                # PaLM / Gemma logit z-loss prevents late-training logit drift & FP16 explosions!
                z_loss = 1.0e-4 * torch.logsumexp(lm_lg, dim=-1).square().mean()
                l_ca = F.cross_entropy(logits[i1:i2].float().reshape(-1, V), yc.reshape(-1), ignore_index=-100)
                l_vm = F.cross_entropy(logits[i2:i3].float().reshape(-1, V), yv.reshape(-1), ignore_index=-100)
                if n_rsi > 0 and yr is not None:
                    l_rs = F.cross_entropy(logits[i3:].float().reshape(-1, V), yr.reshape(-1), ignore_index=-100)
                else:
                    l_rs = torch.zeros((), device=dev, dtype=torch.float32)

            if phase == 1:
                r_w = 0.05 + 0.10 * min(1.0, step / max(1.0, 0.15 * args.steps))
                loss = 1.00 * l_lm + z_loss + 0.14 * l_ca + 0.14 * l_vm + r_w * router_loss
            elif phase == 2:
                loss = 0.90 * l_lm + z_loss + 0.18 * l_ca + 0.18 * l_vm + 0.08 * l_rs + 0.22 * router_loss
            else:
                loss = 0.85 * l_lm + z_loss + 0.22 * l_ca + 0.22 * l_vm + 0.10 * l_rs + 0.30 * router_loss

            scaled_loss = loss / float(args.grad_accum)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            with torch.no_grad():
                inv_ga = 1.0 / float(args.grad_accum)
                m_acc[0].add_(l_lm.detach(), alpha=inv_ga)
                m_acc[1].add_(l_ca.detach(), alpha=inv_ga)
                m_acc[2].add_(l_vm.detach(), alpha=inv_ga)
                m_acc[3].add_(l_rs.detach(), alpha=inv_ga)
                m_acc[4].add_(router_loss.detach(), alpha=inv_ga)
            del logits, lm_lg, l_lm, z_loss, l_ca, l_vm, l_rs, router_loss, loss, scaled_loss, loop_lg_list

        if not step_valid:
            opt.zero_grad(set_to_none=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue

        # Mix Native Phase-3 Online Antidoom FTPO every 2nd step (cached ref_logits -> 0 extra ref model!)
        if (not args.no_antidoom_p3) and phase == 3 and antidoom_pool and (step % 2 == 1):
            pick_ad = [antidoom_pool[int(i)] for i in rng_ad.integers(0, len(antidoom_pool), size=min(8, len(antidoom_pool)))]
            l_ad, _ = ftpo_step_cached(model, pick_ad, dev, beta=0.35, kl_anchor=0.25)
            if torch.isfinite(l_ad):
                ad_scaled = args.antidoom_weight * l_ad
                if use_scaler:
                    scaler.scale(ad_scaled).backward()
                else:
                    ad_scaled.backward()
            del l_ad

        if use_scaler:
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
            if torch.isfinite(gnorm):
                scaler.step(opt)
            else:
                opt.zero_grad(set_to_none=True)
                scaler.update()
                continue
            scaler.update()
        else:
            gnorm = torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
            if not torch.isfinite(gnorm):
                print(f"  [WARN] step {step}: non-finite gnorm, skipping")
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()

        if args.moe_experts >= 2:
            moe_stat = update_moe_load_balance(model, gamma=float(args.moe_bias_gamma))
        else:
            moe_stat = {}

        m_lm, m_ca, m_vm, m_rs, m_rt = m_acc.tolist()
        lm_s += m_lm
        ca_s += m_ca
        vm_s += m_vm
        rs_s += m_rs
        rt_s += m_rt
        cnt += 1
        toks_since += toks_per_step

        if step in eval_steps or (step % log_every == 0):
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            tps = toks_since / max(1e-6, now - t_last)
            row: dict[str, Any] = {
                "step": step,
                "phase": phase,
                "tokens_m": round(step * toks_per_step / 1e6, 3),
                "lr": round(cur_lr, 7),
                "lm_loss": round(lm_s / cnt, 4),
                "calc_loss": round(ca_s / cnt, 4),
                "vm_loss": round(vm_s / cnt, 4),
                "rsi_loss": round(rs_s / cnt, 4),
                "router_loss": round(rt_s / cnt, 4),
                "tok_per_s": round(tps, 1),
            }
            if step in eval_steps:
                vl = eval_lm_split_safe(model, va_mm, args.seq_len, dev, n_batches=24, batch_size=16, seed=1234)
                vf = eval_lm_split_safe(model, fw_va_mm, args.seq_len, dev, n_batches=16, batch_size=16, seed=2345)
                vd = eval_lm_split_safe(model, dl_va_mm, args.seq_len, dev, n_batches=16, batch_size=16, seed=3456)
                vppl = round(math.exp(vl), 2)
                fppl = round(math.exp(vf), 2)
                dppl = round(math.exp(vd), 2)
                row["val_loss"] = round(vl, 4)
                row["val_ppl"] = vppl
                row["fineweb_ppl"] = fppl
                row["dolly_ppl"] = dppl
                if vppl < best_val_ppl:
                    best_val_ppl = vppl
                    torch.save({
                        "step": step,
                        "best_val_ppl": best_val_ppl,
                        "model_kwargs": kw,
                        "tokenizer_path": dmeta["tokenizer_path"],
                        "state_dict": _export_fp16_state_dict(model),
                    }, best_ckpt_p)
                    _atomic_copy_to_backup([best_ckpt_p], args.backup_dir)
                elif best_ckpt_p.exists() and (not math.isfinite(vppl) or vppl > 1.35 * best_val_ppl) and n_rollbacks < 4:
                    n_rollbacks += 1
                    lr_mult *= 0.65
                    bck = torch.load(best_ckpt_p, map_location="cpu", weights_only=False)
                    model.load_state_dict({k: v.float().to(dev) for k, v in bck["state_dict"].items()})
                    opt.state.clear()
                    if use_scaler:
                        scaler = torch.amp.GradScaler("cuda", enabled=True)
                    print(
                        f"  [ROLLBACK #{n_rollbacks}] val_PPL spiked ({vppl:.2f} > 1.35x best {best_val_ppl:.2f})! "
                        f"Restored best ckpt (step {bck['step']}) & scaled lr_mult={lr_mult:.3f}!"
                    )
                print(
                    f"  step {step:5d}/{args.steps} [P{phase}] ({(now-t_start)/60:5.1f}m) | "
                    f"lm={row['lm_loss']:.3f} ca={row['calc_loss']:.3f} vm={row['vm_loss']:.3f} rt={row['router_loss']:.3f} | "
                    f"val={vppl:.2f} ({prose_lbl}={fppl:.2f}, {chat_lbl}={dppl:.2f}, best={best_val_ppl:.2f}) | {tps:,.0f} tok/s"
                )
                if step in preview_steps:
                    print_live_preview(model, tok, dev)
            else:
                print(
                    f"  step {step:5d}/{args.steps} [P{phase}] ({(now-t_start)/60:5.1f}m) | "
                    f"lm={row['lm_loss']:.3f} ca={row['calc_loss']:.3f} vm={row['vm_loss']:.3f} rt={row['router_loss']:.3f} | "
                    f"{tps:,.0f} tok/s"
                )
            history.append(row)
            lm_s = ca_s = vm_s = rs_s = rt_s = 0.0
            cnt = 0
            toks_since = 0
            t_last = time.perf_counter()

        if args.save_every > 0 and (step % args.save_every == 0) and step < args.steps:
            rolling_p = ckpt_dir / f"{args.save_prefix}_rolling.pt"
            live_m_p = out_dir / f"{args.save_prefix}_live_metrics.json"
            torch.save({
                "step": step,
                "best_val_ppl": best_val_ppl,
                "model_kwargs": kw,
                "tokenizer_path": dmeta["tokenizer_path"],
                "state_dict": _export_fp16_state_dict(model),
                "opt_state": opt.state_dict(),
                "scaler_state": scaler.state_dict() if use_scaler else None,
                "history": history,
                "rsi_log": rsi_log,
            }, rolling_p)
            live_m_p.write_text(json.dumps({"step": step, "best_val_ppl": best_val_ppl, "history": history, "rsi_log": rsi_log}, indent=2), encoding="utf-8")
            _atomic_copy_to_backup(
                [rolling_p, live_m_p, out_dir / "pretrain_rsi_buffer.json", Path(dmeta["tokenizer_path"])],
                args.backup_dir,
            )
            bmsg = f" + synced -> {args.backup_dir}" if args.backup_dir else ""
            print(f"  [Checkpoint] Saved rolling checkpoint -> {rolling_p} (step {step:,}){bmsg}")

    if dev.type == "cuda":
        torch.cuda.synchronize()

    # Invariant #2: Automatic Frozen-Backbone Expert Convergence Gate (0.0000 language drift!
    # Skips in 0 steps if joint pretraining already passed all 5 conversational Calc+VM probes!)
    if not args.no_expert_converge:
        frozen_backbone_expert_converge(
            model, tok, dev, chat_format="instruct", max_steps=900,
            batch_size=min(16, args.batch_size), seq_len=args.seq_len, lr=2.0e-3, target_rt=0.05, seed=args.seed,
        )

    wall_s = round(time.perf_counter() - t_start, 1)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2) if dev.type == "cuda" else 0.0

    # --- Unified Evaluation Across Language + CalcExpert + VMExpert + Swarm-Free Discovery ---
    v512 = eval_lm_split_safe(model, va_mm, 512, dev, n_batches=48, batch_size=16, seed=5001)
    v1024 = eval_lm_split_safe(model, va_mm, 1024, dev, n_batches=24, batch_size=8, seed=5002)
    v2048 = eval_lm_split_safe(model, va_mm, 2048, dev, n_batches=12, batch_size=4, seed=5003)
    v_fw = eval_lm_split_safe(model, fw_va_mm, 512, dev, n_batches=32, batch_size=16, seed=5004)
    v_dl = eval_lm_split_safe(model, dl_va_mm, 512, dev, n_batches=24, batch_size=16, seed=5005)
    loop_depth_scaling: dict[str, dict[str, float]] = {}
    if is_looped:
        for r_eval in range(1, int(args.loop_iters) + 3):
            vr = eval_lm_split_safe(model, va_mm, 512, dev, n_batches=24, batch_size=16, seed=5001, num_loops=r_eval)
            loop_depth_scaling[f"R={r_eval}"] = {
                "loss": round(vr, 4),
                "ppl": round(math.exp(vr), 2),
                "eff_layers": model.effective_layers_for(r_eval),
                "state_kb": model.state_memory_kb(r_eval),
            }
        print("  [Test-Time Depth Scaling]", " | ".join(f"{k}: PPL={v['ppl']:.2f} ({v['eff_layers']}L)" for k, v in loop_depth_scaling.items()))
    zft = eval_zero_false_alu_entries(model, tok, dev, n_stories=20)
    ad_eval = (
        eval_doom_loops_greedy(model, tok, ad_va_prompts, dev, max_new_tokens=96)
        if ad_va_prompts else {"doom_loop_rate": -1.0, "mean_unique_4gram": -1.0, "eos_stop_rate": -1.0}
    )

    if args.skip_final_heavy_eval:
        vm_summ = {"code_vm_ood_150": -1.0}
        orig_acc = -1.0
        conv_acc = -1.0
        disc_eval = {"true_discovery_acc": -1.0, "n_true_discovered": 0, "by_family": {}}
    else:
        vm_suite = sample_vm_ood_suite(seed=2029)
        ev_vm = eval_nalu_suite_autonomous(model, tok, vm_suite, dev, max_new_tokens=40)
        vm_summ = print_vm_eval("Unified-CodeVM", ev_vm)

        orig_suite = sample_ood_eval_suite(seed=2026)
        conv_suite = sample_conv_math_ood_suite(seed=2028)
        ev_orig = eval_nalu_suite_autonomous(model, tok, orig_suite, dev, max_new_tokens=56)
        ev_conv = eval_nalu_suite_autonomous(model, tok, conv_suite, dev, max_new_tokens=56)
        orig_acc = round(100.0 * sum(ev_orig[k]["n_ok"] for k in ev_orig) / 320.0, 1)
        conv_acc = round(100.0 * sum(ev_conv[k]["n_ok"] for k in ev_conv) / 100.0, 1)

        disc_eval = eval_mystery_laws_swarm_free(model, tok, dev, max_turns=3, use_live_alu=True)
        print(
            f"  [Unified-Calc] Orig320={orig_acc:.1f}% | ConvMath-OOD-100={conv_acc:.1f}%\n"
            f"  [Swarm-Free Discovery] MysteryLaws-OOD-30={disc_eval['true_discovery_acc']:.1f}% "
            f"({disc_eval['n_true_discovered']}/30, ZERO swarm!) | Families={disc_eval['by_family']}"
        )

    # Export clean FP16 & CPU INT8 checkpoints (keeping Layer-5 `.alu.` exact FP32!)
    fp16_path = ckpt_dir / f"{args.save_prefix}_fp16.pt"
    int8_path = ckpt_dir / f"{args.save_prefix}_int8.pt"
    fp16_sd = _export_fp16_state_dict(model)
    meta_common = {
        "name": args.save_prefix,
        "corpus": f"{dmeta.get('corpus', args.corpus)}_{int(round(args.fineweb_mb))}mb+native_experts+pretrain_rsi",
        "model_kwargs": kw,
        "tokenizer_path": dmeta["tokenizer_path"],
        "val_loss": round(v512, 4),
        "fineweb_val_ppl": round(math.exp(v_fw), 2),
        "dolly_val_ppl": round(math.exp(v_dl), 2),
        "calc_alu_enabled": False,
        "weight_space_alu": True,
        "weight_space_vm": True,
        "summary": {
            "code_vm_ood_150": vm_summ["code_vm_ood_150"],
            "orig_320": orig_acc,
            "conv_math_ood_100": conv_acc,
            "mystery_laws_swarm_free_30": disc_eval["true_discovery_acc"],
            "spurious_execs_20": zft["spurious_alu_execs"],
            "greedy_doom_loop_rate": ad_eval["doom_loop_rate"],
            "greedy_unique_4gram": ad_eval["mean_unique_4gram"],
        },
    }
    torch.save({**meta_common, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_path)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**meta_common, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_path)

    result = {
        **meta_common,
        "params": n_params,
        "active_params": active_params,
        "state_kb": state_kb,
        "total_tokens_trained": total_toks,
        "total_train_seconds": wall_s,
        "peak_train_vram_gb": peak_vram,
        "extrapolation": {
            "512": {"loss": round(v512, 4), "ppl": round(math.exp(v512), 2), "bpc": round(v512 / (math.log(2.0) * cpt), 4)},
            "1024": {"loss": round(v1024, 4), "ppl": round(math.exp(v1024), 2)},
            "2048": {"loss": round(v2048, 4), "ppl": round(math.exp(v2048), 2)},
            "fineweb_edu_512": {"loss": round(v_fw, 4), "ppl": round(math.exp(v_fw), 2)},
            "dolly_15k_512": {"loss": round(v_dl, 4), "ppl": round(math.exp(v_dl), 2)},
        },
        "loop_depth_scaling": loop_depth_scaling,
        "rsi_stats": rsi_engine.stats,
        "rsi_log": rsi_log,
        "antidoom_log": antidoom_log,
        "antidoom_eval": ad_eval,
        "eval_code_vm": vm_summ,
        "eval_mystery_laws_swarm_free": disc_eval,
        "history": history,
        "checkpoints": {"fp16": str(fp16_path), "int8": str(int8_path)},
    }
    res_path = out_dir / f"{args.save_prefix}_metrics.json"
    res_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _atomic_copy_to_backup(
        [fp16_path, int8_path, res_path, out_dir / "pretrain_rsi_buffer.json", Path(dmeta["tokenizer_path"])],
        args.backup_dir,
    )
    print(
        f"\n=== UNIFIED STEP-0 MULTI-EXPERT + PRETRAIN RSI COMPLETE ({wall_s/60:.1f}m, {peak_vram:.2f} GB VRAM) ===\n"
        f"  Combined T=512 PPL={math.exp(v512):.2f} (4x: {math.exp(v2048):.2f}) | FineWeb={math.exp(v_fw):.2f} | Dolly={math.exp(v_dl):.2f}\n"
        f"  CodeVM-OOD={vm_summ['code_vm_ood_150']:.1f}% | Orig320={orig_acc:.1f}% | Conv100={conv_acc:.1f}% | Spurious={zft['spurious_alu_execs']}/20\n"
        f"  Swarm-Free MysteryLaws-OOD={disc_eval['true_discovery_acc']:.1f}% ({disc_eval['n_true_discovered']}/30) | RSI buffer={len(rsi_engine.buffer)} laws\n"
        f"  Exported: {fp16_path} | {int8_path}"
    )


if __name__ == "__main__":
    main()
