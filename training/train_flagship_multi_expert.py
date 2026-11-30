"""
Train our Frontier-Clean ~30.7M Multi-Expert Layer-5 Pure Dense `Titans-TTT-MLP` RNN
(`x = x + SwiGLU(h) + CalcExpert(h) + VMExpert(h)` — DeepSeek-V3 style Shared + 2 Routed Compiled Experts!).

ZERO attention layers, ZERO KV cache, ZERO external tools, ZERO Python interpreter!

Starts from our verified V4.1 `CalcExpert` checkpoint (`flagship_titans_ttt_30m_calcexpert_fp16.pt`),
attaches `VMExpert` cleanly as Expert #2 in Layer 5 (zero-initialized -> exact 0.00e+00 step-0 delta),
and trains on a balanced multi-expert stream:
  - 9 packed `VMExpert` Python-subset code windows (strictly <=6 loop iters, <=45 literals, Pool-A vars)
  - 4 packed V4.1 `CalcExpert` math/worded/conversational replay windows (VMExpert = NOP)
  - 3 fresh TinyStories replay windows (CalcExpert = NOP, VMExpert = NOP)

Evaluates 100% autonomously via `model.step()` on:
  - `CodeVM-OOD 150` (deep 20..200-iter for loops, F(80), 20!, 8d GCD, Collatz(27)=111, mod-pow 10^9+7, Pool-B vars!)
  - Full V4.1 840-problem math retention (`Orig320`, `Hard120`, `WM150`, `Word150`, `Conv100`)
  - TinyStories Val PPL (`T=512`, `4x T=2048`) + 20-story Zero-Spurious-Exec check across BOTH experts!

Exports:
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_fp16.pt
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_multiexpert_int8.pt
  - results_pure_frontier/flagship_30m_multi_expert_metrics.json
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
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.math_calc_data import sample_whole_math_ood_suite
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import (
    sample_conv_math_ood_suite,
    sample_worded_math_ood_suite,
)
from data_utils.fineweb_dolly_data import CorpusBPETokenizer, prepare_fineweb_dolly
from data_utils.tinystories_data import StoryBPETokenizer
from data_utils.vm_code_data import (
    sample_vm_ood_suite,
    sample_vm_train_example,
    verify_vm_data,
)
from models.neural_alu import NUM_READ_SYMS
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from models.vm_expert import VM_CTX_DIM, VM_NOP
from training.debug_boundaries_v8 import sample_hard_ood_suite
from training.train_flagship_neural_alu import (
    ZeroDropNALUPacker,
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
    print_eval_table,
    summarize_eval,
)
from training.train_frontier_pure_showdown import cosine_lr, eval_lm_split, sample_lm_batch


# ---------------------------------------------------------------------------
# 1. Zero-Drop Packed VMExpert Code Batcher + Idle NOP Helpers
# ---------------------------------------------------------------------------

def make_vm_nop_targets(batch_size: int, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    neg = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)
    ctx_idle = torch.zeros((batch_size, seq_len, VM_CTX_DIM), dtype=torch.float32, device=device)
    ctx_idle[:, :, 2] = 1.0   # cf_depth = 0
    ctx_idle[:, :, 7] = 1.0   # cf_top = CF_NONE
    ctx_idle[:, :, 12] = 1.0  # last_mode = VM_NOP
    ctx_idle[:, :, 36] = 1.0  # read_phase = 0 (idle)
    return {
        "mode": torch.full((batch_size, seq_len), VM_NOP, dtype=torch.long, device=device),
        "digit": neg, "op": neg, "cmp": neg, "src1": neg, "src2": neg, "dst": neg,
        "ctx_before": ctx_idle,
        "ctx_after": ctx_idle,
        "read_sym": torch.zeros((batch_size, seq_len, NUM_READ_SYMS), dtype=torch.float32, device=device),
    }


class ZeroDropVMPacker:
    def __init__(self, tok: StoryBPETokenizer, seq_len: int, rng: np.random.Generator):
        self.tok = tok
        self.seq_len = seq_len
        self.rng = rng
        self.pending: deque[dict[str, Any]] = deque()
        self.total_sampled = 0
        self.total_dropped = 0

    def _next_item(self) -> dict[str, Any]:
        if self.pending:
            return self.pending.popleft()
        while True:
            self.total_sampled += 1
            ex = sample_vm_train_example(self.tok, self.rng)
            if len(ex["ids"]) <= self.seq_len + 1:
                return ex
            self.total_dropped += 1

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self.seq_len
        x = np.zeros((batch_size, S), dtype=np.int64)
        y = np.full((batch_size, S), -100, dtype=np.int64)
        v_mode = np.full((batch_size, S), -100, dtype=np.int64)
        v_dig = np.full((batch_size, S), -100, dtype=np.int64)
        v_op = np.full((batch_size, S), -100, dtype=np.int64)
        v_cmp = np.full((batch_size, S), -100, dtype=np.int64)
        v_s1 = np.full((batch_size, S), -100, dtype=np.int64)
        v_s2 = np.full((batch_size, S), -100, dtype=np.int64)
        v_ds = np.full((batch_size, S), -100, dtype=np.int64)
        v_cb = np.zeros((batch_size, S, VM_CTX_DIM), dtype=np.float32)
        v_ca = np.zeros((batch_size, S, VM_CTX_DIM), dtype=np.float32)
        v_rs = np.zeros((batch_size, S, NUM_READ_SYMS), dtype=np.float32)
        for arr in (v_cb, v_ca):
            arr[:, :, 2] = 1.0
            arr[:, :, 7] = 1.0
            arr[:, :, 12] = 1.0
            arr[:, :, 36] = 1.0

        for b in range(batch_size):
            buf_ids: list[int] = []
            buf_sup: list[int] = []
            buf_m, buf_d, buf_op, buf_cmp = [], [], [], []
            buf_s1, buf_s2, buf_ds = [], [], []
            buf_cb, buf_ca, buf_rs = [], [], []
            while len(buf_ids) < S + 1:
                ex = self._next_item()
                if buf_ids and len(buf_ids) + len(ex["ids"]) > S + 1:
                    self.pending.appendleft(ex)
                    break
                buf_ids.extend(ex["ids"])
                buf_sup.extend(ex["lm_sup"])
                buf_m.extend(ex["mode"])
                buf_d.extend(ex["digit"])
                buf_op.extend(ex["op"])
                buf_cmp.extend(ex["cmp"])
                buf_s1.extend(ex["src1"])
                buf_s2.extend(ex["src2"])
                buf_ds.extend(ex["dst"])
                buf_cb.append(ex["ctx_before"])
                buf_ca.append(ex["ctx_after"])
                buf_rs.append(ex["read_sym"])

            L = min(S, len(buf_ids) - 1)
            x[b, :L] = buf_ids[:L]
            v_mode[b, :L] = buf_m[:L]
            v_dig[b, :L] = buf_d[:L]
            v_op[b, :L] = buf_op[:L]
            v_cmp[b, :L] = buf_cmp[:L]
            v_s1[b, :L] = buf_s1[:L]
            v_s2[b, :L] = buf_s2[:L]
            v_ds[b, :L] = buf_ds[:L]
            v_cb[b, :L] = np.concatenate(buf_cb, axis=0)[:L]
            v_ca[b, :L] = np.concatenate(buf_ca, axis=0)[:L]
            v_rs[b, :L] = np.concatenate(buf_rs, axis=0)[:L]
            for t in range(L):
                if buf_sup[t + 1] == 1:
                    y[b, t] = buf_ids[t + 1]

        vm_t = {
            "mode": torch.from_numpy(v_mode).to(device, non_blocking=True),
            "digit": torch.from_numpy(v_dig).to(device, non_blocking=True),
            "op": torch.from_numpy(v_op).to(device, non_blocking=True),
            "cmp": torch.from_numpy(v_cmp).to(device, non_blocking=True),
            "src1": torch.from_numpy(v_s1).to(device, non_blocking=True),
            "src2": torch.from_numpy(v_s2).to(device, non_blocking=True),
            "dst": torch.from_numpy(v_ds).to(device, non_blocking=True),
            "ctx_before": torch.from_numpy(v_cb).to(device, non_blocking=True),
            "ctx_after": torch.from_numpy(v_ca).to(device, non_blocking=True),
            "read_sym": torch.from_numpy(v_rs).to(device, non_blocking=True),
        }
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
            vm_t,
        )


def print_vm_eval(tag: str, ev_vm: dict[str, Any]) -> dict[str, float]:
    ok_tot = sum(ev_vm[k]["n_ok"] for k in ev_vm)
    n_tot = sum(ev_vm[k]["n_total"] for k in ev_vm)
    overall = round(100.0 * ok_tot / max(1, n_tot), 1)
    print(
        f"  [{tag}] CodeVM-OOD-150={overall:.1f}% ({ok_tot}/{n_tot}) | "
        f"deepFor={ev_vm['vm_ood_deep_for']['exact_acc']:.1f}% "
        f"bigWhile={ev_vm['vm_ood_big_while']['exact_acc']:.1f}% "
        f"nestedBr={ev_vm['vm_ood_nested_branch']['exact_acc']:.1f}% "
        f"poolBVars={ev_vm['vm_ood_poolB_vars']['exact_acc']:.1f}% "
        f"multiIf={ev_vm['vm_ood_multi_step_if']['exact_acc']:.1f}%"
    )
    return {
        "code_vm_ood_150": overall,
        **{k: ev_vm[k]["exact_acc"] for k in ev_vm},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=4.5e-4)
    parser.add_argument("--n-vm", type=int, default=9)
    parser.add_argument("--n-calc", type=int, default=4)
    parser.add_argument("--n-story", type=int, default=3)
    parser.add_argument("--expert-layer", type=int, default=5)
    parser.add_argument("--init-ckpt", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_30m_calcexpert_fp16.pt")
    parser.add_argument("--seed", type=int, default=7001)
    args = parser.parse_args()

    assert args.n_vm + args.n_calc + args.n_story == args.batch_size
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')}) | VRAM={props.total_memory/(1024**3):.2f} GB")

    ckpt_path = Path(args.init_ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    kw = dict(ckpt["model_kwargs"])
    tok_path = Path(ckpt["tokenizer_path"]) if "tokenizer_path" in ckpt else None
    tok, tr_mm, va_mm, dmeta = prepare_fineweb_dolly(
        out_dir=Path("results_gpu"), vocab_size=int(kw["vocab_size"]), tokenizer_path=tok_path
    )
    verify_vm_data(tok, n_samples=300)

    kw["calc_expert_layer"] = args.expert_layer
    kw["vm_expert_layer"] = args.expert_layer
    kw["calc_digits"] = 24
    kw["vm_max_cycles"] = 2048
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    missing, unexpected = model.load_state_dict({k: v.float().to(dev) for k, v in ckpt["state_dict"].items()}, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert all("vm_expert" in m for m in missing), f"Unexpected missing keys: {missing}"

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vm_ex = model.blocks[args.expert_layer].vm_expert
    calc_ex = model.blocks[args.expert_layer].calc_expert
    assert vm_ex is not None and calc_ex is not None
    vm_router_p = sum(p.numel() for p in vm_ex.parameters() if p.requires_grad)
    print(
        f"Built Multi-Expert Layer-{args.expert_layer} Pure Dense Titans-TTT-MLP (SwiGLU + CalcExpert + VMExpert, FineWeb-Edu+Dolly):\n"
        f"  total={total_p:,} params | trainable={train_p:,} | VMExpert learned={vm_router_p:,} | 0 Attention, 0 KV Cache, 0 External Tools!"
    )

    pre_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    print(f"Step-0 FineWeb-Edu+Dolly Val PPL (T=512, zero-init VMExpert): {math.exp(pre_v512):.2f} (loss={pre_v512:.4f})")

    # Build strictly held-out eval suites
    vm_suite = sample_vm_ood_suite(seed=2029)
    orig_suite = sample_ood_eval_suite(seed=2026)
    hard_suite = sample_hard_ood_suite(seed=9090)
    wm_suite = sample_whole_math_ood_suite(seed=31415)
    wmo_suite = sample_worded_math_ood_suite(seed=2027)
    conv_suite = sample_conv_math_ood_suite(seed=2028)

    # Differential parameter groups: fast LR on new VMExpert, gentle retention LR on V4.1 backbone & CalcExpert!
    vm_d, vm_nd, calc_d, calc_nd, meta_p, bb_d, bb_nd = [], [], [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "vm_expert" in n:
            (vm_d if p.ndim >= 2 else vm_nd).append(p)
        elif "calc_expert" in n:
            (calc_d if p.ndim >= 2 else calc_nd).append(p)
        elif "W1_init" in n or "W2_init" in n:
            meta_p.append(p)
        elif p.ndim >= 2:
            bb_d.append(p)
        else:
            bb_nd.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": vm_d, "weight_decay": 0.01, "lr_scale": 2.5},
            {"params": vm_nd, "weight_decay": 0.0, "lr_scale": 2.5},
            {"params": calc_d, "weight_decay": 0.01, "lr_scale": 0.4},
            {"params": calc_nd, "weight_decay": 0.0, "lr_scale": 0.4},
            {"params": bb_d, "weight_decay": 0.02, "lr_scale": 0.55},
            {"params": bb_nd, "weight_decay": 0.0, "lr_scale": 0.55},
            {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.15},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    rng_vm = np.random.default_rng(args.seed + 11)
    rng_math = np.random.default_rng(args.seed + 22)
    rng_story = np.random.default_rng(args.seed + 33)
    vm_packer = ZeroDropVMPacker(tok, args.seq_len, rng_vm)
    calc_packer = ZeroDropNALUPacker(tok, args.seq_len, rng_math)

    print(
        f"\n--- Training Multi-Expert Layer-{args.expert_layer} (CalcExpert + VMExpert) "
        f"({args.steps} steps x B={args.batch_size} [{args.n_vm} VM-code + {args.n_calc} Calc-math + {args.n_story} TinyStories], "
        f"T={args.seq_len}, base_lr={args.lr:.1e}, vm_lr={args.lr*2.5:.1e}) ---"
    )

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    eval_steps = sorted({max(1, args.steps // 2), args.steps})
    hist: list[dict[str, Any]] = []
    final_vm_eval: dict[str, Any] | None = None
    final_math_pack: tuple[dict, dict, dict, dict, dict] | None = None

    lm_vm_s = lm_ca_s = rt_s = st_s = 0.0
    cnt = 0

    model.train()
    for step in range(1, args.steps + 1):
        cur_lr = cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        # Assemble 3-way multi-expert batch: [VM-code | Calc-math | TinyStories]
        xv, yv, vm_active = vm_packer.sample_batch(args.n_vm, dev)
        xc, yc, calc_active = calc_packer.sample_batch(args.n_calc, dev)
        xs, ys = sample_lm_batch(tr_mm, args.n_story, args.seq_len, rng_story, dev)

        x = torch.cat([xv, xc, xs], dim=0)

        # Mutual-exclusion NOP targets: CalcExpert is NOP on VM-code & stories; VMExpert is NOP on Calc-math & stories!
        calc_nop_vm = make_story_nop_targets(args.n_vm, args.seq_len, dev)
        calc_nop_st = make_story_nop_targets(args.n_story, args.seq_len, dev)
        calc_t = {k: torch.cat([calc_nop_vm[k], calc_active[k], calc_nop_st[k]], dim=0) for k in calc_active}

        vm_nop_cs = make_vm_nop_targets(args.n_calc + args.n_story, args.seq_len, dev)
        vm_t = {k: torch.cat([vm_active[k], vm_nop_cs[k]], dim=0) for k in vm_active}

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, router_loss = model(
                x, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t, return_router_loss=True
            )

        n1 = args.n_vm
        n2 = args.n_vm + args.n_calc
        l_vm_lm = F.cross_entropy(logits[:n1].float().reshape(-1, logits.size(-1)), yv.reshape(-1), ignore_index=-100)
        l_calc_lm = F.cross_entropy(logits[n1:n2].float().reshape(-1, logits.size(-1)), yc.reshape(-1), ignore_index=-100)
        l_story = F.cross_entropy(logits[n2:].float().reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-100)
        loss = 0.55 * l_vm_lm + 0.30 * l_calc_lm + 0.50 * router_loss + 0.18 * l_story

        if not torch.isfinite(loss):
            print(f"  [WARN] step {step}: non-finite loss, skipping")
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            print(f"  [WARN] step {step}: non-finite gnorm, skipping")
            continue
        opt.step()

        lm_vm_s += float(l_vm_lm.item())
        lm_ca_s += float(l_calc_lm.item())
        rt_s += float(router_loss.item())
        st_s += float(l_story.item())
        cnt += 1

        if step in (50, 150, 300) or step in eval_steps or (step % 200 == 0):
            print(
                f"  step {step:4d}/{args.steps} ({(time.perf_counter()-t0)/60:4.1f}m) | "
                f"lr={cur_lr:.2e} | vm_lm={lm_vm_s/cnt:.4f} calc_lm={lm_ca_s/cnt:.4f} "
                f"router={rt_s/cnt:.4f} story={st_s/cnt:.3f} gnorm={float(gnorm):.2f} | "
                f"vm_packed={vm_packer.total_sampled:,}"
            )
            lm_vm_s = lm_ca_s = rt_s = st_s = 0.0
            cnt = 0

        if step in eval_steps:
            ev_vm = eval_nalu_suite_autonomous(model, tok, vm_suite, dev, max_new_tokens=40)
            vm_summ = print_vm_eval(f"MultiExpert@{step}", ev_vm)
            if step == args.steps:
                ev_o = eval_nalu_suite_autonomous(model, tok, orig_suite, dev, max_new_tokens=56)
                ev_h = eval_nalu_suite_autonomous(model, tok, hard_suite, dev, max_new_tokens=56)
                ev_w = eval_nalu_suite_autonomous(model, tok, wm_suite, dev, max_new_tokens=56)
                ev_wmo = eval_nalu_suite_autonomous(model, tok, wmo_suite, dev, max_new_tokens=56)
                ev_c = eval_nalu_suite_autonomous(model, tok, conv_suite, dev, max_new_tokens=56)
                math_summ = print_eval_table(f"MultiExpert-Math@{step}", ev_o, ev_h, ev_w, ev_wmo, ev_c)
                hist.append({"step": step, **vm_summ, **math_summ})
                final_vm_eval = ev_vm
                final_math_pack = (ev_o, ev_h, ev_w, ev_wmo, ev_c)
            else:
                # Mid-run quick retention probe on Orig320 + Conv100
                ev_o = eval_nalu_suite_autonomous(model, tok, orig_suite, dev, max_new_tokens=56)
                ev_c = eval_nalu_suite_autonomous(model, tok, conv_suite, dev, max_new_tokens=56)
                o_acc = round(100.0 * sum(ev_o[k]["n_ok"] for k in ev_o) / 320.0, 1)
                c_acc = round(100.0 * sum(ev_c[k]["n_ok"] for k in ev_c) / 100.0, 1)
                print(f"    [Retention@{step}] Orig320={o_acc:.1f}% | Conv100={c_acc:.1f}%")
                hist.append({"step": step, **vm_summ, "orig_320": o_acc, "conv_math_ood_100": c_acc})

    total_min = (time.perf_counter() - t0) / 60.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    assert final_vm_eval is not None and final_math_pack is not None
    ev_orig, ev_hard, ev_wm, ev_wmo, ev_conv = final_math_pack
    math_summary = summarize_eval(ev_orig, ev_hard, ev_wm, ev_wmo, ev_conv)
    vm_ok = sum(final_vm_eval[k]["n_ok"] for k in final_vm_eval)
    vm_overall = round(100.0 * vm_ok / 150.0, 1)

    post_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    post_v2048 = eval_lm_split(model, va_mm, 2048, dev, n_batches=16, batch_size=4, seed=5002)
    zft = eval_zero_false_alu_entries(model, tok, dev, n_stories=20)
    print(
        f"\nFineWeb-Edu+Dolly Retention: T=512 PPL={math.exp(post_v512):.2f} (4x T=2048: {math.exp(post_v2048):.2f}, "
        f"base={math.exp(pre_v512):.2f}) | Spurious Calc+VM execs in 20 prompts: {zft['spurious_alu_execs']}/20"
    )
    print(f"Peak VRAM: {peak_gb:.2f} GB | Total Time: {total_min:.1f} min")

    # Export clean FP16 & INT8 checkpoints (keeping BOTH CalcExpert & VMExpert ALUs exact FP32!)
    fp16_path = ckpt_dir / "flagship_titans_ttt_30m_multiexpert_fp16.pt"
    int8_path = ckpt_dir / "flagship_titans_ttt_30m_multiexpert_int8.pt"
    fp16_sd = {
        k: (
            v.detach().cpu().float()
            if (".alu." in k)
            else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        )
        for k, v in model.state_dict().items()
    }
    meta_common = {
        "name": "flagship_titans_ttt_30m_multiexpert_l5",
        "model_kwargs": kw,
        "tokenizer_path": ckpt["tokenizer_path"],
        "val_loss": float(post_v512),
        "val_ppl_512": round(math.exp(post_v512), 2),
        "val_ppl_2048": round(math.exp(post_v2048), 2),
        "calc_alu_enabled": False,
        "weight_space_alu": True,
        "weight_space_vm": True,
        "summary": {"code_vm_ood_150": vm_overall, **math_summary},
    }
    torch.save({**meta_common, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_path)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**meta_common, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_path)
    print(
        f"Exported: {fp16_path} ({fp16_path.stat().st_size/(1024**2):.2f} MB) | "
        f"{int8_path} ({int8_path.stat().st_size/(1024**2):.2f} MB)"
    )

    report = {
        "model": f"30.69M Multi-Expert Layer-{args.expert_layer} Pure Dense Titans-TTT-MLP (SwiGLU + CalcExpert + VMExpert)",
        "architecture": {
            "total_params": total_p,
            "trainable_params": train_p,
            "vm_expert_learned_params": vm_router_p,
            "expert_layer": args.expert_layer,
            "attention_layers": 0,
            "kv_cache": 0,
            "external_tools": 0,
        },
        "training": {
            "steps": args.steps,
            "vm_packed_examples": vm_packer.total_sampled,
            "calc_packed_examples": calc_packer.total_sampled,
            "total_minutes": round(total_min, 2),
            "peak_vram_gb": round(peak_gb, 2),
        },
        "final_summary": {
            "code_vm_ood_150": vm_overall,
            "all_990": round(100.0 * (vm_ok + sum(ev_orig[k]["n_ok"] for k in ev_orig) + sum(ev_hard[k]["n_ok"] for k in ev_hard) + sum(ev_wm[k]["n_ok"] for k in ev_wm) + sum(ev_wmo[k]["n_ok"] for k in ev_wmo) + sum(ev_conv[k]["n_ok"] for k in ev_conv)) / 990.0, 1),
            **math_summary,
        },
        "history": hist,
        "eval_code_vm_ood_150": final_vm_eval,
        "eval_original_320": ev_orig,
        "eval_hard_ood_120": ev_hard,
        "eval_whole_math_150": ev_wm,
        "eval_worded_math_ood_150": ev_wmo,
        "eval_conv_math_ood_100": ev_conv,
        "tinystories_retention": {
            "pre_ft_ppl_512": round(math.exp(pre_v512), 2),
            "post_ft_ppl_512": round(math.exp(post_v512), 2),
            "post_ft_ppl_2048": round(math.exp(post_v2048), 2),
            "spurious_execs_in_20_stories": zft["spurious_alu_execs"],
            "sample_story": zft["sample_story"],
        },
        "checkpoints": {
            "fp16": str(fp16_path),
            "int8": str(int8_path),
        },
    }
    out_json = out_dir / "flagship_30m_multi_expert_metrics.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved metrics -> {out_json}")


if __name__ == "__main__":
    main()
