"""
Controlled Reverse Ablation Ladder: Isolating What Affects English Fluency & Repetition
in our 32.8M Pure-RNN (`Titans-TTT-MLP`).

Disables ONE component at a time under strictly matched architecture (`d=512, L=8, H=8`),
seed (`42`), batch size (`16 x 512 = 8,192 tok/step`), LR (`5.0e-4`), and step budget (`800` steps = `6.55M` tok):

  Rung 1 — A0_full_unified        : Layer-5 Calc+VM Experts + Pretrain RSI + FineWeb-Edu/Dolly (`stable_gates=True`)
  Rung 2 — A1_no_rsi              : Disable Pretrain RSI ONLY (Experts + FineWeb-Edu/Dolly)
  Rung 3 — A2_no_experts          : Also disable Layer-5 Calc+VM Experts (100% Pure LM on FineWeb-Edu/Dolly)
  Rung 4 — A2b_orig_gates         : Same 100% Pure LM on FineWeb-Edu/Dolly, testing `stable_gates=False` vs `True`
  Rung 5 — A3_tinystories_data    : Same 100% Pure LM (`stable_gates=True`), swapping Data -> TinyStories (`BPE-4096`)

Measures for every single rung:
  - Validation PPL & vocab-independent Bits-Per-Character (BPC) at `T=512` & `2x T=1024`
  - FineWeb-Edu & Dolly-15k held-out PPL (for all FineWeb+Dolly rungs)
  - Pure-Greedy (`T=0, rep=1.0`) Doom-Loop Rate (%) & Unique 4-gram Diversity (%) on 32 held-out prompts
  - Sampled (`T=0.65, rep=1.12`) Doom-Loop Rate (%) & Unique 4-gram Diversity (%) on 32 held-out prompts
  - Verbatim side-by-side English samples saved to `results_pure_frontier/reverse_ablation_english.json`
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.fineweb_dolly_data import CorpusBPETokenizer, prepare_fineweb_dolly
from discovery.pretrain_rsi import PretrainRSIEngine
from hip_kernels import has_native_gpu_kernels
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.antidoom_ftpo import find_doom_loop_trigger, unique_ngram_ratio
from training.train_flagship_30m_titans_ttt import eval_lm_split_safe, pack_rsi_pairs
from training.train_flagship_multi_expert import ZeroDropVMPacker, make_vm_nop_targets
from training.train_flagship_neural_alu import ZeroDropNALUPacker, make_story_nop_targets
from training.train_frontier_pure_showdown import cosine_lr, sample_lm_batch


FIXED_DOLLY_SHOWCASE = [
    "### Instruction:\nExplain how photosynthesis works in simple terms.\n\n### Response:\n",
    "### Instruction:\nWhat is the difference between a comet and an asteroid?\n\n### Response:\n",
    "### Instruction:\nWhy do objects fall toward the Earth?\n\n### Response:\n",
    "### Instruction:\nWhat is an LCR circuit?\n\n### Response:\n",
]

FIXED_STORY_SHOWCASE = [
    "Once upon a time, a little fox named Ben found a shiny blue key in the grass.",
    "Lily wanted to bake a big cake for her mom's birthday, so she went to the kitchen.",
    "One sunny morning, Sam and his small brown dog ran down to the quiet pond.",
    "Mia saw a tiny bird with a hurt wing sitting under the old apple tree.",
]


@torch.no_grad()
def eval_lm_pure(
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
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    losses: list[float] = []
    for _ in range(n_batches):
        x, y = sample_lm_batch(val_mm, batch_size, seq_len, rng, device)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, _ = model(x, isolate_docs=True)
        l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        losses.append(float(l.item()))
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def eval_generation_suite(
    model: FrontierPureRNN,
    tok: CorpusBPETokenizer,
    prompts: list[str],
    showcase_prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Evaluate BOTH Pure-Greedy (T=0, rep=1.0) and Sampled (T=0.65, rep=1.12) English quality."""
    model.eval()
    out: dict[str, Any] = {}

    for mode_name, temp, rep_p, pres_p in (
        ("greedy", 0.0, 1.0, 0.0),
        ("sampled", 0.65, 1.12, 0.15),
    ):
        torch.manual_seed(42)
        n_loops = 0
        u4s: list[float] = []
        eos_stops = 0
        lens: list[int] = []
        for pr in prompts:
            pids = torch.tensor([tok.encode(pr)[-180:]], dtype=torch.long, device=device)
            full = model.generate(
                pids,
                max_new_tokens=max_new_tokens,
                temperature=temp,
                min_p=0.05,
                top_p=0.90,
                repetition_penalty=rep_p,
                presence_penalty=pres_p,
                stop_on_eos=True,
            )[0, pids.size(1) :].tolist()
            if full and full[-1] == tok.eos_id:
                eos_stops += 1
            gen = [i for i in full if i != tok.eos_id]
            lens.append(len(gen))
            if find_doom_loop_trigger(gen) is not None:
                n_loops += 1
            u4s.append(unique_ngram_ratio(gen, n=4))
        out[mode_name] = {
            "n_prompts": len(prompts),
            "doom_loop_rate": round(100.0 * n_loops / max(1, len(prompts)), 1),
            "n_loops": n_loops,
            "unique_4gram": round(100.0 * sum(u4s) / max(1, len(u4s)), 1),
            "eos_stop_rate": round(100.0 * eos_stops / max(1, len(prompts)), 1),
            "mean_len": round(sum(lens) / max(1, len(lens)), 1),
        }

    # Verbatim side-by-side showcase samples (both sampled & greedy!)
    showcase: list[dict[str, Any]] = []
    for pr in showcase_prompts:
        row: dict[str, Any] = {"prompt": pr.replace("\n", " ").strip()[:100]}
        for mode_name, temp, rep_p, pres_p in (("sampled", 0.65, 1.12, 0.15), ("greedy", 0.0, 1.0, 0.0)):
            torch.manual_seed(42)
            pids = torch.tensor([tok.encode(pr)], dtype=torch.long, device=device)
            full = model.generate(
                pids,
                max_new_tokens=88,
                temperature=temp,
                min_p=0.05,
                top_p=0.90,
                repetition_penalty=rep_p,
                presence_penalty=pres_p,
                stop_on_eos=True,
            )[0, pids.size(1) :].tolist()
            gen = [i for i in full if i != tok.eos_id]
            row[mode_name] = tok.decode(gen).replace("\n", " ").strip()[:240]
            row[f"{mode_name}_loop"] = find_doom_loop_trigger(gen) is not None
        showcase.append(row)
    out["showcase"] = showcase
    model.train()
    return out


def extract_tinystories_eval_prompts(va_mm: np.memmap, tok: CorpusBPETokenizer, n_prompts: int = 32) -> list[str]:
    """Extract 32 clean document-start 18-token story prefixes from TinyStories valid split."""
    eos_pos = np.flatnonzero(va_mm[:500_000] == tok.eos_id)
    prompts: list[str] = []
    for pos in eos_pos:
        s = int(pos) + 1
        if s + 24 >= len(va_mm):
            continue
        chunk = va_mm[s : s + 18].tolist()
        if tok.eos_id in chunk:
            continue
        txt = tok.decode(chunk).strip()
        if len(txt) >= 40:
            prompts.append(txt)
        if len(prompts) >= n_prompts:
            break
    return prompts


def run_single_rung(
    name: str,
    desc: str,
    use_experts: bool,
    use_rsi: bool,
    use_tinystories: bool,
    stable_gates: bool,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    seed: int,
    dev: torch.device,
    fwd_bundle: dict[str, Any],
    ts_bundle: dict[str, Any],
) -> dict[str, Any]:
    print(f"\n{'='*78}\nRUNG: {name} | {desc}\n{'='*78}", flush=True)
    if use_tinystories:
        tok = ts_bundle["tok"]
        tr_mm = ts_bundle["tr_mm"]
        va_mm = ts_bundle["va_mm"]
        dl_tr_mm = None
        fw_va_mm = None
        dl_va_mm = None
        cpt = ts_bundle["cpt"]
        eval_prompts = ts_bundle["prompts"]
        showcase_prompts = FIXED_STORY_SHOWCASE
    else:
        tok = fwd_bundle["tok"]
        tr_mm = fwd_bundle["tr_mm"]
        va_mm = fwd_bundle["va_mm"]
        dl_tr_mm = fwd_bundle["dl_tr_mm"]
        fw_va_mm = fwd_bundle["fw_va_mm"]
        dl_va_mm = fwd_bundle["dl_va_mm"]
        cpt = fwd_bundle["cpt"]
        eval_prompts = fwd_bundle["prompts"]
        showcase_prompts = FIXED_DOLLY_SHOWCASE

    kw = dict(
        vocab_size=tok.vocab_size,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=1136,
        cell_kind="titans_ttt_mlp",
        ttt_chunk_size=32,
        ttt_mlp_mult=1,
        conv_kernel=4,
        eos_id=tok.eos_id,
        calc_expert_layer=5 if use_experts else -1,
        vm_expert_layer=5 if use_experts else -1,
        calc_digits=24,
        vm_max_cycles=2048,
        stable_gates=stable_gates,
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    vm_ex = model.blocks[5].vm_expert if use_experts else None

    exp_d, exp_nd, meta_p, bb_d, bb_nd = [], [], [], [], []
    meta_keys = ("W1_init", "W2_init", "lr_proj", "wd_proj", "mom_proj", "fast_beta", "fast_eta", "fast_gamma", "mem_mix_proj")
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "calc_expert" in n or "vm_expert" in n:
            (exp_d if p.ndim >= 2 else exp_nd).append(p)
        elif any(k in n for k in meta_keys):
            meta_p.append(p)
        elif p.ndim >= 2:
            bb_d.append(p)
        else:
            bb_nd.append(p)

    groups = [
        {"params": bb_d, "weight_decay": 0.10, "lr_scale": 1.0},
        {"params": bb_nd, "weight_decay": 0.0, "lr_scale": 1.0},
        {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.15},
    ]
    if exp_d:
        groups.append({"params": exp_d, "weight_decay": 0.01, "lr_scale": 1.0})
    if exp_nd:
        groups.append({"params": exp_nd, "weight_decay": 0.0, "lr_scale": 1.0})
    opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))

    rng_lm = np.random.default_rng(seed + 1)
    rng_dl = np.random.default_rng(seed + 11)
    rng_calc = np.random.default_rng(seed + 2)
    rng_vm = np.random.default_rng(seed + 3)
    rng_rsi = np.random.default_rng(seed + 4)

    calc_packer = ZeroDropNALUPacker(tok, seq_len, rng_calc) if use_experts else None
    vm_packer = ZeroDropVMPacker(tok, seq_len, rng_vm) if use_experts else None
    rsi_engine = PretrainRSIEngine(save_path=Path(f"results_pure_frontier/.tmp_rsi_{name}.json")) if use_rsi else None

    p1_end = int(0.50 * steps)
    p2_end = int(0.85 * steps)
    rsi_every = max(120, int(0.18 * steps))
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    toks_per_step = batch_size * seq_len
    eval_fn = eval_lm_split_safe if use_experts else eval_lm_pure

    eval_marks = sorted({steps // 4, steps // 2, (3 * steps) // 4, steps})
    history: list[dict[str, Any]] = []
    t_start = t_last = time.perf_counter()
    lm_s = rt_s = 0.0
    cnt = toks_since = 0
    lm_toks_seen = 0

    for step in range(1, steps + 1):
        cur_lr = cosine_lr(step, steps, lr, warmup_frac=0.06, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        if use_rsi and rsi_engine is not None and vm_ex is not None and step >= p1_end and ((step - p1_end) % rsi_every == 0):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            r_out = rsi_engine.run_rsi_cycle(model, tok, vm_ex, dev, rng_rsi, n_conjectures=4, max_turns=3, difficulty=1)
            print(f"  [RSI @ step {step}] +{r_out['added']} laws (buf={r_out['buffer_size']})", flush=True)
            model.train()

        B = batch_size
        if step <= p1_end:
            phase = 1
        elif step <= p2_end:
            phase = 2
        else:
            phase = 3

        if not use_experts:
            n_calc = n_vm = n_rsi = 0
            n_lm = B
            n_dl = (B // 2) if (phase == 3 and dl_tr_mm is not None) else 0
        else:
            if phase == 1:
                n_calc, n_vm, n_rsi = max(1, B // 8), max(1, B // 8), 0
                n_lm = B - n_calc - n_vm
                n_dl = 0
            elif phase == 2:
                n_calc, n_vm = max(1, B // 8), max(1, B // 8)
                n_rsi = max(1, B // 8) if use_rsi else 0
                n_lm = B - n_calc - n_vm - n_rsi
                n_dl = 0
            else:
                n_calc, n_vm = max(2, B // 5), max(2, B // 5)
                n_rsi = max(1, B // 8) if use_rsi else 0
                n_lm = B - n_calc - n_vm - n_rsi
                n_dl = max(1, n_lm // 2) if dl_tr_mm is not None else 0

        lm_toks_seen += n_lm * seq_len

        if n_dl > 0 and dl_tr_mm is not None:
            xfw, yfw = sample_lm_batch(tr_mm, n_lm - n_dl, seq_len, rng_lm, dev)
            xdl, ydl = sample_lm_batch(dl_tr_mm, n_dl, seq_len, rng_dl, dev)
            xl, yl = torch.cat([xfw, xdl], dim=0), torch.cat([yfw, ydl], dim=0)
        else:
            xl, yl = sample_lm_batch(tr_mm, n_lm, seq_len, rng_lm, dev)

        opt.zero_grad(set_to_none=True)

        if not use_experts:
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                logits, _ = model(xl, isolate_docs=True)
            V = logits.size(-1)
            lm_lg = logits.float().reshape(-1, V)
            l_lm = F.cross_entropy(lm_lg, yl.reshape(-1), ignore_index=-100)
            z_loss = 1.0e-4 * torch.logsumexp(lm_lg, dim=-1).square().mean()
            loss = l_lm + z_loss
            r_val = 0.0
        else:
            assert calc_packer is not None and vm_packer is not None
            xc, yc, calc_act = calc_packer.sample_batch(n_calc, dev)
            xv, yv, vm_act = vm_packer.sample_batch(n_vm, dev)
            if n_rsi > 0 and rsi_engine is not None and vm_ex is not None:
                rsi_pairs = rsi_engine.sample_training_pairs(n_rsi, rng_rsi, vm_ex)
                xr, yr = pack_rsi_pairs(tok, rsi_pairs, seq_len, dev)
                x = torch.cat([xl, xc, xv, xr], dim=0)
            else:
                xr = yr = None
                x = torch.cat([xl, xc, xv], dim=0)

            c_nop_l = make_story_nop_targets(n_lm, seq_len, dev)
            c_nop_vr = make_story_nop_targets(n_vm + n_rsi, seq_len, dev)
            calc_t = {k: torch.cat([c_nop_l[k], calc_act[k], c_nop_vr[k]], dim=0) for k in calc_act}

            v_nop_lc = make_vm_nop_targets(n_lm + n_calc, seq_len, dev)
            if n_rsi > 0:
                v_nop_r = make_vm_nop_targets(n_rsi, seq_len, dev)
                vm_t = {k: torch.cat([v_nop_lc[k], vm_act[k], v_nop_r[k]], dim=0) for k in vm_act}
            else:
                vm_t = {k: torch.cat([v_nop_lc[k], vm_act[k]], dim=0) for k in vm_act}

            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                logits, _, router_loss = model(
                    x, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t, return_router_loss=True
                )
            i1 = n_lm
            i2 = i1 + n_calc
            i3 = i2 + n_vm
            V = logits.size(-1)
            lm_lg = logits[:i1].float().reshape(-1, V)
            l_lm = F.cross_entropy(lm_lg, yl.reshape(-1), ignore_index=-100)
            z_loss = 1.0e-4 * torch.logsumexp(lm_lg, dim=-1).square().mean()
            l_ca = F.cross_entropy(logits[i1:i2].float().reshape(-1, V), yc.reshape(-1), ignore_index=-100)
            l_vm = F.cross_entropy(logits[i2:i3].float().reshape(-1, V), yv.reshape(-1), ignore_index=-100)
            if n_rsi > 0 and yr is not None:
                l_rs = F.cross_entropy(logits[i3:].float().reshape(-1, V), yr.reshape(-1), ignore_index=-100)
            else:
                l_rs = torch.zeros((), device=dev, dtype=torch.float32)

            if phase == 1:
                r_w = 0.05 + 0.10 * min(1.0, step / max(1.0, 0.15 * steps))
                loss = 1.00 * l_lm + z_loss + 0.14 * l_ca + 0.14 * l_vm + r_w * router_loss
            elif phase == 2:
                loss = 0.90 * l_lm + z_loss + 0.18 * l_ca + 0.18 * l_vm + 0.08 * l_rs + 0.22 * router_loss
            else:
                loss = 0.85 * l_lm + z_loss + 0.22 * l_ca + 0.22 * l_vm + 0.10 * l_rs + 0.30 * router_loss
            r_val = float(router_loss.item())

        if not torch.isfinite(loss):
            print(f"  [WARN] step {step}: non-finite loss, skipping", flush=True)
            opt.zero_grad(set_to_none=True)
            continue

        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            continue
        opt.step()

        lm_s += float(l_lm.item())
        rt_s += r_val
        cnt += 1
        toks_since += toks_per_step

        if step in eval_marks:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            tps = toks_since / max(1e-6, now - t_last)
            vl = eval_fn(model, va_mm, seq_len, dev, n_batches=24, batch_size=16, seed=1234)
            vppl = round(math.exp(vl), 2)
            vbpc = round(vl / (math.log(2.0) * cpt), 4)
            row: dict[str, Any] = {
                "step": step,
                "phase": phase,
                "lm_loss": round(lm_s / cnt, 4),
                "router_loss": round(rt_s / cnt, 4),
                "val_ppl": vppl,
                "val_bpc": vbpc,
                "tok_per_s": round(tps, 1),
            }
            extra = ""
            if fw_va_mm is not None and dl_va_mm is not None:
                vf = eval_fn(model, fw_va_mm, seq_len, dev, n_batches=16, batch_size=16, seed=2345)
                vd = eval_fn(model, dl_va_mm, seq_len, dev, n_batches=16, batch_size=16, seed=3456)
                row["fineweb_ppl"] = round(math.exp(vf), 2)
                row["dolly_ppl"] = round(math.exp(vd), 2)
                extra = f" | FW={row['fineweb_ppl']:.2f} Dolly={row['dolly_ppl']:.2f}"
            print(
                f"  step {step:4d}/{steps} [P{phase}] ({(now-t_start)/60:4.1f}m) | "
                f"lm={row['lm_loss']:.3f} rt={row['router_loss']:.3f} | "
                f"val_PPL={vppl:.2f} BPC={vbpc:.4f}{extra} | {tps:,.0f} tok/s",
                flush=True,
            )
            history.append(row)
            lm_s = rt_s = 0.0
            cnt = toks_since = 0
            t_last = time.perf_counter()

    # Final evaluation (T=512, 2x T=1024, FineWeb/Dolly, 32-prompt greedy & sampled English eval)
    v512 = eval_fn(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    v1024 = eval_fn(model, va_mm, 1024, dev, n_batches=16, batch_size=8, seed=5002)
    final_fw = round(math.exp(eval_fn(model, fw_va_mm, 512, dev, n_batches=24, batch_size=16, seed=5004)), 2) if fw_va_mm is not None else None
    final_dl = round(math.exp(eval_fn(model, dl_va_mm, 512, dev, n_batches=24, batch_size=16, seed=5005)), 2) if dl_va_mm is not None else None
    gen_eval = eval_generation_suite(model, tok, eval_prompts, showcase_prompts, dev, max_new_tokens=96)
    wall_min = round((time.perf_counter() - t_start) / 60.0, 2)

    res = {
        "name": name,
        "desc": desc,
        "use_experts": use_experts,
        "use_rsi": use_rsi,
        "dataset": "tinystories_4096" if use_tinystories else "fineweb_edu+dolly_8192",
        "stable_gates": stable_gates,
        "params": n_params,
        "steps": steps,
        "total_tokens": steps * toks_per_step,
        "lm_tokens_seen": lm_toks_seen,
        "wall_min": wall_min,
        "val_ppl_512": round(math.exp(v512), 2),
        "val_bpc_512": round(v512 / (math.log(2.0) * cpt), 4),
        "val_ppl_1024": round(math.exp(v1024), 2),
        "fineweb_ppl": final_fw,
        "dolly_ppl": final_dl,
        "generation": gen_eval,
        "history": history,
    }
    print(
        f"  ==> [{name}] PPL512={res['val_ppl_512']:.2f} (2x={res['val_ppl_1024']:.2f}, BPC={res['val_bpc_512']:.4f}) | "
        f"FW={final_fw} Dolly={final_dl} | "
        f"GreedyLoop={gen_eval['greedy']['doom_loop_rate']:.1f}% (u4={gen_eval['greedy']['unique_4gram']:.1f}%) | "
        f"SampledLoop={gen_eval['sampled']['doom_loop_rate']:.1f}% (u4={gen_eval['sampled']['unique_4gram']:.1f}%) | "
        f"{wall_min:.1f}m",
        flush=True,
    )
    for sc in gen_eval["showcase"][:2]:
        print(f"      [Sampled] {sc['prompt'][:48]} -> {sc['sampled'][:135]}", flush=True)

    # Free GPU memory cleanly between rungs
    tmp_rsi = Path(f"results_pure_frontier/.tmp_rsi_{name}.json")
    if tmp_rsi.exists():
        tmp_rsi.unlink(missing_ok=True)
    del model, opt, calc_packer, vm_packer, rsi_engine
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800, help="Matched steps per ablation rung (800 x 8192 = 6.55M tok).")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="results_pure_frontier/reverse_ablation_english.json")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM={props.total_memory/(1024**3):.2f} GB | BF16={torch.cuda.is_bf16_supported()}", flush=True)
        has_native_gpu_kernels()

    # Load FineWeb-Edu + Dolly 15k (already cached on disk!)
    tok_fw, tr_fw, va_fw, dmeta = prepare_fineweb_dolly(out_dir=Path("results_gpu"), vocab_size=8192)
    dolly_eval_recs = json.loads(Path("data/fineweb_dolly/dolly_valid_prompts.json").read_text(encoding="utf-8"))[:32]
    fwd_bundle = {
        "tok": tok_fw,
        "tr_mm": tr_fw,
        "va_mm": va_fw,
        "dl_tr_mm": dmeta["dolly_train_mm"],
        "fw_va_mm": dmeta["fineweb_valid_mm"],
        "dl_va_mm": dmeta["dolly_valid_mm"],
        "cpt": float(dmeta["chars_per_tok"]),
        "prompts": [r["prompt"] for r in dolly_eval_recs],
    }

    # Load TinyStories (already cached on disk!)
    tok_ts = CorpusBPETokenizer.load(Path("results_gpu/bpe_stories_4096.json"))
    tr_ts = np.memmap(Path("results_gpu/train_4096.bin"), dtype=np.uint16, mode="r")
    va_ts = np.memmap(Path("results_gpu/valid_4096.bin"), dtype=np.uint16, mode="r")
    # Measure exact TinyStories chars/tok directly from a 200k-token slice of va_ts
    ts_sample_txt = tok_ts.decode(va_ts[:200_000].tolist())
    ts_cpt = len(ts_sample_txt) / 200_000.0
    ts_bundle = {
        "tok": tok_ts,
        "tr_mm": tr_ts,
        "va_mm": va_ts,
        "cpt": ts_cpt,
        "prompts": extract_tinystories_eval_prompts(va_ts, tok_ts, n_prompts=32),
    }
    print(f"Loaded both corpora cleanly | FineWeb+Dolly cpt={fwd_bundle['cpt']:.2f} | TinyStories cpt={ts_cpt:.2f}", flush=True)

    rungs = [
        ("A0_full_unified", "Baseline: Experts ON + Pretrain RSI ON + FineWeb/Dolly (stable_gates=True)", True, True, False, True),
        ("A1_no_rsi", "Disable Pretrain RSI ONLY (Experts ON + FineWeb/Dolly)", True, False, False, True),
        ("A2_no_experts", "Disable Pretrain RSI + Pretrain Experts (100% Pure LM FineWeb/Dolly, stable_gates=True)", False, False, False, True),
        ("A2b_orig_gates", "Same 100% Pure LM FineWeb/Dolly with original unbounded gates (stable_gates=False)", False, False, False, False),
        ("A3_tinystories_data", "Also swap Data -> TinyStories (100% Pure LM, BPE-4096, stable_gates=True)", False, False, True, True),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    for name, desc, use_ex, use_rsi, use_ts, sg in rungs:
        res = run_single_rung(
            name=name, desc=desc, use_experts=use_ex, use_rsi=use_rsi, use_tinystories=use_ts,
            stable_gates=sg, steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
            lr=args.lr, seed=args.seed, dev=dev, fwd_bundle=fwd_bundle, ts_bundle=ts_bundle,
        )
        results.append(res)
        out_path.write_text(json.dumps({"steps": args.steps, "lr": args.lr, "rungs": results}, indent=2), encoding="utf-8")

    print("\n" + "=" * 92)
    print(f"REVERSE ABLATION COMPLETE — {args.steps} MATCHED STEPS ({args.steps*args.batch_size*args.seq_len/1e6:.2f}M tok/rung)")
    print("=" * 92)
    print(f"{'Rung':22s} | {'PPL512':>7s} | {'2xPPL':>7s} | {'BPC':>6s} | {'FW_PPL':>7s} | {'DL_PPL':>7s} | {'GrLoop':>7s} | {'SmLoop':>7s} | {'GrU4':>6s}")
    print("-" * 92)
    for r in results:
        fw = f"{r['fineweb_ppl']:.2f}" if r["fineweb_ppl"] is not None else "   n/a "
        dl = f"{r['dolly_ppl']:.2f}" if r["dolly_ppl"] is not None else "   n/a "
        print(
            f"{r['name']:22s} | {r['val_ppl_512']:7.2f} | {r['val_ppl_1024']:7.2f} | {r['val_bpc_512']:6.4f} | "
            f"{fw:>7s} | {dl:>7s} | {r['generation']['greedy']['doom_loop_rate']:6.1f}% | "
            f"{r['generation']['sampled']['doom_loop_rate']:6.1f}% | {r['generation']['greedy']['unique_4gram']:5.1f}%"
        )
    print(f"\nSaved full reverse-ablation report -> {out_path}")


if __name__ == "__main__":
    main()
