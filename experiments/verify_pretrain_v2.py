"""
Controlled Pretraining V2 Verification: Testing ALL 4 Pretraining Fixes with Step-0 Experts + Pretrain RSI ACTIVE!

Strictly matched to `experiments/reverse_ablation_english.py`:
  - Same 32.8M `Titans-TTT-MLP` architecture (`d=512, L=8, H=8, d_ff=1136`), Layer-5 `CalcExpert` + `VMExpert`
  - Same seed (`42`), batch size (`16 x 512 = 8,192 tok/step`), LR (`5.0e-4`), steps (`800` = `6.55M` tokens)
  - Same Phase 1/2/3 boundaries (`50%` / `85%`) and exact same 32-prompt greedy + sampled generation suite!

Rungs:
  1. `V2a_fixes123_fineweb`     : Fixes #1+#2+#3 ON (`detach_router_input=True`, sparse `1/16` Calc/VM = `87.5%` English,
                                  domain-tagged `### Program Law:` micro-budget `<=3.1%` RSI, `gate_mode="long_stable"`),
                                  on the EXACT SAME FineWeb-Edu + Dolly 15k dataset & tokenizer as old `A0_full_unified`!
                                  -> Pure apples-to-apples test of Fixes #1-#3 vs old `A0` (`175.84 PPL`, `81.2%` greedy loops)!
  2. `V2b_all4_clean_textbook`  : Adds Fix #4 (`Cosmopedia-v2 + Simple English Wikipedia + Smol-SmolTalk`, `BPE-8192`)
                                  with ALL 4 fixes ON AND Step-0 `CalcExpert` + `VMExpert` + `Pretrain RSI` ALL ACTIVE!
                                  Evaluates on BOTH held-out SmolTalk prompts AND the exact same 32 Dolly-15k prompts,
                                  plus live autonomous CalcExpert (`Orig` + `ConvMath`), CodeVM (`OOD`), `Spurious/20`,
                                  and exact `784*306` / `sum(1..50)` live probes!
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

from data_utils.clean_textbook_data import prepare_clean_textbook_corpus
from data_utils.fineweb_dolly_data import CorpusBPETokenizer, prepare_fineweb_dolly
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import sample_conv_math_ood_suite
from data_utils.vm_code_data import sample_vm_ood_suite
from discovery.pretrain_rsi import PretrainRSIEngine
from experiments.reverse_ablation_english import FIXED_DOLLY_SHOWCASE, eval_generation_suite
from hip_kernels import has_native_gpu_kernels
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.train_flagship_30m_titans_ttt import eval_lm_split_safe, pack_rsi_pairs
from training.train_flagship_multi_expert import ZeroDropVMPacker, make_vm_nop_targets
from training.train_flagship_neural_alu import (
    ZeroDropNALUPacker,
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)
from training.train_frontier_pure_showdown import cosine_lr, sample_lm_batch


@torch.no_grad()
def eval_expert_health(model: FrontierPureRNN, tok: CorpusBPETokenizer, dev: torch.device) -> dict[str, Any]:
    """Quick stratified OOD check proving Step-0 detached + sparse Layer-5 experts actually work!"""
    model.eval()
    zft = eval_zero_false_alu_entries(model, tok, dev, n_stories=20)

    orig_mini = {k: v[:5] for k, v in sample_ood_eval_suite(seed=2026).items()}          # 40 tasks
    conv_mini = {k: v[:10] for k, v in sample_conv_math_ood_suite(seed=2028).items()}   # 30 tasks
    vm_mini = {k: v[:6] for k, v in sample_vm_ood_suite(seed=2029).items()}             # 30 tasks

    ev_orig = eval_nalu_suite_autonomous(model, tok, orig_mini, dev, max_new_tokens=48)
    ev_conv = eval_nalu_suite_autonomous(model, tok, conv_mini, dev, max_new_tokens=48)
    ev_vm = eval_nalu_suite_autonomous(model, tok, vm_mini, dev, max_new_tokens=40)

    orig_ok = sum(ev_orig[k]["n_ok"] for k in ev_orig)
    orig_tot = sum(ev_orig[k]["n_total"] for k in ev_orig)
    conv_ok = sum(ev_conv[k]["n_ok"] for k in ev_conv)
    conv_tot = sum(ev_conv[k]["n_total"] for k in ev_conv)
    vm_ok = sum(ev_vm[k]["n_ok"] for k in ev_vm)
    vm_tot = sum(ev_vm[k]["n_total"] for k in ev_vm)

    # Exact live probes (temperature=0.0 greedy)
    probes: dict[str, str] = {}
    for pname, prompt, max_t in (
        ("calc_784x306", "What is seven hundred eighty four times three hundred six? That would be", 24),
        ("vm_sum_1_50", "Code:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s\nOutput:", 16),
    ):
        pids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=dev)
        out = model.generate(pids, max_new_tokens=max_t, temperature=0.0, stop_on_eos=True)[0, pids.size(1) :].tolist()
        probes[pname] = tok.decode([i for i in out if i != tok.eos_id]).replace("\n", " ").strip()

    model.train()
    return {
        "spurious_execs_20": int(zft["spurious_alu_execs"]),
        "orig_mini_acc": round(100.0 * orig_ok / max(1, orig_tot), 1),
        "orig_mini_ok": f"{orig_ok}/{orig_tot}",
        "conv_mini_acc": round(100.0 * conv_ok / max(1, conv_tot), 1),
        "conv_mini_ok": f"{conv_ok}/{conv_tot}",
        "vm_mini_acc": round(100.0 * vm_ok / max(1, vm_tot), 1),
        "vm_mini_ok": f"{vm_ok}/{vm_tot}",
        "probes": probes,
    }


def run_v2_rung(
    name: str,
    desc: str,
    bundle: dict[str, Any],
    dolly_prompts: list[str],
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    seed: int,
    dev: torch.device,
) -> dict[str, Any]:
    print(f"\n{'='*82}\nRUNG: {name} | {desc}\n{'='*82}", flush=True)
    tok = bundle["tok"]
    tr_mm = bundle["tr_mm"]
    va_mm = bundle["va_mm"]
    dl_tr_mm = bundle["dl_tr_mm"]
    fw_va_mm = bundle["fw_va_mm"]
    dl_va_mm = bundle["dl_va_mm"]
    cpt = bundle["cpt"]
    native_prompts = bundle["prompts"]
    prose_lbl = bundle["prose_lbl"]
    chat_lbl = bundle["chat_lbl"]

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
        calc_expert_layer=5,
        vm_expert_layer=5,
        calc_digits=24,
        vm_max_cycles=2048,
        stable_gates=True,
        gate_mode="long_stable",
        detach_router_input=True,
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev).train()
    n_params = sum(p.numel() for p in model.parameters())
    vm_ex = model.blocks[5].vm_expert
    assert vm_ex is not None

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

    opt = torch.optim.AdamW(
        [
            {"params": bb_d, "weight_decay": 0.10, "lr_scale": 1.0},
            {"params": bb_nd, "weight_decay": 0.0, "lr_scale": 1.0},
            {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.15},
            {"params": exp_d, "weight_decay": 0.01, "lr_scale": 1.0},
            {"params": exp_nd, "weight_decay": 0.0, "lr_scale": 1.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )

    rng_lm = np.random.default_rng(seed + 1)
    rng_dl = np.random.default_rng(seed + 11)
    rng_calc = np.random.default_rng(seed + 2)
    rng_vm = np.random.default_rng(seed + 3)
    rng_rsi = np.random.default_rng(seed + 4)

    calc_packer = ZeroDropNALUPacker(tok, seq_len, rng_calc)
    vm_packer = ZeroDropVMPacker(tok, seq_len, rng_vm)
    rsi_tmp = Path(f"results_pure_frontier/.tmp_rsi_{name}.json")
    if rsi_tmp.exists():
        rsi_tmp.unlink(missing_ok=True)
    rsi_engine = PretrainRSIEngine(save_path=rsi_tmp)

    p1_end = int(0.50 * steps)
    p2_end = int(0.85 * steps)
    rsi_every = max(120, int(0.18 * steps))
    amp_dtype = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    toks_per_step = batch_size * seq_len

    eval_marks = sorted({steps // 4, steps // 2, (3 * steps) // 4, steps})
    history: list[dict[str, Any]] = []
    rsi_log: list[dict[str, Any]] = []
    t_start = t_last = time.perf_counter()
    lm_s = rt_s = 0.0
    cnt = toks_since = 0
    lm_toks_seen = 0
    rsi_toks_seen = 0

    for step in range(1, steps + 1):
        cur_lr = cosine_lr(step, steps, lr, warmup_frac=0.06, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        if step >= p1_end and ((step - p1_end) % rsi_every == 0):
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            r_out = rsi_engine.run_rsi_cycle(model, tok, vm_ex, dev, rng_rsi, n_conjectures=4, max_turns=3, difficulty=1)
            rsi_log.append({"step": step, **r_out})
            print(f"  [RSI @ step {step}] +{r_out['added']} verified laws (buf={r_out['buffer_size']})", flush=True)
            model.train()

        # V2 Fixes #1 + #2: Sparse 1/16 Calc + 1/16 VM (87.5% English in P1!) + <=3.1% domain-tagged micro-budget RSI!
        B = batch_size
        if step <= p1_end:
            phase = 1
            n_calc, n_vm, n_rsi = max(1, B // 16), max(1, B // 16), 0
            n_lm = B - n_calc - n_vm
            n_dl = 0
        elif step <= p2_end:
            phase = 2
            n_calc, n_vm = max(1, B // 16), max(1, B // 16)
            n_rsi = max(1, B // 16) if (step % 2 == 0) else 0
            n_lm = B - n_calc - n_vm - n_rsi
            n_dl = 0
        else:
            phase = 3
            n_calc, n_vm = max(2, B // 8), max(2, B // 8)
            n_rsi = max(1, B // 16) if (step % 2 == 0) else 0
            n_lm = B - n_calc - n_vm - n_rsi
            n_dl = max(1, n_lm // 2)

        lm_toks_seen += n_lm * seq_len
        rsi_toks_seen += n_rsi * seq_len

        if n_dl > 0:
            xfw, yfw = sample_lm_batch(tr_mm, n_lm - n_dl, seq_len, rng_lm, dev)
            xdl, ydl = sample_lm_batch(dl_tr_mm, n_dl, seq_len, rng_dl, dev)
            xl, yl = torch.cat([xfw, xdl], dim=0), torch.cat([yfw, ydl], dim=0)
        else:
            xl, yl = sample_lm_batch(tr_mm, n_lm, seq_len, rng_lm, dev)

        xc, yc, calc_act = calc_packer.sample_batch(n_calc, dev)
        xv, yv, vm_act = vm_packer.sample_batch(n_vm, dev)
        if n_rsi > 0:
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

        opt.zero_grad(set_to_none=True)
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
        rt_s += float(router_loss.item())
        cnt += 1
        toks_since += toks_per_step

        if step in eval_marks:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            tps = toks_since / max(1e-6, now - t_last)
            vl = eval_lm_split_safe(model, va_mm, seq_len, dev, n_batches=24, batch_size=16, seed=1234)
            vf = eval_lm_split_safe(model, fw_va_mm, seq_len, dev, n_batches=16, batch_size=16, seed=2345)
            vd = eval_lm_split_safe(model, dl_va_mm, seq_len, dev, n_batches=16, batch_size=16, seed=3456)
            vppl = round(math.exp(vl), 2)
            vbpc = round(vl / (math.log(2.0) * cpt), 4)
            row = {
                "step": step,
                "phase": phase,
                "lm_loss": round(lm_s / cnt, 4),
                "router_loss": round(rt_s / cnt, 4),
                "val_ppl": vppl,
                "val_bpc": vbpc,
                "prose_ppl": round(math.exp(vf), 2),
                "chat_ppl": round(math.exp(vd), 2),
                "tok_per_s": round(tps, 1),
            }
            print(
                f"  step {step:4d}/{steps} [P{phase}] ({(now-t_start)/60:4.1f}m) | "
                f"lm={row['lm_loss']:.3f} rt={row['router_loss']:.3f} | "
                f"val_PPL={vppl:.2f} BPC={vbpc:.4f} | {prose_lbl}={row['prose_ppl']:.2f} {chat_lbl}={row['chat_ppl']:.2f} | "
                f"{tps:,.0f} tok/s",
                flush=True,
            )
            history.append(row)
            lm_s = rt_s = 0.0
            cnt = toks_since = 0
            t_last = time.perf_counter()

    # Final Evaluation: PPL/BPC + 32-prompt Greedy & Sampled + Cross-Dolly Prompts + Live Layer-5 Experts!
    v512 = eval_lm_split_safe(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    v1024 = eval_lm_split_safe(model, va_mm, 1024, dev, n_batches=16, batch_size=8, seed=5002)
    final_prose = round(math.exp(eval_lm_split_safe(model, fw_va_mm, 512, dev, n_batches=24, batch_size=16, seed=5004)), 2)
    final_chat = round(math.exp(eval_lm_split_safe(model, dl_va_mm, 512, dev, n_batches=24, batch_size=16, seed=5005)), 2)

    gen_native = eval_generation_suite(model, tok, native_prompts, FIXED_DOLLY_SHOWCASE, dev, max_new_tokens=96)
    gen_dolly_cross = None
    if bundle["corpus_key"] != "fineweb_dolly":
        gen_dolly_cross = eval_generation_suite(model, tok, dolly_prompts, FIXED_DOLLY_SHOWCASE, dev, max_new_tokens=96)

    experts = eval_expert_health(model, tok, dev)
    wall_min = round((time.perf_counter() - t_start) / 60.0, 2)

    res: dict[str, Any] = {
        "name": name,
        "desc": desc,
        "corpus": bundle["corpus_name"],
        "gate_mode": "long_stable",
        "detach_router_input": True,
        "params": n_params,
        "steps": steps,
        "total_tokens": steps * toks_per_step,
        "lm_tokens_seen": lm_toks_seen,
        "lm_share_pct": round(100.0 * lm_toks_seen / (steps * toks_per_step), 1),
        "rsi_share_pct": round(100.0 * rsi_toks_seen / (steps * toks_per_step), 2),
        "wall_min": wall_min,
        "val_ppl_512": round(math.exp(v512), 2),
        "val_bpc_512": round(v512 / (math.log(2.0) * cpt), 4),
        "val_ppl_1024": round(math.exp(v1024), 2),
        "prose_ppl": final_prose,
        "chat_ppl": final_chat,
        "generation": gen_native,
        "generation_on_dolly32": gen_dolly_cross,
        "experts": experts,
        "rsi_laws_discovered": int(rsi_engine.stats.get("unique_laws", 0)),
        "rsi_log": rsi_log,
        "history": history,
    }
    print(
        f"  ==> [{name}] PPL512={res['val_ppl_512']:.2f} (2x={res['val_ppl_1024']:.2f}, BPC={res['val_bpc_512']:.4f}) | "
        f"{prose_lbl}={final_prose:.2f} {chat_lbl}={final_chat:.2f} | "
        f"GrLoop={gen_native['greedy']['doom_loop_rate']:.1f}% (u4={gen_native['greedy']['unique_4gram']:.1f}%, eos={gen_native['greedy']['eos_stop_rate']:.1f}%) | "
        f"SmLoop={gen_native['sampled']['doom_loop_rate']:.1f}%",
        flush=True,
    )
    if gen_dolly_cross is not None:
        print(
            f"      [Cross-Eval on exact same 32 Dolly prompts] "
            f"GrLoop={gen_dolly_cross['greedy']['doom_loop_rate']:.1f}% (u4={gen_dolly_cross['greedy']['unique_4gram']:.1f}%, eos={gen_dolly_cross['greedy']['eos_stop_rate']:.1f}%) | "
            f"SmLoop={gen_dolly_cross['sampled']['doom_loop_rate']:.1f}%",
            flush=True,
        )
    print(
        f"      [Layer-5 Experts] OrigMini={experts['orig_mini_acc']:.1f}% ({experts['orig_mini_ok']}) | "
        f"ConvMini={experts['conv_mini_acc']:.1f}% ({experts['conv_mini_ok']}) | "
        f"VMMini={experts['vm_mini_acc']:.1f}% ({experts['vm_mini_ok']}) | "
        f"Spurious={experts['spurious_execs_20']}/20 | RSI={res['rsi_laws_discovered']} laws | {wall_min:.1f}m",
        flush=True,
    )
    print(
        f"      [Probes] 784*306 -> {experts['probes']['calc_784x306']!r} | "
        f"sum(1..50) -> {experts['probes']['vm_sum_1_50']!r}",
        flush=True,
    )
    for sc in gen_native["showcase"][:2]:
        print(f"      [Greedy]  {sc['prompt'][:48]} -> {sc['greedy'][:130]}", flush=True)
        print(f"      [Sampled] {sc['prompt'][:48]} -> {sc['sampled'][:130]}", flush=True)

    if rsi_tmp.exists():
        rsi_tmp.unlink(missing_ok=True)
    del model, opt, calc_packer, vm_packer, rsi_engine
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800, help="Matched steps per rung (800 x 8192 = 6.55M tok).")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scale-mb", type=float, default=180.0)
    ap.add_argument("--out", type=str, default="results_pure_frontier/verify_pretrain_v2.json")
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} | VRAM={props.total_memory/(1024**3):.2f} GB | BF16={torch.cuda.is_bf16_supported()}", flush=True)
        has_native_gpu_kernels()

    # Load FineWeb-Edu + Dolly 15k (exact same dataset as reverse_ablation_english.py)
    tok_fw, tr_fw, va_fw, dmeta_fw = prepare_fineweb_dolly(out_dir=Path("results_gpu"), vocab_size=8192)
    dolly_eval_recs = json.loads(Path("data/fineweb_dolly/dolly_valid_prompts.json").read_text(encoding="utf-8"))[:32]
    dolly_prompts = [r["prompt"] for r in dolly_eval_recs]
    fw_bundle = {
        "corpus_key": "fineweb_dolly",
        "corpus_name": "fineweb_edu+dolly_8192",
        "prose_lbl": "FW",
        "chat_lbl": "Dolly",
        "tok": tok_fw,
        "tr_mm": tr_fw,
        "va_mm": va_fw,
        "dl_tr_mm": dmeta_fw["dolly_train_mm"],
        "fw_va_mm": dmeta_fw["fineweb_valid_mm"],
        "dl_va_mm": dmeta_fw["dolly_valid_mm"],
        "cpt": float(dmeta_fw["chars_per_tok"]),
        "prompts": dolly_prompts,
    }

    # Load Clean Textbook + SimpleWiki + Smol-SmolTalk (Fix #4)
    tok_ct, tr_ct, va_ct, dmeta_ct = prepare_clean_textbook_corpus(
        out_dir=Path("results_gpu"), vocab_size=8192, scale_mb=args.scale_mb
    )
    smol_eval_recs = json.loads(Path(dmeta_ct["dolly_valid_prompts_path"]).read_text(encoding="utf-8"))[:32]
    ct_bundle = {
        "corpus_key": "clean_textbook",
        "corpus_name": "cosmopedia_v2+simplewiki+smoltalk_8192",
        "prose_lbl": "Prose",
        "chat_lbl": "SmolTalk",
        "tok": tok_ct,
        "tr_mm": tr_ct,
        "va_mm": va_ct,
        "dl_tr_mm": dmeta_ct["dolly_train_mm"],
        "fw_va_mm": dmeta_ct["fineweb_valid_mm"],
        "dl_va_mm": dmeta_ct["dolly_valid_mm"],
        "cpt": float(dmeta_ct["chars_per_tok"]),
        "prompts": [r["prompt"] for r in smol_eval_recs],
    }
    print(f"Loaded both corpora | FW+Dolly cpt={fw_bundle['cpt']:.2f} | CleanTextbook cpt={ct_bundle['cpt']:.2f}", flush=True)

    rungs = [
        (
            "V2a_fixes123_fineweb",
            "Fixes #1+#2+#3 (DetachRouter + 1/16 Experts + <=3.1% Tagged RSI + long_stable) on SAME FineWeb/Dolly!",
            fw_bundle,
        ),
        (
            "V2b_all4_clean_textbook",
            "ALL 4 Fixes (+ Cosmopedia-v2 + SimpleWiki + SmolTalk) with Step-0 Experts + Pretrain RSI ACTIVE!",
            ct_bundle,
        ),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for name, desc, bundle in rungs:
        res = run_v2_rung(
            name=name, desc=desc, bundle=bundle, dolly_prompts=dolly_prompts,
            steps=args.steps, batch_size=args.batch_size, seq_len=args.seq_len,
            lr=args.lr, seed=args.seed, dev=dev,
        )
        results.append(res)
        out_path.write_text(json.dumps({"steps": args.steps, "lr": args.lr, "rungs": results}, indent=2), encoding="utf-8")

    # Side-by-side summary vs cached reverse_ablation_english.json
    prev_path = Path("results_pure_frontier/reverse_ablation_english.json")
    prev_rungs = json.loads(prev_path.read_text(encoding="utf-8"))["rungs"] if prev_path.exists() else []
    print("\n" + "=" * 112)
    print(f"PRETRAINING V2 VERIFICATION COMPLETE — {args.steps} MATCHED STEPS ({args.steps*args.batch_size*args.seq_len/1e6:.2f}M tok/rung)")
    print("=" * 112)
    print(f"{'Rung':25s} | {'PPL512':>7s} | {'2xPPL':>7s} | {'BPC':>6s} | {'GrLoop':>7s} | {'SmLoop':>7s} | {'GrU4':>6s} | {'EOS%':>6s} | {'Experts':>22s}")
    print("-" * 112)
    for r in prev_rungs:
        ex_lbl = "ON (old)" if r["use_experts"] else "OFF (PureLM)"
        print(
            f"{r['name']:25s} | {r['val_ppl_512']:7.2f} | {r['val_ppl_1024']:7.2f} | {r['val_bpc_512']:6.4f} | "
            f"{r['generation']['greedy']['doom_loop_rate']:6.1f}% | {r['generation']['sampled']['doom_loop_rate']:6.1f}% | "
            f"{r['generation']['greedy']['unique_4gram']:5.1f}% | {r['generation']['greedy']['eos_stop_rate']:5.1f}% | {ex_lbl:>22s}"
        )
    print("-" * 112)
    for r in results:
        ex = r["experts"]
        ex_lbl = f"O{ex['orig_mini_acc']:.0f}/C{ex['conv_mini_acc']:.0f}/V{ex['vm_mini_acc']:.0f}/S{ex['spurious_execs_20']}"
        print(
            f"{r['name']:25s} | {r['val_ppl_512']:7.2f} | {r['val_ppl_1024']:7.2f} | {r['val_bpc_512']:6.4f} | "
            f"{r['generation']['greedy']['doom_loop_rate']:6.1f}% | {r['generation']['sampled']['doom_loop_rate']:6.1f}% | "
            f"{r['generation']['greedy']['unique_4gram']:5.1f}% | {r['generation']['greedy']['eos_stop_rate']:5.1f}% | {ex_lbl:>22s}"
        )
    print(f"\nSaved V2 verification report -> {out_path}")


if __name__ == "__main__":
    main()
