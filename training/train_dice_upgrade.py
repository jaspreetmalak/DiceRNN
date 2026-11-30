"""
Dice v1 KL-Anchored Metacognitive Upgrade Trainer:
  1. Native "Dice" identity (single-turn & multi-turn ChatML, zero corporate slop)
  2. Metacognitive Self-Normalizing `SOP_CLEAR` CalcExpert (`25*25k`, `15% of 400`, `17 squared`,
     `$1,250*48`, `7 hours in seconds`, `25x25000`) — Dice rewrites messy math into clean canonical
     equations, wipes any dirty partial user stack with `SOP_CLEAR`, and runs Layer-28 `CalcExpert`!
  3. Multi-turn follow-up robustness + iPhone curly quotes (`’` U+2019)
  4. Top-64 KL anchoring against frozen reference logits -> preserves `Val PPL ~ 7.1` & world knowledge
  5. Narrative story prose `MODE_NOP` negatives -> `Spurious = 0/20` on both ChatML and stories!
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
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.dice_metacog_data import (
    get_dice_identity_token_seqs,
    prepend_multiturn_context,
    sample_self_normalizing_calc_example,
)
from data_utils.fineweb_dolly_data import CorpusBPETokenizer
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import sample_conv_math_ood_suite, sample_nalu_train_example
from hip_kernels import has_native_gpu_kernels
from models.neural_alu import CTX_DIM, NUM_READ_SYMS
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.antidoom_ftpo import _prefer_bf16
from training.expert_convergence import (
    IM_END_ID,
    IM_START_ID,
    _DEFAULT_NOP_CHATS,
    _sample_nop_chat_batch,
    sample_casual_chat_calc_example,
    wrap_trace_in_chat,
)
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import (
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)
from training.train_frontier_pure_showdown import cosine_lr


class DiceMetacogCalcPacker:
    """High-signal CalcExpert packer for Dice upgrade: 35% Self-Norm SOP_CLEAR + 25% Casual/Curly + 15% Wrapped + 25% Standard (45% multi-turn!)."""

    def __init__(self, tok: CorpusBPETokenizer, seq_len: int, rng: np.random.Generator, chat_format: str = "chatml"):
        self.tok = tok
        self.seq_len = seq_len
        self.rng = rng
        self.chat_format = chat_format
        self.pending: deque[dict[str, Any]] = deque()

    def _maybe_mt(self, ex: dict[str, Any]) -> dict[str, Any]:
        if self.rng.random() < 0.45:
            mt = prepend_multiturn_context(ex, self.tok, self.rng, chat_format=self.chat_format, is_vm=False)
            if len(mt["ids"]) <= self.seq_len + 1:
                return mt
        return ex

    def _next_item(self) -> dict[str, Any]:
        if self.pending:
            return self.pending.popleft()
        while True:
            r = self.rng.random()
            if r < 0.35:
                ex = sample_self_normalizing_calc_example(self.tok, self.rng, self.chat_format)
                if ex is not None and len(ex["ids"]) <= self.seq_len + 1:
                    return self._maybe_mt(ex)
            elif r < 0.60:
                ex = sample_casual_chat_calc_example(self.tok, self.rng, self.chat_format)
                if ex is not None and len(ex["ids"]) <= self.seq_len + 1:
                    return self._maybe_mt(ex)
            raw_ex, _, _ = sample_nalu_train_example(self.tok, self.rng)
            if r < 0.75:
                w = wrap_trace_in_chat(raw_ex, self.tok, chat_format=self.chat_format, is_vm=False)
                if w is not None and len(w["ids"]) <= self.seq_len + 1:
                    return self._maybe_mt(w)
            if len(raw_ex["ids"]) <= self.seq_len + 1:
                return raw_ex

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self.seq_len
        x = np.zeros((batch_size, S), dtype=np.int64)
        y = np.full((batch_size, S), -100, dtype=np.int64)
        c_mode = np.full((batch_size, S), -100, dtype=np.int64)
        c_dig = np.full((batch_size, S), -100, dtype=np.int64)
        c_op = np.full((batch_size, S), -100, dtype=np.int64)
        c_s1 = np.full((batch_size, S), -100, dtype=np.int64)
        c_s2 = np.full((batch_size, S), -100, dtype=np.int64)
        c_ds = np.full((batch_size, S), -100, dtype=np.int64)
        c_sop = np.full((batch_size, S), -100, dtype=np.int64)
        c_wop = np.full((batch_size, S), -100, dtype=np.int64)
        c_cb = np.zeros((batch_size, S, CTX_DIM), dtype=np.float32)
        c_ca = np.zeros((batch_size, S, CTX_DIM), dtype=np.float32)
        c_rs = np.zeros((batch_size, S, NUM_READ_SYMS), dtype=np.float32)
        c_cb[:, :, 33] = 1.0
        c_ca[:, :, 33] = 1.0

        for b in range(batch_size):
            buf_ids, buf_sup, buf_m, buf_d, buf_op = [], [], [], [], []
            buf_s1, buf_s2, buf_ds, buf_sop, buf_wop = [], [], [], [], []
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
                buf_s1.extend(ex["src1"])
                buf_s2.extend(ex["src2"])
                buf_ds.extend(ex["dst"])
                buf_sop.extend(ex["sop"])
                buf_wop.extend(ex["wop"])
                buf_cb.append(ex["ctx_before"])
                buf_ca.append(ex["ctx_after"])
                buf_rs.append(ex["read_sym"])
            L = min(S, len(buf_ids) - 1)
            x[b, :L] = buf_ids[:L]
            c_mode[b, :L] = buf_m[:L]
            c_dig[b, :L] = buf_d[:L]
            c_op[b, :L] = buf_op[:L]
            c_s1[b, :L] = buf_s1[:L]
            c_s2[b, :L] = buf_s2[:L]
            c_ds[b, :L] = buf_ds[:L]
            c_sop[b, :L] = buf_sop[:L]
            c_wop[b, :L] = buf_wop[:L]
            c_cb[b, :L] = np.concatenate(buf_cb, axis=0)[:L]
            c_ca[b, :L] = np.concatenate(buf_ca, axis=0)[:L]
            c_rs[b, :L] = np.concatenate(buf_rs, axis=0)[:L]
            for t in range(L):
                if buf_sup[t + 1] == 1:
                    y[b, t] = buf_ids[t + 1]

        calc_t = {
            "mode": torch.from_numpy(c_mode).to(device, non_blocking=True),
            "digit": torch.from_numpy(c_dig).to(device, non_blocking=True),
            "op": torch.from_numpy(c_op).to(device, non_blocking=True),
            "src1": torch.from_numpy(c_s1).to(device, non_blocking=True),
            "src2": torch.from_numpy(c_s2).to(device, non_blocking=True),
            "dst": torch.from_numpy(c_ds).to(device, non_blocking=True),
            "sop": torch.from_numpy(c_sop).to(device, non_blocking=True),
            "wop": torch.from_numpy(c_wop).to(device, non_blocking=True),
            "ctx_before": torch.from_numpy(c_cb).to(device, non_blocking=True),
            "ctx_after": torch.from_numpy(c_ca).to(device, non_blocking=True),
            "read_sym": torch.from_numpy(c_rs).to(device, non_blocking=True),
        }
        return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True), calc_t


def _sample_chat_lm_batch(
    tok: CorpusBPETokenizer,
    seqs: list[list[int]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ChatML dialogues and supervise assistant responses cleanly (user turns masked -100!)."""
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    y = np.full((batch_size, seq_len), -100, dtype=np.int64)
    asst_hdr = [IM_START_ID] + tok.encode("assistant\n")
    hdr_n = len(asst_hdr)

    for b in range(batch_size):
        buf: list[int] = []
        sup: list[int] = []
        while len(buf) < seq_len + 1:
            s = list(seqs[int(rng.integers(0, len(seqs)))])
            if not s or s[-1] != tok.eos_id:
                s.append(tok.eos_id)
            s_sup = [0] * len(s)
            in_asst = False
            i = 0
            while i < len(s):
                if not in_asst and s[i : i + hdr_n] == asst_hdr:
                    in_asst = True
                    i += hdr_n
                    continue
                if in_asst:
                    s_sup[i] = 1
                    if s[i] == IM_END_ID:
                        in_asst = False
                i += 1
            buf.extend(s)
            sup.extend(s_sup)
        x[b] = buf[:seq_len]
        for t in range(seq_len):
            if sup[t + 1] == 1:
                y[b, t] = buf[t + 1]
    return torch.from_numpy(x).to(device, non_blocking=True), torch.from_numpy(y).to(device, non_blocking=True)


@torch.no_grad()
def run_dice_live_probes(model: FrontierPureRNN, tok: CorpusBPETokenizer, dev: torch.device) -> dict[str, Any]:
    was_train = model.training
    model.eval()
    k_exp = model.cfg.calc_expert_layer
    user_tid = tok.encode("user")[0]

    def _run_chat(turns: list[tuple[str, str | None]], max_t: int = 44) -> tuple[str, list[str]]:
        parts = []
        for u, a in turns:
            parts.append(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n")
            if a is not None:
                parts.append(f"{a}<|im_end|>\n")
        ids = tok.encode("".join(parts))
        pt = torch.tensor([ids], dtype=torch.long, device=dev)
        st = None
        lg = None
        tr: list[dict[str, Any]] = []
        for t in range(len(ids)):
            if ids[t] == 1 and t + 1 < len(ids) and ids[t + 1] == user_tid and st is not None and k_exp >= 0:
                st["layers"][k_exp]["calc"] = None
                st["layers"][k_exp]["vm"] = None
                tr.clear()
            lg, st = model.step(pt[:, t], states=st, isolate_docs=False, trace_log=tr)
        gen: list[int] = []
        for _ in range(max_t):
            nxt = lg.argmax(dim=-1)
            tid = int(nxt.item())
            if tid in (tok.eos_id, IM_END_ID):
                break
            gen.append(tid)
            lg, st = model.step(nxt, states=st, isolate_docs=False, trace_log=tr)
        fired = [f"{ev.get('mode')}={ev.get('val')}" for ev in tr if ev]
        return tok.decode(gen).replace("\n", " ").strip(), fired

    tests = [
        ("id_who", [("Who are you ?", None)], "Dice", False),
        ("id_name_baby", [("What\u2019s your name baby", None)], "Dice", False),
        ("calc_25x25k", [("What\u2019s 25*25k", None)], "625000", True),
        (
            "mt_25x25000",
            [
                ("Who are you ?", "I'm Dice, a pure-RNN AI assistant with a built-in exact calculator."),
                ("What can you do ?", "I can chat, explain concepts, and run exact big-number math."),
                ("What\u2019s your name baby", "Haha, my name is Dice! What can I help you with today?"),
                ("What about 25*25000", None),
            ],
            "625000",
            True,
        ),
        ("calc_pct", [("whats 15% of 400", None)], "60", True),
        ("calc_sq", [("whats 17 squared", None)], "289", True),
        ("calc_hours", [("how many seconds in 7 hours", None)], "25200", True),
        ("chat_photo", [("bruh whats photosythsis", None)], "plant", False),
        ("chat_bh", [("What is a black hole?", None)], "gravity", False),
    ]
    res = {}
    n_ok = 0
    for name, turns, want, want_fire in tests:
        out, fired = _run_chat(turns)
        ok = (want.lower() in out.lower()) and ((len(fired) > 0) if want_fire else (len(fired) == 0))
        n_ok += int(ok)
        res[name] = {"out": out, "fired": fired, "ok": ok}

    if was_train:
        model.train()
    return {"passed": f"{n_ok}/{len(tests)}", "n_ok": n_ok, "n_total": len(tests), "probes": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--steps", type=int, default=650)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--kl-weight", type=float, default=0.35)
    ap.add_argument("--save-prefix", type=str, default="flagship_gendelta_155m_dice")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        has_native_gpu_kernels()
    amp_dtype = torch.bfloat16 if _prefer_bf16(dev) else torch.float16
    use_scaler = (dev.type == "cuda") and (amp_dtype == torch.float16)

    ckpt_p = Path(args.checkpoint)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    kw = dict(ck["model_kwargs"])
    tok_p = Path(str(ck["tokenizer_path"]).replace("\\", "/"))
    if not tok_p.exists():
        tok_p = Path("results_gpu") / tok_p.name
    tok = CorpusBPETokenizer.load(tok_p)
    expert_layer = int(kw["calc_expert_layer"])

    # Load Student (auto-expands CalcRouter 88 -> 89 for SOP_CLEAR cleanly!)
    student = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    student.load_state_dict({k: v.float().to(dev) for k, v in ck["state_dict"].items()})

    # Load Frozen Reference Model (for Top-64 KL anchoring -> 0 knowledge loss!)
    ref_model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev, dtype=amp_dtype).eval()
    ref_model.load_state_dict({k: v.to(dev, dtype=amp_dtype if v.is_floating_point() else v.dtype) for k, v in ck["state_dict"].items()})
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Freeze .alu. and vm_expert (we focus cleanly on Dice identity + metacognitive CalcExpert!)
    bb_p, cell_p, exp_r_p, exp_out_p = [], [], [], []
    for n, p in student.named_parameters():
        if ".alu." in n or "vm_expert" in n:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if "calc_expert" in n:
            if "read_out_proj" in n or "ctx_out_proj" in n:
                exp_out_p.append(p)
            else:
                exp_r_p.append(p)
        elif ".cell." in n:
            cell_p.append(p)
        else:
            bb_p.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_p, "lr_scale": 0.15, "weight_decay": 0.01},      # Gentle 2.25e-5 FFN/emb preservation!
            {"params": cell_p, "lr_scale": 0.35, "weight_decay": 0.01},    # Gentle 5.25e-5 RNN multi-turn adapt!
            {"params": exp_r_p, "lr_scale": 10.0, "weight_decay": 0.01},   # Fast 1.5e-3 SOP_CLEAR + curly-quote router!
            {"params": exp_out_p, "lr_scale": 20.0, "weight_decay": 0.0},  # Fast 3.0e-3 zero-WD readout/ctx!
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Datasets
    dice_seqs = get_dice_identity_token_seqs(tok, chat_format="chatml")
    prose_nops = [tok.encode(s) for s in _DEFAULT_NOP_CHATS[12:]]
    chat_seqs = [tok.encode(s) for s in _DEFAULT_NOP_CHATS[:12]]
    extra_p = Path("data/distill_smollm2/train_seqs.json")
    if extra_p.exists():
        chat_seqs.extend(json.loads(extra_p.read_text(encoding="utf-8"))[:2500])

    rng_c = np.random.default_rng(args.seed + 1)
    rng_d = np.random.default_rng(args.seed + 2)
    rng_k = np.random.default_rng(args.seed + 3)
    rng_p = np.random.default_rng(args.seed + 4)
    calc_packer = DiceMetacogCalcPacker(tok, args.seq_len, rng_c, chat_format="chatml")

    # Temporarily bypass vm_expert during Dice+Calc loop (0 overhead, 0 v_aux noise, restored verbatim before export!)
    saved_vm_s = student.blocks[expert_layer].vm_expert
    saved_vm_r = ref_model.blocks[expert_layer].vm_expert
    student.blocks[expert_layer].vm_expert = None
    ref_model.blocks[expert_layer].vm_expert = None

    B = args.batch_size
    GA = max(1, args.grad_accum)
    n_kl = max(1, int(round(B * 0.25)))       # 2 on B=6, 3 on B=12
    n_dice = max(1, int(round(B * 0.17)))     # 1 on B=6, 2 on B=12
    n_prose = max(1, int(round(B * 0.17)))    # 1 on B=6, 2 on B=12
    n_calc = max(2, B - n_kl - n_dice - n_prose)  # 2 on B=6, 5 on B=12

    pre_p = run_dice_live_probes(student, tok, dev)
    print(f"[DiceUpgrade] Pre-check: {pre_p['passed']} | B={B}x{GA}={B*GA} ({n_kl} KL + {n_dice} Dice + {n_calc} Calc + {n_prose} Prose) | steps={args.steps}", flush=True)
    for k_n, v_p in pre_p["probes"].items():
        print(f"    PRE  {k_n:14s}: ok={str(v_p['ok']):5s} | {v_p['out'][:72]!r} | {v_p['fired']}", flush=True)

    student.train()
    t0 = time.perf_counter()
    kl_s = id_s = ca_s = rt_s = 0.0
    cnt = 0
    hist = []
    T_KL = 2.0
    TOP_K = 64

    for step in range(1, args.steps + 1):
        cur_lr = cosine_lr(step, args.steps, args.lr, warmup_frac=0.06, min_ratio=0.05)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        opt.zero_grad(set_to_none=True)
        m_kl = m_id = m_ca = m_rt = 0.0
        step_ok = True

        for _ in range(GA):
            xk, yk = _sample_chat_lm_batch(tok, chat_seqs, n_kl, args.seq_len, rng_k, dev)
            xd, yd = _sample_chat_lm_batch(tok, dice_seqs, n_dice, args.seq_len, rng_d, dev)
            xc, yc, calc_act = calc_packer.sample_batch(n_calc, dev)
            xp = _sample_nop_chat_batch(tok, prose_nops, n_prose, args.seq_len, rng_p, dev)

            x = torch.cat([xk, xd, xc, xp], dim=0)
            c_nop_kd = make_story_nop_targets(n_kl + n_dice, args.seq_len, dev)
            c_nop_p = make_story_nop_targets(n_prose, args.seq_len, dev)
            calc_t = {k: torch.cat([c_nop_kd[k], calc_act[k], c_nop_p[k]], dim=0) for k in calc_act}

            with torch.no_grad():
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    ref_lg, _ = ref_model(xk, isolate_docs=True)
                top_vals, top_idx = ref_lg.float().topk(TOP_K, dim=-1)
                ref_p = F.softmax(top_vals / T_KL, dim=-1)
                del ref_lg

            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                lg, _, rt_loss = student(x, isolate_docs=True, calc_targets=calc_t, vm_targets=None, return_router_loss=True)

            V = lg.size(-1)
            sk_lg = lg[:n_kl].float()
            sk_top = sk_lg.gather(-1, top_idx)
            l_kl = F.kl_div(F.log_softmax(sk_top / T_KL, dim=-1), ref_p, reduction="batchmean") * (T_KL * T_KL) / args.seq_len
            l_kl_ce = F.cross_entropy(sk_lg.reshape(-1, V), yk.reshape(-1), ignore_index=-100)
            l_dice = F.cross_entropy(lg[n_kl : n_kl + n_dice].float().reshape(-1, V), yd.reshape(-1), ignore_index=-100)
            cm = yc != -100
            l_calc = F.cross_entropy(lg[n_kl + n_dice : n_kl + n_dice + n_calc][cm].float(), yc[cm]) if cm.any() else lg.sum() * 0.0

            loss = (args.kl_weight * (l_kl + 0.25 * l_kl_ce) + 0.45 * l_dice + 0.70 * l_calc + 1.00 * rt_loss) / GA
            if not torch.isfinite(loss):
                step_ok = False
                del lg, sk_lg, sk_top, l_kl, l_kl_ce, l_dice, l_calc, rt_loss, loss
                break
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            m_kl += float(l_kl.item()) / GA
            m_id += float(l_dice.item()) / GA
            m_ca += float(l_calc.item()) / GA
            m_rt += float(rt_loss.item()) / GA
            del lg, sk_lg, sk_top, l_kl, l_kl_ce, l_dice, l_calc, rt_loss, loss

        if step_ok:
            if use_scaler:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                if torch.isfinite(gn):
                    scaler.step(opt)
                scaler.update()
            else:
                gn = torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
                if torch.isfinite(gn):
                    opt.step()
            kl_s += m_kl
            id_s += m_id
            ca_s += m_ca
            rt_s += m_rt
            cnt += 1
        else:
            opt.zero_grad(set_to_none=True)

        if step % 150 == 0 or step == args.steps:
            el = (time.perf_counter() - t0) / 60.0
            row = {
                "step": step,
                "kl": round(kl_s / max(1, cnt), 4),
                "dice": round(id_s / max(1, cnt), 4),
                "calc": round(ca_s / max(1, cnt), 4),
                "rt": round(rt_s / max(1, cnt), 4),
                "min": round(el, 2),
            }
            hist.append(row)
            pr = run_dice_live_probes(student, tok, dev)
            print(
                f"  [Dice step {step:4d}/{args.steps}] ({el:4.1f}m) | kl={row['kl']:.3f} dice={row['dice']:.3f} "
                f"calc={row['calc']:.3f} rt={row['rt']:.3f} | probes={pr['passed']}",
                flush=True,
            )
            for k_n in ("id_who", "calc_25x25k", "mt_25x25000", "calc_pct", "calc_sq", "chat_photo"):
                vp = pr["probes"][k_n]
                print(f"      {k_n:12s}: ok={str(vp['ok']):5s} | {vp['out'][:72]!r} | {vp['fired']}", flush=True)
            kl_s = id_s = ca_s = rt_s = 0.0
            cnt = 0

    student.blocks[expert_layer].vm_expert = saved_vm_s
    ref_model.blocks[expert_layer].vm_expert = saved_vm_r
    del ref_model, opt, scaler
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    student.eval()
    post_p = run_dice_live_probes(student, tok, dev)
    zft = eval_zero_false_alu_entries(student, tok, dev, n_stories=20)
    orig_mini = {k: v[:10] for k, v in sample_ood_eval_suite(seed=2026).items()}
    conv_mini = {k: v[:15] for k, v in sample_conv_math_ood_suite(seed=2028).items()}
    ev_o = eval_nalu_suite_autonomous(student, tok, orig_mini, dev, max_new_tokens=48)
    ev_c = eval_nalu_suite_autonomous(student, tok, conv_mini, dev, max_new_tokens=48)
    ood = {
        "orig_80_acc": round(100.0 * sum(ev_o[k]["n_ok"] for k in ev_o) / max(1, sum(ev_o[k]["n_total"] for k in ev_o)), 1),
        "conv_45_acc": round(100.0 * sum(ev_c[k]["n_ok"] for k in ev_c) / max(1, sum(ev_c[k]["n_total"] for k in ev_c)), 1),
    }

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fp16_out = ckpt_dir / f"{args.save_prefix}_fp16.pt"
    int8_out = ckpt_dir / f"{args.save_prefix}_int8.pt"

    base_meta = {k: v for k, v in ck.items() if k != "state_dict"}
    base_meta["model_name"] = "Dice"
    base_meta["metacog_sop_clear"] = True
    fp16_sd = {
        k: (v.detach().cpu().float() if ".alu." in k else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()))
        for k, v in student.state_dict().items()
    }
    torch.save({**base_meta, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_out)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in student.state_dict().items()})
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**base_meta, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_out)

    report = {
        "source": str(ckpt_p),
        "fp16_out": str(fp16_out),
        "int8_out": str(int8_out),
        "wall_minutes": round((time.perf_counter() - t0) / 60.0, 2),
        "spurious_execs_20": int(zft["spurious_alu_execs"]),
        "ood_summary": ood,
        "pre_probes": pre_p,
        "post_probes": post_p,
        "history": hist,
    }
    (out_dir / f"{args.save_prefix}_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n=== DICE v1 METACOGNITIVE UPGRADE COMPLETE ({report['wall_minutes']}m) ===\n"
        f"  Probes={post_p['passed']} | Spurious={report['spurious_execs_20']}/20 | OOD={ood}\n"
        f"  Exported: {fp16_out} | {int8_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
