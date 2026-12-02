"""
Train our Frontier-Clean 30.45M Pure Dense `Titans-TTT-MLP` + Layer-5 MoE `CalcExpert` (V4)
(DeepSeek-V3 style: Shared SwiGLU FFN + Routed Weight-Space 24-Digit `Base10LinearALU` inside Block 5,
followed by Layers 6..7 for fluent conversational mid-sentence & multi-readout English responses!).

ZERO attention layers, ZERO KV cache, ZERO external tools, ZERO `x_emb` side-channels, ZERO tailpiece hacks!

Evaluates 100% autonomously via `model.step()` across ALL 840 Zero-Shot Tests:
  - Original 320 (`Orig320`)
  - V8 OOD-Hard 120 (`Hard120`)
  - WholeMath-150 OOD (`WM150`)
  - WordedMath-OOD 150 (`WordOOD150`)
  - ConvMath-OOD 100 (`ConvOOD100` — free-form conversational replies, unseen prefixes, Pool-B sentences!)
  + TinyStories Val PPL (`T=512` & `4x T=2048`) + 20-story Zero-False-ALU-Exec check!

Exports:
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_calcexpert_fp16.pt
  - results_pure_frontier/checkpoints/flagship_titans_ttt_30m_calcexpert_int8.pt
  - results_pure_frontier/flagship_30m_neural_alu_metrics.json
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
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from models.calc_alu import answers_equal
from training.debug_boundaries_v8 import sample_hard_ood_suite
from data_utils.math_calc_data import sample_whole_math_ood_suite
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import (
    sample_conv_math_ood_suite,
    sample_nalu_train_example,
    sample_worded_math_ood_suite,
    verify_nalu_data,
)
from models.neural_alu import CTX_DIM, MODE_NOP, NUM_READ_SYMS
from models.pure_rnn import sample_logits
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from data_utils.fineweb_dolly_data import CorpusBPETokenizer, prepare_fineweb_dolly
from data_utils.tinystories_data import StoryBPETokenizer
from training.train_frontier_pure_showdown import cosine_lr, eval_lm_split, sample_lm_batch


# ---------------------------------------------------------------------------
# 1. Zero-Drop Packed Micro-Op Sequence Batcher
# ---------------------------------------------------------------------------

class ZeroDropNALUPacker:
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
            ex, _, _ = sample_nalu_train_example(self.tok, self.rng)
            if len(ex["ids"]) <= self.seq_len + 1:
                return ex
            self.total_dropped += 1

    def sample_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        S = self.seq_len
        x = np.full((batch_size, S), self.tok.eos_id, dtype=np.int64)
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
            buf_ids: list[int] = []
            buf_sup: list[int] = []
            buf_m: list[int] = []
            buf_d: list[int] = []
            buf_op: list[int] = []
            buf_s1: list[int] = []
            buf_s2: list[int] = []
            buf_ds: list[int] = []
            buf_sop: list[int] = []
            buf_wop: list[int] = []
            buf_cb: list[np.ndarray] = []
            buf_ca: list[np.ndarray] = []
            buf_rs: list[np.ndarray] = []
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
        return (
            torch.from_numpy(x).to(device, non_blocking=True),
            torch.from_numpy(y).to(device, non_blocking=True),
            calc_t,
        )


def make_story_nop_targets(batch_size: int, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    neg = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)
    ctx_idle = torch.zeros((batch_size, seq_len, CTX_DIM), dtype=torch.float32, device=device)
    ctx_idle[:, :, 33] = 1.0
    return {
        "mode": torch.full((batch_size, seq_len), MODE_NOP, dtype=torch.long, device=device),
        "digit": neg, "op": neg, "src1": neg, "src2": neg, "dst": neg, "sop": neg, "wop": neg,
        "ctx_before": ctx_idle,
        "ctx_after": ctx_idle,
        "read_sym": torch.zeros((batch_size, seq_len, NUM_READ_SYMS), dtype=torch.float32, device=device),
    }


def extract_nalu_answer(text: str) -> str:
    if "Answer:" in text:
        rhs = text.split("Answer:")[-1].strip()
        m = re.match(r"^(-?\d+)", rhs)
        if m:
            return m.group(1)
    ms = re.findall(r"-?\d+", text)
    return ms[-1] if ms else ""


# ---------------------------------------------------------------------------
# 2. 100% Autonomous `model.step()` Evaluator (ZERO External Tools!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_nalu_suite_autonomous(
    model: FrontierPureRNN,
    tok: StoryBPETokenizer,
    suite: dict[str, list[dict[str, Any]]],
    device: torch.device,
    max_new_tokens: int = 56,
) -> dict[str, Any]:
    model.eval()
    results: dict[str, Any] = {}
    eos_id = tok.eos_id

    for bucket_name, items in suite.items():
        n = len(items)
        p_lists = [tok.encode(it["prompt"]) for it in items]
        p_lens = [len(p) for p in p_lists]
        max_p = max(p_lens)
        p_lens_t = torch.tensor(p_lens, dtype=torch.long, device=device)

        st = None
        gen_lists: list[list[int]] = [[] for _ in range(n)]
        done = torch.zeros(n, dtype=torch.bool, device=device)
        cur_tok = torch.zeros(n, dtype=torch.long, device=device)

        for t in range(max_p + max_new_tokens):
            if t < max_p:
                next_in = cur_tok.clone()
                for i in range(n):
                    if t < p_lens[i]:
                        next_in[i] = p_lists[i][t]
            else:
                next_in = cur_tok

            lg, st = model.step(next_in, states=st, isolate_docs=True)
            pred_t = lg.argmax(dim=-1)
            emitting = (t >= (p_lens_t - 1)) & (~done)
            if emitting.any():
                em_cpu = emitting.tolist()
                pr_cpu = pred_t.tolist()
                for i in range(n):
                    if em_cpu[i]:
                        tk = pr_cpu[i]
                        if tk == eos_id or len(gen_lists[i]) >= max_new_tokens:
                            done[i] = True
                        else:
                            gen_lists[i].append(tk)
                cur_tok = torch.where(emitting, pred_t, cur_tok)
            if done.all():
                break

        ok = 0
        examples: list[dict[str, Any]] = []
        for i, it in enumerate(items):
            txt = tok.decode(gen_lists[i])
            pred = extract_nalu_answer(txt)
            is_ok = answers_equal(pred, it["answer"])
            if is_ok:
                ok += 1
            if i < 3:
                tlog: list[dict[str, Any]] = []
                if i < 2:
                    st1 = None
                    for pt in p_lists[i]:
                        lg1, st1 = model.step(torch.tensor([pt], dtype=torch.long, device=device), st1, isolate_docs=True, trace_log=tlog)
                    for _ in range(max_new_tokens):
                        nt = int(lg1.argmax(dim=-1).item())
                        if nt == eos_id:
                            break
                        lg1, st1 = model.step(torch.tensor([nt], dtype=torch.long, device=device), st1, isolate_docs=True, trace_log=tlog)
                examples.append({
                    "prompt": it["prompt"].replace("\nThink:\n", "").strip(),
                    "true": it["answer"],
                    "pred": pred,
                    "ok": is_ok,
                    "trace": txt[:300],
                    "internal_alu_ops": tlog,
                })

        results[bucket_name] = {
            "exact_acc": round(100.0 * ok / max(1, n), 1),
            "n_ok": ok,
            "n_total": n,
            "examples": examples,
        }

    model.train()
    return results


@torch.no_grad()
def eval_zero_false_alu_entries(model: FrontierPureRNN, tok: StoryBPETokenizer | CorpusBPETokenizer, device: torch.device, n_stories: int = 20) -> dict[str, Any]:
    """Verify 0 spurious CalcExpert/VMExpert triggers across 20 non-math FineWeb-Edu & Dolly prompts."""
    model.eval()
    starters = [
        "### Instruction:\nExplain how photosynthesis works in simple terms.\n\n### Response:\n",
        "### Instruction:\nWhat causes ocean tides on Earth?\n\n### Response:\n",
        "### Instruction:\nList three differences between mammals and reptiles.\n\n### Response:\n",
        "### Instruction:\nWhy is the sky blue during a clear afternoon?\n\n### Response:\n",
        "### Instruction:\nSummarize the main role of mitochondria in a cell.\n\n### Response:\n",
        "### Instruction:\nWhat was the Renaissance in European history?\n\n### Response:\n",
        "### Instruction:\nDescribe how a volcano forms along tectonic plates.\n\n### Response:\n",
        "### Instruction:\nGive two examples of renewable energy sources.\n\n### Response:\n",
        "### Instruction:\nWhat is the difference between weather and climate?\n\n### Response:\n",
        "### Instruction:\nExplain what a compiler does in computer science.\n\n### Response:\n",
        "The human nervous system coordinates sensory signals and voluntary movement through",
        "Throughout the nineteenth century, advances in steam navigation reshaped global trade by",
        "Coral reefs support extraordinary marine biodiversity because calcium carbonate structures provide",
        "In classical music, the sonata form organizes themes into an exposition, development, and",
        "Modern astronomy relies on radio and infrared telescopes to observe distant galaxies hidden",
        "Antibiotics revolutionized medicine by targeting bacterial cell walls without harming human cells",
        "Rivers carve valleys over geological timescales through continuous erosion and sediment transport",
        "Public libraries serve communities by offering open access to books, research archives, and",
        "During winter migration, many bird species navigate across continents using Earth's magnetic field",
        "Clean drinking water infrastructure depends on filtration, sedimentation, and careful municipal testing",
    ][:n_stories]

    spurious = 0
    sample_story = ""
    for idx, st_txt in enumerate(starters):
        tlog: list[dict[str, Any]] = []
        p_ids = tok.encode(st_txt)
        st = None
        for pt in p_ids:
            lg, st = model.step(torch.tensor([pt], dtype=torch.long, device=device), st, isolate_docs=True, trace_log=tlog)
        hist = list(p_ids)
        for _ in range(90):
            rec = torch.tensor([hist[-64:]], dtype=torch.long, device=device)
            nt = int(sample_logits(lg, recent_tokens=rec, temperature=0.70, min_p=0.05, top_p=0.92, repetition_penalty=1.08, presence_penalty=0.10).item())
            if nt == tok.eos_id:
                break
            hist.append(nt)
            lg, st = model.step(torch.tensor([nt], dtype=torch.long, device=device), st, isolate_docs=True, trace_log=tlog)
        spurious += len(tlog)
        if idx == 0:
            sample_story = tok.decode(hist).replace("<|endoftext|>", "").strip()
    model.train()
    return {"n_stories": len(starters), "spurious_alu_execs": spurious, "sample_story": sample_story}


def summarize_eval(ev_orig: dict, ev_hard: dict, ev_wm: dict, ev_wmo: dict, ev_conv: dict) -> dict[str, float]:
    id_keys = ["id_add_5d", "id_sub_5d", "id_mul_2d2d", "id_algebra"]
    s2_keys = ["ood_chain_4_5", "ood_word_unseen", "ood_word_compare", "ood_pemdas_combo"]
    ok_o = sum(ev_orig[k]["n_ok"] for k in ev_orig)
    ok_h = sum(ev_hard[k]["n_ok"] for k in ev_hard)
    ok_w = sum(ev_wm[k]["n_ok"] for k in ev_wm)
    ok_wmo = sum(ev_wmo[k]["n_ok"] for k in ev_wmo)
    ok_c = sum(ev_conv[k]["n_ok"] for k in ev_conv)
    return {
        "id_avg": round(sum(ev_orig[k]["exact_acc"] for k in id_keys) / len(id_keys), 1),
        "orig_ood_avg": round(sum(ev_orig[k]["exact_acc"] for k in s2_keys) / len(s2_keys), 1),
        "orig_320": round(100.0 * ok_o / 320.0, 1),
        "hard_120": round(100.0 * ok_h / 120.0, 1),
        "whole_math_150": round(100.0 * ok_w / 150.0, 1),
        "worded_math_ood_150": round(100.0 * ok_wmo / 150.0, 1),
        "conv_math_ood_100": round(100.0 * ok_c / 100.0, 1),
        "all_590": round(100.0 * (ok_o + ok_h + ok_w) / 590.0, 1),
        "all_740": round(100.0 * (ok_o + ok_h + ok_w + ok_wmo) / 740.0, 1),
        "all_840": round(100.0 * (ok_o + ok_h + ok_w + ok_wmo + ok_c) / 840.0, 1),
    }


def print_eval_table(tag: str, ev_orig: dict, ev_hard: dict, ev_wm: dict, ev_wmo: dict, ev_conv: dict) -> dict[str, float]:
    s = summarize_eval(ev_orig, ev_hard, ev_wm, ev_wmo, ev_conv)
    print(
        f"  [{tag}] ALL-840={s['all_840']:.1f}% (ALL-590={s['all_590']:.1f}%) | Orig320={s['orig_320']:.1f}% "
        f"| Hard120={s['hard_120']:.1f}% | WM150={s['whole_math_150']:.1f}% | Word150={s['worded_math_ood_150']:.1f}% | Conv100={s['conv_math_ood_100']:.1f}%"
    )
    print(
        f"    Orig320 : add5={ev_orig['id_add_5d']['exact_acc']:.0f}% sub5={ev_orig['id_sub_5d']['exact_acc']:.0f}% "
        f"mul={ev_orig['id_mul_2d2d']['exact_acc']:.0f}% alg={ev_orig['id_algebra']['exact_acc']:.0f}% | "
        f"ch45={ev_orig['ood_chain_4_5']['exact_acc']:.0f}% wordB={ev_orig['ood_word_unseen']['exact_acc']:.0f}% "
        f"cmpB={ev_orig['ood_word_compare']['exact_acc']:.0f}% pem={ev_orig['ood_pemdas_combo']['exact_acc']:.0f}%"
    )
    print(
        f"    Hard120 : 6-7op={ev_hard['ood_hard_chain_6_7']['exact_acc']:.1f}% "
        f"3mul={ev_hard['ood_hard_triple_mul']['exact_acc']:.1f}% "
        f"cascB={ev_hard['ood_hard_word_cascade']['exact_acc']:.1f}% "
        f"6d+={ev_hard['ood_hard_add_6d']['exact_acc']:.1f}%"
    )
    print(
        f"    WM-150  : 8-10d={ev_wm['wm_big_arith_8_10d']['exact_acc']:.1f}% "
        f"8-10op={ev_wm['wm_deep_pemdas_8_10op']['exact_acc']:.1f}% "
        f"algH={ev_wm['wm_ood_algebra_hard']['exact_acc']:.1f}% "
        f"wordBigB={ev_wm['wm_poolB_word_big']['exact_acc']:.1f}% "
        f"appMultiB={ev_wm['wm_poolB_applied_multi']['exact_acc']:.1f}%"
    )
    print(
        f"    WordOOD : basic={ev_wmo['wmo_basic_and_freeform']['exact_acc']:.1f}% "
        f"multiScale={ev_wmo['wmo_multiscale_big']['exact_acc']:.1f}% "
        f"wPEMDAS={ev_wmo['wmo_pemdas_chains']['exact_acc']:.1f}% "
        f"wordPoolB={ev_wmo['wmo_poolB_worded']['exact_acc']:.1f}% "
        f"mixed={ev_wmo['wmo_mixed_word_digit']['exact_acc']:.1f}%"
    )
    print(
        f"    ConvOOD : freeform={ev_conv['conv_freeform_reply']['exact_acc']:.1f}% "
        f"prefixCont={ev_conv['conv_prefix_continue']['exact_acc']:.1f}% "
        f"poolBSent={ev_conv['conv_poolB_sentence']['exact_acc']:.1f}%"
    )
    return s


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6.5e-4)
    parser.add_argument("--story-ratio", type=float, default=0.19)
    parser.add_argument("--calc-layer", type=int, default=5)
    parser.add_argument("--init-ckpt", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_32m_fineweb_dolly_fp16.pt")
    parser.add_argument("--seed", type=int, default=4244)
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} ({getattr(props, 'gcnArchName', 'gfx1200')}) | VRAM={props.total_memory/(1024**3):.2f} GB")

    base_ckpt_path = Path(args.init_ckpt)
    ckpt = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    kw = dict(ckpt["model_kwargs"])
    tok_path = Path(ckpt["tokenizer_path"]) if "tokenizer_path" in ckpt else None
    tok, tr_mm, va_mm, dmeta = prepare_fineweb_dolly(
        out_dir=Path("results_gpu"), vocab_size=int(kw["vocab_size"]), tokenizer_path=tok_path
    )
    cpt = float(dmeta["chars_per_tok"])
    verify_nalu_data(tok, n_samples=600)

    kw["calc_expert_layer"] = args.calc_layer
    kw["use_calc_space"] = False
    kw["calc_digits"] = 24
    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    missing, unexpected = model.load_state_dict({k: v.float().to(dev) for k, v in ckpt["state_dict"].items()}, strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    assert all("calc_expert" in m for m in missing), f"Unexpected missing keys: {missing}"

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    calc_ex = model.blocks[args.calc_layer].calc_expert
    assert calc_ex is not None
    alu_p = sum(p.numel() for p in calc_ex.alu.parameters())
    router_p = sum(p.numel() for p in calc_ex.parameters() if p.requires_grad)
    print(
        f"Built Frontier-Clean Titans-TTT-MLP + Layer-{args.calc_layer} MoE CalcExpert (V4, FineWeb-Edu+Dolly): total={total_p:,} params "
        f"(trainable={train_p:,}, expert_router={router_p:,}, compiled Linear+ReLU ALU={alu_p:,})"
    )

    pre_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    print(f"Step-0 FineWeb-Edu+Dolly Val PPL (T=512, zero-init Layer-{args.calc_layer} CalcExpert): {math.exp(pre_v512):.2f} (loss={pre_v512:.4f})")

    orig_suite = sample_ood_eval_suite(seed=2026)
    hard_suite = sample_hard_ood_suite(seed=9090)
    wm_suite = sample_whole_math_ood_suite(seed=31415)
    wmo_suite = sample_worded_math_ood_suite(seed=2027)
    conv_suite = sample_conv_math_ood_suite(seed=2028)

    meta_p, router_decay, router_nod, bb_decay, bb_nod = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "calc_expert" in n:
            (router_decay if p.ndim >= 2 else router_nod).append(p)
        elif "W1_init" in n or "W2_init" in n:
            meta_p.append(p)
        elif p.ndim >= 2:
            bb_decay.append(p)
        else:
            bb_nod.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": bb_decay, "weight_decay": 0.02, "lr_scale": 1.0},
            {"params": bb_nod, "weight_decay": 0.0, "lr_scale": 1.0},
            {"params": meta_p, "weight_decay": 0.01, "lr_scale": 0.2},
            {"params": router_decay, "weight_decay": 0.01, "lr_scale": 2.0},
            {"params": router_nod, "weight_decay": 0.0, "lr_scale": 2.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    rng_math = np.random.default_rng(args.seed + 101)
    rng_story = np.random.default_rng(args.seed + 202)
    packer = ZeroDropNALUPacker(tok, args.seq_len, rng_math)

    n_story = max(1, int(round(args.batch_size * args.story_ratio)))
    n_math = args.batch_size - n_story
    print(
        f"\n--- Training Frontier-Clean Layer-{args.calc_layer} CalcExpert V4 ({args.steps} steps x B={args.batch_size} "
        f"[{n_math} math + {n_story} TinyStories NOP], T={args.seq_len}, peak_lr={args.lr:.1e}) ---"
    )

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    hist: list[dict[str, Any]] = []
    eval_steps = sorted({max(1, args.steps // 2), args.steps} if args.steps <= 600 else ({400, 750, args.steps} & set(range(1, args.steps + 1))))
    final_eval_pack: tuple[dict, dict, dict, dict, dict] | None = None
    ml_sum = rl_sum = sl_sum = 0.0
    cnt = 0

    model.train()
    for step in range(1, args.steps + 1):
        cur_lr = cosine_lr(step, args.steps, args.lr, warmup_frac=0.08, min_ratio=0.04)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_scale", 1.0)

        xm, ym, cm = packer.sample_batch(n_math, dev)
        xs, ys = sample_lm_batch(tr_mm, n_story, args.seq_len, rng_story, dev)
        cs = make_story_nop_targets(n_story, args.seq_len, dev)

        x = torch.cat([xm, xs], dim=0)
        calc_t = {k: torch.cat([cm[k], cs[k]], dim=0) for k in cm}

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, router_loss = model(x, isolate_docs=True, calc_targets=calc_t, return_router_loss=True)
        l_math = F.cross_entropy(logits[:n_math].float().reshape(-1, logits.size(-1)), ym.reshape(-1), ignore_index=-100)
        l_story = F.cross_entropy(logits[n_math:].float().reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-100)
        loss = 0.72 * l_math + 0.45 * router_loss + 0.18 * l_story

        if not torch.isfinite(loss):
            print(f"  [WARN] step {step}: non-finite loss, skipping")
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gnorm):
            print(f"  [WARN] step {step}: non-finite gnorm, skipping")
            continue
        opt.step()

        ml_sum += float(l_math.item())
        rl_sum += float(router_loss.item())
        sl_sum += float(l_story.item())
        cnt += 1

        if step in (50, 150) or step in eval_steps:
            ml, rl, sl = ml_sum / max(1, cnt), rl_sum / max(1, cnt), sl_sum / max(1, cnt)
            ml_sum = rl_sum = sl_sum = 0.0
            cnt = 0
            print(
                f"  step {step:4d}/{args.steps} ({(time.perf_counter()-t0)/60:4.1f}m) | "
                f"lr={cur_lr:.2e} | lm={ml:.4f} router={rl:.4f} story={sl:.3f} gnorm={float(gnorm):.2f} | "
                f"packed={packer.total_sampled:,}"
            )

        if step in eval_steps:
            ev_o = eval_nalu_suite_autonomous(model, tok, orig_suite, dev, max_new_tokens=56)
            ev_h = eval_nalu_suite_autonomous(model, tok, hard_suite, dev, max_new_tokens=56)
            ev_w = eval_nalu_suite_autonomous(model, tok, wm_suite, dev, max_new_tokens=56)
            ev_wmo = eval_nalu_suite_autonomous(model, tok, wmo_suite, dev, max_new_tokens=56)
            ev_c = eval_nalu_suite_autonomous(model, tok, conv_suite, dev, max_new_tokens=56)
            summ = print_eval_table(f"CalcExpert-V4@{step}", ev_o, ev_h, ev_w, ev_wmo, ev_c)
            hist.append({"step": step, **summ})
            if step == args.steps:
                final_eval_pack = (ev_o, ev_h, ev_w, ev_wmo, ev_c)

    total_min = (time.perf_counter() - t0) / 60.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    assert final_eval_pack is not None
    ev_orig, ev_hard, ev_wm, ev_wmo, ev_conv = final_eval_pack
    post_summary = summarize_eval(ev_orig, ev_hard, ev_wm, ev_wmo, ev_conv)

    post_v512 = eval_lm_split(model, va_mm, 512, dev, n_batches=32, batch_size=16, seed=5001)
    post_v2048 = eval_lm_split(model, va_mm, 2048, dev, n_batches=16, batch_size=4, seed=5002)
    zft = eval_zero_false_alu_entries(model, tok, dev, n_stories=20)
    print(
        f"\nFineWeb-Edu+Dolly Retention: T=512 PPL={math.exp(post_v512):.2f} (4x T=2048: {math.exp(post_v2048):.2f}, "
        f"base={math.exp(pre_v512):.2f}) | Spurious Layer-{args.calc_layer} CalcExpert execs in 20 prompts: {zft['spurious_alu_execs']}/20"
    )
    print(f"Peak VRAM: {peak_gb:.2f} GB | Total Time: {total_min:.1f} min")

    # Export clean FP16 & INT8 checkpoints (keeping compiled Linear+ReLU ALU exact FP32!)
    fp16_path = ckpt_dir / "flagship_titans_ttt_30m_calcexpert_fp16.pt"
    int8_path = ckpt_dir / "flagship_titans_ttt_30m_calcexpert_int8.pt"
    fp16_sd = {
        k: (v.detach().cpu().float() if "calc_expert.alu." in k else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()))
        for k, v in model.state_dict().items()
    }
    meta_common = {
        "name": "flagship_titans_ttt_30m_calcexpert_v4",
        "model_kwargs": kw,
        "tokenizer_path": ckpt["tokenizer_path"],
        "val_loss": float(post_v512),
        "val_ppl_512": round(math.exp(post_v512), 2),
        "val_ppl_2048": round(math.exp(post_v2048), 2),
        "calc_alu_enabled": False,
        "weight_space_alu": True,
        "summary": post_summary,
    }
    torch.save({**meta_common, "arch": "frontier_pure_rnn", "state_dict": fp16_sd}, fp16_path)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**meta_common, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_path)
    fp16_mb = fp16_path.stat().st_size / (1024**2)
    int8_mb = int8_path.stat().st_size / (1024**2)
    print(f"Exported: {fp16_path} ({fp16_mb:.2f} MB) | {int8_path} ({int8_mb:.2f} MB)")

    report = {
        "model": f"30.45M Frontier-Clean Pure Dense Titans-TTT-MLP + Layer-{args.calc_layer} MoE CalcExpert V4 (0 External Tools!)",
        "architecture": {
            "total_params": total_p,
            "trainable_params": train_p,
            "router_params": router_p,
            "compiled_alu_params": alu_p,
            "calc_expert_layer": args.calc_layer,
            "state_kb": round(model.state_memory_kb() + 18.0, 1),
            "attention_layers": 0,
            "kv_cache": 0,
            "external_tools": 0,
        },
        "training": {
            "steps": args.steps,
            "packed_examples": packer.total_sampled,
            "total_minutes": round(total_min, 2),
            "peak_vram_gb": round(peak_gb, 2),
        },
        "final_summary": post_summary,
        "history": hist,
        "eval_original_320": ev_orig,
        "eval_hard_ood_120": ev_hard,
        "eval_whole_math_150": ev_wm,
        "eval_worded_math_ood_150": ev_wmo,
        "eval_conv_math_ood_100": ev_conv,
        "tinystories_retention": {
            "pre_ft_ppl_512": round(math.exp(pre_v512), 2),
            "post_ft_ppl_512": round(math.exp(post_v512), 2),
            "post_ft_ppl_2048": round(math.exp(post_v2048), 2),
            "bpc_512": round(post_v512 / (math.log(2.0) * cpt), 4),
            "spurious_alu_execs_in_20_stories": zft["spurious_alu_execs"],
            "sample_story": zft["sample_story"],
        },
        "checkpoints": {
            "fp16_path": str(fp16_path),
            "fp16_mb": round(fp16_mb, 2),
            "int8_path": str(int8_path),
            "int8_mb": round(int8_mb, 2),
        },
    }
    json_path = out_dir / "flagship_30m_neural_alu_metrics.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved metrics JSON -> {json_path}")


if __name__ == "__main__":
    main()
