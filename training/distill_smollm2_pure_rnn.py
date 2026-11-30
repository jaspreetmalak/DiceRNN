"""
RADLADS / MOHAWK Attention-to-Pure-RNN Distillation (`SmolLM2-135M` -> 100% Pure Dense `GenDeltaVFirst` RNN)
+ Stage-2 Online Top-128 Logit Distillation from `SmolLM2-1.7B-Instruct`
+ Detached Weight-Space Layer-28 `CalcExpert` & `VMExpert` (including ChatML Casual Math!)
+ Native Stage-3 ChatML Antidoom FTPO!

Architecture of Final Model:
  - 100% Pure Dense RNN (`GenDeltaVFirst`, RWKV-7 decoupled erase/write delta rule + `v_first` skip)
  - ZERO Attention Layers, ZERO KV Cache, Constant `5.16 MB` O(1) Recurrent State!
  - `d_model=576`, `n_layers=30`, `n_heads=9` (`head_dim=64` exact for native `gendelta_hip` CUDA/ROCm kernels!),
    `d_ff=1536`, `vocab_size=49,152` (digit-safe `SmolLM2` tokenizer, `eos_id=0`, `<|im_end|>=2`).
  - Weight-space Layer-28 `CalcExpert` (exact 24-digit ALU) + `VMExpert` (exact Python VM), detached router input.

3-Stage Pipeline (Single Run, Zero Local GPU Needed — Colab T4 / L4 / A100 / G4):
  - Stage 1 (MOHAWK Per-Layer Parallel Alignment):
      Transplant exact `tok_emb`, all 30 `RMSNorm`s (`eps=1e-5`), all 30 SwiGLU FFNs, `norm_f`, & warm-start
      Q/K/A/V/O from `SmolLM2-135M-Instruct`. Freeze FFNs/embeddings and train ONLY the 30 Pure-RNN cells
      in parallel against exact per-layer teacher `self_attn` outputs (`relative MSE`).
  - Stage 2 (End-to-End Top-128 Soft-Logit Distillation from `SmolLM2-1.7B-Instruct` + Layer-28 Experts):
      Unfreeze the entire Pure-RNN and distill end-to-end from frozen `SmolLM2-1.7B-Instruct` (`12x` stronger!)
      via Top-128 KL (`T=2.0`) + CE on ultra-clean multi-turn ChatML (`no_robots` + filtered `smol-smoltalk`
      + live teacher-generated casual/typo chats + `Cosmopedia-v2` + `SimpleWiki`), while simultaneously
      training detached Layer-28 `CalcExpert` + `VMExpert` (`2.5x` router LR, zero backbone interference!).
  - Stage 3 (Surgical 2-Round ChatML Antidoom FTPO + FP16 & CPU INT8 Export):
      Freeze Layer-28 experts, suppress greedy ChatML loops with cached `ref_logits`, and export clean
      FP16 + CPU INT8 checkpoints ready for `serve/app.py` and `generate.py`!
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
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_utils.clean_textbook_data import (
    COSMO_SHARDS,
    SIMPLEWIKI_URL,
    SMOLTALK_TEST_URL,
    SMOLTALK_TRAIN_SHARDS,
    _GOOD_COSMO_AUDIENCES,
    _clean_text,
)
from data_utils.dice_metacog_data import get_dice_identity_token_seqs
from data_utils.fineweb_dolly_data import CorpusBPETokenizer, _HTTPRangeFile
from data_utils.math_neural_alu_data import verify_nalu_data
from data_utils.vm_code_data import verify_vm_data
from hip_kernels import has_native_gpu_kernels
from models.pure_rnn import sample_logits
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.antidoom_ftpo import (
    _prefer_bf16,
    eval_doom_loops_greedy,
    ftpo_step_cached,
    harvest_antidoom_pairs,
)
from training.expert_convergence import (
    ChatAwareNALUPacker,
    ChatAwareVMPacker,
    frozen_backbone_expert_converge,
)
from training.train_flagship_multi_expert import ZeroDropVMPacker, make_vm_nop_targets
from training.train_flagship_neural_alu import (
    ZeroDropNALUPacker,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)
from training.train_frontier_pure_showdown import cosine_lr


IM_START_ID = 1   # <|im_start|>
IM_END_ID = 2     # <|im_end|>
EOS_ID = 0        # <|endoftext|>

NO_ROBOTS_TRAIN_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/main/data/train-00000-of-00001.parquet"
)
NO_ROBOTS_TEST_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/main/data/test-00000-of-00001.parquet"
)

# Phrases that made raw Smol-SmolTalk sound like corporate spam / robotic refusals
_BANNED_SLOP = (
    "dear ",
    "i hope this message finds you well",
    "i hope this email finds you well",
    "as an ai",
    "as a language model",
    "i'm sorry for the confusion",
    "i'm sorry for the misunderstanding",
    "i don't have the ability",
    "snail",
    "bat and a ball",
    "20-foot well",
)

CASUAL_SEED_CONVERSATIONS: list[list[str]] = [
    ["hi"],
    ["hey"],
    ["yo whats up"],
    ["hello!"],
    ["sup"],
    ["good morning"],
    ["who are you?"],
    ["what can you do?"],
    ["bruh whats photosythsis"],
    ["explain how photosynthesis works in simple terms"],
    ["what is the difference between a comet and an asteroid?"],
    ["why do objects fall toward the earth?"],
    ["explain what the water cycle is"],
    ["what is a black hole?"],
    ["why is the sky blue?"],
    ["how does gravity work?"],
    ["write a short story about a robot who learns to paint"],
    ["tell me a short funny joke"],
    ["whats 24+24"],
    ["whats 15 * 12"],
    ["what is 100 divided by 4?"],
    ["can you help me with python?"],
    ["explain recursion like im 12"],
    ["what is an rnn vs a transformer?"],
    ["how do computers store numbers in binary?"],
    ["give me 3 quick dinner ideas"],
    ["whats the capital of japan?"],
    ["who invented the telephone?"],
    ["how many planets are in the solar system?"],
    ["why do we dream?"],
    ["im bored, give me something fun to think about"],
    ["hi", "how are you doing today?"],
    ["hey", "can you explain what DNA is in 2 sentences?"],
    ["whats your name?", "cool, nice to meet you!"],
    ["i got a math question", "whats 45 + 37?"],
    ["tell me a fun fact about space", "tell me another one!"],
    ["explain what electricity is simply", "and how do batteries work?"],
    ["hey can u help me debug my code?", "how do i reverse a list in python?"],
    ["bro why is coffee bitter", "what makes it give you energy?"],
    ["whats the fastest animal on earth?", "how fast can it run?"],
]

LIVE_CHAT_TESTS = [
    ("Casual-Hi", "hi", 0.6),
    ("Typo-Photo", "bruh whats photosythsis", 0.6),
    ("Casual-Math", "whats 24+24", 0.0),
    ("Factual-BH", "What is a black hole?", 0.6),
    ("Calc-OOD", "What is seven hundred eighty four thousand two hundred nineteen times three hundred six? That would be", 0.0),
    ("VM-Sum50", "Code:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s\nOutput:", 0.0),
]


def format_chatml(messages: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for m in messages:
        role = str(m.get("role", "")).strip().lower()
        content = _clean_text(str(m.get("content", "")))
        if role not in ("system", "user", "assistant") or not content:
            continue
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


@torch.no_grad()
def generate_casual_teacher_chats(
    teacher_id: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    cache_path: Path,
) -> list[str]:
    """Generate clean, casual, typo-resilient multi-turn ChatML conversations directly from the 1.7B teacher."""
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) >= len(CASUAL_SEED_CONVERSATIONS):
            return data
    print(f"[CasualPack] Generating {len(CASUAL_SEED_CONVERSATIONS)} clean casual chats from {teacher_id}...", flush=True)
    hf_tok = AutoTokenizer.from_pretrained(teacher_id)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=amp_dtype).to(device).eval()

    out_texts: list[str] = []
    for turns in CASUAL_SEED_CONVERSATIONS:
        msgs: list[dict[str, str]] = [
            {"role": "system", "content": "You are a helpful, friendly, and concise assistant."}
        ]
        for u in turns:
            msgs.append({"role": "user", "content": u})
            prompt = format_chatml(msgs) + "<|im_start|>assistant\n"
            enc = hf_tok(prompt, return_tensors="pt").to(device)
            gen = teacher.generate(
                **enc,
                max_new_tokens=140,
                do_sample=False,
                eos_token_id=[IM_END_ID, EOS_ID],
                pad_token_id=EOS_ID,
            )
            ans_ids = gen[0, enc["input_ids"].size(1) :].tolist()
            while ans_ids and ans_ids[-1] in (IM_END_ID, EOS_ID):
                ans_ids.pop()
            ans = hf_tok.decode(ans_ids, skip_special_tokens=True).strip()
            msgs.append({"role": "assistant", "content": ans})
        # Store without system prompt too so bare user->assistant chats match serve/app.py cleanly!
        out_texts.append(format_chatml(msgs[1:]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_texts, indent=2), encoding="utf-8")
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[CasualPack] Generated {len(out_texts)} clean teacher conversations!", flush=True)
    return out_texts


def build_distill_sequences(
    tok: CorpusBPETokenizer,
    casual_chats: list[str],
    seq_len: int = 512,
    max_smoltalk: int = 18000,
    max_prose_docs: int = 12000,
    cache_dir: Path = Path("data/distill_smollm2"),
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """
    Build clean tokenized sequences (ChatML multi-turn chats + factual textbooks/SimpleWiki)
    strictly filtered against corporate email / robotic refusal slop!
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_cache = cache_dir / "train_seqs.json"
    va_cache = cache_dir / "valid_seqs.json"
    vp_cache = cache_dir / "valid_prompts.json"
    if tr_cache.exists() and va_cache.exists() and vp_cache.exists():
        tr = json.loads(tr_cache.read_text(encoding="utf-8"))
        va = json.loads(va_cache.read_text(encoding="utf-8"))
        vp = json.loads(vp_cache.read_text(encoding="utf-8"))
        print(f"[DistillData] Loaded cached sequences: train={len(tr):,}, valid={len(va):,}, val_prompts={len(vp)}", flush=True)
        return tr, va, vp

    t0 = time.perf_counter()
    train_seqs: list[list[int]] = []
    valid_seqs: list[list[int]] = []
    val_prompts: list[str] = []

    def _is_slop(text: str) -> bool:
        lo = text.lower()
        return any(bad in lo for bad in _BANNED_SLOP)

    def _add_chat_doc(msgs: list[dict[str, str]], is_val: bool = False) -> bool:
        # Drop system prompt for clean direct user->assistant formatting
        clean_msgs = [m for m in msgs if str(m.get("role", "")).lower() in ("user", "assistant")]
        if len(clean_msgs) < 2 or str(clean_msgs[0].get("role", "")).lower() != "user":
            return False
        doc = format_chatml(clean_msgs)
        if len(doc) < 24 or _is_slop(doc):
            return False
        ids = tok.encode(doc)
        if len(ids) < 12 or len(ids) > seq_len + 1:
            if len(ids) > seq_len + 1:
                ids = ids[: seq_len + 1]
            else:
                return False
        if is_val:
            valid_seqs.append(ids)
            u0 = _clean_text(str(clean_msgs[0].get("content", "")))
            if len(val_prompts) < 48 and 6 <= len(u0) <= 160 and "\n" not in u0:
                val_prompts.append(f"<|im_start|>user\n{u0}<|im_end|>\n<|im_start|>assistant\n")
        else:
            train_seqs.append(ids)
        return True

    # 1. Upsample live 1.7B-teacher casual & typo-resilient conversations (30x -> crisp casual grounding!)
    for _ in range(30):
        for ctxt in casual_chats:
            ids = tok.encode(ctxt)[: seq_len + 1]
            if len(ids) >= 8:
                train_seqs.append(ids)

    # 2. HuggingFaceH4/no_robots (human-written clean multi-turn chat — zero synthetic slop!)
    try:
        pf_nr_tr = pq.ParquetFile(_HTTPRangeFile(NO_ROBOTS_TRAIN_URL))
        nr_tr = 0
        for rg in range(pf_nr_tr.num_row_groups):
            tbl = pf_nr_tr.read_row_group(rg, columns=["messages"])
            for msgs in tbl["messages"].to_pylist():
                if _add_chat_doc(msgs, is_val=False):
                    nr_tr += 1
        pf_nr_te = pq.ParquetFile(_HTTPRangeFile(NO_ROBOTS_TEST_URL))
        nr_va = 0
        for rg in range(pf_nr_te.num_row_groups):
            tbl = pf_nr_te.read_row_group(rg, columns=["messages"])
            for msgs in tbl["messages"].to_pylist():
                if _add_chat_doc(msgs, is_val=True):
                    nr_va += 1
        print(f"  [no_robots] train={nr_tr:,} | valid={nr_va:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    except Exception as e:
        print(f"  [WARN] no_robots fetch skipped ({e})", flush=True)

    # 3. Clean, deduplicated, slop-filtered Smol-SmolTalk
    seen_prefix: dict[str, int] = {}
    sm_tr = 0
    for url in SMOLTALK_TRAIN_SHARDS[:2]:
        if sm_tr >= max_smoltalk:
            break
        pf = pq.ParquetFile(_HTTPRangeFile(url))
        for rg in range(pf.num_row_groups):
            if sm_tr >= max_smoltalk:
                break
            tbl = pf.read_row_group(rg, columns=["messages"])
            for msgs in tbl["messages"].to_pylist():
                if not msgs:
                    continue
                u0 = str(msgs[0].get("content", ""))
                norm = re.sub(r"[^a-z0-9 ]+", " ", u0.lower()).split()
                pkey = " ".join(norm[:8]) if len(norm) >= 4 else " ".join(norm)
                if seen_prefix.get(pkey, 0) >= 2:
                    continue
                if _add_chat_doc(msgs, is_val=False):
                    seen_prefix[pkey] = seen_prefix.get(pkey, 0) + 1
                    sm_tr += 1
                    if sm_tr >= max_smoltalk:
                        break
    pf_st_te = pq.ParquetFile(_HTTPRangeFile(SMOLTALK_TEST_URL))
    sm_va = 0
    for rg in range(min(4, pf_st_te.num_row_groups)):
        tbl = pf_st_te.read_row_group(rg, columns=["messages"])
        for msgs in tbl["messages"].to_pylist():
            if _add_chat_doc(msgs, is_val=True):
                sm_va += 1
                if sm_va >= 300:
                    break
    print(f"  [smol-smoltalk clean] train={sm_tr:,} | valid={sm_va:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 4. Clean factual Cosmopedia-v2 textbooks + Simple English Wikipedia
    prose_added = 0
    pf_c = pq.ParquetFile(_HTTPRangeFile(COSMO_SHARDS[0]))
    for rg in range(min(22, pf_c.num_row_groups)):
        if prose_added >= max_prose_docs // 2:
            break
        tbl = pf_c.read_row_group(rg, columns=["text", "audience"])
        for txt, aud in zip(tbl["text"].to_pylist(), tbl["audience"].to_pylist()):
            if aud and str(aud) not in _GOOD_COSMO_AUDIENCES:
                continue
            c = _clean_text(txt)
            if len(c) < 260:
                continue
            ids = tok.encode(c)[: seq_len + 1]
            if len(ids) >= 64:
                train_seqs.append(ids)
                prose_added += 1
                if prose_added >= max_prose_docs // 2:
                    break
    pf_w = pq.ParquetFile(_HTTPRangeFile(SIMPLEWIKI_URL))
    wiki_added = 0
    for rg in range(min(18, pf_w.num_row_groups)):
        if wiki_added >= max_prose_docs // 2:
            break
        tbl = pf_w.read_row_group(rg, columns=["title", "text"])
        for title, txt in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
            c = _clean_text(txt)
            if len(c) < 240:
                continue
            doc = f"{title}\n\n{c}" if title else c
            ids = tok.encode(doc)[: seq_len + 1]
            if len(ids) >= 64:
                train_seqs.append(ids)
                wiki_added += 1
                if wiki_added >= max_prose_docs // 2:
                    break
    # Hold out 120 SimpleWiki valid excerpts
    tbl_wv = pf_w.read_row_group(pf_w.num_row_groups - 2, columns=["title", "text"])
    for title, txt in zip(tbl_wv["title"].to_pylist(), tbl_wv["text"].to_pylist()):
        c = _clean_text(txt)
        if len(c) >= 240:
            ids = tok.encode(f"{title}\n\n{c}" if title else c)[: seq_len + 1]
            if len(ids) >= 64:
                valid_seqs.append(ids)
                if len(valid_seqs) >= 750:
                    break

    print(
        f"[DistillData] Ready: train_seqs={len(train_seqs):,} | valid_seqs={len(valid_seqs):,} | "
        f"val_prompts={len(val_prompts)} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    tr_cache.write_text(json.dumps(train_seqs), encoding="utf-8")
    va_cache.write_text(json.dumps(valid_seqs), encoding="utf-8")
    vp_cache.write_text(json.dumps(val_prompts, indent=2), encoding="utf-8")
    return train_seqs, valid_seqs, val_prompts


def sample_padded_batch(
    seqs: list[list[int]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample single-conversation/doc padded rows (ZERO cross-doc bleed for exact teacher attention match!)."""
    idxs = rng.integers(0, len(seqs), size=batch_size)
    max_l = min(seq_len, max(max(2, len(seqs[int(i)]) - 1) for i in idxs))
    # Round up to multiple of 16 for optimal GPU kernel occupancy
    max_l = min(seq_len, ((max_l + 15) // 16) * 16)
    x = np.full((batch_size, max_l), EOS_ID, dtype=np.int64)
    y = np.full((batch_size, max_l), -100, dtype=np.int64)
    attn_mask = np.zeros((batch_size, max_l), dtype=np.int64)
    for b, idx in enumerate(idxs):
        s = seqs[int(idx)]
        L = min(max_l, len(s) - 1)
        x[b, :L] = s[:L]
        y[b, :L] = s[1 : L + 1]
        attn_mask[b, :L] = 1
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
        torch.from_numpy(attn_mask).to(device, non_blocking=True),
    )


def transplant_smollm2_to_pure_rnn(
    hf_teacher_135m: nn.Module,
    student: FrontierPureRNN,
) -> None:
    """
    Exact MOHAWK/RADLADS weight transplant from `SmolLM2-135M-Instruct` into our 100% Pure Dense
    `GenDeltaVFirst` RNN (`0` attention layers, `0` KV cache!):
      - Copies exact `tok_emb` (tied to `lm_head`), `norm_f`, all 30 `norm1`/`norm2`, & all 30 SwiGLU FFNs!
      - Warm-starts all 30 `GenDeltaVFirst` `q_proj`, `k_proj`, `a_proj`, `v_proj`, `o_proj` (repeating 3 KV heads -> 9)!
      - Initializes `conv_{q,k,a,v}` to exact identity `[0, 0, 0, 1]`!
    """
    t_mod = hf_teacher_135m.model
    with torch.no_grad():
        student.tok_emb.weight.copy_(t_mod.embed_tokens.weight.float())
        student.norm_f.weight.copy_(t_mod.norm.weight.float())

        n_heads = student.cfg.n_heads
        head_dim = student.cfg.d_model // n_heads
        n_kv = int(hf_teacher_135m.config.num_key_value_heads)
        rep = n_heads // n_kv

        def _repeat_kv_proj(w_kv: torch.Tensor) -> torch.Tensor:
            # w_kv: [n_kv * head_dim, d_model] -> [n_heads * head_dim, d_model]
            d_in = w_kv.size(1)
            return w_kv.view(n_kv, head_dim, d_in).repeat_interleave(rep, dim=0).reshape(n_heads * head_dim, d_in)

        for l, (t_blk, s_blk) in enumerate(zip(t_mod.layers, student.blocks)):
            s_blk.norm1.weight.copy_(t_blk.input_layernorm.weight.float())
            s_blk.norm2.weight.copy_(t_blk.post_attention_layernorm.weight.float())
            w_gu = torch.cat([t_blk.mlp.gate_proj.weight.float(), t_blk.mlp.up_proj.weight.float()], dim=0)
            s_blk.ffn.w_gate_up.weight.copy_(w_gu)
            s_blk.ffn.w_down.weight.copy_(t_blk.mlp.down_proj.weight.float())

            cell = s_blk.cell
            cell.q_proj.weight.copy_(t_blk.self_attn.q_proj.weight.float())
            wk = _repeat_kv_proj(t_blk.self_attn.k_proj.weight.float())
            wv = _repeat_kv_proj(t_blk.self_attn.v_proj.weight.float())
            cell.k_proj.weight.copy_(wk)
            cell.a_proj.weight.copy_(wk)
            cell.v_proj.weight.copy_(wv)
            cell.o_proj.weight.copy_(t_blk.self_attn.o_proj.weight.float())
            nn.init.normal_(cell.g_proj.weight, mean=0.0, std=0.04)

            for conv in (cell.conv_q, cell.conv_k, cell.conv_a, cell.conv_v):
                conv.weight.zero_()
                conv.weight[:, -1] = 1.0
                conv.bias.zero_()
    print("[Transplant] Copied exact SmolLM2-135M embeddings, 30 RMSNorms, 30 SwiGLU FFNs, & warm-started 30 GenDeltaVFirst cells!", flush=True)


@torch.no_grad()
def eval_val_ppl(
    model: FrontierPureRNN,
    val_seqs: list[list[int]],
    seq_len: int,
    dev: torch.device,
    amp_dtype: torch.dtype,
    n_batches: int = 24,
    batch_size: int = 8,
    seed: int = 9001,
) -> float:
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    has_c = model.cfg.calc_expert_layer >= 0
    has_v = model.cfg.vm_expert_layer >= 0
    for _ in range(n_batches):
        x, y, _ = sample_padded_batch(val_seqs, batch_size, seq_len, rng, dev)
        B, T = x.shape
        c_nop = make_story_nop_targets(B, T, dev) if has_c else None
        v_nop = make_vm_nop_targets(B, T, dev) if has_v else None
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            logits, _ = model(x, isolate_docs=False, calc_targets=c_nop, vm_targets=v_nop)
        l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        losses.append(float(l.item()))
    if was_train:
        model.train()
    return float(np.mean(losses))


@torch.no_grad()
def print_live_chat_tests(model: FrontierPureRNN, tok: CorpusBPETokenizer, dev: torch.device) -> list[dict[str, str]]:
    was_train = model.training
    model.eval()
    rows: list[dict[str, str]] = []
    for tag, user_txt, temp in LIVE_CHAT_TESTS:
        if tag in ("Calc-OOD", "VM-Sum50"):
            prompt = user_txt
            max_t = 24
        else:
            prompt = f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n"
            max_t = 72
        p_ids = tok.encode(prompt)
        pt = torch.tensor([p_ids], dtype=torch.long, device=dev)
        torch.manual_seed(42)
        st = None
        lg = None
        for t in range(pt.size(1)):
            lg, st = model.step(pt[:, t], states=st, isolate_docs=False)
        hist = pt.clone()
        gen_ids: list[int] = []
        for _ in range(max_t):
            nxt = sample_logits(
                lg,
                recent_tokens=hist[:, -64:],
                temperature=temp,
                min_p=0.05,
                top_p=0.90,
                repetition_penalty=1.10 if temp > 0 else 1.0,
                presence_penalty=0.10 if temp > 0 else 0.0,
            )
            tid = int(nxt.item())
            if tid in (EOS_ID, IM_END_ID):
                break
            gen_ids.append(tid)
            hist = torch.cat([hist, nxt.unsqueeze(1)], dim=1)
            lg, st = model.step(nxt, states=st, isolate_docs=False)
        txt = tok.decode(gen_ids).replace("\n", " ").strip()
        print(f"    [{tag:11s}] {user_txt[:34]:34s} -> {txt[:150]}", flush=True)
        rows.append({"tag": tag, "prompt": user_txt, "response": txt})
    if was_train:
        model.train()
    return rows


def export_fp16_state_dict(model: FrontierPureRNN) -> dict[str, torch.Tensor]:
    return {
        k: (
            v.detach().cpu().float()
            if (".alu." in k)
            else (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        )
        for k, v in model.state_dict().items()
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-teacher", type=str, default="HuggingFaceTB/SmolLM2-135M-Instruct")
    ap.add_argument("--kd-teacher", type=str, default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--stage1-steps", type=int, default=1200, help="MOHAWK per-layer parallel attention alignment steps.")
    ap.add_argument("--stage2-steps", type=int, default=2000, help="End-to-end 1.7B Top-128 Logit KD + Layer-28 Experts steps.")
    ap.add_argument("--stage3-rounds", type=int, default=2, help="Final ChatML Antidoom FTPO rounds.")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-size to GPU VRAM.")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto-size to GPU VRAM.")
    ap.add_argument("--stage1-lr", type=float, default=1.5e-3)
    ap.add_argument("--stage2-lr", type=float, default=2.0e-4)
    ap.add_argument("--save-prefix", type=str, default="flagship_gendelta_155m_smollm2_distill")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if _prefer_bf16(dev) else torch.float16
    use_scaler = (dev.type == "cuda") and (amp_dtype == torch.float16)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if dev.type == "cuda" else 16.0
    if args.batch_size > 0 and args.grad_accum > 0:
        B_s1, GA_s1 = args.batch_size, args.grad_accum
        B_s2, GA_s2 = args.batch_size, args.grad_accum
    elif vram_gb >= 35:
        B_s1, GA_s1 = 16, 1
        B_s2, GA_s2 = 16, 1
    elif vram_gb >= 20:
        B_s1, GA_s1 = 12, 2
        B_s2, GA_s2 = 8, 2
    else:
        B_s1, GA_s1 = 8, 2
        B_s2, GA_s2 = 4, 4

    print(
        f"=== MOHAWK/RADLADS Pure-RNN Distillation (`GenDeltaVFirst` + Layer-28 Calc/VM Experts) ===\n"
        f"  GPU        : {torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU'} ({vram_gb:.1f} GB) | AMP={amp_dtype}\n"
        f"  Teachers   : Stage1={args.base_teacher} | Stage2={args.kd_teacher}\n"
        f"  Schedule   : S1={args.stage1_steps} steps (B={B_s1}x{GA_s1}) | S2={args.stage2_steps} steps (B={B_s2}x{GA_s2}) | S3={args.stage3_rounds} FTPO rounds",
        flush=True,
    )
    if dev.type == "cuda":
        has_native_gpu_kernels()

    # 1. Load digit-safe SmolLM2 tokenizer (49,152 vocab, eos_id=0, <|im_end|>=2)
    tok_p = Path("results_gpu/smollm2_tokenizer.json")
    if not tok_p.exists():
        import urllib.request
        tok_p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            f"https://huggingface.co/{args.base_teacher}/resolve/main/tokenizer.json", tok_p
        )
    tok = CorpusBPETokenizer.load(tok_p)
    verify_nalu_data(tok, n_samples=100)
    verify_vm_data(tok, n_samples=100)

    # 2. Build clean ChatML + casual/typo teacher chats + factual corpus
    casual_chats = generate_casual_teacher_chats(
        args.kd_teacher, dev, amp_dtype, Path("data/distill_smollm2/casual_teacher_chats.json")
    )
    train_seqs, valid_seqs, val_prompts = build_distill_sequences(tok, casual_chats, seq_len=args.seq_len)

    # 3. Build 100% Pure Dense `GenDeltaVFirst` Student (0 attention layers, 0 KV cache, 5.16 MB state!)
    kw = dict(
        vocab_size=tok.vocab_size,
        d_model=576,
        n_layers=30,
        n_heads=9,
        d_ff=1536,
        cell_kind="gendelta_vfirst",
        conv_kernel=4,
        eos_id=EOS_ID,
        calc_expert_layer=28,
        vm_expert_layer=28,
        calc_digits=24,
        vm_max_cycles=2048,
        stable_gates=True,
        gate_mode="long_stable",
        detach_router_input=True,
        rms_norm_eps=1e-5,
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    student = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    n_params = sum(p.numel() for p in student.parameters())
    state_kb = student.state_memory_kb()
    print(f"  Student    : {n_params:,} params | O(1) State = {state_kb/1024:.2f} MB | 0 Attention Layers!", flush=True)

    # 4. Load Stage-1 Teacher (`SmolLM2-135M-Instruct`) and perform exact MOHAWK weight transplant!
    teacher_135m = AutoModelForCausalLM.from_pretrained(args.base_teacher, torch_dtype=amp_dtype).to(dev).eval()
    for p in teacher_135m.parameters():
        p.requires_grad_(False)
    transplant_smollm2_to_pure_rnn(teacher_135m, student)

    # Register forward hooks on all 30 teacher `self_attn` modules to capture exact (normed_in, attn_out)
    hook_in: list[torch.Tensor | None] = [None] * 30
    hook_out: list[torch.Tensor | None] = [None] * 30
    hooks = []
    for l_idx, layer in enumerate(teacher_135m.model.layers):
        def _make_hook(li: int):
            def _hk(_mod, h_args, h_kwargs, out):
                hin = h_args[0] if h_args else h_kwargs["hidden_states"]
                hout = out[0] if isinstance(out, tuple) else out
                hook_in[li] = hin.detach()
                hook_out[li] = hout.detach()
            return _hk
        hooks.append(layer.self_attn.register_forward_hook(_make_hook(l_idx), with_kwargs=True))

    # =========================================================================
    # STAGE 1: MOHAWK PARALLEL PER-LAYER ATTENTION-OUTPUT ALIGNMENT
    # =========================================================================
    print(f"\n{'='*78}\nSTAGE 1: Parallel Per-Layer Attention -> GenDeltaVFirst Alignment ({args.stage1_steps} steps)\n{'='*78}", flush=True)
    for n, p in student.named_parameters():
        p.requires_grad_(".cell." in n)
    s1_params = [p for p in student.parameters() if p.requires_grad]
    opt_s1 = torch.optim.AdamW(s1_params, lr=args.stage1_lr, betas=(0.9, 0.95), weight_decay=0.01)
    scaler_s1 = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng_s1 = np.random.default_rng(args.seed + 10)
    t_start = time.perf_counter()
    s1_hist: list[dict[str, Any]] = []

    pre_s1_ppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, n_batches=12, batch_size=8))
    print(f"  [Stage 1 Step 0] Untrained RNN Cells Val PPL = {pre_s1_ppl:.2f}", flush=True)

    mse_acc = cos_acc = 0.0
    cnt = 0
    for step in range(1, args.stage1_steps + 1):
        cur_lr = cosine_lr(step, args.stage1_steps, args.stage1_lr, warmup_frac=0.05, min_ratio=0.05)
        for pg in opt_s1.param_groups:
            pg["lr"] = cur_lr
        opt_s1.zero_grad(set_to_none=True)
        step_mse = step_cos = 0.0

        for _ in range(GA_s1):
            x, _, attn_mask = sample_padded_batch(train_seqs, B_s1, args.seq_len, rng_s1, dev)
            with torch.no_grad():
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    _ = teacher_135m(input_ids=x, attention_mask=attn_mask, use_cache=False)

            mask3 = attn_mask.unsqueeze(-1).float()
            denom_tok = mask3.sum().clamp_min(1.0)
            v_first_s: torch.Tensor | None = None
            layer_losses: list[torch.Tensor] = []
            cos_vals: list[float] = []

            for l_idx in range(30):
                hin = hook_in[l_idx]
                tgt = hook_out[l_idx]
                assert hin is not None and tgt is not None
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    pred, vf_out = student.blocks[l_idx].cell(
                        hin, doc_ids=None, reset_mask=None, v_first=(None if l_idx == 0 else v_first_s)
                    )
                if l_idx == 0:
                    v_first_s = vf_out.detach()
                pf, tf = pred.float(), tgt.float()
                diff_sq = ((pf - tf).pow(2) * mask3).sum() / (denom_tok * pf.size(-1))
                tgt_var = (tf.pow(2) * mask3).sum() / (denom_tok * pf.size(-1))
                layer_losses.append(diff_sq / (tgt_var + 1e-4))
                with torch.no_grad():
                    c = F.cosine_similarity(pf, tf, dim=-1)
                    cos_vals.append(float((c * attn_mask.float()).sum().item() / attn_mask.float().sum().clamp_min(1.0).item()))

            loss_s1 = torch.stack(layer_losses).mean() / float(GA_s1)
            if torch.isfinite(loss_s1):
                if use_scaler:
                    scaler_s1.scale(loss_s1).backward()
                else:
                    loss_s1.backward()
                step_mse += float(loss_s1.item())
                step_cos += float(np.mean(cos_vals)) / float(GA_s1)
            for l_idx in range(30):
                hook_in[l_idx] = None
                hook_out[l_idx] = None

        if use_scaler:
            scaler_s1.unscale_(opt_s1)
            gn = torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
            if torch.isfinite(gn):
                scaler_s1.step(opt_s1)
            scaler_s1.update()
        else:
            gn = torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
            if torch.isfinite(gn):
                opt_s1.step()

        mse_acc += step_mse
        cos_acc += step_cos
        cnt += 1
        if step % 200 == 0 or step == args.stage1_steps:
            vppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, n_batches=16, batch_size=8))
            el = (time.perf_counter() - t_start) / 60.0
            row = {
                "step": step,
                "rel_mse": round(mse_acc / cnt, 4),
                "mean_cos": round(cos_acc / cnt, 4),
                "val_ppl": round(vppl, 2),
                "min": round(el, 1),
            }
            s1_hist.append(row)
            print(
                f"  [S1 step {step:4d}/{args.stage1_steps}] ({el:4.1f}m) | rel_mse={row['rel_mse']:.4f} | "
                f"cos={row['mean_cos']:.4f} | End2End Val PPL={vppl:.2f}",
                flush=True,
            )
            mse_acc = cos_acc = 0.0
            cnt = 0

    for h in hooks:
        h.remove()
    del teacher_135m, opt_s1, scaler_s1
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("  [Stage 1 Complete — Live Preview Before Stage-2 1.7B Logit KD]:", flush=True)
    print_live_chat_tests(student, tok, dev)

    # =========================================================================
    # STAGE 2: END-TO-END TOP-128 LOGIT KD (`SmolLM2-1.7B-Instruct`) + LAYER-28 EXPERTS
    # =========================================================================
    print(f"\n{'='*78}\nSTAGE 2: End-to-End 1.7B Top-128 Logit Distillation + Layer-28 Calc/VM Experts ({args.stage2_steps} steps)\n{'='*78}", flush=True)
    teacher_kd = AutoModelForCausalLM.from_pretrained(args.kd_teacher, torch_dtype=amp_dtype).to(dev).eval()
    for p in teacher_kd.parameters():
        p.requires_grad_(False)

    # Unfreeze ALL trainable parameters (keeping `.alu.` frozen by construction)
    for n, p in student.named_parameters():
        if ".alu." in n:
            p.requires_grad_(False)
        else:
            p.requires_grad_(True)

    cell_p, exp_r_p, exp_out_p, bb_p = [], [], [], []
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if "calc_expert" in n or "vm_expert" in n:
            if "read_out_proj" in n or "ctx_out_proj" in n:
                exp_out_p.append(p)
            else:
                exp_r_p.append(p)
        elif ".cell." in n:
            cell_p.append(p)
        else:
            bb_p.append(p)

    opt_s2 = torch.optim.AdamW(
        [
            {"params": bb_p, "lr_scale": 0.4, "weight_decay": 0.02},       # Gentle preservation of 2T-token FFNs & emb
            {"params": cell_p, "lr_scale": 1.2, "weight_decay": 0.01},     # Full adaptation of 30 Pure-RNN cells
            {"params": exp_r_p, "lr_scale": 4.0, "weight_decay": 0.01},    # Fast detached Layer-28 router learning!
            {"params": exp_out_p, "lr_scale": 8.0, "weight_decay": 0.0},   # Zero-WD high-LR readout/ctx for ChatML!
        ],
        lr=args.stage2_lr,
        betas=(0.9, 0.95),
    )
    scaler_s2 = torch.amp.GradScaler("cuda", enabled=use_scaler)
    rng_s2 = np.random.default_rng(args.seed + 20)
    calc_packer = ChatAwareNALUPacker(tok, args.seq_len, np.random.default_rng(args.seed + 21), chat_format="chatml")
    vm_packer = ChatAwareVMPacker(tok, args.seq_len, np.random.default_rng(args.seed + 22), chat_format="chatml")
    dice_id_seqs = get_dice_identity_token_seqs(tok, chat_format="chatml")

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_p = ckpt_dir / f"{args.save_prefix}_best.pt"
    best_ppl = float("inf")

    kd_s = ce_s = rt_s = 0.0
    cnt = 0
    s2_hist: list[dict[str, Any]] = []
    t_s2 = time.perf_counter()
    T_KD = 2.0
    TOP_K = 128

    for step in range(1, args.stage2_steps + 1):
        cur_lr = cosine_lr(step, args.stage2_steps, args.stage2_lr, warmup_frac=0.05, min_ratio=0.05)
        for pg in opt_s2.param_groups:
            pg["lr"] = cur_lr * pg["lr_scale"]

        opt_s2.zero_grad(set_to_none=True)
        m_kd = m_ce = m_rt = 0.0
        step_ok = True

        # Microbatches 1..GA_s2: Pure-RNN ChatML + Factual Distillation against 1.7B Teacher!
        for _ in range(GA_s2):
            x, y, attn_mask = sample_padded_batch(train_seqs, B_s2, args.seq_len, rng_s2, dev)
            B, T = x.shape
            with torch.no_grad():
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    t_lg = teacher_kd(input_ids=x, attention_mask=attn_mask, use_cache=False).logits
                top_vals, top_idx = torch.topk(t_lg.float(), k=TOP_K, dim=-1)
                del t_lg

            c_nop = make_story_nop_targets(B, T, dev)
            v_nop = make_vm_nop_targets(B, T, dev)
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                s_lg, _, r_nop = student(
                    x, isolate_docs=False, calc_targets=c_nop, vm_targets=v_nop, return_router_loss=True
                )

            # Exact Top-128 Soft-Logit KL + Hard-Target CE on valid tokens!
            valid = (y != -100)
            s_top = torch.gather(s_lg.float(), dim=-1, index=top_idx)
            p_t = F.softmax(top_vals / T_KD, dim=-1)
            lp_t = F.log_softmax(top_vals / T_KD, dim=-1)
            lp_s = F.log_softmax(s_top / T_KD, dim=-1)
            kl_tok = (p_t * (lp_t - lp_s)).sum(dim=-1) * (T_KD * T_KD)
            l_kd = kl_tok[valid].mean() if valid.any() else torch.zeros((), device=dev)
            l_ce = F.cross_entropy(s_lg.float().reshape(-1, s_lg.size(-1)), y.reshape(-1), ignore_index=-100)
            loss_lm = (0.75 * l_kd + 0.25 * l_ce + 0.15 * r_nop) / float(GA_s2)

            if not torch.isfinite(loss_lm):
                step_ok = False
                del s_lg, s_top, top_vals, top_idx, l_kd, l_ce, r_nop, loss_lm
                break
            if use_scaler:
                scaler_s2.scale(loss_lm).backward()
            else:
                loss_lm.backward()
            m_kd += float(l_kd.item()) / GA_s2
            m_ce += float(l_ce.item()) / GA_s2
            m_rt += float(r_nop.item()) / GA_s2
            del s_lg, s_top, top_vals, top_idx, l_kd, l_ce, r_nop, loss_lm

        # Joint Detached Layer-28 CalcExpert & VMExpert Step (every step, B=2 each -> 4x more joint VM/Calc tokens
        # while backbone is unfrozen so Layers 0..27 co-adapt cleanly to Python VM syntax + conversational math!)
        if step_ok:
            xc, yc, calc_act = calc_packer.sample_batch(2, dev)
            xv, yv, vm_act = vm_packer.sample_batch(2, dev)
            xe = torch.cat([xc, xv], dim=0)
            c_nop_v = make_story_nop_targets(2, args.seq_len, dev)
            v_nop_c = make_vm_nop_targets(2, args.seq_len, dev)
            calc_t = {k: torch.cat([calc_act[k], c_nop_v[k]], dim=0) for k in calc_act}
            vm_t = {k: torch.cat([v_nop_c[k], vm_act[k]], dim=0) for k in vm_act}
            with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                e_lg, _, r_exp = student(
                    xe, isolate_docs=True, calc_targets=calc_t, vm_targets=vm_t, return_router_loss=True
                )
            V = e_lg.size(-1)
            l_ec = F.cross_entropy(e_lg[:2].float().reshape(-1, V), yc.reshape(-1), ignore_index=-100)
            l_ev = F.cross_entropy(e_lg[2:].float().reshape(-1, V), yv.reshape(-1), ignore_index=-100)
            loss_exp = 0.35 * l_ec + 0.35 * l_ev + 1.00 * r_exp
            # Periodic native Dice identity CE step (every 5th step, no teacher KD override -> bakes in Dice identity!)
            if step % 5 == 0 and dice_id_seqs:
                xd, yd, _ = sample_padded_batch(dice_id_seqs, 2, args.seq_len, rng_s2, dev)
                c_nop_d = make_story_nop_targets(2, args.seq_len, dev)
                v_nop_d = make_vm_nop_targets(2, args.seq_len, dev)
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    d_lg, _, r_d = student(xd, isolate_docs=True, calc_targets=c_nop_d, vm_targets=v_nop_d, return_router_loss=True)
                l_dice = F.cross_entropy(d_lg.float().reshape(-1, V), yd.reshape(-1), ignore_index=-100)
                loss_exp = loss_exp + 0.35 * l_dice + 0.50 * r_d
            if torch.isfinite(loss_exp):
                if use_scaler:
                    scaler_s2.scale(loss_exp).backward()
                else:
                    loss_exp.backward()
                m_rt += float(r_exp.item())
            del e_lg, r_exp, l_ec, l_ev, loss_exp

        if not step_ok:
            opt_s2.zero_grad(set_to_none=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            continue

        if use_scaler:
            scaler_s2.unscale_(opt_s2)
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            if torch.isfinite(gn):
                scaler_s2.step(opt_s2)
            scaler_s2.update()
        else:
            gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            if torch.isfinite(gn):
                opt_s2.step()

        kd_s += m_kd
        ce_s += m_ce
        rt_s += m_rt
        cnt += 1

        if step % 250 == 0 or step == args.stage2_steps:
            vppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, n_batches=20, batch_size=8))
            el = (time.perf_counter() - t_s2) / 60.0
            row = {
                "step": step,
                "kd_loss": round(kd_s / cnt, 4),
                "ce_loss": round(ce_s / cnt, 4),
                "rt_loss": round(rt_s / cnt, 4),
                "val_ppl": round(vppl, 2),
                "min": round(el, 1),
            }
            s2_hist.append(row)
            if vppl < best_ppl:
                best_ppl = vppl
                torch.save({"step": step, "val_ppl": best_ppl, "model_kwargs": kw, "state_dict": export_fp16_state_dict(student)}, best_p)
            print(
                f"  [S2 step {step:4d}/{args.stage2_steps}] ({el:4.1f}m) | kd={row['kd_loss']:.3f} ce={row['ce_loss']:.3f} "
                f"rt={row['rt_loss']:.3f} | Val PPL={vppl:.2f} (best={best_ppl:.2f})",
                flush=True,
            )
            if step % 500 == 0 or step == args.stage2_steps:
                print_live_chat_tests(student, tok, dev)
            kd_s = ce_s = rt_s = 0.0
            cnt = 0

    del teacher_kd, opt_s2, scaler_s2
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Invariant #2: Automatic Frozen-Backbone Layer-28 Expert Convergence Gate (0.0000 chat drift!
    # Auto-mixes 50/50 ChatML + narrative prose negatives and verifies conversational replies + rt<=0.05!)
    frozen_backbone_expert_converge(
        student, tok, dev, chat_format="chatml", nop_seqs=train_seqs[:600],
        max_steps=1500, batch_size=24, seq_len=args.seq_len, lr=2.0e-3, target_rt=0.05, seed=args.seed,
    )

    # =========================================================================
    # STAGE 3: SURGICAL 2-ROUND CHATML ANTIDOOM FTPO (FREEZING LAYER-28 EXPERTS)
    # =========================================================================
    ad_hist: list[dict[str, Any]] = []
    chat_stops = (EOS_ID, IM_END_ID)
    pre_ad = eval_doom_loops_greedy(student, tok, val_prompts[:32], dev, max_new_tokens=96, stop_ids=chat_stops)
    print(
        f"\n{'='*78}\nSTAGE 3: Surgical ChatML Antidoom FTPO ({args.stage3_rounds} rounds) | "
        f"Pre-FTPO Greedy Loop={pre_ad['doom_loop_rate']:.1f}% (U4={pre_ad['mean_unique_4gram']:.1f}%)\n{'='*78}",
        flush=True,
    )
    if args.stage3_rounds > 0 and pre_ad["doom_loop_rate"] > 5.0:
        for n, p in student.named_parameters():
            if "calc_expert" in n or "vm_expert" in n or ".alu." in n:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
        opt_ad = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=5.0e-5, betas=(0.9, 0.95), weight_decay=0.01)
        scaler_ad = torch.amp.GradScaler("cuda", enabled=use_scaler)
        # Build 128 harvest ChatML prompts from train_seqs
        tr_ad_prompts: list[str] = []
        for s in train_seqs:
            txt = tok.tok.decode(s, skip_special_tokens=False)
            if "<|im_start|>assistant\n" in txt:
                pr = txt.split("<|im_start|>assistant\n", 1)[0] + "<|im_start|>assistant\n"
                if 24 <= len(pr) <= 240:
                    tr_ad_prompts.append(pr)
            if len(tr_ad_prompts) >= 128:
                break
        pool: list[dict[str, Any]] = []
        rng_ad = np.random.default_rng(args.seed + 30)
        for rd in range(1, args.stage3_rounds + 1):
            new_p = harvest_antidoom_pairs(
                student, tok, tr_ad_prompts, dev, max_new_tokens=96, cache_ref_logits=True, stop_ids=chat_stops
            )
            pool.extend(new_p)
            if not pool:
                break
            student.train()
            for s in range(1, 21):
                pick = [pool[int(i)] for i in rng_ad.integers(0, len(pool), size=min(8, len(pool)))]
                opt_ad.zero_grad(set_to_none=True)
                l_ad, _ = ftpo_step_cached(student, pick, dev, beta=0.35, kl_anchor=0.25)
                if torch.isfinite(l_ad):
                    if use_scaler:
                        scaler_ad.scale(l_ad).backward()
                        scaler_ad.unscale_(opt_ad)
                        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                        if torch.isfinite(gn):
                            scaler_ad.step(opt_ad)
                        scaler_ad.update()
                    else:
                        l_ad.backward()
                        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                        if torch.isfinite(gn):
                            opt_ad.step()
            mid_ad = eval_doom_loops_greedy(student, tok, val_prompts[:32], dev, max_new_tokens=96, stop_ids=chat_stops)
            ad_hist.append({"round": rd, "harvested": len(new_p), "loop_rate": mid_ad["doom_loop_rate"], "u4": mid_ad["mean_unique_4gram"]})
            print(f"  [FTPO Round {rd}] harvested={len(new_p)} | Val-32 Greedy Loop={mid_ad['doom_loop_rate']:.1f}% | U4={mid_ad['mean_unique_4gram']:.1f}%", flush=True)

    final_ppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, n_batches=24, batch_size=8))
    post_ad = eval_doom_loops_greedy(student, tok, val_prompts[:32], dev, max_new_tokens=96, stop_ids=chat_stops)
    zft = eval_zero_false_alu_entries(student, tok, dev, n_stories=20)
    print("\n=== FINAL LIVE CHAT + EXPERT TESTS ===", flush=True)
    showcase = print_live_chat_tests(student, tok, dev)

    # Export clean FP16 & CPU INT8 checkpoints (keeping Layer-28 `.alu.` exact FP32!)
    fp16_path = ckpt_dir / f"{args.save_prefix}_fp16.pt"
    int8_path = ckpt_dir / f"{args.save_prefix}_int8.pt"
    meta_common = {
        "name": args.save_prefix,
        "corpus": "smollm2_135m_mohawk+smollm2_1.7b_kd+no_robots+clean_smoltalk+cosmo+simplewiki+layer28_experts",
        "chat_format": "chatml",
        "stop_token_ids": [EOS_ID, IM_END_ID],
        "model_kwargs": kw,
        "tokenizer_path": tok_p.as_posix(),
        "val_ppl": round(final_ppl, 2),
        "antidoom_ftpo": True,
        "weight_space_alu": True,
        "weight_space_vm": True,
        "summary": {
            "val_ppl": round(final_ppl, 2),
            "greedy_loop_rate": post_ad["doom_loop_rate"],
            "greedy_unique_4gram": post_ad["mean_unique_4gram"],
            "spurious_execs_20": int(zft["spurious_alu_execs"]),
        },
    }
    torch.save({**meta_common, "arch": "frontier_pure_rnn", "state_dict": export_fp16_state_dict(student)}, fp16_path)

    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in student.state_dict().items()})
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
    torch.save({**meta_common, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, int8_path)

    wall_min = round((time.perf_counter() - t_start) / 60.0, 2)
    report = {
        **meta_common,
        "params": n_params,
        "state_kb": state_kb,
        "wall_minutes": wall_min,
        "fp16_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        "int8_mb": round(int8_path.stat().st_size / (1024 * 1024), 2),
        "stage1_history": s1_hist,
        "stage2_history": s2_hist,
        "stage3_antidoom": ad_hist,
        "showcase": showcase,
    }
    res_p = out_dir / f"{args.save_prefix}_metrics.json"
    res_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n=== MOHAWK + 1.7B DISTILLATION COMPLETE ({wall_min:.1f} min) ===\n"
        f"  Val PPL={final_ppl:.2f} | Greedy Loop={post_ad['doom_loop_rate']:.1f}% (U4={post_ad['mean_unique_4gram']:.1f}%) | Spurious={zft['spurious_alu_execs']}/20\n"
        f"  FP16: {fp16_path} ({report['fp16_mb']} MB) | CPU INT8: {int8_path} ({report['int8_mb']} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
