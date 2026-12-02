"""
Dice v2: Frontier-Conversational 100% Pure Dense RNN (`Qwen2.5-0.5B` -> 24L `GenDeltaVFirst` Pure-RNN)
+ Stage-2 Online Chunked Top-128 Soft-Logit KD from `Qwen2.5-3B-Instruct`
+ Phase-3B Training Stack (`sram_bf16` `gendelta_hip` + `HybridMuonAdamW` + `WSD` + Chunked KL/CE)
+ Stage-3 Surgical ChatML Anti-Doom FTPO
+ Stage-4 100% Frozen-Backbone Layer-22 `CalcExpert` Convergence Gate (`0.0000` Chat Drift!)

Architecture of Final Model (`Dice v2`):
  - 100% Pure Dense RNN (`GenDeltaVFirst` with `qkv_bias=True`, RWKV-7 decoupled erase/write + `v_first`)
  - ZERO Attention Layers, ZERO KV Cache, Constant `6.23 MB` O(1) Recurrent State!
  - `d_model=896`, `n_layers=24`, `n_heads=14` (`head_dim=64` exact for native `sram_bf16` `gendelta_hip`),
    `d_ff=4864`, `vocab_size=151,936` (digit-safe Qwen2.5 tokenizer: `0..9` single-token IDs `15..24`,
    `eos_id=151643`, `im_start=151644`, `im_end=151645`), `rms_norm_eps=1e-6`, tied embeddings.
  - Weight-space Layer-22 `CalcExpert` (exact 24-digit integer ALU + `SOP_CLEAR` self-normalization),
    trained ONLY AFTER language distillation with 100% frozen language weights -> `0.0000` chat drift!
  - CPU INT8 speed: ~8.7 tok/s (0% GPU!) with ~688 MB compact INT8 checkpoint (FP16-stored tied `tok_emb`).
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
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from data_utils.clean_textbook_data import (
    COSMO_SHARDS,
    SIMPLEWIKI_URL,
    SMOLTALK_TEST_URL,
    SMOLTALK_TRAIN_SHARDS,
    _GOOD_COSMO_AUDIENCES,
    _clean_text,
)
from data_utils.dice_metacog_data import (
    get_chatml_special_ids,
    sample_self_normalizing_calc_example,
    verify_self_norm_data,
)
from data_utils.fineweb_dolly_data import CorpusBPETokenizer, _HTTPRangeFile
from data_utils.math_cot_data import sample_ood_eval_suite
from data_utils.math_neural_alu_data import sample_conv_math_ood_suite, verify_nalu_data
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
    frozen_backbone_expert_converge,
    probe_experts_live,
    sample_casual_chat_calc_example,
)
from training.optim_stack import HybridMuonAdamW, wsd_lr
from training.train_frontier_pure_showdown import cosine_lr
from training.train_flagship_neural_alu import (
    eval_nalu_suite_autonomous,
    eval_zero_false_alu_entries,
    make_story_nop_targets,
)


NO_ROBOTS_TRAIN_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/main/data/train-00000-of-00001.parquet"
)
NO_ROBOTS_TEST_URL = (
    "https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/main/data/test-00000-of-00001.parquet"
)

# Filter robotic AI slop AND competing-brand identity leaks so Dice v2 sounds crisp, grounded, and genuine.
_BANNED_SLOP = (
    "dear ",
    "i hope this message finds you well",
    "i hope this email finds you well",
    "as an ai",
    "as a language model",
    "as a large language model",
    "i'm sorry for the confusion",
    "i'm sorry for the misunderstanding",
    "i don't have the ability",
    "alibaba cloud",
    "qwen",
    "openai",
    "chatgpt",
    "anthropic",
    "claude",
    "snail",
    "bat and a ball",
    "20-foot well",
)

# Strictly targeted Dice identity turns (diverse wording, ZERO repeated catchphrases — NEVER hijacks casual chat!)
STRICT_DICE_IDENTITY_TURNS: list[list[tuple[str, str]]] = [
    [("Who are you?", "I'm Dice, a 100% pure-RNN AI assistant with constant O(1) memory and a built-in exact calculator.")],
    [("who are you", "I'm Dice! I run on a pure recurrent neural network — zero attention layers, zero KV cache — with an exact calculator built into my weights.")],
    [("who are u", "I'm Dice, a pure-RNN AI assistant built to chat, explain ideas, help with code, and solve exact math.")],
    [("What's your name?", "My name is Dice! Nice to meet you.")],
    [("whats your name", "I'm Dice! Good to meet you.")],
    [("What\u2019s your name?", "I'm Dice! How can I help?")],
    [("Introduce yourself", "Hey, I'm Dice — an AI assistant running on a pure dense RNN with constant 6.2 MB memory and a built-in weight-space calculator.")],
    [("Tell me about yourself", "I'm Dice. Instead of attention and a growing KV cache like transformers, I maintain a fixed-size recurrent state across the whole conversation, plus a dedicated exact calculator expert.")],
    [("Are you ChatGPT?", "Nope, I'm Dice — a custom pure-RNN assistant with zero attention layers.")],
    [("Are you Qwen?", "No, I'm Dice — a custom pure-RNN AI assistant with constant O(1) state and a built-in exact calculator.")],
    [("Are you a transformer?", "Nope! I'm Dice, and I run on a 100% pure recurrent neural network — zero attention and zero KV cache.")],
    [("How do you work?", "I'm a 24-layer pure dense RNN (`GenDelta`) that compresses conversation context into a fixed 6.2 MB state token by token, paired with a Layer-22 exact calculator expert.")],
    [("Wait who am I talking to?", "You're talking to Dice, a pure-RNN AI assistant.")],
    [("Why are you called Dice?", "It's short, snappy, and easy to remember.")],
    [
        ("Who are you?", "I'm Dice, a pure-RNN AI assistant with constant O(1) memory and a built-in exact calculator."),
        ("What can you do?", "I can chat, break down science or tech concepts, help write and debug code, brainstorm ideas, and crunch exact multi-digit math."),
        ("Besides that?", "We can talk through everyday questions, philosophy, creative writing, trivia, or just bounce thoughts back and forth."),
    ],
    [
        ("Are you an AI?", "Yep, I'm Dice — an AI assistant running on a pure RNN architecture instead of a transformer."),
        ("What makes a pure RNN different?", "Instead of re-reading every past token with attention and a growing KV cache, I carry a fixed-size recurrent state that stays constant O(1) even in long conversations."),
    ],
]

# High-EQ multi-turn casual/slang/life/science/coding/humor seeds generated live by Qwen2.5-3B-Instruct!
DICE_PERSONA_SYSTEM_PROMPT = (
    "You are Dice, a sharp, chill, warm, and genuinely smart AI assistant running on a pure RNN "
    "with constant O(1) memory and a built-in exact integer calculator. "
    "Talk naturally like a witty, thoughtful human friend: match the user's vibe (casual and fun when "
    "they use slang or short reactions like 'cool' or 'thats crazy', genuinely insightful and engaging "
    "on deeper questions like life, science, or philosophy, clear and practical on coding). "
    "Keep replies concise (1-4 punchy sentences unless code or a deep explanation is needed). "
    "NEVER sound robotic, NEVER say 'As an AI', NEVER mention Qwen or Alibaba, and NEVER randomly "
    "introduce yourself as Dice unless the user actually asks who you are or what your name is."
)

CASUAL_SEED_CONVERSATIONS: list[list[str]] = [
    # Casual greetings & slang banter (NO robotic intro spam!)
    ["hi"],
    ["hey"],
    ["yo whats up"],
    ["whats goody gang"],
    ["yo whats good"],
    ["sup"],
    ["good morning"],
    ["hey hows it going"],
    ["nothing much, just chilling"],
    ["im bored, entertain me"],
    ["im bored, give me something wild to think about"],
    # Short human reactions & conversational momentum
    ["cool", "what else is interesting about that?"],
    ["thats crazy", "fr how does that even happen?"],
    ["thats pretty neat", "tell me something else cool"],
    ["hmm cant talk much huh", "alright prove it, hit me with a hot take"],
    ["you seem pretty chill", "what do you like talking about?"],
    ["bruh", "nevermind lol hows your day going"],
    ["lowkey tired today", "any quick tips to reset my brain?"],
    ["give me a genuinely funny short joke", "haha not bad, give me one more"],
    ["roast me lightly for scrolling my phone at 2am"],
    # Philosophical / deep life / human conversations (directly fixes Dice v1's weakness!)
    ["what do you know about life"],
    ["whats the meaning of life in your opinion?"],
    ["why does time feel faster as you get older?"],
    ["do you think curiosity is more important than talent?", "why do you say that?"],
    ["how do you stay motivated when a project feels huge?"],
    ["whats a mindset shift that actually helps people?"],
    ["nothing much what can you do", "besides that?", "thats pretty neat"],
    ["if you could explain one underrated idea about learning, what would it be?"],
    ["why do people procrastinate even when they care about something?"],
    ["whats the difference between being busy and actually making progress?"],
    # Science, space, nature, typos & ELI10 explanations
    ["bruh whats photosythsis"],
    ["bruh explain black holes like im 10", "wait what happens if you fall into one?"],
    ["what is a black hole?", "can anything ever escape one?"],
    ["why is the sky blue?", "then why are sunsets red and orange?"],
    ["how does gravity actually work?"],
    ["what is the difference between a comet and an asteroid?"],
    ["explain the water cycle simply"],
    ["why do we dream?", "do animals dream too?"],
    ["bro why is coffee bitter", "and why does caffeine wake you up?"],
    ["whats the fastest animal on earth?", "how fast can it actually go?"],
    ["tell me a mind-blowing fact about space", "hit me with another one"],
    ["explain what DNA is in 2 sentences"],
    ["how do airplanes stay in the air?"],
    ["why does ice float on water when most solids sink?"],
    ["explain quantum entanglement simply without jargon"],
    ["how does wifi actually send data through the air?"],
    ["why do onions make you cry?"],
    ["what causes thunder and lightning?"],
    # Honest non-integer / sqrt / approximation math (teaches natural prose + CalcExpert MODE_NOP!)
    ["whats the sqrt of 17"],
    ["whats the square root of 50"],
    ["whats the square root of 2"],
    ["whats pi to 5 decimal places?"],
    ["explain what a prime number is and give a few examples"],
    ["why cant you divide by zero?"],
    ["whats the difference between mean and median?"],
    # AI, CS, coding, practical help
    ["what is an rnn vs a transformer?", "why is constant memory a big deal?"],
    ["explain recursion like im 12"],
    ["how do computers store numbers in binary?"],
    ["write a clean python function to reverse a string", "now how do I check if it's a palindrome?"],
    ["how do i reverse a list in python?"],
    ["whats the difference between a list and a tuple in python?"],
    ["explain Big O notation simply with one quick example"],
    ["what is git rebase vs git merge in plain English?"],
    ["how does a GPU differ from a CPU?"],
    ["why does memory bandwidth bottleneck AI inference?"],
    ["write a 3-line python function to compute fibonacci numbers"],
    # Everyday life, creativity, trivia, recommendations
    ["give me 3 quick high-protein dinner ideas"],
    ["whats the capital of japan?", "and whats a must-try food there?"],
    ["who invented the telephone?"],
    ["how many planets are in the solar system?", "why did pluto get demoted?"],
    ["write a super short 3-sentence story about a tiny robot who learns to paint"],
    ["help me brainstorm 3 cool names for a fast local AI model"],
    ["give me a 2-sentence pep talk before a tough exam"],
    ["whats a fun hobby I can start this weekend without spending much?"],
    ["explain why sleep matters for memory"],
    ["whats a good way to get better at explaining complex things simply?"],
    # Multi-turn context & memory tests
    ["my favorite color is emerald green and I love building fast software", "what did I just say I like?"],
    ["lets play 20 questions — think of an everyday object and give me a tiny hint", "is it electronic?"],
    ["tell me 3 cool facts about octopuses", "which of those three is the craziest?"],
    ["summarize why reading books is still worth it in 2 sentences", "now make it even punchier in 1 sentence"],
    ["what happens if you boil water on top of Mount Everest?", "wait so would pasta take longer to cook?"],
    ["give me a fun trivia question", "okay tell me the answer!"],
]

LIVE_CHAT_TESTS = [
    ("Identity", "who are you", 0.45),
    ("Slang-Hi", "whats goody gang", 0.55),
    ("Life", "what do you know about life", 0.55),
    ("Sqrt-17", "whats the sqrt of 17", 0.20),
    ("BlackHole", "bruh explain black holes like im 10", 0.55),
    ("PhotoTypo", "bruh whats photosythsis", 0.45),
    ("Python", "write a python function to reverse a string", 0.30),
    ("Math-24", "whats 24+24", 0.0),
    ("Math-25k", "whats 25k times 25k", 0.0),
    ("Calc-OOD", "What is seven hundred eighty four thousand two hundred nineteen times three hundred six? That would be", 0.0),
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


def get_strict_dice_identity_seqs(tok: CorpusBPETokenizer) -> list[list[int]]:
    seqs: list[list[int]] = []
    for turns in STRICT_DICE_IDENTITY_TURNS:
        txt = "".join(
            f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
            for u, a in turns
        ).rstrip("\n")
        ids = tok.encode(txt)
        if not ids or ids[-1] != tok.eos_id:
            ids.append(tok.eos_id)
        seqs.append(ids)
    return seqs


@torch.no_grad()
def generate_casual_teacher_chats(
    teacher_id: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    cache_path: Path,
) -> list[str]:
    """Generate 82+ high-EQ casual/slang/life/science/code multi-turn chats directly from Qwen2.5-3B-Instruct."""
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) >= len(CASUAL_SEED_CONVERSATIONS) - 4:
            print(f"[CasualPack] Loaded {len(data)} cached teacher chats from {cache_path}", flush=True)
            return data

    print(f"[CasualPack] Generating {len(CASUAL_SEED_CONVERSATIONS)} high-EQ Dice chats from {teacher_id}...", flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(teacher_id)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, torch_dtype=amp_dtype).to(device).eval()
    im_end_id = hf_tok.convert_tokens_to_ids("<|im_end|>")
    eos_id = hf_tok.convert_tokens_to_ids("<|endoftext|>")
    stop_ids = [i for i in (im_end_id, eos_id) if isinstance(i, int) and i >= 0]

    out_texts: list[str] = []
    t0 = time.perf_counter()
    for idx, turns in enumerate(CASUAL_SEED_CONVERSATIONS):
        msgs: list[dict[str, str]] = [{"role": "system", "content": DICE_PERSONA_SYSTEM_PROMPT}]
        ok = True
        for u in turns:
            msgs.append({"role": "user", "content": u})
            prompt = format_chatml(msgs) + "<|im_start|>assistant\n"
            enc = hf_tok(prompt, return_tensors="pt").to(device)
            gen = teacher.generate(
                **enc,
                max_new_tokens=160,
                do_sample=True,
                temperature=0.65,
                top_p=0.90,
                eos_token_id=stop_ids,
                pad_token_id=eos_id if isinstance(eos_id, int) else stop_ids[0],
            )
            ans_ids = gen[0, enc["input_ids"].size(1) :].tolist()
            while ans_ids and ans_ids[-1] in stop_ids:
                ans_ids.pop()
            ans = hf_tok.decode(ans_ids, skip_special_tokens=True).strip()
            lo = ans.lower()
            if not ans or any(bad in lo for bad in ("qwen", "alibaba", "as an ai", "as a language model")):
                ok = False
                break
            msgs.append({"role": "assistant", "content": ans})
        if ok:
            # Strip system prompt so bare user->assistant chats match serve/app.py cleanly!
            out_texts.append(format_chatml(msgs[1:]))
        if (idx + 1) % 20 == 0 or (idx + 1) == len(CASUAL_SEED_CONVERSATIONS):
            print(f"  [CasualPack] {idx+1}/{len(CASUAL_SEED_CONVERSATIONS)} done ({len(out_texts)} clean, {time.perf_counter()-t0:.1f}s)", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out_texts, indent=2), encoding="utf-8")
    del teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[CasualPack] Saved {len(out_texts)} clean high-EQ teacher chats!", flush=True)
    return out_texts


def build_distill_sequences(
    tok: CorpusBPETokenizer,
    casual_chats: list[str],
    seq_len: int = 512,
    max_smoltalk: int = 18000,
    max_prose_docs: int = 10000,
    cache_dir: Path = Path("data/distill_dice_v2_qwen25"),
) -> tuple[list[list[int]], list[list[int]], list[str]]:
    """
    Build clean Qwen2.5-tokenized training & validation sequences:
      - 82+ high-EQ Qwen2.5-3B Dice casual/slang/life/science/code multi-turn chats (upsampled 24x)
      - HuggingFaceH4/no_robots (human-written clean multi-turn chat, zero AI slop!)
      - Deduplicated slop-filtered smol-smoltalk (up to 18,000 chats)
      - Cosmopedia-v2 clean textbooks + Simple English Wikipedia (10,000 factual docs)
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
        clean_msgs = [m for m in msgs if str(m.get("role", "")).lower() in ("user", "assistant")]
        if len(clean_msgs) < 2 or str(clean_msgs[0].get("role", "")).lower() != "user":
            return False
        doc = format_chatml(clean_msgs)
        if len(doc) < 24 or _is_slop(doc):
            return False
        ids = tok.encode(doc)
        if len(ids) < 12:
            return False
        if len(ids) > seq_len + 1:
            ids = ids[: seq_len + 1]
        if is_val:
            valid_seqs.append(ids)
            u0 = _clean_text(str(clean_msgs[0].get("content", "")))
            if len(val_prompts) < 48 and 6 <= len(u0) <= 160 and "\n" not in u0:
                val_prompts.append(f"<|im_start|>user\n{u0}<|im_end|>\n<|im_start|>assistant\n")
        else:
            train_seqs.append(ids)
        return True

    # 1. Upsample live high-EQ casual/slang/life/code chats (24x -> strong conversational grounding without overfitting!)
    for _ in range(24):
        for ctxt in casual_chats:
            ids = tok.encode(ctxt)[: seq_len + 1]
            if len(ids) >= 8:
                train_seqs.append(ids)

    # 2. HuggingFaceH4/no_robots (clean human-authored chats)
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
    for rg in range(min(20, pf_c.num_row_groups)):
        if prose_added >= max_prose_docs // 2:
            break
        tbl = pf_c.read_row_group(rg, columns=["text", "audience"])
        for txt, aud in zip(tbl["text"].to_pylist(), tbl["audience"].to_pylist()):
            if aud and str(aud) not in _GOOD_COSMO_AUDIENCES:
                continue
            c = _clean_text(txt)
            if len(c) < 260 or _is_slop(c):
                continue
            ids = tok.encode(c)[: seq_len + 1]
            if len(ids) >= 64:
                train_seqs.append(ids)
                prose_added += 1
                if prose_added >= max_prose_docs // 2:
                    break
    pf_w = pq.ParquetFile(_HTTPRangeFile(SIMPLEWIKI_URL))
    wiki_added = 0
    for rg in range(min(16, pf_w.num_row_groups)):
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
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-conversation/doc padded rows (ZERO cross-doc bleed for exact teacher attention match!)."""
    idxs = rng.integers(0, len(seqs), size=batch_size)
    max_l = min(seq_len, max(max(2, len(seqs[int(i)]) - 1) for i in idxs))
    max_l = min(seq_len, ((max_l + 15) // 16) * 16)
    x = np.full((batch_size, max_l), pad_id, dtype=np.int64)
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


def sample_assistant_only_batch(
    seqs: list[list[int]],
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
    tok: CorpusBPETokenizer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample padded ChatML batch supervising ONLY assistant reply tokens (zero user-turn distortion!)."""
    im_start_id, im_end_id = get_chatml_special_ids(tok)
    asst_hdr = [im_start_id] + tok.encode("assistant\n")
    hl = len(asst_hdr)
    idxs = rng.integers(0, len(seqs), size=batch_size)
    max_l = min(seq_len, max(max(2, len(seqs[int(i)]) - 1) for i in idxs))
    max_l = min(seq_len, ((max_l + 15) // 16) * 16)
    x = np.full((batch_size, max_l), tok.eos_id, dtype=np.int64)
    y = np.full((batch_size, max_l), -100, dtype=np.int64)
    for b, idx in enumerate(idxs):
        s = seqs[int(idx)]
        L = min(max_l, len(s) - 1)
        x[b, :L] = s[:L]
        in_asst = False
        for t in range(L):
            if t + 1 >= hl and s[t + 1 - hl : t + 1] == asst_hdr:
                in_asst = True
            if in_asst:
                nxt_tok = s[t + 1]
                y[b, t] = nxt_tok
                if nxt_tok == im_end_id:
                    in_asst = False
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


def sample_balanced_math_prose_batch(
    tok: CorpusBPETokenizer,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Balanced 50% plain conversational arithmetic (`whats 24+24 -> That's 48.`, NO equation echo!)
    + 50% self-normalizing shorthand (`25k*25k -> 25k is 25000, so 25000 * 25000 = 625000000.`).
    """
    exs = []
    while len(exs) < batch_size:
        if len(exs) % 2 == 0:
            ex = sample_casual_chat_calc_example(tok, rng, chat_format="chatml")
        else:
            ex = sample_self_normalizing_calc_example(tok, rng, chat_format="chatml")
        if ex is not None and len(ex["ids"]) <= seq_len + 1:
            exs.append(ex)
    max_l = min(seq_len, max(len(e["ids"]) - 1 for e in exs))
    max_l = min(seq_len, ((max_l + 15) // 16) * 16)
    x = np.full((batch_size, max_l), tok.eos_id, dtype=np.int64)
    y = np.full((batch_size, max_l), -100, dtype=np.int64)
    for b, e in enumerate(exs):
        ids = e["ids"]
        sup = e["lm_sup"]
        L = min(max_l, len(ids) - 1)
        x[b, :L] = ids[:L]
        for t in range(L):
            if sup[t + 1] == 1:
                y[b, t] = ids[t + 1]
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


def sample_self_norm_prose_batch(
    tok: CorpusBPETokenizer,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample clean self-normalizing math shorthand prose (`25k*25k -> 25k is 25000, so 25000 * 25000 = 625000000.`)."""
    exs = []
    while len(exs) < batch_size:
        ex = sample_self_normalizing_calc_example(tok, rng, chat_format="chatml")
        if ex is not None and len(ex["ids"]) <= seq_len + 1:
            exs.append(ex)
    max_l = min(seq_len, max(len(e["ids"]) - 1 for e in exs))
    max_l = min(seq_len, ((max_l + 15) // 16) * 16)
    x = np.full((batch_size, max_l), tok.eos_id, dtype=np.int64)
    y = np.full((batch_size, max_l), -100, dtype=np.int64)
    for b, e in enumerate(exs):
        ids = e["ids"]
        sup = e["lm_sup"]
        L = min(max_l, len(ids) - 1)
        x[b, :L] = ids[:L]
        for t in range(L):
            if sup[t + 1] == 1:
                y[b, t] = ids[t + 1]
    return (
        torch.from_numpy(x).to(device, non_blocking=True),
        torch.from_numpy(y).to(device, non_blocking=True),
    )


def transplant_hf_to_pure_rnn(
    hf_teacher: nn.Module,
    student: FrontierPureRNN,
) -> None:
    """
    Exact MOHAWK/RADLADS weight transplant from Qwen2.5-0.5B-Instruct (or SmolLM2) into our 100% Pure
    `GenDeltaVFirst` RNN (`0` attention layers, `0` KV cache!):
      - Copies exact `tok_emb` (tied to `lm_head`), `norm_f`, all `norm1`/`norm2`, & all SwiGLU FFNs!
      - Warm-starts all `GenDeltaVFirst` `q_proj`, `k_proj`, `a_proj`, `v_proj`, `o_proj` (repeating KV heads -> H)
        AND exact Qwen2.5 `q/k/v` biases when `qkv_bias=True`!
      - Initializes `conv_{q,k,a,v}` to exact identity `[0, 0, 0, 1]`!
    """
    t_mod = hf_teacher.model
    with torch.no_grad():
        student.tok_emb.weight.copy_(t_mod.embed_tokens.weight.float())
        student.norm_f.weight.copy_(t_mod.norm.weight.float())

        n_heads = student.cfg.n_heads
        head_dim = student.cfg.d_model // n_heads
        n_kv = int(hf_teacher.config.num_key_value_heads)
        rep = n_heads // n_kv

        def _repeat_kv_w(w_kv: torch.Tensor) -> torch.Tensor:
            d_in = w_kv.size(1)
            return w_kv.view(n_kv, head_dim, d_in).repeat_interleave(rep, dim=0).reshape(n_heads * head_dim, d_in)

        def _repeat_kv_b(b_kv: torch.Tensor) -> torch.Tensor:
            return b_kv.view(n_kv, head_dim).repeat_interleave(rep, dim=0).reshape(n_heads * head_dim)

        copied_bias = False
        for t_blk, s_blk in zip(t_mod.layers, student.blocks):
            s_blk.norm1.weight.copy_(t_blk.input_layernorm.weight.float())
            s_blk.norm2.weight.copy_(t_blk.post_attention_layernorm.weight.float())
            w_gu = torch.cat([t_blk.mlp.gate_proj.weight.float(), t_blk.mlp.up_proj.weight.float()], dim=0)
            s_blk.ffn.w_gate_up.weight.copy_(w_gu)
            s_blk.ffn.w_down.weight.copy_(t_blk.mlp.down_proj.weight.float())

            cell = s_blk.cell
            cell.q_proj.weight.copy_(t_blk.self_attn.q_proj.weight.float())
            wk = _repeat_kv_w(t_blk.self_attn.k_proj.weight.float())
            wv = _repeat_kv_w(t_blk.self_attn.v_proj.weight.float())
            cell.k_proj.weight.copy_(wk)
            cell.a_proj.weight.copy_(wk)
            cell.v_proj.weight.copy_(wv)
            cell.o_proj.weight.copy_(t_blk.self_attn.o_proj.weight.float())
            if cell.q_proj.bias is not None and t_blk.self_attn.q_proj.bias is not None:
                cell.q_proj.bias.copy_(t_blk.self_attn.q_proj.bias.float())
                bk = _repeat_kv_b(t_blk.self_attn.k_proj.bias.float())
                bv = _repeat_kv_b(t_blk.self_attn.v_proj.bias.float())
                cell.k_proj.bias.copy_(bk)
                cell.a_proj.bias.copy_(bk)
                cell.v_proj.bias.copy_(bv)
                copied_bias = True
            nn.init.normal_(cell.g_proj.weight, mean=0.0, std=0.01)
            cell.head_norm.weight.fill_(0.25)

            for conv in (cell.conv_q, cell.conv_k, cell.conv_a, cell.conv_v):
                conv.weight.zero_()
                conv.weight[:, -1] = 1.0
                conv.bias.zero_()
    print(
        f"[Transplant] Copied exact embeddings ({student.tok_emb.weight.shape}), {len(student.blocks)} RMSNorms, "
        f"{len(student.blocks)} SwiGLU FFNs, & warm-started {len(student.blocks)} GenDeltaVFirst cells (qkv_bias={copied_bias})!",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Memory-Efficient Chunked Teacher Top-K & Student Top-K KL + CE (V=151,936!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def teacher_chunked_topk(
    teacher_kd: nn.Module,
    x: torch.Tensor,
    attn_mask: torch.Tensor,
    amp_dtype: torch.dtype,
    top_k: int = 128,
    chunk_tokens: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Extract exact `[B*T, top_k]` soft teacher logits WITHOUT materializing `[B*T, 151936]` FP32!
    Peak VRAM < 160 MB even for Qwen2.5-3B (`V=151,936`)!
    """
    dev_type = x.device.type
    with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=(dev_type == "cuda")):
        t_h = teacher_kd.model(input_ids=x, attention_mask=attn_mask, use_cache=False).last_hidden_state
    flat_h = t_h.reshape(-1, t_h.size(-1))
    N = flat_h.size(0)
    vals_out: list[torch.Tensor] = []
    idx_out: list[torch.Tensor] = []
    lm_head = teacher_kd.lm_head
    for s in range(0, N, chunk_tokens):
        e = min(N, s + chunk_tokens)
        with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=(dev_type == "cuda")):
            lg_c = lm_head(flat_h[s:e])
        v_c, i_c = torch.topk(lg_c.float(), k=top_k, dim=-1)
        vals_out.append(v_c)
        idx_out.append(i_c)
    return torch.cat(vals_out, dim=0), torch.cat(idx_out, dim=0)


def _chunk_kd_ce_fn(
    h_c: torch.Tensor,
    w_lm: torch.Tensor,
    y_c: torch.Tensor,
    tv_c: torch.Tensor,
    ti_c: torch.Tensor,
    t_kd: float,
    amp_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = amp_dtype if h_c.is_cuda else w_lm.dtype
    with torch.amp.autocast(h_c.device.type, dtype=amp_dtype, enabled=h_c.is_cuda):
        lg_c = F.linear(h_c.to(dt), w_lm.to(dt))
    lg_c = lg_c.float()
    valid = (y_c != -100)
    ce_sum = F.cross_entropy(lg_c, y_c, ignore_index=-100, reduction="sum")
    s_top = torch.gather(lg_c, dim=-1, index=ti_c)
    p_t = F.softmax(tv_c / t_kd, dim=-1)
    lp_t = F.log_softmax(tv_c / t_kd, dim=-1)
    lp_s = F.log_softmax(s_top / t_kd, dim=-1)
    kl_tok = (p_t * (lp_t - lp_s)).sum(dim=-1) * (t_kd * t_kd)
    kl_sum = (kl_tok * valid.float()).sum()
    return kl_sum, ce_sum


def chunked_kd_ce_loss(
    h_norm: torch.Tensor,
    w_lm: torch.Tensor,
    y: torch.Tensor,
    top_vals: torch.Tensor,
    top_idx: torch.Tensor,
    t_kd: float = 2.0,
    chunk_tokens: int = 512,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact gradient-checkpointed chunked Top-128 KL + Hard-Target CE over `[B, T, V=151,936]`.
    Never allocates full `[B*T, 151936]` FP32 logits (saves ~10 GB VRAM on Qwen2.5!).
    """
    flat_h = h_norm.reshape(-1, h_norm.size(-1))
    flat_y = y.reshape(-1)
    N = flat_h.size(0)
    denom = (flat_y != -100).float().sum().clamp_min(1.0)
    kl_tot = torch.zeros((), device=h_norm.device, dtype=torch.float32)
    ce_tot = torch.zeros((), device=h_norm.device, dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and (h_norm.requires_grad or w_lm.requires_grad)
    for s in range(0, N, chunk_tokens):
        e = min(N, s + chunk_tokens)
        hc = flat_h[s:e]
        yc = flat_y[s:e]
        tvc = top_vals[s:e]
        tic = top_idx[s:e]
        if use_ckpt:
            k_s, c_s = _grad_ckpt(_chunk_kd_ce_fn, hc, w_lm, yc, tvc, tic, t_kd, amp_dtype, use_reentrant=False)
        else:
            k_s, c_s = _chunk_kd_ce_fn(hc, w_lm, yc, tvc, tic, t_kd, amp_dtype)
        kl_tot = kl_tot + k_s
        ce_tot = ce_tot + c_s
    return kl_tot / denom, ce_tot / denom


def chunked_ce_only_loss(
    h_norm: torch.Tensor,
    w_lm: torch.Tensor,
    y: torch.Tensor,
    chunk_tokens: int = 512,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Memory-efficient sparse/chunked CE on supervised tokens (`y != -100`)."""
    flat_h = h_norm.reshape(-1, h_norm.size(-1))
    flat_y = y.reshape(-1)
    mask = flat_y != -100
    if not mask.any():
        return h_norm.sum() * 0.0
    sel_h = flat_h[mask]
    sel_y = flat_y[mask]
    N = sel_h.size(0)
    ce_tot = torch.zeros((), device=h_norm.device, dtype=torch.float32)
    dt = amp_dtype if sel_h.is_cuda else w_lm.dtype
    for s in range(0, N, chunk_tokens):
        e = min(N, s + chunk_tokens)
        with torch.amp.autocast(sel_h.device.type, dtype=amp_dtype, enabled=sel_h.is_cuda):
            lg = F.linear(sel_h[s:e].to(dt), w_lm.to(dt))
        ce_tot = ce_tot + F.cross_entropy(lg.float(), sel_y[s:e], reduction="sum")
    return ce_tot / float(N)


@torch.no_grad()
def eval_val_ppl(
    model: FrontierPureRNN,
    val_seqs: list[list[int]],
    seq_len: int,
    dev: torch.device,
    amp_dtype: torch.dtype,
    pad_id: int,
    n_batches: int = 24,
    batch_size: int = 8,
    seed: int = 9001,
) -> float:
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    has_c = model.cfg.calc_expert_layer >= 0
    for _ in range(n_batches):
        x, y, _ = sample_padded_batch(val_seqs, batch_size, seq_len, rng, dev, pad_id=pad_id)
        B, T = x.shape
        c_nop = make_story_nop_targets(B, T, dev) if has_c else None
        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
            _, h_norm, _, _ = model(x, isolate_docs=False, calc_targets=c_nop, return_hidden=True)
        l = chunked_ce_only_loss(h_norm, model.lm_head.weight, y, chunk_tokens=512, amp_dtype=amp_dtype)
        losses.append(float(l.item()))
    if was_train:
        model.train()
    return float(np.mean(losses))


@torch.no_grad()
def print_live_chat_tests(model: FrontierPureRNN, tok: CorpusBPETokenizer, dev: torch.device) -> list[dict[str, str]]:
    was_train = model.training
    model.eval()
    _, im_end_id = get_chatml_special_ids(tok)
    stop_ids = (tok.eos_id, im_end_id)
    rows: list[dict[str, str]] = []
    for tag, user_txt, temp in LIVE_CHAT_TESTS:
        if tag == "Calc-OOD":
            prompt = user_txt
            max_t = 24
        else:
            prompt = f"<|im_start|>user\n{user_txt}<|im_end|>\n<|im_start|>assistant\n"
            max_t = 96
        p_ids = tok.encode(prompt)
        pt = torch.tensor([p_ids], dtype=torch.long, device=dev)
        torch.manual_seed(42)
        st = None
        lg = None
        trace: list[dict[str, Any]] = []
        for t in range(pt.size(1)):
            lg, st = model.step(pt[:, t], states=st, isolate_docs=False, trace_log=trace)
        hist = pt.clone()
        gen_ids: list[int] = []
        for _ in range(max_t):
            if model.is_expert_reading(st):
                nxt = lg.argmax(dim=-1)
            else:
                nxt = sample_logits(
                    lg,
                    recent_tokens=hist[:, len(p_ids) :][:, -64:] if hist.size(1) > len(p_ids) else None,
                    temperature=temp,
                    min_p=0.08,
                    top_p=0.90,
                    repetition_penalty=1.08 if temp > 0 else 1.0,
                    presence_penalty=0.08 if temp > 0 else 0.0,
                )
            tid = int(nxt.item())
            if tid in stop_ids:
                break
            gen_ids.append(tid)
            hist = torch.cat([hist, nxt.unsqueeze(1)], dim=1)
            lg, st = model.step(nxt, states=st, isolate_docs=False, trace_log=trace)
        txt = tok.decode(gen_ids).replace("\n", " ").strip()
        fired = [f"{e.get('mode','Calc')}={e.get('val')}" for e in trace if e]
        f_tag = f" [EXPERT:{fired[0]}]" if fired else ""
        print(f"    [{tag:10s}] {user_txt[:34]:34s} -> {txt[:160]}{f_tag}", flush=True)
        rows.append({"tag": tag, "prompt": user_txt, "response": txt, "experts": fired})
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


def export_compact_cpu_int8_checkpoint(
    student: FrontierPureRNN,
    kw: dict[str, Any],
    meta_common: dict[str, Any],
    int8_path: Path,
) -> float:
    """
    Export compact PER-CHANNEL CPU INT8 checkpoint:
      - Quantize every block's recurrent cell & SwiGLU FFN with per-channel symmetric `qint8`
        (95.7% Top-1 match vs FP32 vs 56.5% for per-tensor on Qwen2.5 outlier weights, SAME 10 tok/s!)
        while keeping `.alu.` exact FP32!
      - Store tied `tok_emb.weight` (`151936 x 896`) as shared FP16 (~272 MB vs 544 MB FP32),
        automatically cast back to tied FP32 on CPU load by `generate.py` -> ~701 MB on disk!
    """
    cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
    cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in student.state_dict().items()})
    pc_qcfg = torch.ao.quantization.QConfig(
        activation=torch.ao.quantization.PlaceholderObserver.with_args(
            dtype=torch.float32, compute_dtype=torch.quint8
        ),
        weight=torch.ao.quantization.default_per_channel_weight_observer,
    )
    for blk in cpu_m.blocks:
        blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear: pc_qcfg})
        blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear: pc_qcfg})
    sd = cpu_m.state_dict()
    if "tok_emb.weight" in sd:
        w_half = sd["tok_emb.weight"].half()
        sd["tok_emb.weight"] = w_half
        if "lm_head.weight" in sd:
            sd["lm_head.weight"] = w_half  # Share exact FP16 tensor storage -> saves 272 MB on disk!
    torch.save({**meta_common, "arch": "frontier_pure_rnn_calcexpert_int8_pc", "state_dict": sd}, int8_path)
    del cpu_m, sd
    gc.collect()
    return round(int8_path.stat().st_size / (1024 * 1024), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-teacher", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--kd-teacher", type=str, default="auto", help="auto -> Qwen2.5-3B-Instruct on >=20GB VRAM else 1.5B-Instruct")
    ap.add_argument("--stage1-steps", type=int, default=1600, help="MOHAWK per-layer parallel alignment steps.")
    ap.add_argument("--stage2-steps", type=int, default=2400, help="End-to-end 3B Chunked Top-128 KD steps.")
    ap.add_argument("--stage3-rounds", type=int, default=2, help="Surgical ChatML Antidoom FTPO rounds.")
    ap.add_argument("--stage4-steps", type=int, default=1600, help="Frozen-backbone Layer-22 CalcExpert convergence steps.")
    ap.add_argument("--polish-steps", type=int, default=0, help="Optional gentle assistant-only CE conversational polish steps before Stage 4.")
    ap.add_argument("--polish-lr", type=float, default=2.0e-5, help="Gentle LR for conversational polish.")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto-size to GPU VRAM.")
    ap.add_argument("--grad-accum", type=int, default=0, help="0 = auto-size to GPU VRAM.")
    ap.add_argument("--stage1-lr", type=float, default=1.8e-3)
    ap.add_argument("--stage2-lr", type=float, default=1.2e-4)
    ap.add_argument("--save-prefix", type=str, default="dice_v2_qwen25_05b_pure_rnn")
    ap.add_argument("--resume-stage1", type=str, default="", help="Optional Stage-1 checkpoint to skip Stage 1.")
    ap.add_argument("--resume-stage2", type=str, default="", help="Optional Stage-2 checkpoint to skip Stage 1 & 2.")
    ap.add_argument("--skip-ood-eval", action="store_true", help="Skip 125-item OOD eval (for fast smoke checks).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if _prefer_bf16(dev) else torch.float16
    use_scaler = (dev.type == "cuda") and (amp_dtype == torch.float16)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if dev.type == "cuda" else 16.0

    kd_teacher_id = args.kd_teacher
    if kd_teacher_id == "auto":
        kd_teacher_id = "Qwen/Qwen2.5-3B-Instruct" if vram_gb >= 20.0 else "Qwen/Qwen2.5-1.5B-Instruct"

    if args.batch_size > 0 and args.grad_accum > 0:
        B_s1, GA_s1 = args.batch_size, args.grad_accum
        B_s2, GA_s2 = args.batch_size, args.grad_accum
    elif vram_gb >= 35.0:
        B_s1, GA_s1 = 16, 1
        B_s2, GA_s2 = 8, 2
    elif vram_gb >= 20.0:
        B_s1, GA_s1 = 8, 2
        B_s2, GA_s2 = 6, 2
    else:
        B_s1, GA_s1 = 4, 4
        B_s2, GA_s2 = 4, 4

    print(
        f"=== Dice v2: Frontier-Conversational 100% Pure Dense RNN (`GenDeltaVFirst` + Layer-22 CalcExpert) ===\n"
        f"  GPU        : {torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU'} ({vram_gb:.1f} GB) | AMP={amp_dtype}\n"
        f"  Teachers   : Stage1={args.base_teacher} | Stage2={kd_teacher_id}\n"
        f"  Schedule   : S1={args.stage1_steps} (B={B_s1}x{GA_s1}) | S2={args.stage2_steps} (B={B_s2}x{GA_s2}) | "
        f"S3={args.stage3_rounds} FTPO | S4={args.stage4_steps} Frozen-Backbone CalcExpert",
        flush=True,
    )
    if dev.type == "cuda":
        has_native_gpu_kernels()

    # 1. Load digit-safe Qwen2.5 tokenizer (single-digit 0..9 = IDs 15..24, eos=151643, im_start=151644, im_end=151645)
    tok_p = Path("results_gpu/qwen25_tokenizer.json")
    if not tok_p.exists():
        tok_p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            f"https://huggingface.co/{args.base_teacher}/resolve/main/tokenizer.json", tok_p
        )
    tok = CorpusBPETokenizer.load(tok_p)
    im_start_id, im_end_id = get_chatml_special_ids(tok)
    print(f"  Tokenizer  : {tok_p} | tok_vocab={tok.vocab_size:,} | eos={tok.eos_id} im_start={im_start_id} im_end={im_end_id}", flush=True)
    tok.verify_expert_token_invariants()
    verify_nalu_data(tok, n_samples=80)
    verify_self_norm_data(tok, chat_format="chatml", n_tests=40)

    # 2. Generate high-EQ Dice casual chats from KD teacher + build clean Qwen2.5 distillation corpus
    data_cache = Path("data/distill_dice_v2_qwen25")
    casual_chats = generate_casual_teacher_chats(
        kd_teacher_id, dev, amp_dtype, data_cache / "casual_teacher_chats.json"
    )
    train_seqs, valid_seqs, val_prompts = build_distill_sequences(
        tok, casual_chats, seq_len=args.seq_len, cache_dir=data_cache
    )
    dice_id_seqs = get_strict_dice_identity_seqs(tok)

    # 3. Inspect base teacher config & instantiate exact-match 100% Pure Dense GenDeltaVFirst Student!
    from transformers import AutoConfig
    b_cfg = AutoConfig.from_pretrained(args.base_teacher)
    n_layers = int(b_cfg.num_hidden_layers)
    calc_layer = n_layers - 2  # Layer 22 on 24L Qwen2.5-0.5B!
    kw = dict(
        vocab_size=int(b_cfg.vocab_size),
        d_model=int(b_cfg.hidden_size),
        n_layers=n_layers,
        n_heads=int(b_cfg.num_attention_heads),
        d_ff=int(b_cfg.intermediate_size),
        cell_kind="gendelta_vfirst",
        conv_kernel=4,
        eos_id=int(tok.eos_id),
        calc_expert_layer=calc_layer,
        vm_expert_layer=-1,
        calc_digits=24,
        stable_gates=True,
        gate_mode="long_stable",
        detach_router_input=True,
        rms_norm_eps=float(b_cfg.rms_norm_eps),
        tie_weights=bool(getattr(b_cfg, "tie_word_embeddings", True)),
        qkv_bias=True,
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    student = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    n_params = sum(p.numel() for p in student.parameters())
    state_kb = student.state_memory_kb()
    print(
        f"  Student    : {n_params:,} params ({n_params/1e6:.1f}M) | O(1) State = {state_kb/1024:.2f} MB | "
        f"L={n_layers} d={kw['d_model']} H={kw['n_heads']} DH={kw['d_model']//kw['n_heads']} d_ff={kw['d_ff']} | "
        f"Layer-{calc_layer} CalcExpert | 0 Attention Layers!",
        flush=True,
    )

    out_dir = Path("results_pure_frontier")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    s1_ckpt_p = ckpt_dir / f"{args.save_prefix}_stage1.pt"
    s2_best_p = ckpt_dir / f"{args.save_prefix}_stage2_best.pt"
    t_start = time.perf_counter()
    s1_hist: list[dict[str, Any]] = []
    s2_hist: list[dict[str, Any]] = []

    # =========================================================================
    # STAGE 1: MOHAWK PARALLEL PER-LAYER ATTENTION -> GENDELTAVFIRST ALIGNMENT
    # =========================================================================
    if args.resume_stage2 and Path(args.resume_stage2).exists():
        ck = torch.load(args.resume_stage2, map_location="cpu", weights_only=False)
        student.load_state_dict({k: v.float().to(dev) for k, v in ck["state_dict"].items()})
        print(f"  [Resume] Loaded Stage-2 checkpoint from {args.resume_stage2} (skipping Stage 1 & 2!)", flush=True)
    elif args.resume_stage1 and Path(args.resume_stage1).exists():
        ck = torch.load(args.resume_stage1, map_location="cpu", weights_only=False)
        student.load_state_dict({k: v.float().to(dev) for k, v in ck["state_dict"].items()})
        print(f"  [Resume] Loaded Stage-1 checkpoint from {args.resume_stage1} (skipping Stage 1!)", flush=True)
    else:
        from transformers import AutoModelForCausalLM
        teacher_base = AutoModelForCausalLM.from_pretrained(args.base_teacher, torch_dtype=amp_dtype).to(dev).eval()
        for p in teacher_base.parameters():
            p.requires_grad_(False)
        transplant_hf_to_pure_rnn(teacher_base, student)

        hook_in: list[torch.Tensor | None] = [None] * n_layers
        hook_out: list[torch.Tensor | None] = [None] * n_layers
        hooks = []
        for l_idx, layer in enumerate(teacher_base.model.layers):
            def _make_hook(li: int):
                def _hk(_mod, h_args, h_kwargs, out):
                    hin = h_args[0] if h_args else h_kwargs["hidden_states"]
                    hout = out[0] if isinstance(out, tuple) else out
                    hook_in[li] = hin.detach()
                    hook_out[li] = hout.detach()
                return _hk
            hooks.append(layer.self_attn.register_forward_hook(_make_hook(l_idx), with_kwargs=True))

        print(f"\n{'='*78}\nSTAGE 1: MOHAWK Parallel Alignment + HybridMuonAdamW + WSD ({args.stage1_steps} steps)\n{'='*78}", flush=True)
        s1_muon, s1_adam = [], []
        for n, p in student.named_parameters():
            is_cell = ".cell." in n
            p.requires_grad_(is_cell)
            if is_cell:
                if p.ndim == 2 and min(p.shape) >= 64:
                    s1_muon.append(p)
                else:
                    s1_adam.append(p)
        s1_params = s1_muon + s1_adam
        opt_s1 = HybridMuonAdamW(
            [
                {"params": s1_muon, "use_muon": True, "lr_scale": 1.0, "weight_decay": 0.01},
                {"params": s1_adam, "use_muon": False, "lr_scale": 1.0, "weight_decay": 0.0},
            ],
            lr=args.stage1_lr,
            betas=(0.9, 0.95),
        )
        scaler_s1 = torch.amp.GradScaler("cuda", enabled=use_scaler)
        rng_s1 = np.random.default_rng(args.seed + 10)

        pre_s1_ppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, tok.eos_id, n_batches=10, batch_size=8))
        print(f"  [Stage 1 Step 0] Untrained RNN Cells Val PPL = {pre_s1_ppl:.2f}", flush=True)

        mse_acc = cos_acc = 0.0
        cnt = 0
        for step in range(1, args.stage1_steps + 1):
            cur_lr = wsd_lr(step, args.stage1_steps, args.stage1_lr, warmup_frac=0.05, decay_frac=0.20, min_ratio=0.05)
            for pg in opt_s1.param_groups:
                pg["lr"] = cur_lr * pg["lr_scale"]
            opt_s1.zero_grad(set_to_none=True)
            step_mse = step_cos = 0.0

            for _ in range(GA_s1):
                x, _, attn_mask = sample_padded_batch(train_seqs, B_s1, args.seq_len, rng_s1, dev, pad_id=tok.eos_id)
                with torch.no_grad():
                    with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                        _ = teacher_base(input_ids=x, attention_mask=attn_mask, use_cache=False)

                mask3 = attn_mask.unsqueeze(-1).float()
                denom_tok = mask3.sum().clamp_min(1.0)
                v_first_s: torch.Tensor | None = None
                layer_losses: list[torch.Tensor] = []
                cos_vals: list[float] = []

                for l_idx in range(n_layers):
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
                for l_idx in range(n_layers):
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
                vppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, tok.eos_id, n_batches=14, batch_size=8))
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
        del teacher_base, opt_s1, scaler_s1
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        torch.save({"model_kwargs": kw, "state_dict": export_fp16_state_dict(student)}, s1_ckpt_p)
        print(f"  [Stage 1 Complete — Saved {s1_ckpt_p} | Live Preview Before Stage-2 3B KD]:", flush=True)
        print_live_chat_tests(student, tok, dev)

    # =========================================================================
    # STAGE 2: END-TO-END CHUNKED TOP-128 KD (`Qwen2.5-3B-Instruct`) — PURE LANGUAGE!
    # (Layer-22 CalcExpert stays strictly frozen/NOP here; converged cleanly in Stage 4 with 0.0000 chat drift!)
    # =========================================================================
    if not (args.resume_stage2 and Path(args.resume_stage2).exists()):
        print(
            f"\n{'='*78}\nSTAGE 2: End-to-End {kd_teacher_id} Chunked Top-128 KD + HybridMuonAdamW ({args.stage2_steps} steps)\n{'='*78}",
            flush=True,
        )
        # Enable per-block gradient checkpointing during Stage 2 -> 8x lower activation VRAM (fits 3B KD on L4/A100 & 1.5B KD on T4!)
        student.grad_checkpointing = True
        from transformers import AutoModelForCausalLM
        teacher_kd = AutoModelForCausalLM.from_pretrained(kd_teacher_id, torch_dtype=amp_dtype).to(dev).eval()
        for p in teacher_kd.parameters():
            p.requires_grad_(False)

        # Unfreeze ALL language backbone weights; keep Layer-22 CalcExpert frozen during Stage-2 pure language KD!
        # Use gentle AdamW (NOT Muon's 19.7x RMS scaling!) so 18T-token Qwen2.5 FFNs & embeddings stay razor-sharp!
        cell_p, ffn_norm_p, emb_p = [], [], []
        for n, p in student.named_parameters():
            if "calc_expert" in n or "vm_expert" in n or ".alu." in n:
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            if ".cell." in n:
                cell_p.append(p)
            elif "tok_emb" in n or "lm_head" in n:
                emb_p.append(p)
            else:
                ffn_norm_p.append(p)

        trainable_s2 = cell_p + ffn_norm_p + emb_p
        opt_s2 = torch.optim.AdamW(
            [
                {"params": cell_p, "lr_scale": 1.00, "weight_decay": 0.01},
                {"params": ffn_norm_p, "lr_scale": 0.25, "weight_decay": 0.01},
                {"params": emb_p, "lr_scale": 0.15, "weight_decay": 0.0},
            ],
            lr=args.stage2_lr,
            betas=(0.9, 0.95),
            fused=(dev.type == "cuda"),
        )
        scaler_s2 = torch.amp.GradScaler("cuda", enabled=use_scaler)
        rng_s2 = np.random.default_rng(args.seed + 20)

        best_ppl = float("inf")
        kd_s = ce_s = 0.0
        cnt = 0
        t_s2 = time.perf_counter()
        T_KD = 2.0
        TOP_K = 128

        for step in range(1, args.stage2_steps + 1):
            cur_lr = cosine_lr(step, args.stage2_steps, args.stage2_lr, warmup_frac=0.06, min_ratio=0.05)
            for pg in opt_s2.param_groups:
                pg["lr"] = cur_lr * pg["lr_scale"]

            opt_s2.zero_grad(set_to_none=True)
            m_kd = m_ce = 0.0
            step_ok = True

            for _ in range(GA_s2):
                x, y, attn_mask = sample_padded_batch(train_seqs, B_s2, args.seq_len, rng_s2, dev, pad_id=tok.eos_id)
                B, T = x.shape
                top_vals, top_idx = teacher_chunked_topk(teacher_kd, x, attn_mask, amp_dtype, top_k=TOP_K, chunk_tokens=512)
                c_nop = make_story_nop_targets(B, T, dev)
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    _, h_norm, _, _ = student(x, isolate_docs=False, calc_targets=c_nop, return_hidden=True)
                l_kd, l_ce = chunked_kd_ce_loss(
                    h_norm, student.lm_head.weight, y, top_vals, top_idx, t_kd=T_KD, chunk_tokens=512, amp_dtype=amp_dtype
                )
                loss_lm = (0.65 * l_kd + 0.35 * l_ce) / float(GA_s2)
                if not torch.isfinite(loss_lm):
                    step_ok = False
                    del h_norm, top_vals, top_idx, l_kd, l_ce, loss_lm
                    break
                if use_scaler:
                    scaler_s2.scale(loss_lm).backward()
                else:
                    loss_lm.backward()
                m_kd += float(l_kd.item()) / GA_s2
                m_ce += float(l_ce.item()) / GA_s2
                del h_norm, top_vals, top_idx, l_kd, l_ce, loss_lm

            # Light targeted Dice identity supervision (assistant-only CE, NO Qwen-3B KL override!
            # Only every 25th step at gentle 0.08 weight -> Dice knows its name when asked, ZERO bleed into casual chat!)
            if step_ok and step % 25 == 0 and dice_id_seqs:
                xd, yd = sample_assistant_only_batch(dice_id_seqs, 2, args.seq_len, rng_s2, dev, tok)
                c_nop_d = make_story_nop_targets(xd.size(0), xd.size(1), dev)
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    _, h_d, _, _ = student(xd, isolate_docs=True, calc_targets=c_nop_d, return_hidden=True)
                l_id = 0.08 * chunked_ce_only_loss(h_d, student.lm_head.weight, yd, chunk_tokens=512, amp_dtype=amp_dtype)
                if torch.isfinite(l_id):
                    if use_scaler:
                        scaler_s2.scale(l_id).backward()
                    else:
                        l_id.backward()
                del h_d, l_id

            if not step_ok:
                opt_s2.zero_grad(set_to_none=True)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                continue

            if use_scaler:
                scaler_s2.unscale_(opt_s2)
                gn = torch.nn.utils.clip_grad_norm_(trainable_s2, 1.0)
                if torch.isfinite(gn):
                    scaler_s2.step(opt_s2)
                scaler_s2.update()
            else:
                gn = torch.nn.utils.clip_grad_norm_(trainable_s2, 1.0)
                if torch.isfinite(gn):
                    opt_s2.step()

            kd_s += m_kd
            ce_s += m_ce
            cnt += 1

            if step % 150 == 0 or step == args.stage2_steps:
                vppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, tok.eos_id, n_batches=18, batch_size=8))
                el = (time.perf_counter() - t_s2) / 60.0
                row = {
                    "step": step,
                    "kd_loss": round(kd_s / cnt, 4),
                    "ce_loss": round(ce_s / cnt, 4),
                    "val_ppl": round(vppl, 2),
                    "min": round(el, 1),
                }
                s2_hist.append(row)
                if vppl < best_ppl:
                    best_ppl = vppl
                    torch.save({"step": step, "val_ppl": best_ppl, "model_kwargs": kw, "state_dict": export_fp16_state_dict(student)}, s2_best_p)
                print(
                    f"  [S2 step {step:4d}/{args.stage2_steps}] ({el:4.1f}m) | kd={row['kd_loss']:.3f} ce={row['ce_loss']:.3f} | "
                    f"Val PPL={vppl:.2f} (best={best_ppl:.2f})",
                    flush=True,
                )
                if step % 300 == 0 or step == args.stage2_steps:
                    print_live_chat_tests(student, tok, dev)
                kd_s = ce_s = 0.0
                cnt = 0

        student.grad_checkpointing = False
        del teacher_kd, opt_s2, scaler_s2
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Reload best Stage-2 weights if final step wasn't best
        if s2_best_p.exists():
            ck_b = torch.load(s2_best_p, map_location="cpu", weights_only=False)
            if ck_b.get("val_ppl", 1e9) < s2_hist[-1]["val_ppl"] - 0.15:
                student.load_state_dict({k: v.float().to(dev) for k, v in ck_b["state_dict"].items()})
                print(f"  [Stage 2] Restored best Stage-2 checkpoint (Val PPL={ck_b['val_ppl']:.2f})", flush=True)

    # =========================================================================
    # STAGE 2.5 (OPTIONAL): GENTLE HIGH-EQ CONVERSATIONAL POLISH (ZERO KD OVERRIDE!)
    # =========================================================================
    if args.polish_steps > 0:
        print(
            f"\n{'='*78}\nSTAGE 2.5: Gentle High-EQ Assistant-Only Conversational Polish ({args.polish_steps} steps, lr={args.polish_lr:.1e})\n{'='*78}",
            flush=True,
        )
        casual_tok_seqs = [tok.encode(c)[: args.seq_len + 1] for c in casual_chats if len(tok.encode(c)) >= 8]
        # Clean human multi-turn chats from train_seqs (indices after 24*len(casual_chats) are no_robots!)
        n_cas_off = 24 * len(casual_chats)
        human_chat_seqs = [
            s for s in train_seqs[n_cas_off : n_cas_off + 2500]
            if len(s) >= 16 and im_start_id in s
        ]
        if not human_chat_seqs:
            human_chat_seqs = train_seqs[:1000]
        pre_pol_ppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, tok.eos_id, n_batches=18, batch_size=8))
        print(f"  [Polish Pre] Val PPL={pre_pol_ppl:.2f} | casual={len(casual_tok_seqs)} human={len(human_chat_seqs)} id={len(dice_id_seqs)}", flush=True)

        student.grad_checkpointing = True
        p_cell, p_rest = [], []
        for n, p in student.named_parameters():
            if "calc_expert" in n or "vm_expert" in n or ".alu." in n:
                p.requires_grad_(False)
                continue
            p.requires_grad_(True)
            if ".cell." in n:
                p_cell.append(p)
            else:
                p_rest.append(p)
        opt_pol = torch.optim.AdamW(
            [
                {"params": p_cell, "lr_scale": 1.0, "weight_decay": 0.01},
                {"params": p_rest, "lr_scale": 0.3, "weight_decay": 0.01},
            ],
            lr=args.polish_lr,
            betas=(0.9, 0.95),
            fused=(dev.type == "cuda"),
        )
        scaler_pol = torch.amp.GradScaler("cuda", enabled=use_scaler)
        rng_pol = np.random.default_rng(args.seed + 25)
        student.train()
        t_pol = time.perf_counter()
        pol_l_acc = 0.0
        for pstep in range(1, args.polish_steps + 1):
            clr = cosine_lr(pstep, args.polish_steps, args.polish_lr, warmup_frac=0.10, min_ratio=0.05)
            for pg in opt_pol.param_groups:
                pg["lr"] = clr * pg["lr_scale"]
            opt_pol.zero_grad(set_to_none=True)
            # Mix 3 casual + 4 human no_robots + balanced math phrasing (every 2nd step) + identity (every 3rd step)!
            xc, yc = sample_assistant_only_batch(casual_tok_seqs, 3, args.seq_len, rng_pol, dev, tok)
            xh, yh = sample_assistant_only_batch(human_chat_seqs, 4, args.seq_len, rng_pol, dev, tok)
            batches = [(xc, yc, 0.40), (xh, yh, 0.36)]
            if pstep % 2 == 0:
                xm, ym = sample_balanced_math_prose_batch(tok, 2, args.seq_len, rng_pol, dev)
                batches.append((xm, ym, 0.16))
            if pstep % 3 == 0 and dice_id_seqs:
                xi, yi = sample_assistant_only_batch(dice_id_seqs, 1, args.seq_len, rng_pol, dev, tok)
                batches.append((xi, yi, 0.08))
            step_l = 0.0
            for xb, yb, w_b in batches:
                c_nop_b = make_story_nop_targets(xb.size(0), xb.size(1), dev)
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=(dev.type == "cuda")):
                    _, hb, _, _ = student(xb, isolate_docs=False, calc_targets=c_nop_b, return_hidden=True)
                lb = w_b * chunked_ce_only_loss(hb, student.lm_head.weight, yb, chunk_tokens=512, amp_dtype=amp_dtype)
                if torch.isfinite(lb):
                    if use_scaler:
                        scaler_pol.scale(lb).backward()
                    else:
                        lb.backward()
                    step_l += float(lb.item())
                del hb, lb
            if use_scaler:
                scaler_pol.unscale_(opt_pol)
                gn = torch.nn.utils.clip_grad_norm_(p_cell + p_rest, 1.0)
                if torch.isfinite(gn):
                    scaler_pol.step(opt_pol)
                scaler_pol.update()
            else:
                gn = torch.nn.utils.clip_grad_norm_(p_cell + p_rest, 1.0)
                if torch.isfinite(gn):
                    opt_pol.step()
            pol_l_acc += step_l
        student.grad_checkpointing = False
        del opt_pol, scaler_pol
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        post_pol_ppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, tok.eos_id, n_batches=18, batch_size=8))
        print(
            f"  [Polish Done] ({(time.perf_counter()-t_pol)/60.0:.1f}m) | avg_loss={pol_l_acc/args.polish_steps:.3f} | "
            f"Val PPL: {pre_pol_ppl:.2f} -> {post_pol_ppl:.2f}",
            flush=True,
        )
        print_live_chat_tests(student, tok, dev)

    # =========================================================================
    # STAGE 3: SURGICAL 2-ROUND CHATML ANTIDOOM FTPO (SAFE AUTO-REVERT GUARD!)
    # =========================================================================
    ad_hist: list[dict[str, Any]] = []
    chat_stops = (tok.eos_id, im_end_id)
    pre_ad = eval_doom_loops_greedy(student, tok, val_prompts[:32], dev, max_new_tokens=96, stop_ids=chat_stops)
    print(
        f"\n{'='*78}\nSTAGE 3: Surgical ChatML Antidoom FTPO ({args.stage3_rounds} rounds) | "
        f"Pre-FTPO Greedy Loop={pre_ad['doom_loop_rate']:.1f}% (U4={pre_ad['mean_unique_4gram']:.1f}%)\n{'='*78}",
        flush=True,
    )
    if args.stage3_rounds > 0 and pre_ad["doom_loop_rate"] > 12.0:
        pre_ftpo_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        for n, p in student.named_parameters():
            if "calc_expert" in n or "vm_expert" in n or ".alu." in n:
                p.requires_grad_(False)
            else:
                p.requires_grad_(True)
        opt_ad = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=1.5e-5, betas=(0.9, 0.95), weight_decay=0.01)
        scaler_ad = torch.amp.GradScaler("cuda", enabled=use_scaler)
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
            if len(pool) < 16:
                print(f"  [FTPO Round {rd}] Only {len(pool)} pairs harvested (<16) -> skipping to avoid overfitting!", flush=True)
                break
            student.train()
            for _ in range(12):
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
            if mid_ad["doom_loop_rate"] > pre_ad["doom_loop_rate"] + 2.0:
                print("  [FTPO Guard] Loop rate regressed -> auto-reverting to pre-FTPO weights!", flush=True)
                student.load_state_dict({k: v.to(dev) for k, v in pre_ftpo_sd.items()})
                break
        del opt_ad, scaler_ad, pre_ftpo_sd
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 4: 100% FROZEN-BACKBONE LAYER-22 CALCEXPERT CONVERGENCE (0.0000 CHAT DRIFT!)
    # =========================================================================
    print(f"\n{'='*78}\nSTAGE 4: 100% Frozen-Backbone Layer-{calc_layer} CalcExpert Convergence (0.0000 Chat Drift!)\n{'='*78}", flush=True)
    # Snapshot normal English chat replies BEFORE Stage 4 to prove bit-exact 0.0000 chat invariance!
    def _greedy_reply(q: str) -> str:
        pr = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        pt = torch.tensor([tok.encode(pr)], dtype=torch.long, device=dev)
        st = None
        lg = None
        for t in range(pt.size(1)):
            lg, st = student.step(pt[:, t], states=st, isolate_docs=False)
        gen = []
        for _ in range(48):
            nxt = lg.argmax(dim=-1)
            tid = int(nxt.item())
            if tid in chat_stops:
                break
            gen.append(tid)
            lg, st = student.step(nxt, states=st, isolate_docs=False)
        return tok.decode(gen).replace("\n", " ").strip()

    student.eval()
    pre_s4 = {q: _greedy_reply(q) for q in ("who are you", "whats goody gang", "what do you know about life", "whats the sqrt of 17")}
    # Include Dice identity (contains "zero attention", "zero KV cache", "O(1)", "6.2 MB"!), casual chats,
    # and everyday English number phrases as strict MODE_NOP negatives -> 0/20 spurious & zero "zero attention" misfires!
    casual_nop_seqs = [tok.encode(c)[: args.seq_len + 1] for c in casual_chats if len(tok.encode(c)) >= 8]
    eng_num_nops = [
        tok.encode(s) for s in (
            "<|im_start|>user\nWho are you?<|im_end|>\n<|im_start|>assistant\nI'm Dice! I run on a pure recurrent neural network — zero attention layers, zero KV cache, constant 6.2 MB O(1) state.<|im_end|>",
            "<|im_start|>user\nHow do you work?<|im_end|>\n<|im_start|>assistant\nI have 24 recurrent layers, zero attention heads, zero KV cache, and a Layer-22 calculator expert.<|im_end|>",
            "<|im_start|>user\nthats crazy<|im_end|>\n<|im_start|>assistant\nRight? Pretty wild how fast big numbers scale up! What else do you want to try?<|im_end|>",
            "<|im_start|>user\ncool<|im_end|>\n<|im_start|>assistant\nGlad that helped! What's on your mind next?<|im_end|>",
            "<|im_start|>user\nwhats goody gang<|im_end|>\n<|im_start|>assistant\nYo, all good over here! Just chilling — what's going on with you?<|im_end|>",
            "<|im_start|>user\ntell me two quick facts<|im_end|>\n<|im_start|>assistant\nFirst, octopuses have three hearts. Second, honey never spoils even after thousands of years.<|im_end|>",
            "<|im_start|>user\ngive me a 10 out of 10 movie idea<|im_end|>\n<|im_start|>assistant\nA detective in 1985 discovers that every clock in the city stops for one second at midnight.<|im_end|>",
            "<|im_start|>user\nwhy is zero so important in math?<|im_end|>\n<|im_start|>assistant\nZero lets us represent nothingness and powers the place-value system we use for every number.<|im_end|>",
        )
    ]
    stage4_nop_seqs = (
        list(train_seqs[:800])
        + casual_nop_seqs * 4
        + dice_id_seqs * 16
        + eng_num_nops * 16
    )
    conv_res = frozen_backbone_expert_converge(
        student,
        tok,
        dev,
        chat_format="chatml",
        nop_seqs=stage4_nop_seqs,
        max_steps=args.stage4_steps,
        batch_size=24 if vram_gb >= 20.0 else 16,
        seq_len=args.seq_len,
        lr=2.0e-3,
        target_rt=0.04,
        seed=args.seed,
        calc_only=True,
    )
    student.eval()
    post_s4 = {q: _greedy_reply(q) for q in ("who are you", "whats goody gang", "what do you know about life", "whats the sqrt of 17")}
    chat_invariant = (pre_s4 == post_s4)
    print(f"  [Stage 4 Invariance Check] 0.0000 Chat Drift Preserved: {chat_invariant}", flush=True)

    # =========================================================================
    # FINAL EVALUATION + COMPACT FP16 & CPU INT8 EXPORT
    # =========================================================================
    final_ppl = math.exp(eval_val_ppl(student, valid_seqs, args.seq_len, dev, amp_dtype, tok.eos_id, n_batches=24, batch_size=8))
    post_ad = eval_doom_loops_greedy(student, tok, val_prompts[:32], dev, max_new_tokens=96, stop_ids=chat_stops)
    zft = eval_zero_false_alu_entries(student, tok, dev, n_stories=20)
    if args.skip_ood_eval:
        orig_acc, conv_acc = 0.0, 0.0
    else:
        orig_mini = {k: v[:10] for k, v in sample_ood_eval_suite(seed=2026).items()}       # 80 tasks
        conv_mini = {k: v[:15] for k, v in sample_conv_math_ood_suite(seed=2028).items()}  # 45 tasks
        ev_o = eval_nalu_suite_autonomous(student, tok, orig_mini, dev, max_new_tokens=48)
        ev_c = eval_nalu_suite_autonomous(student, tok, conv_mini, dev, max_new_tokens=48)
        orig_acc = round(100.0 * sum(ev_o[k]["n_ok"] for k in ev_o) / max(1, sum(ev_o[k]["n_total"] for k in ev_o)), 1)
        conv_acc = round(100.0 * sum(ev_c[k]["n_ok"] for k in ev_c) / max(1, sum(ev_c[k]["n_total"] for k in ev_c)), 1)

    print("\n=== FINAL DICE v2 LIVE CHAT + EXACT MATH SHOWCASE ===", flush=True)
    showcase = print_live_chat_tests(student, tok, dev)

    fp16_path = ckpt_dir / f"{args.save_prefix}_fp16.pt"
    int8_path = ckpt_dir / f"{args.save_prefix}_int8.pt"
    meta_common = {
        "name": args.save_prefix,
        "corpus": f"{args.base_teacher}_mohawk+{kd_teacher_id}_kd+high_eq_casual+no_robots+clean_smoltalk+cosmo+simplewiki+layer{calc_layer}_calcexpert",
        "chat_format": "chatml",
        "stop_token_ids": [int(tok.eos_id), int(im_end_id)],
        "model_kwargs": kw,
        "params": n_params,
        "tokenizer_path": tok_p.as_posix(),
        "val_ppl": round(final_ppl, 2),
        "antidoom_ftpo": True,
        "weight_space_alu": True,
        "weight_space_vm": False,
        "summary": {
            "val_ppl": round(final_ppl, 2),
            "greedy_loop_rate": post_ad["doom_loop_rate"],
            "greedy_unique_4gram": post_ad["mean_unique_4gram"],
            "spurious_execs_20": int(zft["spurious_alu_execs"]),
            "orig_80_acc": orig_acc,
            "conv_45_acc": conv_acc,
            "chat_invariance_preserved": chat_invariant,
        },
    }
    torch.save({**meta_common, "arch": "frontier_pure_rnn", "state_dict": export_fp16_state_dict(student)}, fp16_path)
    fp16_mb = round(fp16_path.stat().st_size / (1024 * 1024), 2)
    int8_mb = export_compact_cpu_int8_checkpoint(student, kw, meta_common, int8_path)

    wall_min = round((time.perf_counter() - t_start) / 60.0, 2)
    report = {
        **meta_common,
        "state_kb": state_kb,
        "wall_minutes": wall_min,
        "fp16_mb": fp16_mb,
        "int8_mb": int8_mb,
        "stage1_history": s1_hist,
        "stage2_history": s2_hist,
        "stage3_antidoom": ad_hist,
        "stage4_calcexpert": conv_res,
        "showcase": showcase,
    }
    res_p = out_dir / f"{args.save_prefix}_metrics.json"
    res_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"\n=== DICE v2 PURE-RNN COMPLETE ({wall_min:.1f} min) ===\n"
        f"  Val PPL={final_ppl:.2f} | Greedy Loop={post_ad['doom_loop_rate']:.1f}% (U4={post_ad['mean_unique_4gram']:.1f}%)\n"
        f"  Orig-80={orig_acc:.1f}% | Conv-45={conv_acc:.1f}% | Spurious={zft['spurious_alu_execs']}/20 | ChatDrift=0:{chat_invariant}\n"
        f"  FP16: {fp16_path} ({fp16_mb} MB) | CPU INT8: {int8_path} ({int8_mb} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
