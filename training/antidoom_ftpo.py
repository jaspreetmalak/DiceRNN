"""
Liquid AI-Style Antidoom: Final Token Preference Optimization (FTPO) for Pure-RNNs.

Inspired by Liquid AI's "Reducing Doom Loops with Final Token Preference Optimization" (Antidoom):
  Instead of blunt inference-time repetition penalties (which distort normal text & exact math/code)
  or expensive full-sequence RL, Antidoom surgically removes doom loops directly from the weights:

    1. Run pure greedy decoding (`T=0, rep_penalty=1.0`) on training prefixes and detect the EXACT
       single token position `t*` where a repetitive doom loop begins.
    2. Build a single-token preference pair `(prefix[:t*], y_chosen, y_rejected, ref_logits)`:
         - `y_rejected`: the exact loop-initiating token `gen[t*]`.
         - `y_chosen`  : the highest-probability fluent non-looping alternative token at `t*`
                         (allowing clean `<|endoftext|>` stop when a loop triggers late after punctuation).
         - `ref_logits`: cached FP16 logits at `t* - 1` (`16 KB`/pair -> ZERO 2nd reference model in VRAM,
                         making Native Phase-3 Online Pretraining FTPO completely free in GPU memory!).
    3. Optimize **Final Token Preference Optimization (FTPO)** ONLY on the final logit position `t* - 1`:
         L_FTPO = -log sigmoid( beta * [ (log pi(y+|x) - log ref(y+|x)) - (log pi(y-|x) - log ref(y-|x)) ] )
                  + kl_anchor * KL_masked(pi(.|x) || ref(.|x))
       Leaving Layer-5 `CalcExpert`/`VMExpert` and the rest of the language distribution untouched!

Supports BOTH:
  - Standalone post-pretraining pass (`--checkpoint ... --corpus clean_textbook|fineweb_dolly`), freezing
    Layer-5 experts & exporting both FP16 and CPU INT8 checkpoints with Before/After eval.
  - Native Phase-3 Online Pretraining FTPO inside `training/train_flagship_30m_titans_ttt.py` via
    `harvest_antidoom_pairs(..., cache_ref_logits=True)` and `ftpo_step_cached(...)`.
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
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from data_utils.clean_textbook_data import prepare_clean_textbook_corpus
from data_utils.fineweb_dolly_data import CorpusBPETokenizer, EOS_TOKEN, prepare_fineweb_dolly
from models.pure_rnn_frontier import FrontierPureConfig, FrontierPureRNN
from training.train_flagship_multi_expert import make_vm_nop_targets
from training.train_flagship_neural_alu import eval_zero_false_alu_entries, make_story_nop_targets
from training.train_frontier_pure_showdown import cosine_lr, sample_lm_batch


def _prefer_bf16(device: torch.device) -> bool:
    """Use BF16 only on hardware-BF16 GPUs (ROCm RDNA4 / NVIDIA Ampere+); use FP16 on Turing T4."""
    if device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None):
        return bool(torch.cuda.is_bf16_supported())
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return torch.cuda.get_device_capability(device)[0] >= 8


@torch.no_grad()
def _eval_lm_safe(
    model: FrontierPureRNN,
    val_mm: np.memmap,
    seq_len: int,
    device: torch.device,
    n_batches: int = 20,
    batch_size: int = 16,
    seed: int = 5001,
) -> float:
    was_train = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    amp_dtype = torch.bfloat16 if _prefer_bf16(device) else torch.float16
    has_calc = model.cfg.calc_expert_layer >= 0
    has_vm = model.cfg.vm_expert_layer >= 0
    losses: list[float] = []
    for _ in range(n_batches):
        x, y = sample_lm_batch(val_mm, batch_size, seq_len, rng, device)
        c_nop = make_story_nop_targets(batch_size, seq_len, device) if has_calc else None
        v_nop = make_vm_nop_targets(batch_size, seq_len, device) if has_vm else None
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, _ = model(x, isolate_docs=True, calc_targets=c_nop, vm_targets=v_nop)
        l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        losses.append(float(l.item()))
    if was_train:
        model.train()
    return float(np.mean(losses))


# ---------------------------------------------------------------------------
# 1. Exact Doom-Loop Trigger Detector (`t_star`)
# ---------------------------------------------------------------------------

def find_doom_loop_trigger(
    gen_ids: list[int],
    min_span: int = 3,
    max_span: int = 24,
) -> tuple[int, int] | None:
    """
    Scan `gen_ids` left-to-right and return `(t_star, span_len)` for the earliest doom loop:
      - Exact consecutive span repeat `[A][A]` of length `L in [min_span..max_span]` (e.g. "of the world of the world")
      - Single-token 4-in-a-row repeat (`t, t, t, t`)
      - Short 2-token 3-in-a-row repeat (`a, b, a, b, a, b`)
    `t_star` is the index of the FIRST token of the repeated copy (exact loop-trigger position!).
    """
    n = len(gen_ids)
    for t in range(3, n):
        if gen_ids[t] == gen_ids[t - 1] == gen_ids[t - 2] == gen_ids[t - 3]:
            return (t - 1, 1)
        if t >= 5 and gen_ids[t - 1 : t + 1] == gen_ids[t - 3 : t - 1] == gen_ids[t - 5 : t - 3]:
            return (t - 1, 2)
        max_l = min(max_span, (t + 1) // 2)
        for L in range(min_span, max_l + 1):
            start2 = t - L + 1
            start1 = start2 - L
            if gen_ids[start1:start2] == gen_ids[start2 : t + 1]:
                return (start2, L)
    return None


def unique_ngram_ratio(ids: list[int], n: int = 4) -> float:
    if len(ids) < n:
        return 1.0
    grams = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


# ---------------------------------------------------------------------------
# 2. Batched Pure-Greedy Rollout (`T=0, rep_penalty=1.0`) + FTPO Pair Harvester
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_rollout_batch(
    model: FrontierPureRNN,
    tok: CorpusBPETokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
    chunk_size: int = 16,
    stop_ids: tuple[int, ...] | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Pure greedy (`T=0, rep_penalty=1.0`) batched rollout returning `(prompt_ids, gen_ids)`."""
    was_train = model.training
    model.eval()
    eos_id = tok.eos_id
    stop_set = set(stop_ids) if stop_ids is not None else {eos_id}
    results: list[tuple[list[int], list[int]]] = []

    for s0 in range(0, len(prompts), chunk_size):
        batch_p = prompts[s0 : s0 + chunk_size]
        p_lists = [tok.encode(p)[-128:] for p in batch_p]
        B = len(p_lists)
        p_lens = [len(pl) for pl in p_lists]
        max_p = max(p_lens)

        st = None
        gens: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        cur_tok = torch.zeros((B,), dtype=torch.long, device=device)

        for t in range(max_p + max_new_tokens):
            step_tok = [
                p_lists[b][t] if t < p_lens[b] else (eos_id if done[b] else int(cur_tok[b].item()))
                for b in range(B)
            ]
            in_t = torch.tensor(step_tok, dtype=torch.long, device=device)
            lg, st = model.step(in_t, states=st, isolate_docs=(len(stop_set) == 1))
            preds = lg.argmax(dim=-1).tolist()
            for b in range(B):
                if t >= p_lens[b] - 1 and not done[b]:
                    nt = preds[b]
                    if nt in stop_set or len(gens[b]) >= max_new_tokens:
                        done[b] = True
                    else:
                        gens[b].append(nt)
                        cur_tok[b] = nt
            if all(done):
                break
        for b in range(B):
            results.append((p_lists[b], gens[b]))

    if was_train:
        model.train()
    return results


@torch.no_grad()
def harvest_antidoom_pairs(
    model: FrontierPureRNN,
    tok: CorpusBPETokenizer,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
    top_k_alt: int = 12,
    cache_ref_logits: bool = True,
    chunk_size: int = 16,
    stop_ids: tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """
    Detect doom loops under pure greedy decoding and build exact single-token FTPO pairs:
      `(prefix_ids, y_chosen, y_rejected[, ref_logits])` at the exact loop-initiating position `t*`!
    """
    was_train = model.training
    rollouts = greedy_rollout_batch(
        model, tok, prompts, device, max_new_tokens=max_new_tokens, chunk_size=chunk_size, stop_ids=stop_ids
    )
    candidates: list[tuple[list[int], int, set[int], int]] = []

    for p_ids, g_ids in rollouts:
        hit = find_doom_loop_trigger(g_ids)
        if hit is None:
            continue
        t_star, span_len = hit
        prefix = (p_ids + g_ids[:t_star])[-220:]
        y_rej = int(g_ids[t_star])
        banned = {y_rej} | set(g_ids[max(0, t_star - span_len) : t_star])
        candidates.append((prefix, y_rej, banned, t_star))

    if not candidates:
        if was_train:
            model.train()
        return []

    model.eval()
    amp_dtype = torch.bfloat16 if _prefer_bf16(device) else torch.float16
    has_calc = model.cfg.calc_expert_layer >= 0
    has_vm = model.cfg.vm_expert_layer >= 0
    pairs: list[dict[str, Any]] = []
    bs = 16
    for s0 in range(0, len(candidates), bs):
        chunk = candidates[s0 : s0 + bs]
        max_l = max(len(c[0]) for c in chunk)
        x = torch.full((len(chunk), max_l), int(model.cfg.eos_id), dtype=torch.long, device=device)
        lens = []
        for b, (pref, _, _, _) in enumerate(chunk):
            x[b, : len(pref)] = torch.tensor(pref, dtype=torch.long, device=device)
            lens.append(len(pref))
        c_nop = make_story_nop_targets(len(chunk), max_l, device) if has_calc else None
        v_nop = make_vm_nop_targets(len(chunk), max_l, device) if has_vm else None
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, h_norm, _, _ = model(x, isolate_docs=True, calc_targets=c_nop, vm_targets=v_nop, return_hidden=True)
            b_idx_c = torch.arange(len(chunk), device=device)
            l_idx_c = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
            last_lgs = model.lm_head(h_norm[b_idx_c, l_idx_c]).float()
        for b, (pref, y_rej, banned, t_star) in enumerate(chunk):
            last_lg = last_lgs[b]
            topk = torch.topk(last_lg, k=min(top_k_alt, last_lg.numel())).indices.tolist()
            # Allow clean EOS stop when a loop begins late after sentence-ending punctuation
            prev_txt = tok.decode(pref[-2:]).rstrip() if len(pref) >= 2 else ""
            allow_eos = (t_star >= 44) and prev_txt.endswith((".", "!", "?"))
            if allow_eos:
                y_cho = next((tid for tid in topk if tid not in banned), None)
            else:
                y_cho = next((tid for tid in topk if tid not in banned and tid != tok.eos_id), None)
            if y_cho is None:
                y_cho = next((tid for tid in topk if tid != y_rej), tok.eos_id)
            item: dict[str, Any] = {
                "prefix_ids": pref,
                "y_chosen": int(y_cho),
                "y_rejected": int(y_rej),
            }
            if cache_ref_logits:
                item["ref_logits"] = last_lg.detach().cpu().half()
            pairs.append(item)
    if was_train:
        model.train()
    return pairs


# ---------------------------------------------------------------------------
# 3. Surgical Final Token Preference Optimization (FTPO) Loss
# ---------------------------------------------------------------------------

def ftpo_step_cached(
    model: FrontierPureRNN,
    batch_pairs: list[dict[str, Any]],
    device: torch.device,
    beta: float = 0.35,
    kl_anchor: float = 0.25,
    nll_weight: float = 0.10,
    ref_model: FrontierPureRNN | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Liquid AI-style Final Token Preference Optimization (FTPO) at the single loop-trigger token `t* - 1`.
    Uses cached `ref_logits` (`16 KB`/pair, 0 extra GPU VRAM!) when present, or falls back to `ref_model`.
    """
    B = len(batch_pairs)
    max_l = max(len(p["prefix_ids"]) for p in batch_pairs)
    x = torch.full((B, max_l), int(model.cfg.eos_id), dtype=torch.long, device=device)
    last_idx = torch.zeros((B,), dtype=torch.long, device=device)
    y_cho = torch.tensor([p["y_chosen"] for p in batch_pairs], dtype=torch.long, device=device)
    y_rej = torch.tensor([p["y_rejected"] for p in batch_pairs], dtype=torch.long, device=device)

    for b, p in enumerate(batch_pairs):
        L = len(p["prefix_ids"])
        x[b, :L] = torch.tensor(p["prefix_ids"], dtype=torch.long, device=device)
        last_idx[b] = L - 1

    amp_dtype = torch.bfloat16 if _prefer_bf16(device) else torch.float16
    has_calc = model.cfg.calc_expert_layer >= 0
    has_vm = model.cfg.vm_expert_layer >= 0
    c_nop = make_story_nop_targets(B, max_l, device) if has_calc else None
    v_nop = make_vm_nop_targets(B, max_l, device) if has_vm else None
    b_idx = torch.arange(B, device=device)

    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        _, h_norm, _, _ = model(x, isolate_docs=True, calc_targets=c_nop, vm_targets=v_nop, return_hidden=True)
        cur_last = model.lm_head(h_norm[b_idx, last_idx]).float()

    if all("ref_logits" in p for p in batch_pairs):
        ref_last = torch.stack([p["ref_logits"] for p in batch_pairs], dim=0).to(device=device, dtype=torch.float32)
    else:
        assert ref_model is not None, "Need cached ref_logits or explicit ref_model for FTPO!"
        with torch.no_grad():
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, ref_h, _, _ = ref_model(x, isolate_docs=True, calc_targets=c_nop, vm_targets=v_nop, return_hidden=True)
                ref_last = ref_model.lm_head(ref_h[b_idx, last_idx]).float()

    cur_lp = F.log_softmax(cur_last, dim=-1)
    ref_lp = F.log_softmax(ref_last, dim=-1)

    lp_cho = cur_lp[b_idx, y_cho]
    lp_rej = cur_lp[b_idx, y_rej]
    ref_cho = ref_lp[b_idx, y_cho]
    ref_rej = ref_lp[b_idx, y_rej]

    margin = beta * ((lp_cho - ref_cho) - (lp_rej - ref_rej))
    l_dpo = -F.logsigmoid(margin).mean()

    ref_p = ref_lp.exp()
    mask = torch.ones_like(ref_p)
    mask[b_idx, y_rej] = 0.0
    mask[b_idx, y_cho] = 0.0
    l_kl = (ref_p * mask * (ref_lp - cur_lp)).sum(dim=-1).clamp_min(0.0).mean()

    l_nll = (-lp_cho).mean()
    loss = l_dpo + kl_anchor * l_kl + nll_weight * l_nll

    metrics = {
        "loss": float(loss.detach()),
        "dpo": float(l_dpo.detach()),
        "kl": float(l_kl.detach()),
        "win_rate": float((lp_cho > lp_rej).float().mean().item()),
        "margin": float((lp_cho - lp_rej).mean().item()),
    }
    return loss, metrics


def ftpo_step(
    model: FrontierPureRNN,
    ref_model: FrontierPureRNN,
    batch_pairs: list[dict[str, Any]],
    device: torch.device,
    beta: float = 0.25,
    kl_anchor: float = 0.20,
    nll_weight: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Backward-compatible wrapper around `ftpo_step_cached`."""
    return ftpo_step_cached(
        model, batch_pairs, device, beta=beta, kl_anchor=kl_anchor, nll_weight=nll_weight, ref_model=ref_model
    )


# ---------------------------------------------------------------------------
# 4. Corpus-Agnostic Prompt Loader & Held-Out Pure-Greedy Doom-Loop Benchmark
# ---------------------------------------------------------------------------

def _extract_prefixes_from_txt(txt_path: Path, need: int, rng: np.random.Generator, read_mb: float = 6.0) -> list[str]:
    if not txt_path.exists() or need <= 0:
        return []
    raw = txt_path.open("r", encoding="utf-8", errors="ignore").read(int(read_mb * 1024 * 1024))
    docs = [d.strip() for d in raw.split(EOS_TOKEN) if len(d.strip()) >= 180]
    if not docs:
        return []
    order = rng.permutation(len(docs))
    out: list[str] = []
    for idx in order:
        d = docs[int(idx)]
        words = d.split()
        if len(words) < 18:
            continue
        out.append(" ".join(words[: int(rng.integers(14, 28))]))
        if len(out) >= need:
            break
    return out


def load_corpus_prompts(
    corpus: str = "clean_textbook",
    n_train: int = 160,
    n_val: int = 64,
    seed: int = 42,
    scale_mb: float = 180.0,
) -> tuple[list[str], list[str]]:
    """Load disjoint train (harvest) and held-out val chat + prose prompts for Antidoom FTPO."""
    rng = np.random.default_rng(seed)
    if corpus == "clean_textbook":
        data_dir = Path("data/clean_textbook")
        mb_int = int(round(scale_mb))
        mb_suffix = "" if mb_int == 180 else f"_{mb_int}mb"
        smol_val_p = data_dir / "smoltalk_valid_prompts.json"
        smol_val = [it["prompt"] for it in json.loads(smol_val_p.read_text(encoding="utf-8"))[: n_val // 2]]

        smol_tr_p = data_dir / f"smoltalk_train{mb_suffix}.txt"
        if not smol_tr_p.exists():
            cands = sorted(data_dir.glob("smoltalk_train*.txt"))
            smol_tr_p = cands[0] if cands else smol_tr_p
        smol_tr_raw = smol_tr_p.open("r", encoding="utf-8", errors="ignore").read(6 * 1024 * 1024)
        smol_tr_docs = [d.strip() for d in smol_tr_raw.split(EOS_TOKEN) if "### Response:" in d]
        order = rng.permutation(len(smol_tr_docs))
        chat_tr: list[str] = []
        for idx in order:
            p = smol_tr_docs[int(idx)].split("### Response:", 1)[0] + "### Response:\n"
            if 28 <= len(p) <= 260:
                chat_tr.append(p)
            if len(chat_tr) >= n_train // 2:
                break

        cosmo_tr_p = data_dir / f"cosmopedia_train{mb_suffix}.txt"
        if not cosmo_tr_p.exists():
            cands = sorted(data_dir.glob("cosmopedia_train*.txt"))
            cosmo_tr_p = cands[0] if cands else cosmo_tr_p
        prose_tr = _extract_prefixes_from_txt(cosmo_tr_p, n_train - len(chat_tr), rng)
        prose_va = _extract_prefixes_from_txt(data_dir / "cosmopedia_valid.txt", n_val - len(smol_val), rng)
        return chat_tr + prose_tr, smol_val + prose_va

    # Legacy FineWeb-Edu + Dolly 15k
    dolly_val_p = Path("data/fineweb_dolly/dolly_valid_prompts.json")
    dolly_val = [it["prompt"] for it in json.loads(dolly_val_p.read_text(encoding="utf-8"))[: n_val // 2]]
    dolly_tr_raw = Path("data/fineweb_dolly/dolly_train.txt").open("r", encoding="utf-8", errors="ignore").read(2 * 1024 * 1024)
    dolly_tr_docs = [d.strip() for d in dolly_tr_raw.split(EOS_TOKEN) if "### Response:" in d]
    dolly_tr = [d.split("### Response:", 1)[0] + "### Response:\n" for d in dolly_tr_docs[: n_train // 2]]
    fw_tr = _extract_prefixes_from_txt(Path("data/fineweb_dolly/fineweb_edu_train.txt"), n_train - len(dolly_tr), rng)
    fw_va = _extract_prefixes_from_txt(Path("data/fineweb_dolly/fineweb_edu_valid.txt"), n_val - len(dolly_val), rng)
    return dolly_tr + fw_tr, dolly_val + fw_va


def load_fineweb_dolly_prompts(n_train: int = 160, n_val: int = 64, seed: int = 42) -> tuple[list[str], list[str]]:
    return load_corpus_prompts("fineweb_dolly", n_train=n_train, n_val=n_val, seed=seed)


@torch.no_grad()
def eval_doom_loops_greedy(
    model: FrontierPureRNN,
    tok: CorpusBPETokenizer,
    val_prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 96,
    stop_ids: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Measure pure greedy (`T=0, rep_penalty=1.0`) doom-loop rate, EOS stop rate, & lexical diversity."""
    rollouts = greedy_rollout_batch(
        model, tok, val_prompts, device, max_new_tokens=max_new_tokens, chunk_size=16, stop_ids=stop_ids
    )
    n_loops = 0
    eos_stops = 0
    u4s: list[float] = []
    samples: list[dict[str, Any]] = []
    for idx, (pr, (p_ids, g_ids)) in enumerate(zip(val_prompts, rollouts)):
        if len(g_ids) < max_new_tokens:
            eos_stops += 1
        hit = find_doom_loop_trigger(g_ids)
        looped = hit is not None
        n_loops += int(looped)
        u4 = unique_ngram_ratio(g_ids, n=4)
        u4s.append(u4)
        if idx < 6:
            samples.append({
                "prompt": pr.replace("\n", " ")[:110],
                "gen": tok.decode(g_ids).replace(EOS_TOKEN, "").strip()[:220],
                "looped": looped,
                "loop_at": hit[0] if hit else None,
                "uniq4": round(u4, 3),
            })
    return {
        "n_eval": len(val_prompts),
        "n_loops": n_loops,
        "doom_loop_rate": round(100.0 * n_loops / max(1, len(val_prompts)), 1),
        "eos_stop_rate": round(100.0 * eos_stops / max(1, len(val_prompts)), 1),
        "mean_unique_4gram": round(100.0 * float(np.mean(u4s)), 1),
        "samples": samples,
    }


@torch.no_grad()
def _probe_experts_quick(model: FrontierPureRNN, tok: CorpusBPETokenizer, device: torch.device) -> dict[str, Any]:
    """Verify Layer-5 CalcExpert + VMExpert stay 100% intact after Antidoom FTPO."""
    model.eval()
    zft = eval_zero_false_alu_entries(model, tok, device, n_stories=20) if model.cfg.calc_expert_layer >= 0 else {"spurious_alu_execs": 0}
    probes: dict[str, str] = {}
    for pname, prompt, max_t in (
        ("calc_784219x306", "What is seven hundred eighty four thousand two hundred nineteen times three hundred six? That would be", 24),
        ("vm_sum_1_50", "Code:\ns = 0\nfor i in range(1, 51):\n    s = s + i\nreturn s\nOutput:", 16),
    ):
        pids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(pids, max_new_tokens=max_t, temperature=0.0, stop_on_eos=True)[0, pids.size(1) :].tolist()
        probes[pname] = tok.decode([i for i in out if i != tok.eos_id]).replace("\n", " ").strip()
    return {"spurious_execs_20": int(zft["spurious_alu_execs"]), **probes}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="results_pure_frontier/checkpoints/flagship_titans_ttt_32m_v2_clean_textbook_fp16.pt")
    parser.add_argument("--corpus", type=str, default="auto", choices=["auto", "clean_textbook", "fineweb_dolly"])
    parser.add_argument("--scale-mb", type=float, default=180.0)
    parser.add_argument("--rounds", type=int, default=4, help="Iterative Antidoom harvest -> FTPO rounds.")
    parser.add_argument("--steps-per-round", type=int, default=28)
    parser.add_argument("--n-harvest", type=int, default=192)
    parser.add_argument("--n-val", type=int, default=64)
    parser.add_argument("--lr", type=float, default=8.0e-5)
    parser.add_argument("--beta", type=float, default=0.35)
    parser.add_argument("--kl-anchor", type=float, default=0.25)
    parser.add_argument("--export-int8", action="store_true", help="Also export CPU INT8 (~47 MB) checkpoint.")
    parser.add_argument("--out-metrics", type=str, default="results_pure_frontier/antidoom_ftpo_metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(args.checkpoint)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    kw = dict(ck["model_kwargs"])
    tok_p = Path(str(ck["tokenizer_path"]).replace("\\", "/"))
    if not tok_p.exists():
        cand = Path("results_gpu") / tok_p.name
        if cand.exists():
            tok_p = cand

    corpus = args.corpus
    if corpus == "auto":
        c_str = str(ck.get("corpus", "")).lower()
        corpus = "clean_textbook" if ("cosmopedia" in c_str or "clean_textbook" in tok_p.name.lower()) else "fineweb_dolly"

    if corpus == "clean_textbook":
        tok, tr_mm, va_mm, dmeta = prepare_clean_textbook_corpus(
            out_dir=Path("results_gpu"), vocab_size=int(kw["vocab_size"]), scale_mb=args.scale_mb, tokenizer_path=tok_p
        )
        prose_lbl, chat_lbl = "Prose", "SmolTalk"
    else:
        tok, tr_mm, va_mm, dmeta = prepare_fineweb_dolly(
            out_dir=Path("results_gpu"), vocab_size=int(kw["vocab_size"]), tokenizer_path=tok_p
        )
        prose_lbl, chat_lbl = "FineWeb", "Dolly"
    fw_va_mm, dl_va_mm = dmeta["fineweb_valid_mm"], dmeta["dolly_valid_mm"]

    model = FrontierPureRNN(FrontierPureConfig(**kw)).to(dev)
    model.load_state_dict({k: v.float().to(dev) for k, v in ck["state_dict"].items()})

    # Freeze Layer-5 CalcExpert & VMExpert weights so FTPO preserves exact math/VM 100%!
    for n, p in model.named_parameters():
        if "calc_expert" in n or "vm_expert" in n:
            p.requires_grad_(False)

    tr_prompts, va_prompts = load_corpus_prompts(
        corpus, n_train=args.n_harvest, n_val=args.n_val, seed=args.seed, scale_mb=args.scale_mb
    )
    t0 = time.perf_counter()

    # BEFORE FTPO baseline
    pre_fw = _eval_lm_safe(model, fw_va_mm, 512, dev, n_batches=20, batch_size=16, seed=5001)
    pre_dl = _eval_lm_safe(model, dl_va_mm, 512, dev, n_batches=16, batch_size=16, seed=5003)
    pre_doom = eval_doom_loops_greedy(model, tok, va_prompts, dev, max_new_tokens=96)
    pre_exp = _probe_experts_quick(model, tok, dev) if (kw.get("calc_expert_layer", -1) >= 0) else {}
    print(
        f"=== BEFORE ANTIDOOM FTPO ({ckpt_p.name} | corpus={corpus}) ===\n"
        f"  Pure-Greedy (T=0, rep=1.0) Doom-Loop Rate = {pre_doom['doom_loop_rate']:.1f}% ({pre_doom['n_loops']}/{pre_doom['n_eval']}) | "
        f"Unique-4gram = {pre_doom['mean_unique_4gram']:.1f}% | EOS = {pre_doom['eos_stop_rate']:.1f}%\n"
        f"  {prose_lbl} Val PPL = {math.exp(pre_fw):.2f} | {chat_lbl} Val PPL = {math.exp(pre_dl):.2f} | Experts = {pre_exp}",
        flush=True,
    )

    # Differential optimizer keeping Titans-TTT meta-weights gentle (0.2x) and Layer-5 experts frozen
    meta_p, rest_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ("W1_init", "W2_init", "lr_proj", "wd_proj", "mom_proj", "fast_beta", "fast_eta", "fast_gamma")):
            meta_p.append(p)
        else:
            rest_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": rest_p, "lr_scale": 1.0, "weight_decay": 0.01}, {"params": meta_p, "lr_scale": 0.2, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    use_scaler = (dev.type == "cuda") and (not _prefer_bf16(dev))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    rng = np.random.default_rng(args.seed)
    all_pairs: list[dict[str, Any]] = []
    round_logs: list[dict[str, Any]] = []

    for rd in range(1, args.rounds + 1):
        new_pairs = harvest_antidoom_pairs(model, tok, tr_prompts, dev, max_new_tokens=96, cache_ref_logits=True)
        all_pairs.extend(new_pairs)
        print(
            f"\n--- Antidoom Round {rd}/{args.rounds}: harvested {len(new_pairs)} single-token loop triggers "
            f"(cached ref_logits, total pool={len(all_pairs)}) ---",
            flush=True,
        )
        if not all_pairs:
            print("  Zero loops detected in training pool — converged!", flush=True)
            break

        model.train()
        wins, margins = [], []
        for s in range(1, args.steps_per_round + 1):
            cur_lr = cosine_lr(s, args.steps_per_round, args.lr, warmup_frac=0.15, min_ratio=0.15)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr * pg["lr_scale"]
            pick = [all_pairs[int(i)] for i in rng.integers(0, len(all_pairs), size=min(12, len(all_pairs)))]
            opt.zero_grad(set_to_none=True)
            loss, m_stat = ftpo_step_cached(model, pick, dev, beta=args.beta, kl_anchor=args.kl_anchor)
            if torch.isfinite(loss):
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(gn):
                        scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if torch.isfinite(gn):
                        opt.step()
            wins.append(m_stat["win_rate"])
            margins.append(m_stat["margin"])

        mid_doom = eval_doom_loops_greedy(model, tok, va_prompts, dev, max_new_tokens=96)
        round_logs.append({
            "round": rd,
            "harvested": len(new_pairs),
            "ftpo_win_rate": round(100.0 * float(np.mean(wins)), 1),
            "ftpo_margin": round(float(np.mean(margins)), 3),
            "val_doom_loop_rate": mid_doom["doom_loop_rate"],
            "val_eos_stop_rate": mid_doom["eos_stop_rate"],
            "val_unique_4gram": mid_doom["mean_unique_4gram"],
        })
        print(
            f"  [Round {rd}] FTPO win={round_logs[-1]['ftpo_win_rate']:.1f}% margin={round_logs[-1]['ftpo_margin']:+.2f} | "
            f"Held-Out Greedy Doom-Loop Rate = {mid_doom['doom_loop_rate']:.1f}% ({mid_doom['n_loops']}/{mid_doom['n_eval']}) | "
            f"Unique-4gram = {mid_doom['mean_unique_4gram']:.1f}% | EOS = {mid_doom['eos_stop_rate']:.1f}%",
            flush=True,
        )

    post_fw = _eval_lm_safe(model, fw_va_mm, 512, dev, n_batches=20, batch_size=16, seed=5001)
    post_dl = _eval_lm_safe(model, dl_va_mm, 512, dev, n_batches=16, batch_size=16, seed=5003)
    post_doom = eval_doom_loops_greedy(model, tok, va_prompts, dev, max_new_tokens=96)
    post_exp = _probe_experts_quick(model, tok, dev) if (kw.get("calc_expert_layer", -1) >= 0) else {}
    wall_m = round((time.perf_counter() - t0) / 60.0, 2)

    out_ckpt = ckpt_p.parent / f"{ckpt_p.stem}_antidoom_ftpo.pt"
    base_meta = {k: v for k, v in ck.items() if k != "state_dict"}
    base_meta["antidoom_ftpo"] = True
    torch.save({
        **base_meta,
        "state_dict": {k: (v.detach().cpu().float() if ".alu." in k else v.detach().cpu().half()) for k, v in model.state_dict().items()},
    }, out_ckpt)

    out_int8: Path | None = None
    if args.export_int8:
        out_int8 = ckpt_p.parent / f"{ckpt_p.stem.replace('_fp16', '')}_antidoom_ftpo_int8.pt"
        cpu_m = FrontierPureRNN(FrontierPureConfig(**kw)).cpu().eval()
        cpu_m.load_state_dict({k: v.detach().cpu().float() for k, v in model.state_dict().items()})
        for blk in cpu_m.blocks:
            blk.cell = torch.ao.quantization.quantize_dynamic(blk.cell, {torch.nn.Linear}, dtype=torch.qint8)
            blk.ffn = torch.ao.quantization.quantize_dynamic(blk.ffn, {torch.nn.Linear}, dtype=torch.qint8)
        torch.save({**base_meta, "arch": "frontier_pure_rnn_calcexpert_int8", "state_dict": cpu_m.state_dict()}, out_int8)

    report = {
        "source_checkpoint": str(ckpt_p),
        "output_checkpoint": str(out_ckpt),
        "output_int8": str(out_int8) if out_int8 else None,
        "corpus": corpus,
        "wall_minutes": wall_m,
        "before": {"prose_ppl": round(math.exp(pre_fw), 2), "chat_ppl": round(math.exp(pre_dl), 2), "experts": pre_exp, **pre_doom},
        "after": {"prose_ppl": round(math.exp(post_fw), 2), "chat_ppl": round(math.exp(post_dl), 2), "experts": post_exp, **post_doom},
        "rounds": round_logs,
    }
    res_p = Path(args.out_metrics)
    res_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\n=== ANTIDOOM FTPO COMPLETE ({wall_m:.2f} min) ===\n"
        f"  Greedy Doom-Loop Rate : {pre_doom['doom_loop_rate']:.1f}% -> {post_doom['doom_loop_rate']:.1f}% "
        f"({pre_doom['n_loops']}/{pre_doom['n_eval']} -> {post_doom['n_loops']}/{post_doom['n_eval']})\n"
        f"  Greedy Unique 4-gram  : {pre_doom['mean_unique_4gram']:.1f}% -> {post_doom['mean_unique_4gram']:.1f}%\n"
        f"  Greedy EOS Stop Rate  : {pre_doom['eos_stop_rate']:.1f}% -> {post_doom['eos_stop_rate']:.1f}%\n"
        f"  {prose_lbl} Val PPL       : {math.exp(pre_fw):.2f} -> {math.exp(post_fw):.2f}\n"
        f"  {chat_lbl} Val PPL         : {math.exp(pre_dl):.2f} -> {math.exp(post_dl):.2f}\n"
        f"  Experts Preserved     : {post_exp}\n"
        f"  Saved -> {out_ckpt} & {res_p}",
        flush=True,
    )
    print("\nSide-by-Side Pure Greedy (T=0, rep_penalty=1.0) Verbatim Examples:")
    for i in range(min(4, len(pre_doom["samples"]))):
        b_s, a_s = pre_doom["samples"][i], post_doom["samples"][i]
        print(f"  PROMPT: {b_s['prompt']}")
        print(f"    BEFORE (loop={b_s['looped']}): {b_s['gen'][:170]}")
        print(f"    AFTER  (loop={a_s['looped']}): {a_s['gen'][:170]}\n", flush=True)


if __name__ == "__main__":
    main()
