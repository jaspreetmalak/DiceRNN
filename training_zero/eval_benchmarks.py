"""
Dice-Zero Comprehensive Scientific Intelligence & Reasoning-Effort Benchmark Suite:
  1. Zero-shot Multiple-Choice Log-Likelihood Benchmarks (Pure-RNN, O(1) state!)
     compared across ALL Design-A Latent Depths (`R=1` vs `R=2` vs `R=3`):
       - MMLU (balanced subset across subjects)
       - PIQA (physical commonsense)
       - ARC-Easy & ARC-Challenge (science reasoning)
       - HellaSwag (commonsense continuation)
  2. Generative Reasoning Benchmarks Across ALL 3 Reasoning Efforts (`low (R=1)` vs `medium (R=2)` vs `high (R=3)`):
       - GSM8K-test (exact numeric match!)
       - MBPP / Algorithmic Python Coding pass@1 (isolated subprocess unit tests!)
       - Programmatic Logic Puzzles (Knights & Knaves, Syllogisms, Sequence Deduction — exact verifier!)
  3. Monotonic Test-Time Depth Scaling (`R=1 -> R=2 -> R=3`), Effort-Budget Compliance (`<think>` token
     scaling across low/medium/high), and Anti-Doom 4-Gram Loop Audit!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer as HFTokenizer

from training_zero.gendelta_ops import _is_native_bf16
from training_zero.model import DiceZeroConfig, DiceZeroModel
from training_zero.rlvr_grpo import (
    check_logic_answer,
    check_math_answer,
    check_python_code,
    generate_coding_tasks,
    generate_logic_puzzles,
    has_doom_loop,
)
from training_zero.sft_reasoning import EFFORT_TO_LOOPS, _split_think_answer


# ---------------------------------------------------------------------------
# 1. Multiple-Choice Zero-Shot Log-Likelihood Scorer (R=1 vs R=2 vs R=3)
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_mc_choice(
    model: DiceZeroModel,
    tok: HFTokenizer,
    context: str,
    choice: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_loops: int = 3,
) -> float:
    """Length-normalized log-likelihood (`acc_norm`) of `choice` given `context` at loop depth `R=num_loops`."""
    c_ids = tok.encode(context).ids
    full_ids = tok.encode(context + choice).ids
    if len(full_ids) <= len(c_ids):
        return -1e9
    x = torch.tensor([full_ids[:-1]], device=device, dtype=torch.long)
    y = torch.tensor([full_ids[1:]], device=device, dtype=torch.long)
    start = max(0, len(c_ids) - 1)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        h, _ = model.forward_hidden(x, isolate_docs=False, num_loops=num_loops)
        hc = h[:, start:, :]
        yc = y[:, start:]
        logits = F.linear(hc, model.lm_head_weight().to(hc.dtype)).float()
        lp = F.log_softmax(logits, dim=-1).gather(-1, yc.unsqueeze(-1)).squeeze(-1)
    return float(lp.mean().item())


def _offline_synthetic_mc_items() -> dict[str, list[tuple[str, list[str], int]]]:
    """Tiny deterministic offline MC benchmark items for unit-testing eval_mc_suite without network."""
    return {
        "MMLU": [
            ("Question: What is the chemical symbol for gold?\nA. Ag\nB. Au\nC. Fe\nD. Cu\nAnswer:", [" A", " B", " C", " D"], 1),
            ("Question: Which planet is closest to the Sun?\nA. Mercury\nB. Venus\nC. Mars\nD. Jupiter\nAnswer:", [" A", " B", " C", " D"], 0),
        ],
        "PIQA": [
            ("Goal: To boil water quickly on a stove.\nSolution:", [" Put a lid on the pot to trap heat.", " Put ice cubes into the pot first."], 0),
            ("Goal: Keep a wooden cutting board clean.\nSolution:", [" Wash it with warm soapy water and dry it.", " Leave raw meat on it overnight."], 0),
        ],
        "ARC-Easy": [
            ("Question: Which force pulls objects toward Earth?\nAnswer:", [" Magnetism", " Gravity", " Friction", " Tension"], 1),
        ],
        "ARC-Challenge": [
            ("Question: Why does a metal spoon feel colder than a wooden spoon at room temperature?\nAnswer:", [" Metal conducts heat away faster.", " Metal has a lower temperature.", " Wood generates heat.", " Metal reflects air."], 0),
        ],
        "HellaSwag": [
            ("A baker slides a tray of fresh dough into the hot oven and closes the door.", [" After twenty minutes, golden loaves of bread fill the kitchen with warmth.", " The bicycle immediately flies into outer space."], 0),
        ],
    }


_MC_TASK_CANONICAL: dict[str, str] = {
    "mmlu": "MMLU",
    "piqa": "PIQA",
    "arc_easy": "ARC-Easy",
    "arc-easy": "ARC-Easy",
    "arceasy": "ARC-Easy",
    "arc_challenge": "ARC-Challenge",
    "arc-challenge": "ARC-Challenge",
    "arcchallenge": "ARC-Challenge",
    "hellaswag": "HellaSwag",
}
_GEN_TASK_CANONICAL: dict[str, str] = {
    "gsm8k": "gsm8k",
    "code": "code",
    "mbpp": "code",
    "logic": "logic",
}


def parse_eval_tasks(tasks_arg: str | list[str] | None) -> tuple[set[str] | None, set[str] | None]:
    """
    Parse `--tasks` filter into `(mc_selected, gen_selected)` sets.
    Returns `(None, None)` when empty/`all` (meaning run all tasks).
    Supports comma- or space-separated names: `mmlu,piqa,arc_easy,arc_challenge,hellaswag,mc,gsm8k,code,mbpp,logic,gen,all`.
    """
    if not tasks_arg:
        return None, None
    raw_items = [tasks_arg] if isinstance(tasks_arg, str) else list(tasks_arg)
    tokens = [tok.strip().lower() for item in raw_items for tok in item.split(",") if tok.strip()]
    if not tokens or "all" in tokens:
        return None, None
    mc_sel: set[str] = set()
    gen_sel: set[str] = set()
    for t in tokens:
        if t == "mc":
            mc_sel.update(_MC_TASK_CANONICAL.values())
        elif t == "gen":
            gen_sel.update(_GEN_TASK_CANONICAL.values())
        elif t in _MC_TASK_CANONICAL:
            mc_sel.add(_MC_TASK_CANONICAL[t])
        elif t in _GEN_TASK_CANONICAL:
            gen_sel.add(_GEN_TASK_CANONICAL[t])
        else:
            valid = sorted(set(_MC_TASK_CANONICAL) | set(_GEN_TASK_CANONICAL) | {"mc", "gen", "all"})
            raise ValueError(f"Unknown --tasks entry {t!r}; valid options: {valid}")
    return mc_sel, gen_sel


def merge_eval_scorecards(json_paths: list[str | Path], out_json: str | Path | None = None) -> dict[str, Any]:
    """Merge K sharded eval JSON files (from parallel T4 workers) into one unified scorecard."""
    merged: dict[str, Any] = {}
    for p in json_paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        for k, v in data.items():
            if k == "scorecard_summary":
                continue
            if k.startswith("mc_R") and isinstance(v, dict):
                dst = merged.setdefault(k, {})
                for bk, bv in v.items():
                    if bk != "MC_Average":
                        dst[bk] = bv
            elif k in ("gsm8k_efforts", "code_efforts", "logic_efforts"):
                merged[k] = v
            elif k == "eval_minutes":
                merged[k] = round(float(merged.get(k, 0.0)) + float(v), 2)
            elif k not in merged:
                merged[k] = v
    for k, v in merged.items():
        if k.startswith("mc_R") and isinstance(v, dict):
            vals = [fv for bk, fv in v.items() if bk != "MC_Average"]
            if vals:
                v["MC_Average"] = round(float(np.mean(vals)), 2)
    merged["scorecard_summary"] = build_scorecard_summary(merged)
    if out_json is not None:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def _hf_retry_eval(fn, retries: int = 3, base_delay: float = 2.0):
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                raise
            time.sleep(base_delay * (2.0 ** attempt))
    assert last_exc is not None
    raise last_exc


def _read_eval_parquet(
    repo_id: str,
    filename: str,
    revision: str = "main",
    columns: list[str] | None = None,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """
    Download & read a HuggingFace Parquet benchmark file via `huggingface_hub` + `pyarrow.parquet`
    (ZERO `datasets` dependency, optional persistent `--cache-dir`, Windows-safe cleanup!).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    def _load_file(pq_path: str | Path) -> list[dict[str, Any]]:
        pf = pq.ParquetFile(pq_path)
        avail = set(pf.schema_arrow.names)
        need_cols = [c for c in (columns or pf.schema_arrow.names) if c in avail]
        rows: list[dict[str, Any]] = []
        try:
            for rgi in range(pf.num_row_groups):
                tbl = pf.read_row_group(rgi, columns=need_cols)
                n_r = tbl.num_rows
                col_lists = {c: tbl[c].to_pylist() for c in need_cols}
                del tbl
                for i in range(n_r):
                    rows.append({c: col_lists[c][i] for c in need_cols})
                del col_lists
        finally:
            del pf
            gc.collect()
        return rows

    if cache_dir is not None:
        repo_sub = cache_dir / repo_id.replace("/", "__")
        cached_file = repo_sub / Path(*filename.split("/"))
        if cached_file.exists():
            return _load_file(cached_file)
        repo_sub.mkdir(parents=True, exist_ok=True)
        local_pq = _hf_retry_eval(
            lambda: hf_hub_download(
                repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision, local_dir=str(repo_sub)
            )
        )
        return _load_file(local_pq)

    with tempfile.TemporaryDirectory(prefix="dz_eval_pq_") as td:
        local_pq = _hf_retry_eval(
            lambda: hf_hub_download(
                repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision, local_dir=td
            )
        )
        return _load_file(local_pq)


def _load_mc_datasets(
    n_per_task: int = 100,
    synthetic_only: bool = False,
    selected_tasks: set[str] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, list[tuple[str, list[str], int]]]:
    """Load standardized `(context, choices, gold_idx)` lists via Direct Parquet (ZERO `datasets` dependency!)."""
    def _want(name: str) -> bool:
        return selected_tasks is None or name in selected_tasks

    if synthetic_only:
        return {k: v for k, v in _offline_synthetic_mc_items().items() if _want(k)}

    mc_items: dict[str, list[tuple[str, list[str], int]]] = {}

    # 1. MMLU subset (balanced stride across all 57 subjects in `all/validation`)
    if _want("MMLU"):
        try:
            rows = _read_eval_parquet(
                "cais/mmlu",
                "all/validation-00000-of-00001.parquet",
                columns=["question", "subject", "choices", "answer"],
                cache_dir=cache_dir,
            )
            stride = max(1, len(rows) // max(1, n_per_task))
            selected = rows[::stride][:n_per_task]
            letters = ["A", "B", "C", "D"]
            items: list[tuple[str, list[str], int]] = []
            for row in selected:
                ch = row["choices"]
                if not isinstance(ch, list) or len(ch) != 4:
                    continue
                q = (
                    f"Subject: {row.get('subject', 'general')}\n"
                    f"Question: {row['question']}\n"
                    f"A. {ch[0]}\nB. {ch[1]}\nC. {ch[2]}\nD. {ch[3]}\nAnswer:"
                )
                gold_idx = int(row["answer"])
                items.append((q, [f" {letters[k]}" for k in range(4)], gold_idx))
            if items:
                mc_items["MMLU"] = items
        except Exception as exc:
            print(f"  [Eval Load MMLU] skipped: {exc}", flush=True)

    # 2. PIQA (Parquet-native `baber/piqa` on main, fallback to `ybisk/piqa @ refs/convert/parquet`)
    if _want("PIQA"):
        for piqa_repo, piqa_file, piqa_rev in (
            ("baber/piqa", "piqa_validation.parquet", "main"),
            ("ybisk/piqa", "plain_text/validation/0000.parquet", "refs/convert/parquet"),
        ):
            try:
                rows = _read_eval_parquet(
                    piqa_repo, piqa_file, revision=piqa_rev, columns=["goal", "sol1", "sol2", "label"], cache_dir=cache_dir
                )
                items = []
                for row in rows[:n_per_task]:
                    lbl = int(row["label"])
                    if lbl not in (0, 1):
                        continue
                    ctx = f"Goal: {row['goal']}\nSolution:"
                    items.append((ctx, [" " + str(row["sol1"]), " " + str(row["sol2"])], lbl))
                if items:
                    mc_items["PIQA"] = items
                    break
            except Exception as exc:
                print(f"  [Eval Load PIQA ({piqa_repo})] skipped: {exc}", flush=True)

    # 3. ARC-Easy & ARC-Challenge
    for subset in ("ARC-Easy", "ARC-Challenge"):
        if not _want(subset):
            continue
        try:
            rows = _read_eval_parquet(
                "allenai/ai2_arc",
                f"{subset}/validation-00000-of-00001.parquet",
                columns=["question", "choices", "answerKey"],
                cache_dir=cache_dir,
            )
            items = []
            for row in rows[:n_per_task]:
                ch_obj = row["choices"]
                labels = ch_obj["label"]
                texts = ch_obj["text"]
                gold = row["answerKey"]
                if gold not in labels:
                    continue
                q = f"Question: {row['question']}\nAnswer:"
                items.append((q, [" " + str(t) for t in texts], labels.index(gold)))
            if items:
                mc_items[subset] = items
        except Exception as exc:
            print(f"  [Eval Load {subset}] skipped: {exc}", flush=True)

    # 4. HellaSwag
    if _want("HellaSwag"):
        try:
            rows = _read_eval_parquet(
                "Rowan/hellaswag",
                "data/validation-00000-of-00001.parquet",
                columns=["ctx", "endings", "label"],
                cache_dir=cache_dir,
            )
            items = []
            for row in rows[:n_per_task]:
                lbl = str(row["label"]).strip()
                if not lbl.isdigit():
                    continue
                items.append((str(row["ctx"]), [" " + str(e) for e in row["endings"]], int(lbl)))
            if items:
                mc_items["HellaSwag"] = items
        except Exception as exc:
            print(f"  [Eval Load HellaSwag] skipped: {exc}", flush=True)

    return mc_items


def eval_mc_suite(
    model: DiceZeroModel,
    tok: HFTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_per_task: int = 100,
    num_loops: int = 3,
    mc_cache: dict[str, list[tuple[str, list[str], int]]] | None = None,
    synthetic_only: bool = False,
    selected_tasks: set[str] | None = None,
) -> dict[str, float]:
    """Evaluate zero-shot MC accuracy across selected MMLU/PIQA/ARC/HellaSwag tasks at `R=num_loops`."""
    mc_items = (
        mc_cache
        if mc_cache is not None
        else _load_mc_datasets(n_per_task=n_per_task, synthetic_only=synthetic_only, selected_tasks=selected_tasks)
    )
    scores: dict[str, float] = {}

    for task_name, items in mc_items.items():
        correct = 0
        total = len(items)
        for ctx, choices, gold_idx in items:
            ch_scores = [score_mc_choice(model, tok, ctx, ch, device, amp_dtype, num_loops) for ch in choices]
            pred_idx = int(max(range(len(ch_scores)), key=lambda i: ch_scores[i]))
            if pred_idx == gold_idx:
                correct += 1
        acc = round(100.0 * correct / max(1, total), 2)
        scores[task_name] = acc
        print(f"  [Eval {task_name:14s} R={num_loops}] {acc:5.2f}% ({correct}/{total})", flush=True)

    if scores:
        scores["MC_Average"] = round(float(np.mean(list(scores.values()))), 2)
    return scores


# ---------------------------------------------------------------------------
# 2. Generative Reasoning Evaluators (`low (R=1)` / `medium (R=2)` / `high (R=3)`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def greedy_generate(
    model: Any,
    tok: HFTokenizer,
    prompt: str,
    effort: str,
    max_new_tokens: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> tuple[str, list[int]]:
    R_loop = EFFORT_TO_LOOPS.get(effort, 3)
    prefix = (
        f"<|im_start|>system\nReasoning: {effort}<|im_end|>\n"
        f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    p_ids = tok.encode(prefix).ids
    cfg = model.backbone.cfg if hasattr(model, "backbone") else model.cfg
    stop_ids = {cfg.eos_id, cfg.im_end_id}
    st = model.init_state(1, device, num_loops=R_loop)
    logits = None
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
        for tid in p_ids:
            logits = model.step(torch.tensor([tid], device=device, dtype=torch.long), st, isolate_docs=False, num_loops=R_loop)
        gen: list[int] = []
        for _ in range(max_new_tokens):
            nxt = int(logits[0].argmax().item())
            if nxt in stop_ids:
                break
            gen.append(nxt)
            logits = model.step(torch.tensor([nxt], device=device, dtype=torch.long), st, isolate_docs=False, num_loops=R_loop)
    return tok.decode(gen, skip_special_tokens=False), gen


def _eval_generative_items(
    name: str,
    items: list[dict[str, Any]],
    checker,
    model: DiceZeroModel,
    tok: HFTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_tok_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Shared evaluator across `low (R=1)`, `medium (R=2)`, `high (R=3)` tracking accuracy, tokens, think-tokens & loops."""
    max_tok_map = max_tok_map or {"low": 160, "medium": 512, "high": 1024}
    out: dict[str, Any] = {}
    n_total = len(items)

    for effort in ("low", "medium", "high"):
        correct = loops = fmt_ok = 0
        tot_toks = tot_think_toks = 0
        for row in items:
            txt, gen = greedy_generate(model, tok, row["prompt"], effort, max_tok_map[effort], device, amp_dtype)
            if checker(txt, row):
                correct += 1
            if has_doom_loop(gen):
                loops += 1
            if "<think>" in txt and "</think>" in txt:
                fmt_ok += 1
            th, _ = _split_think_answer(txt)
            tot_think_toks += len(tok.encode(th).ids) if th else 0
            tot_toks += len(gen)

        acc = round(100.0 * correct / max(1, n_total), 2)
        avg_t = round(tot_toks / max(1, n_total), 1)
        avg_th = round(tot_think_toks / max(1, n_total), 1)
        loop_r = round(100.0 * loops / max(1, n_total), 1)
        fmt_r = round(100.0 * fmt_ok / max(1, n_total), 1)
        out[effort] = {
            "R": EFFORT_TO_LOOPS[effort],
            "acc": acc,
            "correct": correct,
            "total": n_total,
            "avg_tokens": avg_t,
            "avg_think_tokens": avg_th,
            "format_rate": fmt_r,
            "loop_rate": loop_r,
        }
        print(
            f"  [{name}-{n_total} effort={effort:6s} R={EFFORT_TO_LOOPS[effort]}] "
            f"acc={acc:5.1f}% | avg_tok={avg_t:5.1f} | think_tok={avg_th:5.1f} | fmt={fmt_r:4.0f}% | loops={loop_r:.1f}%",
            flush=True,
        )

    out["think_tokens_monotonic"] = bool(
        out["low"]["avg_think_tokens"] <= out["medium"]["avg_think_tokens"] <= out["high"]["avg_think_tokens"]
    )
    out["acc_gain_high_vs_low"] = round(out["high"]["acc"] - out["low"]["acc"], 2)
    return out


def eval_gsm8k_efforts(
    model: DiceZeroModel,
    tok: HFTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_problems: int = 50,
    max_tok_map: dict[str, int] | None = None,
    items_override: list[dict[str, Any]] | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    if items_override is not None:
        items = items_override[:n_problems]
    else:
        rows = _read_eval_parquet(
            "openai/gsm8k", "main/test-00000-of-00001.parquet", columns=["question", "answer"], cache_dir=cache_dir
        )[:n_problems]
        items = []
        for row in rows:
            m = re.search(r"####\s*([-+]?\d+(?:,\d+)*(?:\.\d+)?)", str(row.get("answer") or ""))
            if m and row.get("question"):
                items.append({"prompt": str(row["question"]).strip(), "gold": m.group(1).replace(",", "")})
    return _eval_generative_items(
        "GSM8K",
        items,
        lambda txt, row: check_math_answer(txt, row["gold"]),
        model,
        tok,
        device,
        amp_dtype,
        max_tok_map=max_tok_map,
    )


def eval_code_efforts(
    model: DiceZeroModel,
    tok: HFTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_problems: int = 40,
    code_timeout: float = 2.5,
    max_tok_map: dict[str, int] | None = None,
    synthetic_only: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate MBPP-sanitized-test + algorithmic Python pass@1 across `low / medium / high` reasoning efforts."""
    items: list[dict[str, Any]] = []
    if not synthetic_only:
        try:
            rows = _read_eval_parquet(
                "google-research-datasets/mbpp",
                "sanitized/test-00000-of-00001.parquet",
                columns=["prompt", "test_list", "test_imports"],
                cache_dir=cache_dir,
            )[:n_problems]
            for row in rows:
                imp_lines = row.get("test_imports") or []
                test_lines = row.get("test_list") or []
                tests = "\n".join(list(imp_lines) + list(test_lines)).strip()
                if tests and row.get("prompt"):
                    items.append({
                        "prompt": f"Write a Python function to solve the following task. Wrap your final code in ```python ... ```.\n\n{row['prompt']}",
                        "tests": tests,
                    })
        except Exception as exc:
            print(f"  [Eval Load MBPP] skipped (using programmatic coding suite): {exc}", flush=True)

    if not items:
        items = generate_coding_tasks(seed=707)[:n_problems]

    return _eval_generative_items(
        "MBPP/Code",
        items,
        lambda txt, row: check_python_code(txt, row["tests"], timeout=code_timeout),
        model,
        tok,
        device,
        amp_dtype,
        max_tok_map=max_tok_map,
    )


def eval_logic_efforts(
    model: DiceZeroModel,
    tok: HFTokenizer,
    device: torch.device,
    amp_dtype: torch.dtype,
    n_problems: int = 45,
    seed: int = 909,
    max_tok_map: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate held-out Knights & Knaves, Syllogism, and Sequence Deduction puzzles across `low / medium / high`."""
    items = generate_logic_puzzles(n_puzzles=n_problems, seed=seed)
    return _eval_generative_items(
        "Logic",
        items,
        lambda txt, row: check_logic_answer(txt, row["gold"], row.get("meta")),
        model,
        tok,
        device,
        amp_dtype,
        max_tok_map=max_tok_map,
    )


def build_scorecard_summary(res: dict[str, Any]) -> dict[str, Any]:
    """Compute compact headline deltas (`R=3 vs R=1` MC gain + `low/med/high` reasoning accuracy table)."""
    summary: dict[str, Any] = {}
    if "mc_R1" in res and "mc_R3" in res:
        deltas = {}
        for k, v3 in res["mc_R3"].items():
            if k in res["mc_R1"]:
                deltas[k] = round(v3 - res["mc_R1"][k], 2)
        summary["mc_delta_R3_vs_R1"] = deltas
    gen_table: dict[str, dict[str, float]] = {}
    for key in ("gsm8k_efforts", "code_efforts", "logic_efforts"):
        if key in res:
            gen_table[key] = {e: res[key][e]["acc"] for e in ("low", "medium", "high") if e in res[key]}
    if gen_table:
        summary["generative_acc_by_effort"] = gen_table
    return summary


def main() -> None:
    ap = argparse.ArgumentParser("Dice-Zero Comprehensive Intelligence & Reasoning Effort Evaluator")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok-json", default="results_gpu/smollm2_tokenizer.json")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--kernel-backend", default="auto", help="CUDA recurrence backend (auto, cuda_sram, ref_fp32)")
    ap.add_argument("--cache-dir", default="", help="Optional persistent local Parquet benchmark cache directory")
    ap.add_argument("--loops", type=int, nargs="+", default=[1, 2, 3], help="Depth loop counts for MC benchmarks")
    ap.add_argument("--n-mc", type=int, default=100)
    ap.add_argument("--n-gsm8k", type=int, default=50)
    ap.add_argument("--n-code", type=int, default=40)
    ap.add_argument("--n-logic", type=int, default=45)
    ap.add_argument("--tasks", nargs="+", default=None, help="Shardable task filter: mmlu,piqa,arc_easy,arc_challenge,hellaswag,mc,gsm8k,code,logic,gen,all")
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--skip-gsm8k", action="store_true")
    ap.add_argument("--skip-code", action="store_true")
    ap.add_argument("--skip-logic", action="store_true")
    ap.add_argument("--synthetic-eval", action="store_true", help="Use offline synthetic suites (no HF download)")
    ap.add_argument("--out-json", default="/content/eval_benchmarks.json")
    args = ap.parse_args()

    mc_sel, gen_sel = parse_eval_tasks(args.tasks)
    run_mc = (not args.skip_mc) and (mc_sel is None or len(mc_sel) > 0)
    run_gsm8k = (not args.skip_gsm8k) and (gen_sel is None or "gsm8k" in gen_sel)
    run_code = (not args.skip_code) and (gen_sel is None or "code" in gen_sel)
    run_logic = (not args.skip_logic) and (gen_sel is None or "logic" in gen_sel)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        assert torch.cuda.is_available(), "--device cuda requested but CUDA is not available"
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16_ok = (device.type == "cuda") and _is_native_bf16()
    amp_dtype = torch.bfloat16 if bf16_ok else (torch.float16 if device.type == "cuda" else torch.float32)
    tok = HFTokenizer.from_file(args.tok_json)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = DiceZeroConfig(**ck["cfg"])
    cfg.kernel_backend = args.kernel_backend if device.type == "cuda" else "ref_fp32"
    cfg.use_mtp = False
    backbone = DiceZeroModel(cfg).to(device).eval()
    sd_clean = {k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    backbone.load_state_dict(sd_clean, strict=False)

    gen_model: Any = backbone
    if "calc_expert" in ck and "calc_layer" in ck:
        from training_zero.calc_attach import CalcExpert, DiceZeroWithCalcExpert

        ce = CalcExpert(d_model=cfg.d_model, n_digits=24, router_dim=int(ck.get("router_dim", 256))).to(device).eval()
        ce.load_state_dict(ck["calc_expert"])
        gen_model = DiceZeroWithCalcExpert(backbone, ce, int(ck["calc_layer"])).eval()
        print(f"[Eval] Attached Stage 5 CalcExpert at Layer {ck['calc_layer']}!", flush=True)

    t0 = time.perf_counter()
    res: dict[str, Any] = {
        "ckpt": args.ckpt,
        "step": ck.get("step", ck.get("global_step")),
        "tokens_seen": ck.get("tokens_seen", ck.get("total_tokens_seen")),
    }

    if run_mc:
        mc_cache = _load_mc_datasets(
            n_per_task=args.n_mc, synthetic_only=args.synthetic_eval, selected_tasks=mc_sel, cache_dir=cache_dir
        )
        for R in args.loops:
            res[f"mc_R{R}"] = eval_mc_suite(
                backbone, tok, device, amp_dtype, n_per_task=args.n_mc, num_loops=R, mc_cache=mc_cache
            )

    if run_gsm8k:
        override = (
            [{"prompt": "What is (12 * 5) + 7? Put your answer in \\boxed{}.", "gold": "67"}]
            if args.synthetic_eval
            else None
        )
        res["gsm8k_efforts"] = eval_gsm8k_efforts(
            gen_model, tok, device, amp_dtype, n_problems=args.n_gsm8k, items_override=override, cache_dir=cache_dir
        )

    if run_code:
        res["code_efforts"] = eval_code_efforts(
            gen_model, tok, device, amp_dtype, n_problems=args.n_code, synthetic_only=args.synthetic_eval, cache_dir=cache_dir
        )

    if run_logic:
        res["logic_efforts"] = eval_logic_efforts(
            gen_model, tok, device, amp_dtype, n_problems=args.n_logic
        )

    res["scorecard_summary"] = build_scorecard_summary(res)
    res["eval_minutes"] = round((time.perf_counter() - t0) / 60.0, 2)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    tmp_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)
    print(f"\n[Eval Done] Scorecard summary: {json.dumps(res['scorecard_summary'])}", flush=True)
    print(f"[Eval Done] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
