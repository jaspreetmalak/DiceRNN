"""
Clean Small-LM Pretraining Corpus Loader: Cosmopedia-v2 + Simple English Wikipedia + Smol-SmolTalk.

Engineered specifically from our 5-rung reverse ablation (`docs/PRETRAINING_ABLATION_AND_ARCHITECTURE_GUIDE.md`):
  - Adult web scrapes (FineWeb-Edu: 1.81 BPC) pack citations, tables, and noisy web fragments that
    spread a 32.8M Pure-RNN too thin.
  - TinyStories (0.80 BPC) produces fluent English in 6.5M tokens, but only knows toddler stories.
  - This corpus hits the sweet spot: **real-world knowledge + clear modern adult English + clean chat**:
      1. Cosmopedia-v2 (`HuggingFaceTB/smollm-corpus`, filtered to clear audiences: middle_school,
         general, high_school, children — clean textbooks, explainers, wikihow, stories, dialogues).
      2. Simple English Wikipedia (`wikimedia/wikipedia`, `20231101.simple` — real factual articles
         on science, history, math, technology in clear low-noise English).
      3. Smol-SmolTalk (`HuggingFaceTB/smol-smoltalk` — HuggingFace's clean small-model chat corpus,
         using its official disjoint `test-00000-of-00001.parquet` for held-out chat evaluation).

Uses HTTP Range Parquet streaming (zero full-dataset bloat!) and our digit-safe BPE-8192 tokenizer
(`Digits(individual_digits=True)` + `ByteLevel`, `eos_id=0`) for 100% compatibility with Layer-5
`CalcExpert` and `VMExpert`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from data_utils.fineweb_dolly_data import (
    CorpusBPETokenizer,
    EOS_TOKEN,
    _HTTPRangeFile,
    _encode_txt_to_bin,
    _interleave_token_arrays,
)


COSMO_SHARDS = [
    f"https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve/main/cosmopedia-v2/train-{i:05d}-of-00104.parquet"
    for i in range(6)
]
SIMPLEWIKI_URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet"
)
SMOLTALK_TRAIN_SHARDS = [
    f"https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/main/data/train-{i:05d}-of-00004.parquet"
    for i in range(4)
]
SMOLTALK_TEST_URL = (
    "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/main/data/test-00000-of-00001.parquet"
)

_GOOD_COSMO_AUDIENCES = {
    "middle_school_students",
    "general",
    "children",
    "young_children",
    "high_school_studnets",  # upstream typo in Cosmopedia metadata
    "high_school_students",
}

_CLEAN_WS_RE = re.compile(r"\n{3,}")


def _clean_text(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    s = _CLEAN_WS_RE.sub("\n\n", s)
    return s


def _download_cosmopedia(train_txt: Path, valid_txt: Path, target_tr_mb: float, target_va_mb: float = 4.0) -> None:
    if train_txt.exists() and valid_txt.exists() and train_txt.stat().st_size >= int(target_tr_mb * 0.9 * 1024 * 1024):
        return
    train_txt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Streaming Cosmopedia-v2 (clear textbook/explainer filter): target train={target_tr_mb:.0f} MB, valid={target_va_mb:.0f} MB...")

    pf0 = pq.ParquetFile(_HTTPRangeFile(COSMO_SHARDS[0]))
    n_rgs0 = pf0.num_row_groups
    va_start = max(1, n_rgs0 - 16)

    if not valid_txt.exists() or valid_txt.stat().st_size < int(target_va_mb * 0.9 * 1024 * 1024):
        va_b = 0
        va_lim = int(target_va_mb * 1024 * 1024)
        with valid_txt.open("w", encoding="utf-8", newline="\n") as f_va:
            for rg in range(n_rgs0 - 1, va_start - 1, -1):
                if va_b >= va_lim:
                    break
                tbl = pf0.read_row_group(rg, columns=["text", "audience"])
                for txt, aud in zip(tbl["text"].to_pylist(), tbl["audience"].to_pylist()):
                    if aud and str(aud) not in _GOOD_COSMO_AUDIENCES:
                        continue
                    c = _clean_text(txt)
                    if len(c) < 220 or len(c) > 6000:
                        continue
                    doc = c + EOS_TOKEN + "\n"
                    f_va.write(doc)
                    va_b += len(doc.encode("utf-8"))
                    if va_b >= va_lim:
                        break

    tr_b = tr_docs = 0
    tr_lim = int(target_tr_mb * 1024 * 1024)
    with train_txt.open("w", encoding="utf-8", newline="\n") as f_tr:
        for si, url in enumerate(COSMO_SHARDS):
            if tr_b >= tr_lim:
                break
            pf = pf0 if si == 0 else pq.ParquetFile(_HTTPRangeFile(url))
            max_rg = (va_start - 2) if si == 0 else pf.num_row_groups
            for rg in range(max_rg):
                if tr_b >= tr_lim:
                    break
                tbl = pf.read_row_group(rg, columns=["text", "audience"])
                for txt, aud in zip(tbl["text"].to_pylist(), tbl["audience"].to_pylist()):
                    if aud and str(aud) not in _GOOD_COSMO_AUDIENCES:
                        continue
                    c = _clean_text(txt)
                    if len(c) < 220 or len(c) > 6000:
                        continue
                    doc = c + EOS_TOKEN + "\n"
                    f_tr.write(doc)
                    tr_b += len(doc.encode("utf-8"))
                    tr_docs += 1
                    if tr_b >= tr_lim:
                        break
                if (rg + 1) % 25 == 0 or tr_b >= tr_lim:
                    print(f"  Cosmopedia-v2 [s{si} rg {rg+1}/{max_rg}]: {tr_docs:,} docs | {tr_b/1e6:.1f}/{target_tr_mb:.0f} MB ({time.perf_counter()-t0:.1f}s)")


def _download_simplewiki(train_txt: Path, valid_txt: Path, target_tr_mb: float, target_va_mb: float = 3.0) -> None:
    if train_txt.exists() and valid_txt.exists() and train_txt.stat().st_size >= int(target_tr_mb * 0.85 * 1024 * 1024):
        return
    train_txt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Streaming Simple English Wikipedia: target train={target_tr_mb:.0f} MB, valid={target_va_mb:.0f} MB...")

    pf = pq.ParquetFile(_HTTPRangeFile(SIMPLEWIKI_URL))
    n_rgs = pf.num_row_groups
    va_start = max(1, n_rgs - 16)

    def _fmt_article(title: str, text: str) -> str | None:
        t = (title or "").strip()
        c = _clean_text(text)
        if not t or len(c) < 280:
            return None
        if "may refer to:" in c[:160].lower() or c.startswith("REDIRECT"):
            return None
        # Strip noisy trailing Reference / Other websites sections
        for cut_hdr in ("\nReferences\n", "\nOther websites\n", "\nRelated pages\n", "\nExternal links\n"):
            idx = c.find(cut_hdr)
            if idx > 220:
                c = c[:idx].strip()
        if len(c) < 250:
            return None
        return f"{t}\n\n{c}{EOS_TOKEN}\n"

    if not valid_txt.exists() or valid_txt.stat().st_size < int(target_va_mb * 0.85 * 1024 * 1024):
        va_b = 0
        va_lim = int(target_va_mb * 1024 * 1024)
        with valid_txt.open("w", encoding="utf-8", newline="\n") as f_va:
            for rg in range(n_rgs - 1, va_start - 1, -1):
                if va_b >= va_lim:
                    break
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                for ti, tx in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
                    doc = _fmt_article(ti, tx)
                    if doc is None:
                        continue
                    f_va.write(doc)
                    va_b += len(doc.encode("utf-8"))
                    if va_b >= va_lim:
                        break

    tr_b = tr_docs = 0
    tr_lim = int(target_tr_mb * 1024 * 1024)
    with train_txt.open("w", encoding="utf-8", newline="\n") as f_tr:
        for rg in range(va_start - 2):
            if tr_b >= tr_lim:
                break
            tbl = pf.read_row_group(rg, columns=["title", "text"])
            for ti, tx in zip(tbl["title"].to_pylist(), tbl["text"].to_pylist()):
                doc = _fmt_article(ti, tx)
                if doc is None:
                    continue
                f_tr.write(doc)
                tr_b += len(doc.encode("utf-8"))
                tr_docs += 1
                if tr_b >= tr_lim:
                    break
            if (rg + 1) % 30 == 0 or tr_b >= tr_lim:
                print(f"  SimpleWiki [rg {rg+1}/{va_start-2}]: {tr_docs:,} articles | {tr_b/1e6:.1f}/{target_tr_mb:.0f} MB ({time.perf_counter()-t0:.1f}s)")


def _format_smoltalk_messages(msgs: list[dict[str, Any]]) -> tuple[str, str | None] | None:
    """Format clean Smol-SmolTalk conversation into `### Instruction / ### Response` turns."""
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None
    parts: list[str] = []
    first_user: str | None = None
    turns = 0
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).strip().lower()
        content = _clean_text(str(m.get("content", "")))
        if not content:
            continue
        if role == "user":
            if first_user is None:
                first_user = content
            parts.append(f"### Instruction:\n{content}\n")
        elif role == "assistant":
            if not parts:
                return None
            parts.append(f"### Response:\n{content}\n")
            turns += 1
            if turns >= 2:  # Keep conversations compact (<512 tokens) for small RNN context!
                break
    if turns == 0 or first_user is None:
        return None
    full = "\n".join(parts).strip()
    if len(full) < 60 or len(full) > 2600:
        return None
    # Skip code-fence heavy / markdown-table heavy chat turns during English chat pretraining
    if "```" in full or "|---" in full:
        return None
    return full + EOS_TOKEN + "\n", first_user


def _download_smoltalk(
    train_txt: Path,
    valid_txt: Path,
    prompts_json: Path,
    target_tr_mb: float,
    target_va_mb: float = 2.0,
) -> None:
    if (
        train_txt.exists()
        and valid_txt.exists()
        and prompts_json.exists()
        and train_txt.stat().st_size >= int(target_tr_mb * 0.9 * 1024 * 1024)
    ):
        return
    train_txt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Streaming Smol-SmolTalk: target train={target_tr_mb:.0f} MB, official test={target_va_mb:.0f} MB...")

    # Official held-out test split + clean 64-prompt eval suite
    if not valid_txt.exists() or not prompts_json.exists():
        pf_te = pq.ParquetFile(_HTTPRangeFile(SMOLTALK_TEST_URL))
        va_b = 0
        va_lim = int(target_va_mb * 1024 * 1024)
        val_prompts: list[dict[str, str]] = []
        with valid_txt.open("w", encoding="utf-8", newline="\n") as f_va:
            for rg in range(pf_te.num_row_groups):
                if va_b >= va_lim and len(val_prompts) >= 64:
                    break
                tbl = pf_te.read_row_group(rg, columns=["messages"])
                for msgs in tbl["messages"].to_pylist():
                    fm = _format_smoltalk_messages(msgs)
                    if fm is None:
                        continue
                    doc, u0 = fm
                    f_va.write(doc)
                    va_b += len(doc.encode("utf-8"))
                    if len(val_prompts) < 64 and 18 <= len(u0) <= 180 and "\n" not in u0:
                        val_prompts.append({"prompt": f"### Instruction:\n{u0}\n\n### Response:\n"})
                    if va_b >= va_lim and len(val_prompts) >= 64:
                        break
        prompts_json.write_text(json.dumps(val_prompts, indent=2), encoding="utf-8")

    tr_b = tr_docs = tr_dedup = 0
    tr_lim = int(target_tr_mb * 1024 * 1024)
    # Deduplicate repetitive synthetic prompts (e.g. smol-magpie-ultra has ~960 snail-well & ~510 bat-ball repeats!)
    seen_prefix: dict[str, int] = {}
    with train_txt.open("w", encoding="utf-8", newline="\n") as f_tr:
        for si, url in enumerate(SMOLTALK_TRAIN_SHARDS):
            if tr_b >= tr_lim:
                break
            pf = pq.ParquetFile(_HTTPRangeFile(url))
            for rg in range(pf.num_row_groups):
                if tr_b >= tr_lim:
                    break
                tbl = pf.read_row_group(rg, columns=["messages"])
                for msgs in tbl["messages"].to_pylist():
                    fm = _format_smoltalk_messages(msgs)
                    if fm is None:
                        continue
                    doc, u0 = fm
                    norm_words = re.sub(r"[^a-z0-9 ]+", " ", u0.lower()).split()
                    pkey = " ".join(norm_words[:8]) if len(norm_words) >= 4 else " ".join(norm_words)
                    if seen_prefix.get(pkey, 0) >= 2:
                        tr_dedup += 1
                        continue
                    seen_prefix[pkey] = seen_prefix.get(pkey, 0) + 1
                    f_tr.write(doc)
                    tr_b += len(doc.encode("utf-8"))
                    tr_docs += 1
                    if tr_b >= tr_lim:
                        break
                if (rg + 1) % 25 == 0 or tr_b >= tr_lim:
                    print(
                        f"  Smol-SmolTalk [s{si} rg {rg+1}/{pf.num_row_groups}]: {tr_docs:,} chats "
                        f"(dedup_skipped={tr_dedup:,}) | {tr_b/1e6:.1f}/{target_tr_mb:.0f} MB ({time.perf_counter()-t0:.1f}s)"
                    )


def prepare_clean_textbook_corpus(
    data_dir: Path = Path("data/clean_textbook"),
    out_dir: Path = Path("results_gpu"),
    vocab_size: int = 8192,
    scale_mb: float = 180.0,
    tokenizer_path: Path | None = None,
) -> tuple[CorpusBPETokenizer, np.memmap, np.memmap, dict[str, Any]]:
    """
    Build & load the clean Small-LM corpus (Cosmopedia-v2 55% + SimpleWiki 25% + Smol-SmolTalk 20%).
    Drop-in compatible with `prepare_fineweb_dolly(...)` metadata keys (`fineweb_valid_mm` -> prose val,
    `dolly_train_mm` / `dolly_valid_mm` -> SmolTalk chat train/val!).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    mb_int = int(round(scale_mb))
    mb_suffix = "" if mb_int == 180 else f"_{mb_int}mb"
    cosmo_mb = round(scale_mb * 0.55, 1)
    wiki_mb = round(scale_mb * 0.25, 1)
    chat_mb = round(scale_mb * 0.20, 1)

    c_tr_txt = data_dir / f"cosmopedia_train{mb_suffix}.txt"
    c_va_txt = data_dir / "cosmopedia_valid.txt"
    w_tr_txt = data_dir / f"simplewiki_train{mb_suffix}.txt"
    w_va_txt = data_dir / "simplewiki_valid.txt"
    s_tr_txt = data_dir / f"smoltalk_train{mb_suffix}.txt"
    s_va_txt = data_dir / "smoltalk_valid.txt"
    s_prompts = data_dir / "smoltalk_valid_prompts.json"

    _download_cosmopedia(c_tr_txt, c_va_txt, target_tr_mb=cosmo_mb, target_va_mb=4.0)
    _download_simplewiki(w_tr_txt, w_va_txt, target_tr_mb=wiki_mb, target_va_mb=3.0)
    _download_smoltalk(s_tr_txt, s_va_txt, s_prompts, target_tr_mb=chat_mb, target_va_mb=2.0)

    default_tok_path = out_dir / f"bpe_clean_textbook_{vocab_size}.json"
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        tok_path = Path(tokenizer_path)
        tok = CorpusBPETokenizer.load(tok_path)
        tag = f"ct_{vocab_size}" if tok_path.resolve() == default_tok_path.resolve() else tok_path.stem
    else:
        tok_path = default_tok_path
        tok = CorpusBPETokenizer.train_or_load([c_tr_txt, w_tr_txt, s_tr_txt], tok_path, vocab_size=vocab_size)
        tag = f"ct_{vocab_size}"

    c_tr_bin = out_dir / f"cosmo_train_{tag}{mb_suffix}.bin"
    c_va_bin = out_dir / f"cosmo_valid_{tag}.bin"
    w_tr_bin = out_dir / f"simplewiki_train_{tag}{mb_suffix}.bin"
    w_va_bin = out_dir / f"simplewiki_valid_{tag}.bin"
    s_tr_bin = out_dir / f"smoltalk_train_{tag}{mb_suffix}.bin"
    s_va_bin = out_dir / f"smoltalk_valid_{tag}.bin"
    prose_va_bin = out_dir / f"clean_prose_valid_{tag}.bin"
    mix_tr_bin = out_dir / f"clean_textbook_train_{tag}{mb_suffix}.bin"
    mix_va_bin = out_dir / f"clean_textbook_valid_{tag}.bin"

    c_tr_arr = np.fromfile(c_tr_bin, dtype=np.uint16) if c_tr_bin.exists() else _encode_txt_to_bin(tok, c_tr_txt, c_tr_bin)
    c_va_arr = np.fromfile(c_va_bin, dtype=np.uint16) if c_va_bin.exists() else _encode_txt_to_bin(tok, c_va_txt, c_va_bin)
    w_tr_arr = np.fromfile(w_tr_bin, dtype=np.uint16) if w_tr_bin.exists() else _encode_txt_to_bin(tok, w_tr_txt, w_tr_bin)
    w_va_arr = np.fromfile(w_va_bin, dtype=np.uint16) if w_va_bin.exists() else _encode_txt_to_bin(tok, w_va_txt, w_va_bin)
    s_tr_arr = np.fromfile(s_tr_bin, dtype=np.uint16) if s_tr_bin.exists() else _encode_txt_to_bin(tok, s_tr_txt, s_tr_bin)
    s_va_arr = np.fromfile(s_va_bin, dtype=np.uint16) if s_va_bin.exists() else _encode_txt_to_bin(tok, s_va_txt, s_va_bin)

    if not prose_va_bin.exists():
        prose_va = _interleave_token_arrays(c_va_arr, w_va_arr, dolly_upsample=1, eos_id=tok.eos_id)
        prose_va.tofile(prose_va_bin)
    else:
        prose_va = np.fromfile(prose_va_bin, dtype=np.uint16)

    if not mix_tr_bin.exists():
        prose_tr = _interleave_token_arrays(c_tr_arr, w_tr_arr, dolly_upsample=1, eos_id=tok.eos_id)
        mix_tr = _interleave_token_arrays(prose_tr, s_tr_arr, dolly_upsample=1, eos_id=tok.eos_id)
        mix_tr.tofile(mix_tr_bin)
        print(
            f"Built Clean Textbook+SimpleWiki+SmolTalk train shard: {len(mix_tr):,} tokens "
            f"(Cosmo={len(c_tr_arr):,} + SimpleWiki={len(w_tr_arr):,} + SmolTalk={len(s_tr_arr):,})"
        )
    if not mix_va_bin.exists():
        mix_va = _interleave_token_arrays(prose_va, s_va_arr, dolly_upsample=1, eos_id=tok.eos_id)
        mix_va.tofile(mix_va_bin)

    tr_mm = np.memmap(mix_tr_bin, dtype=np.uint16, mode="r")
    va_mm = np.memmap(mix_va_bin, dtype=np.uint16, mode="r")
    prose_va_mm = np.memmap(prose_va_bin, dtype=np.uint16, mode="r")
    s_tr_mm = np.memmap(s_tr_bin, dtype=np.uint16, mode="r")
    s_va_mm = np.memmap(s_va_bin, dtype=np.uint16, mode="r")

    va_bytes = c_va_txt.stat().st_size + w_va_txt.stat().st_size + s_va_txt.stat().st_size
    meta: dict[str, Any] = {
        "corpus": "cosmopedia_v2+simplewiki+smoltalk",
        "vocab_size": int(tok.vocab_size),
        "tokenizer_path": tok_path.as_posix(),
        "train_tokens": int(len(tr_mm)),
        "valid_tokens": int(len(va_mm)),
        "fineweb_train_tokens": int(len(c_tr_arr) + len(w_tr_arr)),
        "dolly_train_tokens": int(len(s_tr_arr)),
        "fineweb_valid_tokens": int(len(prose_va_mm)),
        "dolly_valid_tokens": int(len(s_va_mm)),
        "chars_per_tok": round(va_bytes / max(1, len(va_mm)), 4),
        "fineweb_valid_mm": prose_va_mm,
        "dolly_train_mm": s_tr_mm,
        "dolly_valid_mm": s_va_mm,
        "dolly_valid_prompts_path": s_prompts.as_posix(),
    }
    return tok, tr_mm, va_mm, meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--scale-mb", type=float, default=180.0)
    ap.add_argument("--vocab-size", type=int, default=8192)
    args = ap.parse_args()

    tok, tr_mm, va_mm, meta = prepare_clean_textbook_corpus(vocab_size=args.vocab_size, scale_mb=args.scale_mb)
    print("\n=== Clean Textbook + SimpleWiki + Smol-SmolTalk Summary ===")
    for k, v in meta.items():
        if not k.endswith("_mm"):
            print(f"  {k}: {v}")
    for sample in ["2025", "photosynthesis", "def fibonacci(n):", "Answer: -42", "### Instruction:\nExplain gravity."]:
        enc = tok.tok.encode(sample)
        print(f"  tok({sample!r:35s}) -> {len(enc.ids):2d} toks: {enc.tokens}")
