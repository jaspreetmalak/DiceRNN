"""
FineWeb-Edu + Databricks Dolly 15k Corpus Loader & Digit-Safe BPE Tokenizer.

Replaces TinyStories with:
  1. FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample/10BT`, `int_score >= 3`):
     Streams only the needed Parquet row groups over HTTP Range requests (zero 2 GB full-shard download!),
     producing ~160 MB clean educational train text + ~8 MB strictly disjoint held-out validation text.
  2. Databricks Dolly 15k (`databricks/databricks-dolly-15k`, all 15,011 human-authored instruction records):
     Clean 95/5 deterministic train/val split formatted as `### Instruction / ### Context / ### Response`.

Preserves exact `<|endoftext|>` document boundaries at token ID 0 (for 0.00 cross-document leak in our
RDNA 4 HIP Titans-TTT-MLP / KDA kernels) AND enforces `Digits(individual_digits=True)` pre-tokenization
(Llama-3 / DeepSeek / Gemma style) so every digit `0..9` is ALWAYS a single token for `CalcExpert` & `VMExpert`.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import io
import json
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


EOS_TOKEN = "<|endoftext|>"

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_PARQUET_PATH = "sample/10BT/000_00000.parquet"
FINEWEB_PARQUET_SHARDS = [f"sample/10BT/{i:03d}_00000.parquet" for i in range(6)]
FINEWEB_PARQUET_URL = (
    f"https://huggingface.co/datasets/{FINEWEB_REPO}/resolve/main/{FINEWEB_PARQUET_PATH}"
)
DOLLY_REPO = "databricks/databricks-dolly-15k"
DOLLY_FILENAME = "databricks-dolly-15k.jsonl"

# Small seed snippet appended ONLY to the 25 MB BPE vocabulary training slice so
# CalcExpert / VMExpert tokens (` -`, `~`, `:`, Python keywords, Dolly headers)
# are guaranteed single-token pieces regardless of corpus sampling variance.
_BPE_SPECIAL_VOCAB_SEED = (
    "### Instruction:\n### Context:\n### Response:\n"
    "Answer: -1 -2 -3 -4 -5 -6 -7 -8 -9 -0 Output: -12 Result: -34\n"
    "Code:\nPython:\nProgram:\nTrace:\nMath:\nSolve:\nQuestion:\nThink:\n"
    "for i in range(1, n + 1):\nwhile x > 0:\nif a == b:\nelse:\nreturn y\nprint(x)\n"
    "~ : = == != <= >= < > + - * // / % ( ) [ ] , .\n"
) * 600


# ---------------------------------------------------------------------------
# 1. Digit-Safe Byte-Level BPE Tokenizer (Drop-in Compatible with StoryBPETokenizer)
# ---------------------------------------------------------------------------

class CorpusBPETokenizer:
    """Byte-level BPE tokenizer with `<|endoftext|>` EOS support and guaranteed single-digit tokens."""

    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        eid = tok.token_to_id(EOS_TOKEN)
        assert eid is not None, f"Expected {EOS_TOKEN} in tokenizer vocab, got None"
        self.eos_id = int(eid)
        self.im_start_id = tok.token_to_id("<|im_start|>")
        self.im_end_id = tok.token_to_id("<|im_end|>")

    @classmethod
    def load(cls, path: Path) -> "CorpusBPETokenizer":
        tok = Tokenizer.from_file(str(path))
        return cls(tok)

    @classmethod
    def train_or_load(
        cls,
        train_files: Path | list[Path],
        save_path: Path,
        vocab_size: int = 8192,
        include_math_code_seed: bool = True,
    ) -> "CorpusBPETokenizer":
        if save_path.exists():
            tok = Tokenizer.from_file(str(save_path))
            if tok.get_vocab_size() == vocab_size and tok.token_to_id(EOS_TOKEN) == 0:
                return cls(tok)

        paths = [train_files] if isinstance(train_files, Path) else list(train_files)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        slice_path = save_path.parent / f"bpe_slice_{vocab_size}.txt"

        # Build a clean ~25 MB balanced training slice across all input corpora
        chunks: list[bytes] = []
        if len(paths) == 1:
            with paths[0].open("rb") as f:
                chunks.append(f.read(25 * 1024 * 1024))
        else:
            # First file (FineWeb-Edu): 18 MB; remaining files (Dolly): up to 7 MB
            with paths[0].open("rb") as f:
                chunks.append(f.read(18 * 1024 * 1024))
            per_other = max(2 * 1024 * 1024, (7 * 1024 * 1024) // max(1, len(paths) - 1))
            for p in paths[1:]:
                with p.open("rb") as f:
                    chunks.append(f.read(per_other))
        if include_math_code_seed:
            chunks.append(_BPE_SPECIAL_VOCAB_SEED.encode("utf-8"))
        slice_path.write_bytes(b"\n".join(chunks))

        tok = Tokenizer(models.BPE())
        # Digits(individual_digits=True) BEFORE ByteLevel keeps every 0..9 a single token
        # AND preserves `' '` -> ['Ġ'], `' -'` -> ['Ġ-'], `' 42'` -> ['Ġ', '4', '2']!
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False),
        ])
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=[EOS_TOKEN],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train([str(slice_path)], trainer)
        tok.save(str(save_path))
        slice_path.unlink(missing_ok=True)

        wrapped = cls(tok)
        wrapped.verify_expert_token_invariants()
        return wrapped

    def verify_expert_token_invariants(self) -> None:
        """Verify invariants required by Layer-5 `CalcExpert` & `VMExpert`."""
        assert self.eos_id >= 0
        assert len(self.encode(" ")) == 1, f"Space must be 1 token, got {self.encode(' ')}"
        assert len(self.encode(" -")) == 1, f"' -' must be 1 token, got {self.encode(' -')}"
        for d in range(10):
            ids = self.encode(str(d))
            assert len(ids) == 1, f"Digit {d} must be 1 token, got {ids}"
        assert len(self.encode("2025")) == 4, f"Multi-digit merge detected: {self.tok.encode('2025').tokens}"
        assert len(self.encode(" 42")) == 3, f"' 42' must be 3 tokens, got {self.tok.encode(' 42').tokens}"
        assert len(self.encode(" -42")) == 3, f"' -42' must be 3 tokens, got {self.tok.encode(' -42').tokens}"

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


# ---------------------------------------------------------------------------
# 2. Zero-Bloat HTTP Range Reader for Streaming FineWeb-Edu Parquet Row Groups
# ---------------------------------------------------------------------------

class _HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests (reads ONLY needed Parquet row groups!)."""

    def __init__(self, url: str, timeout: int = 30):
        self.url = url
        self.timeout = timeout
        self.pos = 0
        # Resolve final CDN URL & Content-Length via a tiny 1-byte Range request
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "fineweb-edu-loader/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.resolved_url = resp.geturl()
            cr = resp.headers.get("Content-Range", "")
            if "/" in cr:
                self._size = int(cr.rsplit("/", 1)[1])
            else:
                self._size = int(resp.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self._size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        self.pos = max(0, min(self._size, self.pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self._size:
            return b""
        if size is None or size < 0:
            end = self._size - 1
        else:
            end = min(self._size - 1, self.pos + size - 1)
        if end < self.pos:
            return b""
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.resolved_url,
                    headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "fineweb-edu-loader/1.0"},
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = resp.read()
                self.pos += len(data)
                return data
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _download_fineweb_edu_slice(
    train_txt: Path,
    valid_txt: Path,
    target_train_mb: float = 160.0,
    target_valid_mb: float = 8.0,
    min_edu_score: int = 3,
) -> dict[str, int]:
    """Stream FineWeb-Edu Parquet row groups over HTTP Range until exact MB budgets are met."""
    if train_txt.exists() and valid_txt.exists():
        if train_txt.stat().st_size >= int(target_train_mb * 0.9 * 1024 * 1024):
            return {
                "fineweb_train_bytes": train_txt.stat().st_size,
                "fineweb_valid_bytes": valid_txt.stat().st_size,
            }

    train_txt.parent.mkdir(parents=True, exist_ok=True)
    target_tr_bytes = int(target_train_mb * 1024 * 1024)
    target_va_bytes = int(target_valid_mb * 1024 * 1024)

    print(
        f"Streaming FineWeb-Edu ({FINEWEB_REPO}/sample/10BT, int_score>={min_edu_score}): "
        f"target train={target_train_mb:.0f} MB, valid={target_valid_mb:.0f} MB..."
    )
    t0 = time.perf_counter()

    # 1. Always pull strictly disjoint held-out validation from the LAST row groups of shard 0
    shard0_url = f"https://huggingface.co/datasets/{FINEWEB_REPO}/resolve/main/{FINEWEB_PARQUET_SHARDS[0]}"
    rf0 = _HTTPRangeFile(shard0_url)
    pf0 = pq.ParquetFile(rf0)
    n_rgs0 = pf0.num_row_groups
    va_reserved_start = max(1, n_rgs0 - 12)  # Reserve tail row groups strictly for held-out validation

    va_docs = 0
    va_bytes = 0
    if not valid_txt.exists() or valid_txt.stat().st_size < int(target_valid_mb * 0.9 * 1024 * 1024):
        va_rg = n_rgs0 - 1
        with valid_txt.open("w", encoding="utf-8", newline="\n") as f_va:
            while va_bytes < target_va_bytes and va_rg >= va_reserved_start:
                tbl = pf0.read_row_group(va_rg, columns=["text", "int_score"])
                texts = tbl["text"].to_pylist()
                scores = tbl["int_score"].to_pylist()
                for txt, sc in zip(texts, scores):
                    if sc is not None and int(sc) < min_edu_score:
                        continue
                    clean = (txt or "").strip()
                    if len(clean) < 200:
                        continue
                    doc = clean + EOS_TOKEN + "\n"
                    f_va.write(doc)
                    va_bytes += len(doc.encode("utf-8"))
                    va_docs += 1
                    if va_bytes >= target_va_bytes:
                        break
                va_rg -= 1
    else:
        va_bytes = valid_txt.stat().st_size

    # 2. Stream training docs across shard 0 (stopping well before va_reserved_start) -> shard 1..5
    tr_bytes = 0
    tr_docs = 0
    with train_txt.open("w", encoding="utf-8", newline="\n") as f_tr:
        for s_idx, shard_rel in enumerate(FINEWEB_PARQUET_SHARDS):
            if tr_bytes >= target_tr_bytes:
                break
            if s_idx == 0:
                pf = pf0
                max_rg = va_reserved_start - 2
            else:
                s_url = f"https://huggingface.co/datasets/{FINEWEB_REPO}/resolve/main/{shard_rel}"
                pf = pq.ParquetFile(_HTTPRangeFile(s_url))
                max_rg = pf.num_row_groups
            for rg_idx in range(max_rg):
                if tr_bytes >= target_tr_bytes:
                    break
                tbl = pf.read_row_group(rg_idx, columns=["text", "int_score"])
                texts = tbl["text"].to_pylist()
                scores = tbl["int_score"].to_pylist()
                for txt, sc in zip(texts, scores):
                    if sc is not None and int(sc) < min_edu_score:
                        continue
                    clean = (txt or "").strip()
                    if len(clean) < 200:
                        continue
                    doc = clean + EOS_TOKEN + "\n"
                    f_tr.write(doc)
                    tr_bytes += len(doc.encode("utf-8"))
                    tr_docs += 1
                    if tr_bytes >= target_tr_bytes:
                        break
                if (rg_idx + 1) % 8 == 0 or tr_bytes >= target_tr_bytes:
                    print(
                        f"  FineWeb-Edu train [shard {s_idx} rg {rg_idx+1}/{max_rg}]: "
                        f"{tr_docs:,} docs | {tr_bytes/1e6:.1f}/{target_train_mb:.0f} MB ({time.perf_counter()-t0:.1f}s)"
                    )

    print(
        f"FineWeb-Edu ready in {time.perf_counter()-t0:.1f}s: "
        f"train={tr_docs:,} docs ({tr_bytes/1e6:.1f} MB) | valid=({valid_txt.stat().st_size/1e6:.1f} MB)"
    )
    return {
        "fineweb_train_docs": tr_docs,
        "fineweb_valid_docs": va_docs,
        "fineweb_train_bytes": train_txt.stat().st_size,
        "fineweb_valid_bytes": valid_txt.stat().st_size,
    }


# ---------------------------------------------------------------------------
# 3. Databricks Dolly 15k Downloader & Clean Instruction Formatter
# ---------------------------------------------------------------------------

def format_dolly_prompt(instruction: str, context: str = "") -> str:
    inst = instruction.strip()
    ctx = context.strip()
    if ctx:
        return f"### Instruction:\n{inst}\n\n### Context:\n{ctx}\n\n### Response:\n"
    return f"### Instruction:\n{inst}\n\n### Response:\n"


def format_dolly_record(rec: dict[str, Any]) -> str:
    prompt = format_dolly_prompt(rec.get("instruction", ""), rec.get("context", ""))
    resp = (rec.get("response", "") or "").strip()
    return f"{prompt}{resp}{EOS_TOKEN}\n"


def _download_dolly_15k(
    train_txt: Path,
    valid_txt: Path,
    prompts_json: Path,
    val_frac: float = 0.05,
    seed: int = 42,
) -> dict[str, int]:
    if train_txt.exists() and valid_txt.exists() and prompts_json.exists():
        return {
            "dolly_train_bytes": train_txt.stat().st_size,
            "dolly_valid_bytes": valid_txt.stat().st_size,
        }

    train_txt.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Downloading Databricks Dolly 15k ({DOLLY_REPO}/{DOLLY_FILENAME})...")
    jsonl_path = Path(hf_hub_download(repo_id=DOLLY_REPO, filename=DOLLY_FILENAME, repo_type="dataset"))
    records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if (obj.get("instruction") or "").strip() and (obj.get("response") or "").strip():
                records.append(obj)

    rng = random.Random(seed)
    rng.shuffle(records)
    n_val = max(250, int(len(records) * val_frac))
    val_recs = records[:n_val]
    tr_recs = records[n_val:]

    with train_txt.open("w", encoding="utf-8", newline="\n") as f_tr:
        for rec in tr_recs:
            f_tr.write(format_dolly_record(rec))

    val_prompts: list[dict[str, str]] = []
    with valid_txt.open("w", encoding="utf-8", newline="\n") as f_va:
        for rec in val_recs:
            f_va.write(format_dolly_record(rec))
            if len(val_prompts) < 100 and not (rec.get("context") or "").strip() and len(rec.get("instruction", "")) <= 160:
                val_prompts.append({
                    "category": str(rec.get("category", "")),
                    "prompt": format_dolly_prompt(rec["instruction"]),
                    "reference": str(rec["response"]).strip(),
                })
    prompts_json.write_text(json.dumps(val_prompts, indent=2), encoding="utf-8")

    print(
        f"Dolly 15k ready in {time.perf_counter()-t0:.1f}s: "
        f"train={len(tr_recs):,} ({train_txt.stat().st_size/1e6:.2f} MB) | "
        f"valid={len(val_recs):,} ({valid_txt.stat().st_size/1e6:.2f} MB)"
    )
    return {
        "dolly_train_records": len(tr_recs),
        "dolly_valid_records": len(val_recs),
        "dolly_train_bytes": train_txt.stat().st_size,
        "dolly_valid_bytes": valid_txt.stat().st_size,
    }


# ---------------------------------------------------------------------------
# 4. Chunked Encoder + Balanced FineWeb-Edu + Dolly Shard Builder
# ---------------------------------------------------------------------------

def _encode_txt_to_bin(tok: CorpusBPETokenizer, txt_path: Path, out_bin: Path) -> np.ndarray:
    """Streaming low-RAM chunked BPE encoder (safe for 1-2 GB text files even on 12 GB Colab RAM)."""
    t0 = time.perf_counter()
    chunk_target = 8 * 1024 * 1024  # 8 MB char chunks
    total_chars = 0
    total_toks = 0
    leftover = ""
    with txt_path.open("r", encoding="utf-8", errors="ignore") as f_in, out_bin.open("wb") as f_out:
        while True:
            buf = f_in.read(chunk_target)
            if not buf:
                if leftover:
                    ids = tok.encode(leftover)
                    arr = np.asarray(ids, dtype=np.uint16)
                    arr.tofile(f_out)
                    total_chars += len(leftover)
                    total_toks += len(arr)
                break
            chunk = leftover + buf
            cut = chunk.rfind(EOS_TOKEN)
            if cut != -1:
                cut_end = cut + len(EOS_TOKEN)
                to_enc = chunk[:cut_end]
                leftover = chunk[cut_end:]
            else:
                to_enc = chunk
                leftover = ""
            if to_enc:
                ids = tok.encode(to_enc)
                arr = np.asarray(ids, dtype=np.uint16)
                arr.tofile(f_out)
                total_chars += len(to_enc)
                total_toks += len(arr)
    dt = time.perf_counter() - t0
    print(f"Encoded {txt_path.name}: {total_chars:,} chars -> {total_toks:,} tokens ({total_chars/max(1,total_toks):.2f} chars/tok) in {dt:.1f}s")
    return np.fromfile(out_bin, dtype=np.uint16)


def _interleave_token_arrays(
    fw_arr: np.ndarray,
    dl_arr: np.ndarray,
    dolly_upsample: int = 3,
    block_docs_fw: int = 4,
    eos_id: int = 0,
) -> np.ndarray:
    """Interleave FineWeb-Edu and upsampled Dolly 15k strictly on `<|endoftext|>` document boundaries."""
    fw_cuts = np.flatnonzero(fw_arr == eos_id)
    dl_cuts = np.flatnonzero(dl_arr == eos_id)
    if len(fw_cuts) == 0 or len(dl_cuts) == 0:
        return np.concatenate([fw_arr] + [dl_arr] * max(1, dolly_upsample))

    fw_docs: list[np.ndarray] = []
    prev = 0
    for c in fw_cuts:
        fw_docs.append(fw_arr[prev : c + 1])
        prev = int(c) + 1
    if prev < len(fw_arr):
        fw_docs.append(fw_arr[prev:])

    dl_docs: list[np.ndarray] = []
    prev = 0
    for c in dl_cuts:
        dl_docs.append(dl_arr[prev : c + 1])
        prev = int(c) + 1
    if prev < len(dl_arr):
        dl_docs.append(dl_arr[prev:])

    dl_pool = dl_docs * max(1, dolly_upsample)
    # Interleave proportionally across the full combined shard so random windows see BOTH!
    ratio = max(1, len(fw_docs) // max(1, len(dl_pool)))
    out_parts: list[np.ndarray] = []
    di = 0
    for fi, doc in enumerate(fw_docs):
        out_parts.append(doc)
        if (fi + 1) % ratio == 0 and di < len(dl_pool):
            out_parts.append(dl_pool[di])
            di += 1
    while di < len(dl_pool):
        out_parts.append(dl_pool[di])
        di += 1
    return np.concatenate(out_parts)


def prepare_fineweb_dolly(
    data_dir: Path = Path("data/fineweb_dolly"),
    out_dir: Path = Path("results_gpu"),
    vocab_size: int = 8192,
    fineweb_train_mb: float = 160.0,
    fineweb_valid_mb: float = 8.0,
    dolly_upsample: int = 3,
    tokenizer_path: Path | None = None,
) -> tuple[CorpusBPETokenizer, np.memmap, np.memmap, dict[str, Any]]:
    """
    Prepare FineWeb-Edu + Databricks Dolly 15k shards and digit-safe BPE tokenizer.

    Drop-in replacement for `prepare_tinystories(...)`:
      returns `(tok, combined_train_mm, combined_valid_mm, meta)`.
      `meta` also provides separate `fineweb_valid_mm`, `dolly_train_mm`, `dolly_valid_mm`,
      `dolly_valid_prompts`, and `tokenizer_path`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    mb_int = int(round(fineweb_train_mb))
    mb_suffix = "" if mb_int == 160 else f"_{mb_int}mb"
    fw_tr_txt = data_dir / f"fineweb_edu_train{mb_suffix}.txt"
    fw_va_txt = data_dir / "fineweb_edu_valid.txt"
    dl_tr_txt = data_dir / "dolly_train.txt"
    dl_va_txt = data_dir / "dolly_valid.txt"
    dl_prompts = data_dir / "dolly_valid_prompts.json"

    _download_fineweb_edu_slice(
        fw_tr_txt, fw_va_txt, target_train_mb=fineweb_train_mb, target_valid_mb=fineweb_valid_mb
    )
    _download_dolly_15k(dl_tr_txt, dl_va_txt, dl_prompts)

    default_tok_path = out_dir / f"bpe_fineweb_dolly_{vocab_size}.json"
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        tok_path = Path(tokenizer_path)
        tok = CorpusBPETokenizer.load(tok_path)
        tag = f"fwd_{vocab_size}" if tok_path.resolve() == default_tok_path.resolve() else tok_path.stem
    else:
        tok_path = default_tok_path
        tok = CorpusBPETokenizer.train_or_load([fw_tr_txt, dl_tr_txt], tok_path, vocab_size=vocab_size)
        tag = f"fwd_{vocab_size}"

    fw_tr_bin = out_dir / f"fineweb_edu_train_{tag}{mb_suffix}.bin"
    fw_va_bin = out_dir / f"fineweb_edu_valid_{tag}.bin"
    dl_tr_bin = out_dir / f"dolly_train_{tag}.bin"
    dl_va_bin = out_dir / f"dolly_valid_{tag}.bin"
    mix_tr_bin = out_dir / f"fineweb_dolly_train_{tag}{mb_suffix}.bin"
    mix_va_bin = out_dir / f"fineweb_dolly_valid_{tag}.bin"

    fw_tr_arr = np.fromfile(fw_tr_bin, dtype=np.uint16) if fw_tr_bin.exists() else _encode_txt_to_bin(tok, fw_tr_txt, fw_tr_bin)
    fw_va_arr = np.fromfile(fw_va_bin, dtype=np.uint16) if fw_va_bin.exists() else _encode_txt_to_bin(tok, fw_va_txt, fw_va_bin)
    dl_tr_arr = np.fromfile(dl_tr_bin, dtype=np.uint16) if dl_tr_bin.exists() else _encode_txt_to_bin(tok, dl_tr_txt, dl_tr_bin)
    dl_va_arr = np.fromfile(dl_va_bin, dtype=np.uint16) if dl_va_bin.exists() else _encode_txt_to_bin(tok, dl_va_txt, dl_va_bin)

    if not mix_tr_bin.exists():
        mix_tr = _interleave_token_arrays(fw_tr_arr, dl_tr_arr, dolly_upsample=dolly_upsample, eos_id=tok.eos_id)
        mix_tr.tofile(mix_tr_bin)
        print(
            f"Built interleaved FineWeb-Edu + Dolly train shard: {len(mix_tr):,} tokens "
            f"(FineWeb={len(fw_tr_arr):,} + {dolly_upsample}x Dolly={len(dl_tr_arr)*dolly_upsample:,})"
        )
    if not mix_va_bin.exists():
        mix_va = _interleave_token_arrays(fw_va_arr, dl_va_arr, dolly_upsample=1, eos_id=tok.eos_id)
        mix_va.tofile(mix_va_bin)

    tr_mm = np.memmap(mix_tr_bin, dtype=np.uint16, mode="r")
    va_mm = np.memmap(mix_va_bin, dtype=np.uint16, mode="r")
    fw_va_mm = np.memmap(fw_va_bin, dtype=np.uint16, mode="r")
    dl_tr_mm = np.memmap(dl_tr_bin, dtype=np.uint16, mode="r")
    dl_va_mm = np.memmap(dl_va_bin, dtype=np.uint16, mode="r")

    va_bytes = fw_va_txt.stat().st_size + dl_va_txt.stat().st_size
    meta: dict[str, Any] = {
        "corpus": "fineweb_edu+dolly_15k",
        "vocab_size": int(tok.vocab_size),
        "tokenizer_path": tok_path.as_posix(),
        "train_tokens": int(len(tr_mm)),
        "valid_tokens": int(len(va_mm)),
        "fineweb_train_tokens": int(len(fw_tr_arr)),
        "dolly_train_tokens": int(len(dl_tr_arr)),
        "fineweb_valid_tokens": int(len(fw_va_mm)),
        "dolly_valid_tokens": int(len(dl_va_mm)),
        "chars_per_tok": round(va_bytes / max(1, len(va_mm)), 4),
        "fineweb_valid_mm": fw_va_mm,
        "dolly_train_mm": dl_tr_mm,
        "dolly_valid_mm": dl_va_mm,
        "dolly_valid_prompts_path": str(dl_prompts),
    }
    return tok, tr_mm, va_mm, meta


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fineweb-mb", type=float, default=160.0)
    ap.add_argument("--vocab-size", type=int, default=8192)
    args = ap.parse_args()

    tok, tr_mm, va_mm, meta = prepare_fineweb_dolly(vocab_size=args.vocab_size, fineweb_train_mb=args.fineweb_mb)
    print("\n=== FineWeb-Edu + Dolly 15k Summary ===")
    for k, v in meta.items():
        if not k.endswith("_mm"):
            print(f"  {k}: {v}")
    for sample in ["2025", "photosynthesis", "algorithm", "def fibonacci(n):", "Answer: -42", "### Instruction:\nExplain gravity."]:
        enc = tok.tok.encode(sample)
        print(f"  tok({sample!r:35s}) -> {len(enc.ids):2d} toks: {enc.tokens}")
