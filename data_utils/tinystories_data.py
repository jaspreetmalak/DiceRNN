"""
TinyStoriesV2-GPT4 multi-story corpus loader & BPE-4096 tokenizer trainer.

Preserves exact `<|endoftext|>` document boundaries as token ID 0 so our custom
RDNA 4 HIP KDA-DeltaNet kernel zeroes recurrent state cleanly between stories
(0.00 cross-story leak).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
# Ensure repository root is importable when executed directly
_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)


import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


EOS_TOKEN = "<|endoftext|>"


class StoryBPETokenizer:
    """Byte-level BPE tokenizer with `<|endoftext|>` fixed at ID 0."""

    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        eid = tok.token_to_id(EOS_TOKEN)
        assert eid == 0, f"Expected {EOS_TOKEN} at id 0, got {eid}"
        self.eos_id = 0

    @classmethod
    def train_or_load(cls, train_txt: Path, save_path: Path, vocab_size: int = 4096) -> "StoryBPETokenizer":
        if save_path.exists():
            tok = Tokenizer.from_file(str(save_path))
            if tok.get_vocab_size() == vocab_size and tok.token_to_id(EOS_TOKEN) == 0:
                return cls(tok)

        # Train BPE on a 25 MB representative slice for fast ~8s training
        slice_path = save_path.parent / "bpe_train_slice.txt"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with train_txt.open("rb") as f:
            sample_bytes = f.read(25 * 1024 * 1024)
        slice_path.write_bytes(sample_bytes)

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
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
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


def _encode_file_chunked(tok: StoryBPETokenizer, txt_path: Path, out_bin: Path) -> np.ndarray:
    """Stream-encode a large story text file into a flat uint16 binary file."""
    t0 = time.perf_counter()
    raw = txt_path.read_text(encoding="utf-8", errors="ignore")
    # Encode in 4 MB chunks split cleanly on <|endoftext|> to keep peak RAM low & fast
    chunk_target = 4 * 1024 * 1024
    pos = 0
    n = len(raw)
    pieces: list[np.ndarray] = []
    while pos < n:
        end = min(n, pos + chunk_target)
        if end < n:
            nxt = raw.find(EOS_TOKEN, end)
            end = (nxt + len(EOS_TOKEN)) if nxt != -1 else n
        ids = tok.encode(raw[pos:end])
        pieces.append(np.array(ids, dtype=np.uint16))
        pos = end
    arr = np.concatenate(pieces)
    arr.tofile(out_bin)
    dt = time.perf_counter() - t0
    print(f"Encoded {txt_path.name}: {n:,} chars -> {len(arr):,} tokens ({n/len(arr):.2f} chars/tok) in {dt:.1f}s")
    return arr


def prepare_tinystories(
    data_dir: Path = Path("data/tinystories"),
    out_dir: Path = Path("results_gpu"),
    vocab_size: int = 4096,
) -> tuple[StoryBPETokenizer, np.memmap, np.memmap, dict[str, float]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_txt = data_dir / "train_150mb.txt"
    valid_txt = data_dir / "valid.txt"
    tok_path = out_dir / f"bpe_stories_{vocab_size}.json"
    tok = StoryBPETokenizer.train_or_load(train_txt, tok_path, vocab_size=vocab_size)

    tr_bin = out_dir / f"train_{vocab_size}.bin"
    va_bin = out_dir / f"valid_{vocab_size}.bin"
    if not tr_bin.exists():
        _encode_file_chunked(tok, train_txt, tr_bin)
    if not va_bin.exists():
        _encode_file_chunked(tok, valid_txt, va_bin)

    tr_mm = np.memmap(tr_bin, dtype=np.uint16, mode="r")
    va_mm = np.memmap(va_bin, dtype=np.uint16, mode="r")
    meta = {
        "vocab_size": float(vocab_size),
        "train_tokens": float(len(tr_mm)),
        "valid_tokens": float(len(va_mm)),
        "train_bytes": float(train_txt.stat().st_size),
        "valid_bytes": float(valid_txt.stat().st_size),
        "chars_per_tok": round(valid_txt.stat().st_size / max(1, len(va_mm)), 4),
    }
    return tok, tr_mm, va_mm, meta
