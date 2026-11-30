"""
Official WikiText-2 multi-document corpus loader and BPE-2048 tokenizer trainer.

Cleans PTB hyphen/punctuation artifacts (@-@, @.@, @,@) and inserts explicit <|eos|>
document boundaries before every top-level Wikipedia article (`= Article Title =`),
enabling bit-exact cross-document isolation during packed sequence training.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


ARTICLE_RE = re.compile(r"^\s*=\s+[^=].*?\s+=\s*$")


def clean_wikitext_with_doc_boundaries(raw_text: str, eos_token: str = "<|eos|>") -> tuple[str, int]:
    """
    Clean PTB tokenization markers and insert `eos_token` before each new top-level Wikipedia article.
    Returns (cleaned_text, num_articles).
    """
    lines = raw_text.splitlines()
    out_lines: list[str] = []
    n_articles = 0
    for line in lines:
        s = line.strip()
        if not s:
            continue
        # Normalize PTB punctuation markers while keeping genuine text intact
        s = s.replace(" @-@ ", "-").replace(" @.@ ", ".").replace(" @,@ ", ",")
        s = re.sub(r"\s+([.,;:!?])", r"\1", s)
        s = s.replace(" 's", "'s").replace(" n't", "n't").replace(" 're", "'re").replace(" 've", "'ve")
        if ARTICLE_RE.match(s):
            if n_articles > 0:
                out_lines.append(eos_token)
            n_articles += 1
        out_lines.append(s)
    return "\n".join(out_lines) + "\n", n_articles


class WikiBPETokenizer:
    """Byte-level BPE tokenizer with <|eos|> fixed at token ID 0."""

    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        eid = tok.token_to_id("<|eos|>")
        assert eid == 0, f"Expected <|eos|> at id 0, got {eid}"
        self.eos_id = 0

    @classmethod
    def train_or_load(cls, train_txt: Path, save_path: Path, vocab_size: int = 2048) -> "WikiBPETokenizer":
        if save_path.exists():
            tok = Tokenizer.from_file(str(save_path))
            if tok.get_vocab_size() == vocab_size and tok.token_to_id("<|eos|>") == 0:
                return cls(tok)

        raw = train_txt.read_text(encoding="utf-8")
        cleaned, _ = clean_wikitext_with_doc_boundaries(raw)
        clean_tmp = save_path.parent / "wikitext2_train_clean.txt"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        clean_tmp.write_text(cleaned, encoding="utf-8")

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|eos|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train([str(clean_tmp)], trainer)
        tok.save(str(save_path))
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)


def prepare_wikitext2_arrays(
    data_dir: Path = Path("data"),
    out_dir: Path = Path("results_v3"),
    vocab_size: int = 2048,
) -> tuple[WikiBPETokenizer, dict[str, np.ndarray], dict[str, float]]:
    """Train/load BPE-2048 tokenizer and cache encoded train/valid/test numpy arrays."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / f"bpe_wiki_{vocab_size}.json"
    tok = WikiBPETokenizer.train_or_load(data_dir / "wikitext2_train.txt", tok_path, vocab_size=vocab_size)

    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, float] = {}
    for split in ["train", "valid", "test"]:
        npy_path = out_dir / f"wiki_{split}_{vocab_size}.npy"
        raw = (data_dir / f"wikitext2_{split}.txt").read_text(encoding="utf-8")
        cleaned, n_art = clean_wikitext_with_doc_boundaries(raw)
        if npy_path.exists():
            arr = np.load(npy_path)
        else:
            arr = np.array(tok.encode(cleaned), dtype=np.int64)
            np.save(npy_path, arr)
        arrays[split] = arr
        meta[f"{split}_chars"] = float(len(cleaned))
        meta[f"{split}_tokens"] = float(len(arr))
        meta[f"{split}_articles"] = float(n_art)
        meta[f"{split}_chars_per_tok"] = round(len(cleaned) / max(1, len(arr)), 4)

    return tok, arrays, meta
