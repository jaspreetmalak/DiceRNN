"""
Byte-level BPE subword tokenizer trained on Tiny Shakespeare using HuggingFace `tokenizers`.
"""

from __future__ import annotations

from pathlib import Path
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


class BPETokenizer:
    """Thin wrapper around HuggingFace byte-level BPE tokenizer."""

    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()

    @classmethod
    def train_or_load(cls, text_path: Path, save_path: Path, vocab_size: int = 512) -> "BPETokenizer":
        if save_path.exists():
            tok = Tokenizer.from_file(str(save_path))
            if tok.get_vocab_size() == vocab_size:
                return cls(tok)

        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=2,
            special_tokens=["<|eos|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train([str(text_path)], trainer)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(save_path))
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    @property
    def eos_id(self) -> int:
        eid = self.tok.token_to_id("<|eos|>")
        return 0 if eid is None else eid
