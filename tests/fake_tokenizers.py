"""Deterministic synthetic tokenizers used by the unit tests.

They implement just enough of the HuggingFace tokenizer surface that
``speccache.token_align`` needs, so the alignment logic can be tested exactly
without downloading any model.
"""

from __future__ import annotations

from typing import Dict, List


class FixedWidthFastTokenizer:
    """Splits text into fixed-width character groups; exposes offset mappings."""

    is_fast = True

    def __init__(self, width: int = 1, vocab_base: int = 1000):
        self.width = int(width)
        self.vocab_base = int(vocab_base)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> Dict[str, List]:
        ids: List[int] = []
        offsets: List[tuple] = []
        for start in range(0, len(text), self.width):
            end = min(start + self.width, len(text))
            piece = text[start:end]
            ids.append(self.vocab_base + (hash(piece) % 5000))
            offsets.append((start, end))
        out: Dict[str, List] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self(text, add_special_tokens, False)["input_ids"]


class WhitespaceFastTokenizer:
    """Splits on whitespace, keeping each run of spaces attached to the word."""

    is_fast = True

    def __init__(self, vocab_base: int = 2000):
        self.vocab_base = int(vocab_base)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
    ) -> Dict[str, List]:
        ids: List[int] = []
        offsets: List[tuple] = []
        i = 0
        n = len(text)
        while i < n:
            start = i
            while i < n and not text[i].isspace():
                i += 1
            while i < n and text[i].isspace():
                i += 1
            piece = text[start:i]
            ids.append(self.vocab_base + (hash(piece) % 5000))
            offsets.append((start, i))
        out: Dict[str, List] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return self(text, add_special_tokens, False)["input_ids"]


class SlowCharTokenizer:
    """A per-character tokenizer with no offset support (exercises the fallback)."""

    is_fast = False

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        return [ord(c) for c in text]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids)
