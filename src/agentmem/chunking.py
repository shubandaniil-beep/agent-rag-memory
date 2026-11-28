"""Text chunking: paragraphs first, then sentences, then hard splits."""

from __future__ import annotations

import re
from typing import Iterator

_PARA_RE = re.compile(r"\n\s*\n")
_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def _units(text: str, max_chars: int) -> Iterator[str]:
    for para in _PARA_RE.split(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            yield para
            continue
        for sent in _SENT_RE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) <= max_chars:
                yield sent
            else:
                for i in range(0, len(sent), max_chars):
                    yield sent[i : i + max_chars]


def _tail(s: str, n: int) -> str:
    """Last ~n chars of s, starting at a word boundary."""
    if n <= 0 or not s:
        return ""
    t = s[-n:]
    if len(s) > n:
        sp = t.find(" ")
        if 0 <= sp < len(t) - 1:
            t = t[sp + 1 :]
    return t.strip()


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most ``max_chars`` with ~``overlap`` chars carried over."""
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be in [0, max_chars)")
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    cur = ""
    for unit in _units(text, max_chars):
        candidate = f"{cur}\n{unit}" if cur else unit
        if len(candidate) <= max_chars:
            cur = candidate
            continue
        if cur:
            chunks.append(cur)
        tail = _tail(cur, overlap)
        cur = f"{tail} {unit}" if tail and len(tail) + 1 + len(unit) <= max_chars else unit
    if cur:
        chunks.append(cur)
    return chunks
