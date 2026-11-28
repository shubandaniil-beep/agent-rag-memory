"""Rerankers: second-stage scoring of the top candidates.

A reranker exposes ``rerank(query, texts) -> list[float]`` with scores in [0, 1].
"""

from __future__ import annotations

import math
from typing import Callable, Protocol, Sequence, runtime_checkable

from .extraction import llm_rerank
from .llm import LLM


@runtime_checkable
class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Local cross-encoder (``pip install 'agentmem[st]'``). Default model is multilingual."""

    def __init__(self, model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", device: str | None = None):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Install extras: pip install 'agentmem[st]'") from e
        self._model = CrossEncoder(model, device=device)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:  # pragma: no cover - needs model
        if not texts:
            return []
        raw = self._model.predict([(query, t) for t in texts])
        return [1.0 / (1.0 + math.exp(-float(s))) for s in raw]


class LLMReranker:
    """Rerank with an LLM (one call per query). Accurate, slower and paid."""

    def __init__(self, llm: LLM):
        self.llm = llm

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return llm_rerank(self.llm, query, texts) if texts else []


class CallableReranker:
    def __init__(self, fn: Callable[[str, list[str]], Sequence[float]]):
        self._fn = fn

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        scores = [float(s) for s in self._fn(query, list(texts))]
        if len(scores) != len(texts):
            raise ValueError("Reranker returned wrong number of scores")
        return [min(1.0, max(0.0, s)) for s in scores]
