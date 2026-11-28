"""Embedding backends.

Every embedder exposes ``name``, ``dim`` and ``embed(texts) -> np.ndarray`` of
shape ``(len(texts), dim)`` with L2-normalized float32 rows.
"""

from __future__ import annotations

import hashlib
import re
from typing import Callable, Protocol, Sequence, runtime_checkable

import numpy as np

_WORD_RE = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        n = float(np.linalg.norm(mat))
        return mat / n if n > 0 else mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class HashingEmbedder:
    """Dependency-free lexical embedder (feature hashing).

    Uses word unigrams, word bigrams and character trigrams, so it tolerates
    word-form changes (useful for Russian morphology). It is NOT semantic:
    synonyms will not match. Use it for tests, offline work and prototyping;
    switch to a neural embedder for production.
    """

    def __init__(self, dim: int = 512):
        if dim < 16:
            raise ValueError("dim must be >= 16")
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str):
        tokens = _WORD_RE.findall(text.lower())
        for tok in tokens:
            yield tok, 1.0
            padded = f"#{tok}#"
            for i in range(len(padded) - 2):
                yield "c:" + padded[i : i + 3], 0.3
        for a, b in zip(tokens, tokens[1:]):
            yield f"b:{a} {b}", 0.5

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for feat, weight in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                sign = 1.0 if (h >> 63) & 1 else -1.0
                out[i, h % self.dim] += sign * weight
        return normalize(out)


class SentenceTransformerEmbedder:
    """Local neural embeddings via ``sentence-transformers`` (``pip install agentmem[st]``).

    The default model is multilingual and handles Russian and English.
    """

    def __init__(
        self,
        model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str | None = None,
        batch_size: int = 32,
    ):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Install extras: pip install 'agentmem[st]'") from e
        self._model = SentenceTransformer(model, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        self.name = f"st:{model}"
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - needs model download
        vecs = self._model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return normalize(np.asarray(vecs))


class OpenAIEmbedder:
    """OpenAI-compatible embeddings API (``pip install agentmem[openai]``).

    Works with any OpenAI-compatible endpoint via ``base_url`` (e.g. a local
    Ollama or vLLM server). Reads ``OPENAI_API_KEY`` from the environment.
    """

    _KNOWN_DIMS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dim: int | None = None,
        base_url: str | None = None,
        batch_size: int = 256,
        client=None,
    ):
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover - optional dependency
                raise ImportError("Install extras: pip install 'agentmem[openai]'") from e
            client = OpenAI(base_url=base_url) if base_url else OpenAI()
        self._client = client
        self.model = model
        self._dimensions_param = dim
        resolved = dim or self._KNOWN_DIMS.get(model)
        if resolved is None:
            raise ValueError(f"Unknown dim for model {model!r}; pass dim=...")
        self.dim = resolved
        self.name = f"openai:{model}:{self.dim}"
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            kwargs = {"model": self.model, "input": list(texts[i : i + self.batch_size])}
            if self._dimensions_param:
                kwargs["dimensions"] = self._dimensions_param
            resp = self._client.embeddings.create(**kwargs)
            rows.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return normalize(np.asarray(rows, dtype=np.float32).reshape(len(texts), self.dim))


class CallableEmbedder:
    """Wrap any function ``list[str] -> array-like (n, dim)`` (Voyage, Cohere, Ollama, ...)."""

    def __init__(self, fn: Callable[[list[str]], Sequence[Sequence[float]]], dim: int, name: str):
        self._fn = fn
        self.dim = dim
        self.name = name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vecs = np.asarray(self._fn(list(texts)), dtype=np.float32)
        if vecs.shape != (len(texts), self.dim):
            raise ValueError(f"Embedder returned shape {vecs.shape}, expected {(len(texts), self.dim)}")
        return normalize(vecs)


def get_embedder(spec: str | None = None) -> Embedder:
    """Build an embedder from a short spec string.

    ``hashing`` | ``hashing:1024`` | ``st`` | ``st:<model>`` | ``openai`` | ``openai:<model>``
    """
    spec = (spec or "hashing").strip()
    backend, _, arg = spec.partition(":")
    backend = backend.lower()
    if backend == "hashing":
        return HashingEmbedder(int(arg) if arg else 512)
    if backend == "st":
        return SentenceTransformerEmbedder(arg) if arg else SentenceTransformerEmbedder()
    if backend == "openai":
        return OpenAIEmbedder(arg) if arg else OpenAIEmbedder()
    raise ValueError(f"Unknown embedder spec: {spec!r}")
