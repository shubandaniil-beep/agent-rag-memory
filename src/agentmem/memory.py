"""High-level agent memory API: remember / recall / forget / build_context."""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .chunking import chunk_text
from .embeddings import Embedder, HashingEmbedder, normalize
from .store import SQLiteStore, content_hash
from .types import Memory, MemoryKind, SearchResult, kind_value

_DAY = 86400.0


def _kinds(kinds: "str | MemoryKind | Iterable[str | MemoryKind] | None") -> list[str] | None:
    if kinds is None:
        return None
    if isinstance(kinds, (str, MemoryKind)):
        return [kind_value(kinds)]
    return [kind_value(k) for k in kinds] or None


class AgentMemory:
    """Persistent RAG memory for agents.

    * Storage: one SQLite file (rows, float32 vectors, FTS5 index).
    * Retrieval: hybrid = ``alpha * cosine + (1 - alpha) * bm25``, plus
      recency decay and importance boosts (Generative-Agents style scoring).
    * Isolation: ``namespace`` per agent / user / project.
    * Hygiene: exact + near-duplicate merging, TTL expiry, chunking of long texts.

    Example::

        mem = AgentMemory("memory.db", namespace="agent-1")
        mem.remember("User prefers answers in Russian", kind="semantic", importance=0.9)
        for r in mem.recall("what language does the user like?"):
            print(r.score, r.memory.text)
    """

    def __init__(
        self,
        path: str | Path = "agent_memory.db",
        embedder: Embedder | None = None,
        *,
        namespace: str = "default",
        dedup_threshold: float = 0.95,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
    ):
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.namespace = namespace
        self.dedup_threshold = dedup_threshold
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.store = SQLiteStore(path, self.embedder.dim, self.embedder.name)

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "AgentMemory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def scoped(self, namespace: str) -> "_ScopedMemory":
        """View of this memory bound to another namespace (shares the DB connection)."""
        return _ScopedMemory(self, namespace)

    # ----------------------------------------------------------------- write
    def remember(
        self,
        text: str,
        *,
        kind: str | MemoryKind = MemoryKind.SEMANTIC,
        metadata: dict[str, Any] | None = None,
        importance: float = 0.5,
        ttl: float | None = None,
        source: str | None = None,
        namespace: str | None = None,
        chunk: bool = True,
        dedup: bool = True,
    ) -> list[str]:
        """Store text. Long text is chunked. Returns ids (one per chunk).

        ``ttl`` is in seconds. Duplicates (exact or cosine >= ``dedup_threshold``
        within the same namespace and kind) reinforce the existing memory
        instead of creating a new row; the existing id is returned.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("text must be non-empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        ns = namespace or self.namespace
        kind_s = kind_value(kind)
        meta = dict(metadata or {})
        pieces = chunk_text(text, self.chunk_size, self.chunk_overlap) if chunk else [text]
        parent_id = uuid.uuid4().hex if len(pieces) > 1 else None
        vecs = self.embedder.embed(pieces)
        now = time.time()
        expires_at = now + ttl if ttl else None

        # Chunks of one document are often similar to each other (overlap,
        # boilerplate), so multi-chunk texts only merge exact duplicates.
        near_dup = len(pieces) == 1
        ids: list[str] = []
        for i, (piece, vec) in enumerate(zip(pieces, vecs)):
            if dedup:
                dup = self._find_duplicate(piece, vec, ns, kind_s, near=near_dup)
                if dup is not None:
                    self._reinforce(dup, importance, meta, expires_at)
                    if dup.id not in ids:
                        ids.append(dup.id)
                    continue
            mem = Memory(
                text=piece,
                namespace=ns,
                kind=kind_s,
                metadata=meta,
                importance=importance,
                created_at=now,
                expires_at=expires_at,
                source=source,
                parent_id=parent_id,
                chunk_index=i,
            )
            self.store.add(mem, vec)
            ids.append(mem.id)
        return ids

    def remember_many(self, items: Sequence[str | dict[str, Any]], **defaults: Any) -> list[str]:
        """Bulk remember. Items are strings or dicts of ``remember`` kwargs (with ``text``)."""
        ids: list[str] = []
        for item in items:
            kwargs = {**defaults, **(item if isinstance(item, dict) else {"text": item})}
            ids.extend(self.remember(kwargs.pop("text"), **kwargs))
        return ids

    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        metadata: dict[str, Any] | None = None,
        importance: float | None = None,
    ) -> bool:
        emb = self.embedder.embed([text])[0] if text is not None else None
        return self.store.update(memory_id, text=text, embedding=emb, metadata=metadata, importance=importance)

    def _find_duplicate(self, text: str, vec: np.ndarray, ns: str, kind: str, near: bool = True) -> Memory | None:
        exact = self.store.find_by_hash(ns, content_hash(text), kind)
        if exact is not None:
            return exact
        if not near or self.dedup_threshold >= 1.0:
            return None
        hits = self.store.vector_search(vec, namespace=ns, k=1, kinds=[kind])
        if hits and hits[0][1] >= self.dedup_threshold:
            return hits[0][0]
        return None

    def _reinforce(self, mem: Memory, importance: float, meta: dict[str, Any], expires_at: float | None) -> None:
        new_exp = None if mem.expires_at is None or expires_at is None else max(mem.expires_at, expires_at)
        self.store.update(
            mem.id,
            metadata={**mem.metadata, **meta},
            importance=max(mem.importance, importance),
            expires_at=new_exp,
        )
        self.store.touch([mem.id])

    # ------------------------------------------------------------------ read
    def get(self, memory_id: str) -> Memory | None:
        return self.store.get(memory_id)

    def list(
        self,
        *,
        namespace: str | None = None,
        kinds: str | Iterable[str] | None = None,
        filters: dict[str, Any] | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Memory]:
        return self.store.list(
            namespace=namespace or self.namespace, kinds=_kinds(kinds), filters=filters, limit=limit, offset=offset
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        *,
        namespace: str | None = None,
        kinds: str | Iterable[str] | None = None,
        filters: dict[str, Any] | None = None,
        alpha: float = 0.7,
        recency_weight: float = 0.1,
        importance_weight: float = 0.1,
        half_life_days: float | None = 30.0,
        min_relevance: float = 0.0,
        touch: bool = True,
    ) -> list[SearchResult]:
        """Hybrid search.

        ``score = relevance + recency_weight * recency + importance_weight * importance``
        where ``relevance = alpha * cosine + (1 - alpha) * bm25_normalized``.
        Results with ``relevance <= min_relevance`` are dropped.
        """
        if not query or not query.strip() or k <= 0:
            return []
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        ns = namespace or self.namespace
        kinds_l = _kinds(kinds)
        now = time.time()
        qvec = normalize(self.embedder.embed([query])[0])
        n = max(k * 4, 20)

        cands: dict[str, dict[str, Any]] = {}
        if alpha > 0.0:
            for mem, s in self.store.vector_search(qvec, namespace=ns, k=n, kinds=kinds_l, filters=filters, now=now):
                cands[mem.id] = {"m": mem, "v": max(0.0, s), "kw": 0.0}
        if alpha < 1.0:
            hits = self.store.keyword_search(query, namespace=ns, k=n, kinds=kinds_l, filters=filters, now=now)
            top = max((s for _, s, _ in hits), default=0.0)
            for mem, s, emb in hits:
                c = cands.get(mem.id)
                if c is None:
                    c = cands[mem.id] = {"m": mem, "v": max(0.0, float(emb @ qvec)), "kw": 0.0}
                c["kw"] = (s / top) if top > 0 else 0.0

        results: list[SearchResult] = []
        for c in cands.values():
            mem: Memory = c["m"]
            relevance = alpha * c["v"] + (1.0 - alpha) * c["kw"]
            if relevance <= min_relevance:
                continue
            if half_life_days:
                last = max(mem.created_at, mem.last_accessed or 0.0)
                age_days = max(0.0, now - last) / _DAY
                recency = 0.5 ** (age_days / half_life_days)
            else:
                recency = 0.0
            score = relevance + recency_weight * recency + importance_weight * mem.importance
            results.append(SearchResult(mem, score, relevance, c["v"], c["kw"], recency))

        results.sort(key=lambda r: r.score, reverse=True)
        results = results[:k]
        if touch and results:
            self.store.touch([r.memory.id for r in results], now)
        return results

    def build_context(
        self,
        query: str,
        k: int = 5,
        *,
        max_chars: int = 4000,
        header: str = "Relevant memories:",
        **recall_kwargs: Any,
    ) -> str:
        """Recall and format memories as a block ready to paste into an LLM prompt."""
        results = self.recall(query, k=k, **recall_kwargs)
        lines: list[str] = []
        used = len(header)
        for r in results:
            date = datetime.fromtimestamp(r.memory.created_at).strftime("%Y-%m-%d")
            line = f"- [{r.memory.kind} | {date}] {r.memory.text}"
            if used + 1 + len(line) > max_chars:
                break
            lines.append(line)
            used += 1 + len(line)
        return f"{header}\n" + "\n".join(lines) if lines else ""

    # ---------------------------------------------------------------- delete
    def forget(
        self,
        memory_id: str | Iterable[str] | None = None,
        *,
        namespace: str | None = None,
        kinds: str | Iterable[str] | None = None,
        filters: dict[str, Any] | None = None,
        parent_id: str | None = None,
    ) -> int:
        """Delete by id(s), or by namespace/kind/metadata/parent filter. Returns rows deleted."""
        if memory_id is not None:
            return self.store.delete([memory_id] if isinstance(memory_id, str) else memory_id)
        if kinds is None and filters is None and parent_id is None:
            raise ValueError("Refusing to forget a whole namespace implicitly; use clear(namespace) instead")
        return self.store.delete_where(
            namespace=namespace or self.namespace, kinds=_kinds(kinds), filters=filters, parent_id=parent_id
        )

    def clear(self, namespace: str | None = None) -> int:
        """Delete every memory in a namespace (default: current)."""
        return self.store.delete_where(namespace=namespace or self.namespace)

    def purge_expired(self) -> int:
        return self.store.purge_expired()

    # ----------------------------------------------------------------- stats
    def count(self, *, namespace: str | None = None, kinds: str | Iterable[str] | None = None) -> int:
        return self.store.count(namespace=namespace or self.namespace, kinds=_kinds(kinds))

    def stats(self) -> dict[str, Any]:
        return {"path": self.store.path, **self.store.stats()}


class _ScopedMemory:
    """Thin proxy that injects a fixed namespace into every call."""

    _NS_METHODS = {"remember", "remember_many", "list", "recall", "build_context", "forget", "clear", "count"}

    def __init__(self, parent: AgentMemory, namespace: str):
        self._parent = parent
        self.namespace = namespace

    def __getattr__(self, name: str):
        attr = getattr(self._parent, name)
        if name not in self._NS_METHODS:
            return attr

        def bound(*args, **kwargs):
            if name == "clear":
                return attr(args[0] if args else self.namespace)
            kwargs.setdefault("namespace", self.namespace)
            return attr(*args, **kwargs)

        return bound
