"""High-level agent memory API."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from . import extraction
from .chunking import chunk_text
from .config import default_db_path, load_config
from .embeddings import Embedder, HashingEmbedder, get_embedder, normalize
from .llm import LLM, get_llm
from .rerank import Reranker
from .store import SQLiteStore, content_hash
from .types import Memory, MemoryKind, SearchResult, kind_value

_DAY = 86400.0
_REL_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhdw])$")
_UNITS = {"s": 1, "m": 60, "h": 3600, "d": _DAY, "w": 7 * _DAY}



def _kinds(kinds: "str | MemoryKind | Iterable[str | MemoryKind] | None") -> list[str] | None:
    if kinds is None:
        return None
    if isinstance(kinds, (str, MemoryKind)):
        return [kind_value(kinds)]
    return [kind_value(k) for k in kinds] or None


def to_timestamp(value: float | int | str | datetime | None) -> float | None:
    """Accept a unix timestamp, a datetime, an ISO date string, or a relative age like ``"7d"``/``"12h"``."""
    if value is None or isinstance(value, (int, float)):
        return None if value is None else float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    m = _REL_RE.match(value.strip().lower())
    if m:
        return time.time() - float(m.group(1)) * _UNITS[m.group(2)]
    return datetime.fromisoformat(value.strip()).timestamp()


def get_reranker(spec: str | None, llm: LLM | None = None) -> Reranker | None:
    if not spec or spec.lower() == "none":
        return None
    backend, _, arg = spec.partition(":")
    if backend == "cross-encoder":
        from .rerank import CrossEncoderReranker

        return CrossEncoderReranker(arg) if arg else CrossEncoderReranker()
    if backend == "llm":
        if llm is None:
            raise ValueError("reranker='llm' needs an LLM (set llm=...)")
        from .rerank import LLMReranker

        return LLMReranker(llm)
    raise ValueError(f"Unknown reranker spec: {spec!r}")


class AgentMemory:
    """Persistent long-term memory for AI agents.

    Storage is one SQLite file (rows, float32 vectors, FTS5 index, history,
    core blocks, links). Retrieval is hybrid (cosine + BM25) with recency and
    importance boosts, optional reranking and MMR diversification.

    With an ``llm`` it also does mem0-style memory management:
    :meth:`add_messages` extracts facts from a conversation and reconciles them
    with existing memories (ADD / UPDATE / DELETE / NONE), keeping old versions
    as superseded history; :meth:`reflect` turns episodes into insights.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        embedder: Embedder | None = None,
        *,
        namespace: str = "default",
        llm: LLM | None = None,
        reranker: Reranker | None = None,
        dedup_threshold: float = 0.95,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        query_cache_size: int = 256,
    ):
        self.embedder: Embedder = embedder or HashingEmbedder()
        self.namespace = namespace
        self.llm = llm
        self.reranker = reranker
        self.dedup_threshold = dedup_threshold
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._qcache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._qcache_size = query_cache_size
        self.store = SQLiteStore(path or default_db_path(), self.embedder.dim, self.embedder.name)

    @classmethod
    def from_config(cls, config_path: str | Path | None = None, **overrides: Any) -> "AgentMemory":
        """Build from ``~/.agentmem/config.toml`` + ``AGENTMEM_*`` env vars + overrides."""
        kwargs = {k: overrides.pop(k) for k in list(overrides) if k not in ("db", "namespace", "embedder", "llm", "reranker")}
        cfg = load_config(config_path, **overrides)
        llm = get_llm(cfg.llm)
        return cls(
            cfg.db, get_embedder(cfg.embedder), namespace=cfg.namespace, llm=llm,
            reranker=get_reranker(cfg.reranker, llm), **kwargs,
        )

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "AgentMemory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def scoped(self, namespace: str) -> "_ScopedMemory":
        """View bound to another namespace, sharing this connection."""
        return _ScopedMemory(self, namespace)

    def _ns(self, namespace: Any) -> Any:
        return namespace if namespace else self.namespace

    def _embed_query(self, text: str) -> np.ndarray:
        vec = self._qcache.get(text)
        if vec is None:
            vec = normalize(self.embedder.embed([text])[0])
            self._qcache[text] = vec
            if len(self._qcache) > self._qcache_size:
                self._qcache.popitem(last=False)
        else:
            self._qcache.move_to_end(text)
        return vec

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
        derived_from: Sequence[str] | None = None,
        _vectors: Sequence[np.ndarray] | None = None,
    ) -> list[str]:
        """Store text (chunked if long). Returns ids, one per chunk.

        ``ttl`` in seconds. Duplicates (exact, or cosine >= ``dedup_threshold``
        for single-chunk texts) reinforce the existing memory instead.
        ``derived_from`` links the new memory to its sources.
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("text must be non-empty")
        if not 0.0 <= importance <= 1.0:
            raise ValueError("importance must be in [0, 1]")
        ns = self._ns(namespace)
        if not isinstance(ns, str):
            raise ValueError("remember() needs a single namespace")
        kind_s = kind_value(kind)
        meta = dict(metadata or {})
        pieces = chunk_text(text, self.chunk_size, self.chunk_overlap) if chunk else [text]
        parent_id = uuid.uuid4().hex if len(pieces) > 1 else None
        vecs = _vectors if _vectors is not None and len(_vectors) == len(pieces) else self.embedder.embed(pieces)
        now = time.time()
        expires_at = now + ttl if ttl else None
        near_dup = len(pieces) == 1  # chunks of one document are similar to each other by nature

        ids: list[str] = []
        with self.store.transaction():
            ids = self._store_pieces(pieces, vecs, ns, kind_s, meta, importance, now, expires_at, source,
                                     parent_id, dedup, near_dup)
            if derived_from:
                for mid in ids:
                    self.store.add_links(mid, derived_from, "derived_from")
        return ids

    def _store_pieces(self, pieces, vecs, ns, kind_s, meta, importance, now, expires_at, source, parent_id,
                      dedup, near_dup) -> list[str]:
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
                text=piece, namespace=ns, kind=kind_s, metadata=meta, importance=importance, created_at=now,
                expires_at=expires_at, source=source, parent_id=parent_id, chunk_index=i,
            )
            self.store.add(mem, vec)
            ids.append(mem.id)
        return ids

    def remember_many(self, items: Sequence[str | dict[str, Any]], *, batch_size: int = 128, **defaults: Any) -> list[str]:
        """Bulk remember in one transaction with batched embedding calls.

        Items are strings or dicts of ``remember`` kwargs (with ``text``).
        """
        jobs = [{**defaults, **(it if isinstance(it, dict) else {"text": it})} for it in items]
        ids: list[str] = []
        with self.store.transaction():
            for start in range(0, len(jobs), batch_size):
                batch = jobs[start : start + batch_size]
                # pre-embed texts that will not be chunked; long ones are embedded per chunk inside remember()
                short = [j for j in batch if len(j["text"].strip()) <= self.chunk_size or not j.get("chunk", True)]
                vecs = self.embedder.embed([j["text"].strip() for j in short]) if short else []
                for j, v in zip(short, vecs):
                    j["_vectors"] = [v]
                for j in batch:
                    j = dict(j)
                    ids.extend(self.remember(j.pop("text"), **j))
        return ids

    def update(
        self, memory_id: str, *, text: str | None = None, metadata: dict[str, Any] | None = None,
        importance: float | None = None,
    ) -> bool:
        """Edit in place (no new version). Use :meth:`supersede` to keep history."""
        emb = self.embedder.embed([text])[0] if text is not None else None
        return self.store.update(memory_id, text=text, embedding=emb, metadata=metadata, importance=importance)

    def supersede(self, memory_id: str, new_text: str | None, *, reason: str = "", **remember_kwargs: Any) -> str | None:
        """Replace a memory with a new version (old one kept as history). ``new_text=None`` just invalidates it."""
        old = self.store.get(memory_id)
        if old is None or not old.active:
            raise KeyError(f"No active memory {memory_id!r}")
        new_id = None
        if new_text:
            remember_kwargs.setdefault("kind", old.kind)
            remember_kwargs.setdefault("importance", old.importance)
            remember_kwargs.setdefault("metadata", old.metadata)
            remember_kwargs.setdefault("source", old.source)
            new_id = self.remember(new_text, namespace=old.namespace, dedup=False, chunk=False, **remember_kwargs)[0]
        self.store.supersede(memory_id, new_id, reason=reason)
        return new_id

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
            mem.id, metadata={**mem.metadata, **meta}, importance=max(mem.importance, importance),
            expires_at=new_exp if new_exp != mem.expires_at else ..., event="reinforce",
        )
        self.store.touch([mem.id])

    # ------------------------------------------------------- LLM management
    def _require_llm(self, llm: LLM | None) -> LLM:
        llm = llm or self.llm
        if llm is None:
            raise ValueError("This operation needs an LLM: AgentMemory(..., llm=AnthropicLLM())")
        return llm

    def add_messages(
        self,
        messages: Sequence[dict[str, Any]] | str,
        *,
        namespace: str | None = None,
        metadata: dict[str, Any] | None = None,
        source: str | None = None,
        infer: bool = True,
        keep_raw: bool = False,
        llm: LLM | None = None,
        candidates_per_fact: int = 5,
    ) -> list[dict[str, Any]]:
        """Learn from a conversation.

        With an LLM and ``infer=True``: extract facts, compare each with similar
        existing memories and apply ADD / UPDATE (supersede) / DELETE (invalidate) / NONE.
        Without an LLM (or ``infer=False``) the transcript is stored as an episodic memory.
        ``keep_raw=True`` stores the transcript as well. Returns the applied operations.
        """
        ns = self._ns(namespace)
        meta = dict(metadata or {})
        transcript = extraction.render_messages(messages)
        if not transcript:
            return []
        llm = llm or self.llm
        results: list[dict[str, Any]] = []
        if keep_raw or not infer or llm is None:
            ids = self.remember(
                transcript, kind=MemoryKind.EPISODIC, importance=0.2 if infer and llm else 0.4,
                metadata={**meta, "raw": True}, source=source, namespace=ns,
            )
            results += [{"action": "ADD", "id": i, "text": transcript, "raw": True} for i in ids]
        if not infer or llm is None:
            return results

        facts = extraction.extract_facts(llm, messages)
        if not facts:
            return results
        existing: dict[str, Memory] = {}
        fact_vecs = self.embedder.embed([f["text"] for f in facts])
        for vec in fact_vecs:
            for mem, _score, _emb in self.store.vector_search(
                vec, namespace=ns, k=candidates_per_fact, kinds=["semantic", "procedural", "episodic"]
            ):
                if not mem.metadata.get("raw"):
                    existing.setdefault(mem.id, mem)
        candidates = list(existing.values())[:40]
        ops = extraction.reconcile(llm, facts, candidates)

        for op in ops:
            fact = facts[op["fact"]]
            target = candidates[op["target"]] if op["target"] >= 0 else None
            entry: dict[str, Any] = {"action": op["action"], "fact": fact["text"]}
            if op["action"] == "ADD":
                ids = self.remember(
                    op["text"], kind=fact["kind"], importance=fact["importance"], metadata=meta,
                    source=source, namespace=ns, chunk=False,
                )
                entry.update(id=ids[0], text=op["text"])
            elif op["action"] == "UPDATE" and target is not None:
                if content_hash(op["text"]) == content_hash(target.text) or not self.store.get(target.id).active:
                    entry.update(action="NONE", id=target.id, text=target.text)
                else:
                    new_id = self.supersede(
                        target.id, op["text"], reason=fact["text"], kind=fact["kind"],
                        importance=max(target.importance, fact["importance"]),
                        metadata={**target.metadata, **meta}, source=source or target.source,
                    )
                    entry.update(id=new_id, text=op["text"], previous_id=target.id, previous_text=target.text)
            elif op["action"] == "DELETE" and target is not None:
                self.store.supersede(target.id, None, reason=fact["text"])
                entry.update(id=target.id, text=target.text)
            else:
                if target is not None:
                    self.store.touch([target.id])
                entry.update(action="NONE", id=target.id if target else None, text=target.text if target else None)
            results.append(entry)
        return results

    def reflect(
        self,
        *,
        namespace: str | None = None,
        since: Any = None,
        limit: int = 50,
        min_items: int = 5,
        max_insights: int = 5,
        llm: LLM | None = None,
    ) -> list[str]:
        """Consolidate recent episodic memories into semantic insights (linked to their sources).

        By default only episodes since the previous reflection are used.
        """
        llm = self._require_llm(llm)
        ns = self._ns(namespace)
        meta_key = f"last_reflection:{ns}"
        since_ts = to_timestamp(since)
        if since_ts is None and meta_key in (meta := self.store.meta()):
            since_ts = float(meta[meta_key])
        episodes = self.store.list(
            namespace=ns, kinds=["episodic"], since=since_ts, limit=limit, order="created_at DESC"
        )
        if len(episodes) < min_items:
            return []
        episodes.reverse()
        ids: list[str] = []
        for ins in extraction.reflect(llm, episodes, max_insights=max_insights):
            sources = [episodes[i].id for i in ins["sources"]]
            ids += self.remember(
                ins["text"], kind=MemoryKind.SEMANTIC, importance=ins["importance"],
                metadata={"reflection": True}, namespace=ns, derived_from=sources, chunk=False,
            )
        self.store.set_meta(**{meta_key: str(time.time())})
        return ids

    # ------------------------------------------------------------------ core
    def core_set(self, key: str, value: str, *, namespace: str | None = None) -> None:
        """Core memory: small always-in-context blocks (persona, user profile, project rules)."""
        if not key or not key.strip():
            raise ValueError("key must be non-empty")
        self.store.core_set(self._ns(namespace), key.strip(), value)

    def core_get(self, key: str, *, namespace: str | None = None) -> str | None:
        return self.store.core_get(self._ns(namespace), key)

    def core_delete(self, key: str, *, namespace: str | None = None) -> bool:
        return self.store.core_delete(self._ns(namespace), key)

    def core(self, *, namespace: Any = None) -> dict[str, str]:
        ns = self._ns(namespace)
        return self.store.core_all([ns] if isinstance(ns, str) else list(ns))

    # ------------------------------------------------------------------ read
    def get(self, memory_id: str) -> Memory | None:
        return self.store.get(memory_id)

    def history(self, memory_id: str | None = None, *, namespace: str | None = None, limit: int = 100):
        return self.store.history(memory_id, namespace=namespace, limit=limit)

    def links(self, memory_id: str) -> list[dict[str, str]]:
        return self.store.links(memory_id)

    def lineage(self, memory_id: str) -> list[Memory]:
        """All versions of a fact, newest first (follows ``supersedes`` links)."""
        chain, seen, cur = [], set(), memory_id
        while cur and cur not in seen:
            seen.add(cur)
            mem = self.store.get(cur)
            if mem is None:
                break
            chain.append(mem)
            prev = [l["dst"] for l in self.store.links(cur) if l["src"] == cur and l["relation"] == "supersedes"]
            cur = prev[0] if prev else None
        return chain

    def list(
        self, *, namespace: Any = None, kinds: Any = None, filters: dict[str, Any] | None = None,
        since: Any = None, until: Any = None, include_superseded: bool = False, limit: int = 50, offset: int = 0,
    ) -> list[Memory]:
        return self.store.list(
            namespace=self._ns(namespace), kinds=_kinds(kinds), filters=filters, since=to_timestamp(since),
            until=to_timestamp(until), include_superseded=include_superseded, limit=limit, offset=offset,
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        *,
        namespace: Any = None,
        kinds: Any = None,
        filters: dict[str, Any] | None = None,
        since: Any = None,
        until: Any = None,
        as_of: Any = None,
        include_superseded: bool = False,
        alpha: float = 0.7,
        recency_weight: float = 0.1,
        importance_weight: float = 0.1,
        half_life_days: float | None = 30.0,
        min_relevance: float = 0.0,
        rerank: bool | None = None,
        mmr: float | None = None,
        touch: bool = True,
    ) -> list[SearchResult]:
        """Hybrid search over one or several namespaces.

        ``score = relevance + recency_weight * recency + importance_weight * importance``,
        ``relevance = alpha * cosine + (1 - alpha) * bm25_norm`` (or the reranker score).

        * ``namespace``: a name or a list (e.g. ``["user", "project:x"]``).
        * ``since`` / ``until``: timestamp, datetime, ISO date or relative (``"7d"``).
        * ``as_of``: time travel — what was valid at that moment (includes later-superseded facts).
        * ``rerank``: use the configured reranker on the top candidates (default: if one is set).
        * ``mmr``: 0..1 lambda for Maximal Marginal Relevance diversification (e.g. 0.7).
        """
        if not query or not query.strip() or k <= 0:
            return []
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if mmr is not None and not 0.0 <= mmr <= 1.0:
            raise ValueError("mmr must be in [0, 1]")
        ns = self._ns(namespace)
        kinds_l = _kinds(kinds)
        now = time.time()
        tf = {
            "since": to_timestamp(since), "until": to_timestamp(until), "as_of": to_timestamp(as_of),
            "active": not include_superseded,
        }
        qvec = self._embed_query(query)
        use_rerank = self.reranker is not None if rerank is None else bool(rerank)
        if use_rerank and self.reranker is None:
            raise ValueError("rerank=True but no reranker configured")
        pool_size = max(k * 3, 20) if (use_rerank or mmr is not None) else k
        n = max(k * 4, 20, pool_size)

        cands: dict[str, dict[str, Any]] = {}
        if alpha > 0.0:
            for mem, s, emb in self.store.vector_search(qvec, namespace=ns, k=n, kinds=kinds_l, filters=filters, now=now, **tf):
                cands[mem.id] = {"m": mem, "v": max(0.0, s), "kw": 0.0, "e": emb}
        if alpha < 1.0:
            hits = self.store.keyword_search(query, namespace=ns, k=n, kinds=kinds_l, filters=filters, now=now, **tf)
            top = max((s for _, s, _ in hits), default=0.0)
            for mem, s, emb in hits:
                c = cands.get(mem.id)
                if c is None:
                    c = cands[mem.id] = {"m": mem, "v": max(0.0, float(emb @ qvec)), "kw": 0.0, "e": emb}
                c["kw"] = (s / top) if top > 0 else 0.0

        def boost(mem: Memory) -> tuple[float, float]:
            if half_life_days:
                last = max(mem.created_at, mem.last_accessed or 0.0)
                recency = 0.5 ** (max(0.0, now - last) / _DAY / half_life_days)
            else:
                recency = 0.0
            return recency, recency_weight * recency + importance_weight * mem.importance

        scored: list[tuple[SearchResult, np.ndarray]] = []
        for c in cands.values():
            relevance = alpha * c["v"] + (1.0 - alpha) * c["kw"]
            if relevance <= min_relevance:
                continue
            recency, extra = boost(c["m"])
            scored.append((SearchResult(c["m"], relevance + extra, relevance, c["v"], c["kw"], recency), c["e"]))
        scored.sort(key=lambda x: x[0].score, reverse=True)
        scored = scored[:pool_size]

        if use_rerank and scored:
            rr = self.reranker.rerank(query, [r.memory.text for r, _ in scored])
            for (res, _), s in zip(scored, rr):
                res.relevance = float(s)
                res.score = res.relevance + boost(res.memory)[1]
            scored.sort(key=lambda x: x[0].score, reverse=True)

        if mmr is not None and len(scored) > 1:
            results = _mmr(scored, k, mmr)
        else:
            results = [r for r, _ in scored[:k]]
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
        include_core: bool = True,
        core_header: str = "Core memory:",
        **recall_kwargs: Any,
    ) -> str:
        """Core blocks + recalled memories, formatted for an LLM prompt."""
        parts: list[str] = []
        used = 0
        if include_core:
            core = self.core(namespace=recall_kwargs.get("namespace"))
            if core:
                block = core_header + "\n" + "\n".join(f"- {key}: {val}" for key, val in core.items())
                parts.append(block)
                used += len(block) + 1
        lines: list[str] = []
        used += len(header)
        for r in self.recall(query, k=k, **recall_kwargs) if query and query.strip() else []:
            date = datetime.fromtimestamp(r.memory.created_at).strftime("%Y-%m-%d")
            line = f"- [{r.memory.kind} | {date}] {r.memory.text}"
            if used + 1 + len(line) > max_chars:
                break
            lines.append(line)
            used += 1 + len(line)
        if lines:
            parts.append(header + "\n" + "\n".join(lines))
        return "\n\n".join(parts)

    # ---------------------------------------------------------------- delete
    def forget(
        self,
        memory_id: str | Iterable[str] | None = None,
        *,
        namespace: str | None = None,
        kinds: Any = None,
        filters: dict[str, Any] | None = None,
        parent_id: str | None = None,
        since: Any = None,
        until: Any = None,
    ) -> int:
        """Hard-delete by id(s) or by filter. Returns rows deleted. See :meth:`supersede` for soft delete."""
        if memory_id is not None:
            return self.store.delete([memory_id] if isinstance(memory_id, str) else memory_id)
        if kinds is None and filters is None and parent_id is None and since is None and until is None:
            raise ValueError("Refusing to forget a whole namespace implicitly; use clear(namespace) instead")
        return self.store.delete_where(
            namespace=self._ns(namespace), kinds=_kinds(kinds), filters=filters, parent_id=parent_id,
            since=to_timestamp(since), until=to_timestamp(until),
        )

    def clear(self, namespace: str | None = None) -> int:
        """Delete every memory in a namespace (default: current)."""
        return self.store.delete_where(namespace=self._ns(namespace))

    def purge_expired(self) -> int:
        return self.store.purge_expired()

    def prune(
        self,
        *,
        namespace: str | None = None,
        max_items: int | None = None,
        superseded_days: float | None = 90.0,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Housekeeping: drop expired rows, old superseded versions, and (with ``max_items``)
        the lowest-retention memories above the cap. Memories with ``metadata.pinned`` or
        importance >= 0.9 are never pruned by the cap."""
        report: dict[str, Any] = {"expired": 0, "superseded": 0, "over_cap": []}
        if not dry_run:
            report["expired"] = self.store.purge_expired()
            if superseded_days is not None:
                report["superseded"] = self.store.purge_superseded(time.time() - superseded_days * _DAY)
        if max_items is not None:
            ns = self._ns(namespace)
            items = self.store.list(namespace=ns, limit=10**9)
            if len(items) > max_items:
                now = time.time()

                def retention(m: Memory) -> float:
                    last = max(m.created_at, m.last_accessed or 0.0)
                    recency = 0.5 ** ((now - last) / _DAY / 30.0)
                    return 0.5 * m.importance + 0.3 * recency + 0.2 * min(1.0, math.log1p(m.access_count) / 3)

                removable = [m for m in items if not m.metadata.get("pinned") and m.importance < 0.9]
                removable.sort(key=retention)
                victims = removable[: len(items) - max_items]
                report["over_cap"] = [m.id for m in victims]
                if not dry_run:
                    self.store.delete(report["over_cap"])
        return report

    def vacuum(self) -> None:
        self.store.vacuum()

    # -------------------------------------------------------- import/export
    def export_jsonl(self, path: str | Path, *, namespace: Any = None, include_embeddings: bool = False) -> int:
        """Back up memories + core blocks to JSON Lines. Returns number of memories written."""
        n = 0
        with open(path, "w", encoding="utf-8") as fh:
            meta = self.store.meta()
            fh.write(json.dumps({"type": "header", "embedder": meta.get("embedder"), "dim": int(meta.get("dim", 0)),
                                 "schema_version": meta.get("schema_version"), "exported_at": time.time()}) + "\n")
            for mem, emb in self.store.iter_rows(namespace):
                row = {"type": "memory", **mem.to_dict()}
                if include_embeddings:
                    row["embedding"] = [round(float(x), 6) for x in emb]
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                n += 1
            nss = [namespace] if isinstance(namespace, str) else (list(namespace) if namespace else self.store.namespaces())
            with self.store._lock:
                rows = self.store._conn.execute("SELECT namespace, key, value FROM core_blocks").fetchall()
            for ns, key, value in rows:
                if namespace is None or ns in nss:
                    fh.write(json.dumps({"type": "core", "namespace": ns, "key": key, "value": value}, ensure_ascii=False) + "\n")
        return n

    def import_jsonl(self, path: str | Path, *, namespace: str | None = None, batch_size: int = 64) -> int:
        """Restore from :meth:`export_jsonl`. Re-embeds unless the file carries matching vectors.
        Existing ids are skipped. ``namespace`` overrides the stored namespace."""
        header: dict[str, Any] = {}
        pending: list[Memory] = []
        imported = 0
        dim_ok = False

        def flush() -> int:
            if not pending:
                return 0
            need = [m for m in pending if not hasattr(m, "_emb")]
            vecs = self.embedder.embed([m.text for m in need]) if need else []
            for m, v in zip(need, vecs):
                m._emb = v  # type: ignore[attr-defined]
            with self.store.transaction():
                for m in pending:
                    self.store.add(m, m._emb, log=False)  # type: ignore[attr-defined]
                    self.store.log_event(m.id, m.namespace, "import")
            count = len(pending)
            pending.clear()
            return count

        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                typ = row.pop("type", "memory")
                if typ == "header":
                    header = row
                    dim_ok = header.get("embedder") == self.embedder.name and header.get("dim") == self.embedder.dim
                    continue
                if typ == "core":
                    self.store.core_set(namespace or row["namespace"], row["key"], row["value"])
                    continue
                emb = row.pop("embedding", None)
                if self.store.get(row["id"]) is not None:
                    continue
                fields = {k: v for k, v in row.items() if k in Memory.__dataclass_fields__}
                if namespace:
                    fields["namespace"] = namespace
                mem = Memory(**fields)
                if emb is not None and dim_ok:
                    mem._emb = np.asarray(emb, dtype=np.float32)  # type: ignore[attr-defined]
                pending.append(mem)
                if len(pending) >= batch_size:
                    imported += flush()
        imported += flush()
        return imported

    def reembed(self, new_embedder: Embedder, *, batch_size: int = 64) -> int:
        """Re-index every stored memory with another embedder (e.g. hashing -> sentence-transformers)."""
        pairs: list[tuple[str, np.ndarray]] = []
        buf: list[Memory] = []
        for mem, _ in self.store.iter_rows():
            buf.append(mem)
            if len(buf) >= batch_size:
                pairs += zip([m.id for m in buf], new_embedder.embed([m.text for m in buf]))
                buf = []
        if buf:
            pairs += zip([m.id for m in buf], new_embedder.embed([m.text for m in buf]))
        self.store.replace_embeddings(pairs, new_embedder.dim)
        self.store.set_meta(embedder=new_embedder.name, dim=str(new_embedder.dim))
        self.embedder = new_embedder
        self._qcache.clear()
        return len(pairs)

    # ----------------------------------------------------------------- stats
    def count(self, *, namespace: Any = None, kinds: Any = None) -> int:
        return self.store.count(namespace=self._ns(namespace), kinds=_kinds(kinds))

    def namespaces(self) -> list[str]:
        return self.store.namespaces()

    def stats(self) -> dict[str, Any]:
        return {
            "path": self.store.path,
            "llm": type(self.llm).__name__ if self.llm else None,
            "reranker": type(self.reranker).__name__ if self.reranker else None,
            **self.store.stats(),
        }


def _mmr(scored: list[tuple[SearchResult, np.ndarray]], k: int, lam: float) -> list[SearchResult]:
    """Greedy Maximal Marginal Relevance over (result, embedding) pairs."""
    max_score = max(r.score for r, _ in scored) or 1.0
    remaining = list(range(len(scored)))
    chosen: list[int] = []
    embs = np.stack([normalize(e) for _, e in scored])
    while remaining and len(chosen) < k:
        best, best_val = remaining[0], -math.inf
        for i in remaining:
            sim = float(np.max(embs[chosen] @ embs[i])) if chosen else 0.0
            val = lam * (scored[i][0].score / max_score) - (1 - lam) * sim
            if val > best_val:
                best, best_val = i, val
        chosen.append(best)
        remaining.remove(best)
    return [scored[i][0] for i in chosen]


class _ScopedMemory:
    """Thin proxy that injects a fixed namespace into every call."""

    _NS_METHODS = {
        "remember", "remember_many", "list", "recall", "build_context", "forget", "count", "add_messages",
        "reflect", "core_set", "core_get", "core_delete", "core", "prune", "export_jsonl", "import_jsonl",
    }

    def __init__(self, parent: AgentMemory, namespace: str):
        self._parent = parent
        self.namespace = namespace

    def clear(self) -> int:
        return self._parent.clear(self.namespace)

    def __getattr__(self, name: str):
        attr = getattr(self._parent, name)
        if name not in self._NS_METHODS:
            return attr

        def bound(*args, **kwargs):
            kwargs.setdefault("namespace", self.namespace)
            return attr(*args, **kwargs)

        return bound
