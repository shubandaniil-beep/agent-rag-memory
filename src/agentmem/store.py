"""SQLite storage: rows + float32 embedding BLOBs + FTS5 full-text index."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from .embeddings import normalize
from .types import Memory

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memories (
    rid           INTEGER PRIMARY KEY,
    id            TEXT NOT NULL UNIQUE,
    namespace     TEXT NOT NULL,
    kind          TEXT NOT NULL,
    text          TEXT NOT NULL,
    metadata      TEXT NOT NULL DEFAULT '{}',
    importance    REAL NOT NULL DEFAULT 0.5,
    created_at    REAL NOT NULL,
    last_accessed REAL,
    access_count  INTEGER NOT NULL DEFAULT 0,
    expires_at    REAL,
    source        TEXT,
    parent_id     TEXT,
    chunk_index   INTEGER NOT NULL DEFAULT 0,
    content_hash  TEXT NOT NULL,
    embedding     BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mem_ns_kind ON memories(namespace, kind);
CREATE INDEX IF NOT EXISTS idx_mem_hash    ON memories(namespace, content_hash);
CREATE INDEX IF NOT EXISTS idx_mem_parent  ON memories(parent_id);
CREATE INDEX IF NOT EXISTS idx_mem_expires ON memories(expires_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    text, tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.rid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    DELETE FROM memories_fts WHERE rowid = old.rid;
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text ON memories BEGIN
    UPDATE memories_fts SET text = new.text WHERE rowid = old.rid;
END;
"""

_COLS = (
    "rid, id, namespace, kind, text, metadata, importance, created_at, last_accessed, "
    "access_count, expires_at, source, parent_id, chunk_index, content_hash, embedding"
)
_KEY_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CACHE_SIZE = 8


class EmbedderMismatchError(ValueError):
    """The database was created with a different embedder or dimension."""


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).lower().encode()).hexdigest()


def build_fts_query(text: str, max_terms: int = 32) -> str:
    """Turn free text into a safe FTS5 OR-query with crude prefix stemming.

    Long alphabetic words get both an exact term and a truncated prefix term
    (``памяти`` -> ``"памяти" OR "памя"*``), so exact matches rank higher while
    other word forms still match. Tokens with digits (ids, codes) are never
    truncated.
    """
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        if term not in seen and len(terms) < max_terms:
            seen.add(term)
            terms.append(term)

    for tok in _WORD_RE.findall(text.lower()):
        if len(tok) < 2:
            continue
        if len(tok) < 4:
            add(f'"{tok}"')
        elif len(tok) >= 6 and tok.isalpha():
            add(f'"{tok}"')
            add(f'"{tok[: max(4, len(tok) - 2)]}"*')
        else:
            add(f'"{tok}"*')
    return " OR ".join(terms)


def _sql_val(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float, str)):
        return v
    raise TypeError(f"Unsupported filter value type: {type(v).__name__}")


class SQLiteStore:
    def __init__(self, path: str | Path, dim: int, embedder_name: str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._version = 0
        self._cache_version = 0
        self._cache: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._check_meta(dim, embedder_name)

    # ------------------------------------------------------------------ meta
    def _check_meta(self, dim: int, embedder_name: str) -> None:
        meta = dict(self._conn.execute("SELECT key, value FROM meta").fetchall())
        if not meta:
            with self._conn:
                self._conn.executemany(
                    "INSERT INTO meta(key, value) VALUES (?, ?)",
                    [("schema_version", SCHEMA_VERSION), ("embedder", embedder_name), ("dim", str(dim))],
                )
            return
        if meta.get("embedder") != embedder_name or int(meta.get("dim", -1)) != dim:
            raise EmbedderMismatchError(
                f"Database {self.path!r} was built with embedder={meta.get('embedder')!r} "
                f"dim={meta.get('dim')}, got embedder={embedder_name!r} dim={dim}. "
                "Use the same embedder or re-index into a new database."
            )

    def meta(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn.execute("SELECT key, value FROM meta").fetchall())

    # --------------------------------------------------------------- helpers
    def _bump(self) -> None:
        self._version += 1

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        return Memory(
            id=row["id"],
            namespace=row["namespace"],
            kind=row["kind"],
            text=row["text"],
            metadata=json.loads(row["metadata"]),
            importance=row["importance"],
            created_at=row["created_at"],
            last_accessed=row["last_accessed"],
            access_count=row["access_count"],
            expires_at=row["expires_at"],
            source=row["source"],
            parent_id=row["parent_id"],
            chunk_index=row["chunk_index"],
        )

    def _emb(self, blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    @staticmethod
    def _where(
        namespace: str | None,
        kinds: Sequence[str] | None,
        filters: dict[str, Any] | None,
        now: float | None,
        alias: str = "",
        parent_id: str | None = None,
    ) -> tuple[str, list[Any]]:
        p = f"{alias}." if alias else ""
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append(f"{p}namespace = ?")
            params.append(namespace)
        if kinds:
            clauses.append(f"{p}kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if parent_id is not None:
            clauses.append(f"{p}parent_id = ?")
            params.append(parent_id)
        if now is not None:
            clauses.append(f"({p}expires_at IS NULL OR {p}expires_at > ?)")
            params.append(now)
        for key, val in (filters or {}).items():
            if not _KEY_RE.match(key):
                raise ValueError(f"Invalid metadata filter key: {key!r}")
            path = f'$."{key}"'
            if isinstance(val, (list, tuple, set)):
                vals = [_sql_val(v) for v in val]
                if not vals:
                    clauses.append("0")
                    continue
                clauses.append(f"json_extract({p}metadata, ?) IN ({','.join('?' * len(vals))})")
                params.append(path)
                params.extend(vals)
            elif val is None:
                clauses.append(f"json_extract({p}metadata, ?) IS NULL")
                params.append(path)
            else:
                clauses.append(f"json_extract({p}metadata, ?) = ?")
                params.extend([path, _sql_val(val)])
        return (" AND ".join(clauses) or "1=1"), params

    # ----------------------------------------------------------------- write
    def add(self, mem: Memory, embedding: np.ndarray) -> None:
        emb = normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        if emb.shape[0] != self.dim:
            raise ValueError(f"Embedding dim {emb.shape[0]} != store dim {self.dim}")
        with self._lock, self._conn:
            self._conn.execute(
                f"INSERT INTO memories ({_COLS.replace('rid, ', '')}) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    mem.id,
                    mem.namespace,
                    mem.kind,
                    mem.text,
                    json.dumps(mem.metadata, ensure_ascii=False),
                    float(mem.importance),
                    float(mem.created_at),
                    mem.last_accessed,
                    int(mem.access_count),
                    mem.expires_at,
                    mem.source,
                    mem.parent_id,
                    int(mem.chunk_index),
                    content_hash(mem.text),
                    emb.tobytes(),
                ),
            )
            self._bump()

    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        embedding: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
        importance: float | None = None,
        expires_at: float | None | type(...) = ...,
    ) -> bool:
        sets: list[str] = []
        params: list[Any] = []
        if text is not None:
            if embedding is None:
                raise ValueError("Changing text requires a new embedding")
            sets += ["text = ?", "content_hash = ?"]
            params += [text, content_hash(text)]
        if embedding is not None:
            emb = normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
            if emb.shape[0] != self.dim:
                raise ValueError(f"Embedding dim {emb.shape[0]} != store dim {self.dim}")
            sets.append("embedding = ?")
            params.append(emb.tobytes())
        if metadata is not None:
            sets.append("metadata = ?")
            params.append(json.dumps(metadata, ensure_ascii=False))
        if importance is not None:
            sets.append("importance = ?")
            params.append(float(importance))
        if expires_at is not ...:
            sets.append("expires_at = ?")
            params.append(expires_at)
        if not sets:
            return False
        with self._lock, self._conn:
            cur = self._conn.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", (*params, memory_id))
            self._bump()
            return cur.rowcount > 0

    def touch(self, ids: Iterable[str], now: float | None = None) -> None:
        ids = list(ids)
        if not ids:
            return
        now = now or time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                "UPDATE memories SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                [(now, i) for i in ids],
            )
        # access stats do not affect vectors: no cache bump needed

    def delete(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        with self._lock, self._conn:
            cur = self._conn.executemany("DELETE FROM memories WHERE id = ?", [(i,) for i in ids])
            self._bump()
            return cur.rowcount

    def delete_where(
        self,
        *,
        namespace: str | None = None,
        kinds: Sequence[str] | None = None,
        filters: dict[str, Any] | None = None,
        parent_id: str | None = None,
    ) -> int:
        where, params = self._where(namespace, kinds, filters, None, parent_id=parent_id)
        with self._lock, self._conn:
            cur = self._conn.execute(f"DELETE FROM memories WHERE {where}", params)
            self._bump()
            return cur.rowcount

    def purge_expired(self, now: float | None = None) -> int:
        now = now or time.time()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,)
            )
            self._bump()
            return cur.rowcount

    # ------------------------------------------------------------------ read
    def get(self, memory_id: str) -> Memory | None:
        with self._lock:
            row = self._conn.execute(f"SELECT {_COLS} FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def get_embedding(self, memory_id: str) -> np.ndarray | None:
        with self._lock:
            row = self._conn.execute("SELECT embedding FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._emb(row[0]).copy() if row else None

    def find_by_hash(self, namespace: str, h: str, kind: str | None = None) -> Memory | None:
        where, params = self._where(namespace, [kind] if kind else None, None, time.time())
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_COLS} FROM memories WHERE {where} AND content_hash = ? LIMIT 1", (*params, h)
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def list(
        self,
        *,
        namespace: str | None = None,
        kinds: Sequence[str] | None = None,
        filters: dict[str, Any] | None = None,
        parent_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        include_expired: bool = False,
    ) -> list[Memory]:
        now = None if include_expired else time.time()
        where, params = self._where(namespace, kinds, filters, now, parent_id=parent_id)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLS} FROM memories WHERE {where} "
                "ORDER BY created_at DESC, chunk_index ASC LIMIT ? OFFSET ?",
                (*params, int(limit), int(offset)),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def count(self, *, namespace: str | None = None, kinds: Sequence[str] | None = None) -> int:
        where, params = self._where(namespace, kinds, None, time.time())
        with self._lock:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM memories WHERE {where}", params).fetchone()[0])

    def stats(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT namespace, kind, COUNT(*) FROM memories GROUP BY namespace, kind ORDER BY namespace, kind"
            ).fetchall()
            total = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        by_ns: dict[str, dict[str, int]] = {}
        for ns, kind, n in rows:
            by_ns.setdefault(ns, {})[kind] = n
        return {"total": total, "namespaces": by_ns, **{k: v for k, v in self.meta().items()}}

    # ---------------------------------------------------------------- search
    def keyword_search(
        self,
        query: str,
        *,
        namespace: str | None,
        k: int,
        kinds: Sequence[str] | None = None,
        filters: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> list[tuple[Memory, float, np.ndarray]]:
        fts_q = build_fts_query(query)
        if not fts_q:
            return []
        where, params = self._where(namespace, kinds, filters, now or time.time(), alias="m")
        sql = (
            f"SELECT {', '.join('m.' + c.strip() for c in _COLS.split(','))}, "
            "-bm25(memories_fts) AS kscore "
            "FROM memories_fts JOIN memories m ON m.rid = memories_fts.rowid "
            f"WHERE memories_fts MATCH ? AND {where} "
            "ORDER BY bm25(memories_fts) LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, (fts_q, *params, int(k))).fetchall()
        return [(self._row_to_memory(r), float(r["kscore"]), self._emb(r["embedding"])) for r in rows]

    def _matrix(
        self, namespace: str | None, kinds: Sequence[str] | None, filters: dict[str, Any] | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        where, params = self._where(namespace, kinds, filters, None)
        key = (where, tuple(params))
        with self._lock:
            if self._cache_version != self._version:
                self._cache.clear()
                self._cache_version = self._version
            entry = self._cache.get(key)
            if entry is not None:
                return entry
            rows = self._conn.execute(
                f"SELECT rid, expires_at, embedding FROM memories WHERE {where}", params
            ).fetchall()
            rids = np.fromiter((r[0] for r in rows), dtype=np.int64, count=len(rows))
            expires = np.fromiter(
                (r[1] if r[1] is not None else np.inf for r in rows), dtype=np.float64, count=len(rows)
            )
            if rows:
                mat = np.frombuffer(b"".join(r[2] for r in rows), dtype=np.float32).reshape(len(rows), self.dim)
            else:
                mat = np.zeros((0, self.dim), dtype=np.float32)
            if len(self._cache) >= _CACHE_SIZE:
                self._cache.pop(next(iter(self._cache)))
            entry = (rids, expires, mat)
            self._cache[key] = entry
            return entry

    def vector_search(
        self,
        query_vec: np.ndarray,
        *,
        namespace: str | None,
        k: int,
        kinds: Sequence[str] | None = None,
        filters: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> list[tuple[Memory, float]]:
        now = now or time.time()
        rids, expires, mat = self._matrix(namespace, kinds, filters)
        if len(rids) == 0 or k <= 0:
            return []
        q = normalize(np.asarray(query_vec, dtype=np.float32).reshape(-1))
        scores = mat @ q
        scores = np.where(expires > now, scores, -np.inf)
        n = min(k, int(np.isfinite(scores).sum()))
        if n <= 0:
            return []
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        top_rids = [int(rids[i]) for i in top]
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLS} FROM memories WHERE rid IN ({','.join('?' * len(top_rids))})", top_rids
            ).fetchall()
        by_rid = {r["rid"]: self._row_to_memory(r) for r in rows}
        return [(by_rid[rid], float(scores[i])) for rid, i in zip(top_rids, top) if rid in by_rid]

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        with self._lock:
            self._conn.close()
