"""SQLite storage: rows + float32 embedding BLOBs + FTS5 index + history/core/links.

Schema is versioned; ``_MIGRATIONS`` upgrades older databases in place, so a
database created by an older agentmem keeps working after an upgrade.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .embeddings import normalize
from .types import Memory

_BASE_SCHEMA = """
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

# version -> SQL that upgrades from version-1 to version
_MIGRATIONS: dict[int, str] = {
    2: """
    ALTER TABLE memories ADD COLUMN updated_at REAL;
    ALTER TABLE memories ADD COLUMN superseded_by TEXT;
    ALTER TABLE memories ADD COLUMN superseded_at REAL;
    CREATE INDEX IF NOT EXISTS idx_mem_active  ON memories(namespace, superseded_at);
    CREATE INDEX IF NOT EXISTS idx_mem_created ON memories(namespace, created_at);

    CREATE TABLE IF NOT EXISTS history (
        id        INTEGER PRIMARY KEY,
        memory_id TEXT NOT NULL,
        namespace TEXT,
        event     TEXT NOT NULL,
        old_text  TEXT,
        new_text  TEXT,
        details   TEXT,
        at        REAL NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_hist_mem ON history(memory_id);

    CREATE TABLE IF NOT EXISTS core_blocks (
        namespace  TEXT NOT NULL,
        key        TEXT NOT NULL,
        value      TEXT NOT NULL,
        updated_at REAL NOT NULL,
        PRIMARY KEY (namespace, key)
    );

    CREATE TABLE IF NOT EXISTS links (
        src        TEXT NOT NULL,
        dst        TEXT NOT NULL,
        relation   TEXT NOT NULL,
        created_at REAL NOT NULL,
        PRIMARY KEY (src, dst, relation)
    );
    CREATE INDEX IF NOT EXISTS idx_links_dst ON links(dst);
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_vocab USING fts5vocab(memories_fts, 'row');
    CREATE TRIGGER IF NOT EXISTS memories_ad_links AFTER DELETE ON memories BEGIN
        DELETE FROM links WHERE src = old.id OR dst = old.id;
    END;
    """,
}
SCHEMA_VERSION = max(_MIGRATIONS)

_COL_LIST = [
    "rid", "id", "namespace", "kind", "text", "metadata", "importance", "created_at",
    "last_accessed", "access_count", "expires_at", "source", "parent_id", "chunk_index",
    "content_hash", "embedding", "updated_at", "superseded_by", "superseded_at",
]
_COLS = ", ".join(_COL_LIST)
_INSERT_COLS = [c for c in _COL_LIST if c != "rid"]
_KEY_RE = re.compile(r"^[A-Za-z0-9_\-.]+$")
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_OPS = {"$eq": "=", "$ne": "!=", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}


class EmbedderMismatchError(ValueError):
    """The database was created with a different embedder or dimension."""


def content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).lower().encode()).hexdigest()


def fts_terms(text: str, max_terms: int = 32) -> list[tuple[str, str, bool]]:
    """Tokens of a query as ``(fts_term, token, is_prefix)``.

    Long alphabetic words get both an exact term and a truncated prefix term
    (``памяти`` -> ``"памяти" OR "памя"*``), so exact matches rank higher while
    other word forms still match. Tokens with digits (ids, codes) are never
    truncated. Every term is a quoted phrase, so user input cannot inject FTS syntax.
    """
    terms: list[tuple[str, str, bool]] = []
    seen: set[str] = set()

    def add(tok: str, prefix: bool) -> None:
        term = f'"{tok}"*' if prefix else f'"{tok}"'
        if term not in seen and len(terms) < max_terms:
            seen.add(term)
            terms.append((term, tok, prefix))

    for tok in _WORD_RE.findall(text.lower()):
        if len(tok) < 2:
            continue
        if len(tok) < 4:
            add(tok, False)
        elif len(tok) >= 6 and tok.isalpha():
            add(tok, False)
            add(tok[: max(4, len(tok) - 2)], True)
        else:
            add(tok, True)
    return terms


def build_fts_query(text: str, max_terms: int = 32) -> str:
    """Safe FTS5 OR-query for free text (see :func:`fts_terms`)."""
    return " OR ".join(t for t, _, _ in fts_terms(text, max_terms))


def _sql_val(v: Any) -> Any:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float, str)):
        return v
    raise TypeError(f"Unsupported filter value type: {type(v).__name__}")


def _as_list(x: str | Sequence[str] | None) -> list[str] | None:
    if x is None:
        return None
    if isinstance(x, str):
        return [x]
    return list(x) or None


class SQLiteStore:
    def __init__(self, path: str | Path, dim: int, embedder_name: str):
        self.path = str(Path(path).expanduser()) if str(path) != ":memory:" else ":memory:"
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30.0)
        self._conn.row_factory = sqlite3.Row
        self._depth = 0  # nesting level of transaction()
        self._index: _VectorIndex | None = None  # in-memory vector index, built lazily
        self._index_dv = -1  # PRAGMA data_version the index was built at
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_BASE_SCHEMA)
            self._migrate()
            self._check_meta(dim, embedder_name)

    # ------------------------------------------------------------ schema/meta
    def _migrate(self) -> None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        current = int(row[0]) if row else 1
        for version in sorted(v for v in _MIGRATIONS if v > current):
            with self._conn:
                for stmt in _split_sql(_MIGRATIONS[version]):
                    self._conn.execute(stmt)
                self._conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (str(version),),
                )

    def _check_meta(self, dim: int, embedder_name: str) -> None:
        meta = self.meta()
        if "embedder" not in meta:
            self.set_meta(embedder=embedder_name, dim=str(dim))
            return
        if meta.get("embedder") != embedder_name or int(meta.get("dim", -1)) != dim:
            raise EmbedderMismatchError(
                f"Database {self.path!r} was built with embedder={meta.get('embedder')!r} "
                f"dim={meta.get('dim')}, got embedder={embedder_name!r} dim={dim}. "
                "Open it with the original embedder and call reembed(new_embedder) to migrate."
            )

    def meta(self) -> dict[str, str]:
        with self._lock:
            return dict(self._conn.execute("SELECT key, value FROM meta").fetchall())

    def set_meta(self, **values: str) -> None:
        with self._tx():
            self._conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                list(values.items()),
            )

    # --------------------------------------------------------------- helpers
    def _bump(self) -> None:
        """Drop the vector index; it is rebuilt on the next search."""
        self._index = None

    @contextmanager
    def _tx(self) -> Iterator[None]:
        """Re-entrant transaction: only the outermost block commits."""
        with self._lock:
            self._depth += 1
            try:
                yield
            except BaseException:
                self._depth -= 1
                if self._depth == 0:
                    self._conn.rollback()
                    self._index = None  # may hold rows that were rolled back
                raise
            self._depth -= 1
            if self._depth == 0:
                self._conn.commit()

    def transaction(self):
        """Group many writes into one commit (much faster for bulk loads)."""
        return self._tx()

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
            updated_at=row["updated_at"],
            superseded_by=row["superseded_by"],
            superseded_at=row["superseded_at"],
        )

    @staticmethod
    def _emb(blob: bytes) -> np.ndarray:
        return np.frombuffer(blob, dtype=np.float32)

    @staticmethod
    def _filter_clause(p: str, key: str, val: Any) -> tuple[list[str], list[Any]]:
        if not _KEY_RE.match(key):
            raise ValueError(f"Invalid metadata filter key: {key!r}")
        path = "$." + ".".join(f'"{part}"' for part in key.split("."))
        col = f"json_extract({p}metadata, ?)"
        if isinstance(val, dict):
            clauses: list[str] = []
            params: list[Any] = []
            for op, arg in val.items():
                if op in _OPS:
                    clauses.append(f"{col} {_OPS[op]} ?")
                    params += [path, _sql_val(arg)]
                elif op in ("$in", "$nin"):
                    vals = [_sql_val(v) for v in arg]
                    if not vals:
                        clauses.append("0" if op == "$in" else "1")
                        continue
                    neg = "NOT " if op == "$nin" else ""
                    clauses.append(f"{col} {neg}IN ({','.join('?' * len(vals))})")
                    params += [path, *vals]
                elif op == "$exists":
                    clauses.append(f"json_type({p}metadata, ?) IS {'NOT ' if arg else ''}NULL")
                    params.append(path)
                elif op == "$contains":
                    clauses.append(f"EXISTS (SELECT 1 FROM json_each({p}metadata, ?) WHERE value = ?)")
                    params += [path, _sql_val(arg)]
                else:
                    raise ValueError(f"Unknown filter operator: {op!r}")
            return clauses, params
        if isinstance(val, (list, tuple, set)):
            return SQLiteStore._filter_clause(p, key, {"$in": list(val)})
        if val is None:
            return [f"{col} IS NULL"], [path]
        return [f"{col} = ?"], [path, _sql_val(val)]

    @classmethod
    def _where(
        cls,
        namespace: str | Sequence[str] | None,
        kinds: Sequence[str] | None,
        filters: dict[str, Any] | None,
        now: float | None,
        alias: str = "",
        parent_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        active: bool = True,
        as_of: float | None = None,
    ) -> tuple[str, list[Any]]:
        """Build a WHERE clause.

        ``active``: hide superseded/invalidated memories. ``as_of``: instead show
        what was valid at that timestamp (created before it, superseded after it).
        """
        p = f"{alias}." if alias else ""
        clauses: list[str] = []
        params: list[Any] = []
        nss = _as_list(namespace)
        if nss:
            clauses.append(f"{p}namespace IN ({','.join('?' * len(nss))})")
            params.extend(nss)
        if kinds:
            clauses.append(f"{p}kind IN ({','.join('?' * len(kinds))})")
            params.extend(kinds)
        if parent_id is not None:
            clauses.append(f"{p}parent_id = ?")
            params.append(parent_id)
        if now is not None:
            clauses.append(f"({p}expires_at IS NULL OR {p}expires_at > ?)")
            params.append(now)
        if since is not None:
            clauses.append(f"{p}created_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append(f"{p}created_at < ?")
            params.append(until)
        if as_of is not None:
            clauses.append(f"{p}created_at <= ? AND ({p}superseded_at IS NULL OR {p}superseded_at > ?)")
            params += [as_of, as_of]
        elif active:
            clauses.append(f"{p}superseded_at IS NULL")
        for key, val in (filters or {}).items():
            c, prm = cls._filter_clause(p, key, val)
            clauses.extend(c)
            params.extend(prm)
        return (" AND ".join(clauses) or "1=1"), params

    def _db_version(self) -> int:
        # Changes whenever *another* connection commits (multi-process safety).
        return int(self._conn.execute("PRAGMA data_version").fetchone()[0])

    # ----------------------------------------------------------------- write
    def add(self, mem: Memory, embedding: np.ndarray, *, log: bool = True) -> None:
        emb = self._prep(embedding)
        values = {
            "id": mem.id,
            "namespace": mem.namespace,
            "kind": mem.kind,
            "text": mem.text,
            "metadata": json.dumps(mem.metadata, ensure_ascii=False),
            "importance": float(mem.importance),
            "created_at": float(mem.created_at),
            "last_accessed": mem.last_accessed,
            "access_count": int(mem.access_count),
            "expires_at": mem.expires_at,
            "source": mem.source,
            "parent_id": mem.parent_id,
            "chunk_index": int(mem.chunk_index),
            "content_hash": content_hash(mem.text),
            "embedding": emb.tobytes(),
            "updated_at": mem.updated_at,
            "superseded_by": mem.superseded_by,
            "superseded_at": mem.superseded_at,
        }
        with self._tx():
            cur = self._conn.execute(
                f"INSERT INTO memories ({', '.join(_INSERT_COLS)}) VALUES ({', '.join('?' * len(_INSERT_COLS))})",
                [values[c] for c in _INSERT_COLS],
            )
            if log:
                self._log(mem.id, mem.namespace, "add", None, mem.text)
            if self._index is not None:
                self._index.append(cur.lastrowid, mem, emb)

    def _prep(self, embedding: np.ndarray) -> np.ndarray:
        emb = normalize(np.asarray(embedding, dtype=np.float32).reshape(-1))
        if emb.shape[0] != self.dim:
            raise ValueError(f"Embedding dim {emb.shape[0]} != store dim {self.dim}")
        return emb

    def update(
        self,
        memory_id: str,
        *,
        text: str | None = None,
        embedding: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
        importance: float | None = None,
        expires_at: Any = ...,
        event: str | None = "update",
    ) -> bool:
        sets: list[str] = []
        params: list[Any] = []
        if text is not None:
            if embedding is None:
                raise ValueError("Changing text requires a new embedding")
            sets += ["text = ?", "content_hash = ?"]
            params += [text, content_hash(text)]
        if embedding is not None:
            sets.append("embedding = ?")
            params.append(self._prep(embedding).tobytes())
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
        sets.append("updated_at = ?")
        params.append(time.time())
        with self._tx():
            old = self._conn.execute("SELECT namespace, text FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if old is None:
                return False
            self._conn.execute(f"UPDATE memories SET {', '.join(sets)} WHERE id = ?", (*params, memory_id))
            if event:
                details = {k: v for k, v in (("metadata", metadata), ("importance", importance)) if v is not None}
                self._log(memory_id, old["namespace"], event, old["text"], text, details or None)
            if embedding is not None or expires_at is not ...:
                self._bump()
            return True

    def supersede(self, old_id: str, new_id: str | None, *, reason: str = "") -> bool:
        """Mark a memory as no longer valid. ``new_id`` points at its replacement (or None)."""
        now = time.time()
        with self._tx():
            old = self._conn.execute(
                "SELECT namespace, text FROM memories WHERE id = ? AND superseded_at IS NULL", (old_id,)
            ).fetchone()
            if old is None:
                return False
            self._conn.execute(
                "UPDATE memories SET superseded_by = ?, superseded_at = ?, updated_at = ? WHERE id = ?",
                (new_id, now, now, old_id),
            )
            if new_id:
                self._add_link(new_id, old_id, "supersedes", now)
            self._log(
                old_id, old["namespace"], "supersede" if new_id else "invalidate", old["text"], None,
                {"by": new_id, "reason": reason} if reason or new_id else None,
            )
            self._bump()
            return True

    def touch(self, ids: Iterable[str], now: float | None = None) -> None:
        ids = list(ids)
        if not ids:
            return
        now = now or time.time()
        with self._tx():
            self._conn.executemany(
                "UPDATE memories SET last_accessed = ?, access_count = access_count + 1 WHERE id = ?",
                [(now, i) for i in ids],
            )

    def delete(self, ids: Iterable[str]) -> int:
        ids = list(ids)
        if not ids:
            return 0
        with self._tx():
            n = 0
            for i in ids:
                row = self._conn.execute("SELECT namespace, text FROM memories WHERE id = ?", (i,)).fetchone()
                if row is None:
                    continue
                self._conn.execute("DELETE FROM memories WHERE id = ?", (i,))
                self._log(i, row["namespace"], "delete", row["text"], None)
                n += 1
            self._bump()
            return n

    def delete_where(self, **where: Any) -> int:
        clause, params = self._where(
            where.get("namespace"), where.get("kinds"), where.get("filters"), None,
            parent_id=where.get("parent_id"), since=where.get("since"), until=where.get("until"), active=False,
        )
        with self._tx():
            cur = self._conn.execute(f"DELETE FROM memories WHERE {clause}", params)
            self._bump()
            return cur.rowcount

    def purge_expired(self, now: float | None = None) -> int:
        now = now or time.time()
        with self._tx():
            cur = self._conn.execute("DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
            self._bump()
            return cur.rowcount

    def purge_superseded(self, older_than: float) -> int:
        with self._tx():
            cur = self._conn.execute(
                "DELETE FROM memories WHERE superseded_at IS NOT NULL AND superseded_at <= ?", (older_than,)
            )
            self._bump()
            return cur.rowcount

    # --------------------------------------------------------------- history
    def _log(
        self, memory_id: str, namespace: str | None, event: str, old: str | None, new: str | None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO history(memory_id, namespace, event, old_text, new_text, details, at) VALUES (?,?,?,?,?,?,?)",
            (memory_id, namespace, event, old, new, json.dumps(details, ensure_ascii=False) if details else None,
             time.time()),
        )

    def log_event(self, memory_id: str, namespace: str | None, event: str, details: dict[str, Any] | None = None):
        with self._tx():
            self._log(memory_id, namespace, event, None, None, details)

    def history(self, memory_id: str | None = None, *, namespace: str | None = None, limit: int = 100):
        clauses, params = [], []
        if memory_id:
            clauses.append("memory_id = ?")
            params.append(memory_id)
        if namespace:
            clauses.append("namespace = ?")
            params.append(namespace)
        where = " AND ".join(clauses) or "1=1"
        with self._lock:
            rows = self._conn.execute(
                f"SELECT memory_id, namespace, event, old_text, new_text, details, at FROM history "
                f"WHERE {where} ORDER BY id DESC LIMIT ?",
                (*params, int(limit)),
            ).fetchall()
        return [
            {**dict(r), "details": json.loads(r["details"]) if r["details"] else None} for r in rows
        ]

    # ------------------------------------------------------------------ core
    def core_set(self, namespace: str, key: str, value: str) -> None:
        with self._tx():
            self._conn.execute(
                "INSERT INTO core_blocks(namespace, key, value, updated_at) VALUES (?,?,?,?) "
                "ON CONFLICT(namespace, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (namespace, key, value, time.time()),
            )

    def core_get(self, namespace: str, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM core_blocks WHERE namespace = ? AND key = ?", (namespace, key)
            ).fetchone()
        return row[0] if row else None

    def core_all(self, namespaces: Sequence[str]) -> dict[str, str]:
        if not namespaces:
            return {}
        with self._lock:
            rows = self._conn.execute(
                f"SELECT namespace, key, value FROM core_blocks WHERE namespace IN ({','.join('?' * len(namespaces))}) "
                "ORDER BY key",
                list(namespaces),
            ).fetchall()
        # later namespaces in the list override earlier ones for the same key
        order = {ns: i for i, ns in enumerate(namespaces)}
        out: dict[str, tuple[int, str]] = {}
        for ns, key, value in rows:
            if key not in out or order[ns] >= out[key][0]:
                out[key] = (order[ns], value)
        return {k: v for k, (_, v) in sorted(out.items())}

    def core_delete(self, namespace: str, key: str) -> bool:
        with self._tx():
            return self._conn.execute(
                "DELETE FROM core_blocks WHERE namespace = ? AND key = ?", (namespace, key)
            ).rowcount > 0

    # ----------------------------------------------------------------- links
    def _add_link(self, src: str, dst: str, relation: str, now: float) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO links(src, dst, relation, created_at) VALUES (?,?,?,?)", (src, dst, relation, now)
        )

    def add_links(self, src: str, dsts: Iterable[str], relation: str) -> None:
        now = time.time()
        with self._tx():
            for d in dsts:
                self._add_link(src, d, relation, now)

    def links(self, memory_id: str) -> list[dict[str, str]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT src, dst, relation FROM links WHERE src = ? OR dst = ? ORDER BY created_at",
                (memory_id, memory_id),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ read
    def get(self, memory_id: str) -> Memory | None:
        with self._lock:
            row = self._conn.execute(f"SELECT {_COLS} FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def get_many(self, ids: Sequence[str]) -> dict[str, Memory]:
        if not ids:
            return {}
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLS} FROM memories WHERE id IN ({','.join('?' * len(ids))})", list(ids)
            ).fetchall()
        return {r["id"]: self._row_to_memory(r) for r in rows}

    def find_by_hash(self, namespace: str, h: str, kind: str | None = None) -> Memory | None:
        where, params = self._where(namespace, [kind] if kind else None, None, time.time())
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_COLS} FROM memories INDEXED BY idx_mem_hash WHERE content_hash = ? AND {where} LIMIT 1",
                (h, *params),
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def list(
        self,
        *,
        namespace: str | Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        filters: dict[str, Any] | None = None,
        parent_id: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 50,
        offset: int = 0,
        include_expired: bool = False,
        include_superseded: bool = False,
        order: str = "created_at DESC",
    ) -> list[Memory]:
        if order not in {"created_at DESC", "created_at ASC", "importance DESC", "last_accessed DESC"}:
            raise ValueError(f"Unsupported order: {order!r}")
        now = None if include_expired else time.time()
        where, params = self._where(
            namespace, kinds, filters, now, parent_id=parent_id, since=since, until=until,
            active=not include_superseded,
        )
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLS} FROM memories WHERE {where} ORDER BY {order}, chunk_index ASC LIMIT ? OFFSET ?",
                (*params, int(limit), int(offset)),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def iter_rows(self, namespace: str | Sequence[str] | None = None, batch: int = 500) -> Iterator[tuple[Memory, np.ndarray]]:
        """Iterate every row (including superseded/expired) with its embedding."""
        where, params = self._where(namespace, None, None, None, active=False)
        last = 0
        while True:
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT {_COLS} FROM memories WHERE {where} AND rid > ? ORDER BY rid LIMIT ?",
                    (*params, last, batch),
                ).fetchall()
            if not rows:
                return
            for r in rows:
                yield self._row_to_memory(r), self._emb(r["embedding"]).copy()
            last = rows[-1]["rid"]

    def replace_embeddings(self, pairs: Sequence[tuple[str, np.ndarray]], new_dim: int) -> None:
        """Overwrite stored vectors (used by re-embedding). Caller updates meta afterwards."""
        self.dim = new_dim
        self._index = None
        with self._tx():
            self._conn.executemany(
                "UPDATE memories SET embedding = ? WHERE id = ?",
                [(normalize(np.asarray(v, np.float32).reshape(-1)).tobytes(), i) for i, v in pairs],
            )
            self._bump()

    def count(self, *, namespace: str | Sequence[str] | None = None, kinds: Sequence[str] | None = None) -> int:
        where, params = self._where(namespace, kinds, None, time.time())
        with self._lock:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM memories WHERE {where}", params).fetchone()[0])

    def namespaces(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT DISTINCT namespace FROM memories ORDER BY 1")]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT namespace, kind, COUNT(*) FROM memories WHERE superseded_at IS NULL "
                "GROUP BY namespace, kind ORDER BY namespace, kind"
            ).fetchall()
            total = self._conn.execute("SELECT COUNT(*) FROM memories WHERE superseded_at IS NULL").fetchone()[0]
            superseded = self._conn.execute(
                "SELECT COUNT(*) FROM memories WHERE superseded_at IS NOT NULL"
            ).fetchone()[0]
            core = self._conn.execute("SELECT COUNT(*) FROM core_blocks").fetchone()[0]
        by_ns: dict[str, dict[str, int]] = {}
        for ns, kind, n in rows:
            by_ns.setdefault(ns, {})[kind] = n
        size = Path(self.path).stat().st_size if self.path != ":memory:" and Path(self.path).exists() else 0
        return {
            "total": total, "superseded": superseded, "core_blocks": core, "namespaces": by_ns,
            "db_bytes": size, **self.meta(),
        }

    # ---------------------------------------------------------------- search
    def keyword_search(
        self, query: str, *, namespace: str | Sequence[str] | None, k: int,
        kinds: Sequence[str] | None = None, filters: dict[str, Any] | None = None, now: float | None = None,
        **time_filters: Any,
    ) -> list[tuple[Memory, float, np.ndarray]]:
        fts_q = self._selective_query(fts_terms(query))
        if not fts_q:
            return []
        where, params = self._where(namespace, kinds, filters, now or time.time(), alias="m", **time_filters)
        cols = ", ".join("m." + c for c in _COL_LIST)
        # Stage 1: FTS5's optimized top-N by rank, then apply filters. Cheap even when
        # query terms are frequent. Stage 2 (exact) only if filters removed too many.
        pre = max(int(k) * 20, 500)
        fast = (
            f"SELECT {cols}, f.kscore FROM (SELECT rowid, -rank AS kscore FROM memories_fts "
            "WHERE memories_fts MATCH ? ORDER BY rank LIMIT ?) f "
            f"JOIN memories m ON m.rid = f.rowid WHERE {where} ORDER BY f.kscore DESC LIMIT ?"
        )
        exact = (
            f"SELECT {cols}, -bm25(memories_fts) AS kscore "
            "FROM memories_fts JOIN memories m ON m.rid = memories_fts.rowid "
            f"WHERE memories_fts MATCH ? AND {where} ORDER BY bm25(memories_fts) LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(fast, (fts_q, pre, *params, int(k))).fetchall()
            if len(rows) < k:
                total = self._conn.execute(
                    "SELECT COUNT(*) FROM (SELECT 1 FROM memories_fts WHERE memories_fts MATCH ? LIMIT ?)",
                    (fts_q, pre + 1),
                ).fetchone()[0]
                if total > pre:
                    rows = self._conn.execute(exact, (fts_q, *params, int(k))).fetchall()
        return [(self._row_to_memory(r), float(r["kscore"]), self._emb(r["embedding"])) for r in rows]

    def _selective_query(self, terms: list[tuple[str, str, bool]], max_df: float = 0.2) -> str:
        """Drop very common terms (document frequency > ``max_df``): they barely change
        BM25 ranking but force FTS5 to score almost every row. Keeps at least two terms."""
        if len(terms) <= 2:
            return " OR ".join(t for t, _, _ in terms)
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            if total < 2000:
                return " OR ".join(t for t, _, _ in terms)
            dfs = []
            for term, tok, prefix in terms:
                if prefix:
                    row = self._conn.execute(
                        "SELECT COALESCE(SUM(doc), 0) FROM memories_fts_vocab WHERE term >= ? AND term < ?",
                        (tok, tok + "\U0010ffff"),
                    ).fetchone()
                else:
                    row = self._conn.execute("SELECT doc FROM memories_fts_vocab WHERE term = ?", (tok,)).fetchone()
                dfs.append((row[0] if row else 0) / total)
        keep = [t for (t, _, _), df in zip(terms, dfs) if df <= max_df]
        if len(keep) < 2:
            ranked = sorted(zip(dfs, range(len(terms))))
            keep = [terms[i][0] for _, i in ranked[:2]]
        return " OR ".join(keep)

    def _get_index(self) -> "_VectorIndex":
        """In-memory index of every row. Appended to on local inserts; rebuilt after
        other local changes or when another connection/process committed."""
        with self._lock:
            dv = self._db_version()
            if self._index is None or dv != self._index_dv:
                rows = self._conn.execute(
                    "SELECT rid, namespace, kind, expires_at, created_at, superseded_at, embedding FROM memories"
                ).fetchall()
                self._index = _VectorIndex.from_rows(rows, self.dim)
                self._index_dv = dv
            return self._index

    def vector_search(
        self, query_vec: np.ndarray, *, namespace: str | Sequence[str] | None, k: int,
        kinds: Sequence[str] | None = None, filters: dict[str, Any] | None = None, now: float | None = None,
        since: float | None = None, until: float | None = None, active: bool = True, as_of: float | None = None,
    ) -> list[tuple[Memory, float, np.ndarray]]:
        if k <= 0:
            return []
        now = now or time.time()
        with self._lock:
            idx = self._get_index()
            rids, mat = idx.view()
            if len(rids) == 0:
                return []
            mask = idx.mask(namespace, kinds, now=now, since=since, until=until, active=active, as_of=as_of)
            if filters:
                where, params = self._where(None, None, filters, None, active=False)
                allowed = np.fromiter(
                    (r[0] for r in self._conn.execute(f"SELECT rid FROM memories WHERE {where}", params)), dtype=np.int64
                )
                mask &= np.isin(rids, allowed)
        q = normalize(np.asarray(query_vec, dtype=np.float32).reshape(-1))
        scores = np.where(mask, mat @ q, -np.inf)
        n = min(k, int(np.count_nonzero(mask)))
        if n <= 0:
            return []
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top])]
        top_rids = [int(rids[i]) for i in top]
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_COLS} FROM memories WHERE rid IN ({','.join('?' * len(top_rids))})", top_rids
            ).fetchall()
        by_rid = {r["rid"]: r for r in rows}
        return [
            (self._row_to_memory(by_rid[rid]), float(scores[i]), self._emb(by_rid[rid]["embedding"]))
            for rid, i in zip(top_rids, top)
            if rid in by_rid
        ]

    # ------------------------------------------------------------- lifecycle
    def vacuum(self) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO memories_fts(memories_fts) VALUES ('optimize')")
            self._conn.commit()
            self._conn.execute("VACUUM")

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class _VectorIndex:
    """Columnar arrays over all rows: ids, int-coded namespace/kind, timestamps, vectors.

    Namespaces and kinds are small integer codes, so filtering is a vectorized
    comparison. Arrays grow by doubling, so appends are amortized O(1).
    """

    _COLS = (("rid", np.int64), ("ns", np.int32), ("kind", np.int32),
             ("exp", np.float64), ("created", np.float64), ("sup", np.float64))

    def __init__(self, dim: int, capacity: int = 0):
        self.dim = dim
        self.n = 0
        self.codes: dict[str, int] = {}
        self._c = {name: np.zeros(capacity, dt) for name, dt in self._COLS}
        self._mat = np.zeros((capacity, dim), np.float32)

    def _code(self, s: str) -> int:
        return self.codes.setdefault(s, len(self.codes))

    @classmethod
    def from_rows(cls, rows: Sequence[sqlite3.Row], dim: int) -> "_VectorIndex":
        n = len(rows)
        idx = cls(dim, n)
        if n:
            c = idx._c
            c["rid"][:] = [r[0] for r in rows]
            c["ns"][:] = [idx._code(r[1]) for r in rows]
            c["kind"][:] = [idx._code("k:" + r[2]) for r in rows]
            c["exp"][:] = [np.inf if r[3] is None else r[3] for r in rows]
            c["created"][:] = [r[4] for r in rows]
            c["sup"][:] = [np.nan if r[5] is None else r[5] for r in rows]
            idx._mat[:] = np.frombuffer(b"".join(r[6] for r in rows), np.float32).reshape(n, dim)
            idx.n = n
        return idx

    def append(self, rid: int, mem: Memory, emb: np.ndarray) -> None:
        if self.n == len(self._mat):
            cap = max(64, 2 * self.n)
            for name, dt in self._COLS:
                grown = np.zeros(cap, dt)
                grown[: self.n] = self._c[name][: self.n]
                self._c[name] = grown
            mat = np.zeros((cap, self.dim), np.float32)
            mat[: self.n] = self._mat[: self.n]
            self._mat = mat
        i = self.n
        self._c["rid"][i] = rid
        self._c["ns"][i] = self._code(mem.namespace)
        self._c["kind"][i] = self._code("k:" + mem.kind)
        self._c["exp"][i] = np.inf if mem.expires_at is None else mem.expires_at
        self._c["created"][i] = mem.created_at
        self._c["sup"][i] = np.nan if mem.superseded_at is None else mem.superseded_at
        self._mat[i] = emb
        self.n += 1

    def view(self) -> tuple[np.ndarray, np.ndarray]:
        return self._c["rid"][: self.n], self._mat[: self.n]

    def _isin(self, col: str, names: Sequence[str], prefix: str = "") -> np.ndarray:
        wanted = [self.codes[prefix + n] for n in names if prefix + n in self.codes]
        return np.isin(self._c[col][: self.n], np.array(wanted, np.int32))

    def mask(self, namespace, kinds, *, now, since, until, active, as_of) -> np.ndarray:
        c = {k: v[: self.n] for k, v in self._c.items()}
        m = c["exp"] > now
        nss = _as_list(namespace)
        if nss:
            m &= self._isin("ns", nss)
        if kinds:
            m &= self._isin("kind", kinds, "k:")
        if since is not None:
            m &= c["created"] >= since
        if until is not None:
            m &= c["created"] < until
        if as_of is not None:
            m &= (c["created"] <= as_of) & (np.isnan(c["sup"]) | (c["sup"] > as_of))
        elif active:
            m &= np.isnan(c["sup"])
        return m


def _split_sql(script: str) -> list[str]:
    """Split a migration script into statements, keeping trigger bodies intact."""
    out, buf, depth = [], [], 0
    for line in script.strip().splitlines():
        s = line.strip()
        if not s:
            continue
        buf.append(line)
        up = s.upper()
        if up.startswith("CREATE TRIGGER"):
            depth += 1
        if depth and up.startswith("END;"):
            depth -= 1
            out.append("\n".join(buf))
            buf = []
        elif not depth and s.endswith(";"):
            out.append("\n".join(buf))
            buf = []
    if buf:
        out.append("\n".join(buf))
    return out
