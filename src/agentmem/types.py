"""Core data types."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class MemoryKind(str, Enum):
    """Standard memory kinds. Any string is accepted as a kind; these are conventions."""

    EPISODIC = "episodic"  # events, conversation turns, observations
    SEMANTIC = "semantic"  # facts, user preferences, knowledge
    PROCEDURAL = "procedural"  # how-to, skills, successful action sequences
    DOCUMENT = "document"  # chunks of ingested documents


def kind_value(kind: "MemoryKind | str") -> str:
    return kind.value if isinstance(kind, Enum) else str(kind)


@dataclass
class Memory:
    text: str
    namespace: str = "default"
    kind: str = MemoryKind.SEMANTIC.value
    metadata: dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    last_accessed: float | None = None
    access_count: int = 0
    expires_at: float | None = None
    source: str | None = None
    parent_id: str | None = None
    chunk_index: int = 0
    updated_at: float | None = None
    superseded_by: str | None = None  # id of the memory that replaced this one
    superseded_at: float | None = None  # set when replaced or invalidated

    @property
    def active(self) -> bool:
        return self.superseded_at is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "updated_at": self.updated_at,
            "superseded_by": self.superseded_by,
            "superseded_at": self.superseded_at,
            "id": self.id,
            "namespace": self.namespace,
            "kind": self.kind,
            "text": self.text,
            "metadata": self.metadata,
            "importance": self.importance,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "access_count": self.access_count,
            "expires_at": self.expires_at,
            "source": self.source,
            "parent_id": self.parent_id,
            "chunk_index": self.chunk_index,
        }


@dataclass
class SearchResult:
    memory: Memory
    score: float  # final ranking score (relevance + recency/importance boosts)
    relevance: float  # hybrid relevance in [0, 1]
    vector_score: float  # cosine similarity, clamped to [0, 1]
    keyword_score: float  # BM25 normalized to [0, 1] within the result set
    recency: float  # exponential decay in [0, 1]

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.memory.to_dict(),
            "score": round(self.score, 4),
            "relevance": round(self.relevance, 4),
            "vector_score": round(self.vector_score, 4),
            "keyword_score": round(self.keyword_score, 4),
            "recency": round(self.recency, 4),
        }
