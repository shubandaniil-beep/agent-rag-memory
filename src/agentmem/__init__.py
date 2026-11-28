"""agentmem: lightweight RAG memory for AI agents."""

from .chunking import chunk_text
from .embeddings import (
    CallableEmbedder,
    Embedder,
    HashingEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    get_embedder,
)
from .memory import AgentMemory
from .store import EmbedderMismatchError, SQLiteStore
from .types import Memory, MemoryKind, SearchResult

__version__ = "0.1.0"

__all__ = [
    "AgentMemory",
    "CallableEmbedder",
    "Embedder",
    "EmbedderMismatchError",
    "HashingEmbedder",
    "Memory",
    "MemoryKind",
    "OpenAIEmbedder",
    "SQLiteStore",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "chunk_text",
    "get_embedder",
]
