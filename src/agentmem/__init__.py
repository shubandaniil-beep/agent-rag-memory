"""agentmem: long-term RAG memory for AI agents."""

from .chunking import chunk_text
from .client import MemoryClient, MemoryClientError
from .config import Config, load_config
from .embeddings import (
    CallableEmbedder,
    Embedder,
    HashingEmbedder,
    OpenAIEmbedder,
    SentenceTransformerEmbedder,
    get_embedder,
)
from .llm import LLM, AnthropicLLM, CallableLLM, LLMError, LLMRefusalError, get_llm
from .memory import AgentMemory, get_reranker
from .rerank import CallableReranker, CrossEncoderReranker, LLMReranker, Reranker
from .store import EmbedderMismatchError, SQLiteStore
from .types import Memory, MemoryKind, SearchResult

__version__ = "0.2.0"

__all__ = [
    "AgentMemory",
    "AnthropicLLM",
    "CallableEmbedder",
    "CallableLLM",
    "CallableReranker",
    "Config",
    "CrossEncoderReranker",
    "Embedder",
    "EmbedderMismatchError",
    "HashingEmbedder",
    "LLM",
    "LLMError",
    "LLMRefusalError",
    "LLMReranker",
    "Memory",
    "MemoryClient",
    "MemoryClientError",
    "MemoryKind",
    "OpenAIEmbedder",
    "Reranker",
    "SQLiteStore",
    "SearchResult",
    "SentenceTransformerEmbedder",
    "chunk_text",
    "get_embedder",
    "get_llm",
    "get_reranker",
    "load_config",
]
