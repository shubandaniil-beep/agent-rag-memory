"""MCP server exposing memory tools to any MCP client (Claude Code, Claude Desktop, ...).

Install: ``pip install 'agentmem[mcp]'``. Run: ``agentmem-mcp`` (stdio transport).
Config via env: ``AGENTMEM_DB``, ``AGENTMEM_NAMESPACE``, ``AGENTMEM_EMBEDDER``.
"""

from __future__ import annotations

import os
from typing import Any

from .embeddings import get_embedder
from .memory import AgentMemory


def build_server(memory: AgentMemory):
    try:  # mcp >= 2.0
        from mcp.server.mcpserver import MCPServer as _Server
    except ImportError:
        try:  # mcp 1.x
            from mcp.server.fastmcp import FastMCP as _Server
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Install extras: pip install 'agentmem[mcp]'") from e

    server = _Server("agentmem")

    @server.tool()
    def remember(
        text: str,
        kind: str = "semantic",
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Save something worth remembering long-term.

        kind: episodic (events), semantic (facts/preferences), procedural (how-to), document.
        importance: 0..1, higher = surfaces more often.
        """
        ids = memory.remember(
            text, kind=kind, importance=importance, metadata=metadata, ttl=ttl_seconds, namespace=namespace
        )
        return {"ids": ids}

    @server.tool()
    def recall(
        query: str,
        k: int = 5,
        kind: str | None = None,
        filters: dict[str, Any] | None = None,
        namespace: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search memory (hybrid vector + keyword). Returns the most relevant memories."""
        results = memory.recall(query, k=k, kinds=kind, filters=filters, namespace=namespace)
        return [
            {
                "id": r.memory.id,
                "text": r.memory.text,
                "kind": r.memory.kind,
                "metadata": r.memory.metadata,
                "score": round(r.score, 4),
            }
            for r in results
        ]

    @server.tool()
    def forget(memory_id: str) -> dict[str, Any]:
        """Delete one memory by id."""
        return {"deleted": memory.forget(memory_id)}

    @server.tool()
    def memory_stats() -> dict[str, Any]:
        """Counts per namespace and kind, plus embedder info."""
        return memory.stats()

    return server


def main() -> None:  # pragma: no cover - runs a blocking stdio server
    memory = AgentMemory(
        os.path.expanduser(os.environ.get("AGENTMEM_DB", "~/.agentmem/memory.db")),
        get_embedder(os.environ.get("AGENTMEM_EMBEDDER")),
        namespace=os.environ.get("AGENTMEM_NAMESPACE", "default"),
    )
    build_server(memory).run()


if __name__ == "__main__":  # pragma: no cover
    main()
