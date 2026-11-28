"""MCP server exposing memory tools to any MCP client (Claude Code, Claude Desktop, ...).

Install: ``pip install 'agentmem[mcp]'``. Run: ``agentmem-mcp`` (stdio transport).
Configured like everything else: ``~/.agentmem/config.toml`` and ``AGENTMEM_*`` env vars.
"""

from __future__ import annotations

from typing import Any

from .memory import AgentMemory

INSTRUCTIONS = """Long-term memory shared across sessions and projects.
- Call `recall` (or `get_context`) at the start of a task to load relevant memories.
- Call `remember` for durable facts: user preferences, project decisions, fixes that worked.
  Use `add_conversation` instead when an LLM is configured, it extracts and de-duplicates facts.
- When a fact changed, call `update_memory` with the memory id (old version is kept as history).
- Use `core_memory_set` for small always-relevant blocks (user profile, project rules).
- Namespaces: "user" for personal facts, "project:<name>" for project facts."""


def build_server(memory: AgentMemory):
    try:  # mcp >= 2.0
        from mcp.server.mcpserver import MCPServer as _Server
    except ImportError:
        try:  # mcp 1.x
            from mcp.server.fastmcp import FastMCP as _Server
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Install extras: pip install 'agentmem[mcp]'") from e

    try:
        server = _Server("agentmem", instructions=INSTRUCTIONS)
    except TypeError:  # pragma: no cover - very old SDK
        server = _Server("agentmem")

    def _compact(r) -> dict[str, Any]:
        m = r.memory
        return {"id": m.id, "text": m.text, "kind": m.kind, "namespace": m.namespace, "metadata": m.metadata,
                "score": round(r.score, 4)}

    @server.tool()
    def remember(
        text: str,
        kind: str = "semantic",
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
        namespace: str | None = None,
    ) -> dict[str, Any]:
        """Save a durable memory.

        kind: semantic (facts/preferences), procedural (how-to that worked), episodic (events), document.
        importance: 0..1 (0.9+ only for identity-level facts or explicit "remember this").
        """
        return {"ids": memory.remember(text, kind=kind, importance=importance, metadata=metadata,
                                       ttl=ttl_seconds, namespace=namespace)}

    @server.tool()
    def recall(
        query: str,
        k: int = 5,
        namespaces: list[str] | None = None,
        kind: str | None = None,
        filters: dict[str, Any] | None = None,
        since: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search memory (hybrid semantic + keyword). since: ISO date or relative like "7d"."""
        results = memory.recall(query, k=k, namespace=namespaces, kinds=kind, filters=filters, since=since, mmr=0.75)
        return [_compact(r) for r in results]

    @server.tool()
    def get_context(query: str, k: int = 8, namespaces: list[str] | None = None, max_chars: int = 4000) -> str:
        """Core memory + the most relevant memories as one prompt-ready text block."""
        return memory.build_context(query, k=k, namespace=namespaces, max_chars=max_chars, mmr=0.75)

    @server.tool()
    def add_conversation(messages: list[dict[str, Any]], namespace: str | None = None) -> list[dict[str, Any]]:
        """Learn from conversation turns [{"role": "user"|"assistant", "content": "..."}].
        With an LLM configured: extracts facts and reconciles them (ADD/UPDATE/DELETE/NONE)."""
        return memory.add_messages(messages, namespace=namespace)

    @server.tool()
    def update_memory(memory_id: str, new_text: str, reason: str = "") -> dict[str, Any]:
        """Replace a memory with a corrected version; the old one stays in history."""
        return {"new_id": memory.supersede(memory_id, new_text, reason=reason)}

    @server.tool()
    def forget(memory_id: str, hard: bool = False) -> dict[str, Any]:
        """Invalidate a memory (kept in history), or delete it permanently with hard=True."""
        if hard:
            return {"deleted": memory.forget(memory_id)}
        memory.supersede(memory_id, None, reason="forgotten via MCP")
        return {"invalidated": memory_id}

    @server.tool()
    def list_memories(namespace: str | None = None, kind: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        """Most recent memories."""
        return [{"id": m.id, "text": m.text, "kind": m.kind, "importance": m.importance}
                for m in memory.list(namespace=namespace, kinds=kind, limit=limit)]

    @server.tool()
    def core_memory_get(namespace: str | None = None) -> dict[str, str]:
        """All core memory blocks of a namespace."""
        return memory.core(namespace=namespace)

    @server.tool()
    def core_memory_set(key: str, value: str, namespace: str | None = None) -> dict[str, Any]:
        """Set a core memory block (always included in get_context). Empty value deletes it."""
        if value:
            memory.core_set(key, value, namespace=namespace)
        else:
            memory.core_delete(key, namespace=namespace)
        return {"ok": True}

    @server.tool()
    def memory_stats() -> dict[str, Any]:
        """Counts per namespace and kind, plus embedder info."""
        return memory.stats()

    return server


def main() -> None:  # pragma: no cover - runs a blocking stdio server
    build_server(AgentMemory.from_config()).run()


if __name__ == "__main__":  # pragma: no cover
    main()
