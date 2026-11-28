import asyncio
import json

import pytest

pytest.importorskip("mcp")

from agentmem import AgentMemory
from agentmem.mcp_server import build_server


def _payload(result):
    # mcp 2.x: CallToolResult; mcp 1.x: content list or (content, structured) tuple
    content = getattr(result, "content", None)
    if content is None:
        content = result[0] if isinstance(result, tuple) else result
    texts = []
    for c in content:
        try:
            texts.append(json.loads(c.text))
        except json.JSONDecodeError:
            texts.append(c.text)
    return texts[0] if len(texts) == 1 else texts


def _first(found):
    return found if isinstance(found, dict) else found[0]


def test_mcp_tools_roundtrip(tmp_path):
    mem = AgentMemory(tmp_path / "mcp.db")
    server = build_server(mem)

    async def go():
        tools = {t.name for t in await server.list_tools()}
        assert {"remember", "recall", "get_context", "add_conversation", "update_memory", "forget",
                "list_memories", "core_memory_get", "core_memory_set", "memory_stats"} <= tools

        mid = _payload(await server.call_tool("remember", {"text": "API key rotates every 90 days"}))["ids"][0]
        found = _first(_payload(await server.call_tool("recall", {"query": "how often does the key rotate"})))
        assert found["id"] == mid

        new_id = _payload(await server.call_tool(
            "update_memory", {"memory_id": mid, "new_text": "API key rotates every 30 days"}
        ))["new_id"]
        assert not mem.get(mid).active and mem.get(new_id).active

        await server.call_tool("core_memory_set", {"key": "owner", "value": "security team"})
        ctx = _payload(await server.call_tool("get_context", {"query": "key rotation"}))
        assert "owner: security team" in ctx and "30 days" in ctx

        assert _payload(await server.call_tool("forget", {"memory_id": new_id})) == {"invalidated": new_id}
        assert _payload(await server.call_tool("forget", {"memory_id": new_id, "hard": True})) == {"deleted": 1}

        ops = _payload(await server.call_tool(
            "add_conversation", {"messages": [{"role": "user", "content": "we deploy on Fridays"}]}
        ))
        assert _first(ops)["action"] == "ADD"

    asyncio.run(go())
    mem.close()
