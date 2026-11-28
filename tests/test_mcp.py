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
    texts = [json.loads(c.text) for c in content]
    return texts[0] if len(texts) == 1 else texts


def test_mcp_tools_roundtrip(tmp_path):
    mem = AgentMemory(tmp_path / "mcp.db")
    server = build_server(mem)

    async def go():
        tools = {t.name for t in await server.list_tools()}
        assert {"remember", "recall", "forget", "memory_stats"} <= tools
        saved = _payload(await server.call_tool("remember", {"text": "API key rotates every 90 days"}))
        mid = saved["ids"][0]
        found = _payload(await server.call_tool("recall", {"query": "how often does the key rotate"}))
        assert found["id"] == mid if isinstance(found, dict) else found[0]["id"] == mid
        assert _payload(await server.call_tool("forget", {"memory_id": mid})) == {"deleted": 1}

    asyncio.run(go())
    mem.close()
