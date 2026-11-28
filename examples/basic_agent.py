"""Minimal agent loop with long-term memory.

Runs without any API key: the "LLM" is a stub that echoes the retrieved context.
Swap `fake_llm` for a real call (Anthropic, OpenAI, local model) in your agent.

    python examples/basic_agent.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from agentmem import AgentMemory, MemoryKind


def fake_llm(system: str, user: str) -> str:
    return f"(answer to {user!r} using {system.count('- [')} memories)"


def agent_turn(mem: AgentMemory, user_msg: str) -> str:
    context = mem.build_context(user_msg, k=4, max_chars=1500)
    system = "You are a helpful assistant." + (f"\n\n{context}" if context else "")
    reply = fake_llm(system, user_msg)
    mem.remember(f"User: {user_msg}\nAssistant: {reply}", kind=MemoryKind.EPISODIC, importance=0.3)
    return reply


def main() -> None:
    db = Path(tempfile.mkdtemp()) / "demo.db"
    with AgentMemory(db, namespace="demo-agent") as mem:
        mem.remember("User's name is Alex and they prefer concise answers", importance=0.9)
        mem.remember("Production database is PostgreSQL 16 on port 5432", metadata={"topic": "infra"})
        mem.remember("To restart the worker run `make restart-worker`", kind=MemoryKind.PROCEDURAL)
        mem.remember("Reminder: standup moved to 11:00 today", kind=MemoryKind.EPISODIC, ttl=8 * 3600)

        for q in ["how do I restart the worker?", "which port does the database use?"]:
            print("Q:", q)
            for r in mem.recall(q, k=2, touch=False):
                print(f"   {r.score:.3f} [{r.memory.kind}] {r.memory.text}")
            print("A:", agent_turn(mem, q), "\n")

        print(mem.stats())


if __name__ == "__main__":
    main()
