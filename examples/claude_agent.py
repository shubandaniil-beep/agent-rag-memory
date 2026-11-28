"""Chat agent on Claude with long-term memory shared across projects.

    pip install "agentmem[anthropic] @ git+https://github.com/shubandaniil-beep/agent-rag-memory.git"
    export ANTHROPIC_API_KEY=...        # or `ant auth login`
    python examples/claude_agent.py

Each turn: load core memory + relevant memories into the system prompt, answer,
then let the LLM extract durable facts from the turn and reconcile them with
what is already stored (new facts added, changed facts superseded).
"""

from __future__ import annotations

import anthropic

from agentmem import AgentMemory, AnthropicLLM

MODEL = "claude-opus-5-5"
NAMESPACES = ["user", "project:demo"]  # personal memory + this project's memory

client = anthropic.Anthropic()
mem = AgentMemory.from_config(namespace="project:demo", llm=None)
mem.llm = AnthropicLLM(MODEL, effort="low", client=client)  # cheap, fast fact extraction

SYSTEM = "You are a helpful assistant with long-term memory. Use the memory below when relevant."


def chat_turn(history: list[dict], user_msg: str) -> str:
    context = mem.build_context(user_msg, k=8, namespace=NAMESPACES, mmr=0.75)
    history.append({"role": "user", "content": user_msg})
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=f"{SYSTEM}\n\n{context}" if context else SYSTEM,
        messages=history,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # re-run on a fallback model if a safety classifier declines
    )
    if response.stop_reason == "refusal":
        history.pop()
        return "(the model declined this request)"
    reply = "".join(b.text for b in response.content if b.type == "text")
    history.append({"role": "assistant", "content": response.content})

    # learn from this turn: extract facts, de-duplicate, supersede outdated ones
    for op in mem.add_messages([{"role": "user", "content": user_msg}, {"role": "assistant", "content": reply}]):
        if op["action"] != "NONE":
            print(f"  [memory {op['action']}] {op.get('text')}")
    return reply


def main() -> None:
    history: list[dict] = []
    print("Chat with memory. Ctrl+C to exit.")
    try:
        while True:
            msg = input("> ").strip()
            if msg:
                print(chat_turn(history, msg))
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        mem.close()


if __name__ == "__main__":
    main()
