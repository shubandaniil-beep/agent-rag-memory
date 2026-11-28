"""LLM backends used for fact extraction, conflict resolution, reflection and reranking.

An LLM here is anything with ``complete_json(system, prompt, schema) -> dict``.
The bundled backend is Claude via the official ``anthropic`` SDK
(``pip install 'agentmem[anthropic]'``). Any other provider can be plugged in
with :class:`CallableLLM`.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Protocol, runtime_checkable


class LLMError(RuntimeError):
    """The LLM call failed or returned something unusable."""


class LLMRefusalError(LLMError):
    """The model declined the request (``stop_reason == "refusal"``)."""


@runtime_checkable
class LLM(Protocol):
    def complete_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]: ...


class AnthropicLLM:
    """Claude through the Anthropic SDK with JSON-schema structured outputs.

    * ``model`` defaults to ``claude-opus-5-5``; pass any other Claude model id.
    * ``effort`` controls thinking depth/cost (``low`` .. ``max``). Memory
      extraction is a light task, ``medium`` is a sensible default.
    * ``fallbacks=True`` enables the server-side refusal fallback
      (beta ``server-side-fallback-2026-07-01``, ``fallbacks="default"``): if a
      safety classifier declines, the API re-runs the request on a fallback model.
      Set ``fallbacks=False`` on platforms that don't support it (Bedrock, Vertex, Foundry).
    * Credentials resolve the usual SDK way (``ANTHROPIC_API_KEY``, ``ant auth login`` profile, ...).
    """

    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        *,
        effort: str = "medium",
        max_tokens: int = 16000,
        fallbacks: bool = True,
        client: Any = None,
    ):
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - optional dependency
                raise ImportError("Install extras: pip install 'agentmem[anthropic]'") from e
            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        }
        if self.fallbacks:
            response = self._client.beta.messages.create(betas=[self.FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            response = self._client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            raise LLMRefusalError(f"Model declined: {getattr(details, 'category', None)}")
        if response.stop_reason == "max_tokens":
            raise LLMError("Response truncated by max_tokens")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise LLMError("No text block in response")
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"Invalid JSON from model: {e}") from e


class CallableLLM:
    """Wrap ``fn(system, prompt, schema) -> dict | str`` (any provider, a local model, a test stub)."""

    def __init__(self, fn: Callable[[str, str, dict[str, Any]], dict[str, Any] | str]):
        self._fn = fn

    def complete_json(self, system: str, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        out = self._fn(system, prompt, schema)
        if isinstance(out, str):
            try:
                out = json.loads(out)
            except json.JSONDecodeError as e:
                raise LLMError(f"Invalid JSON from LLM: {e}") from e
        if not isinstance(out, dict):
            raise LLMError(f"LLM returned {type(out).__name__}, expected an object")
        return out


def get_llm(spec: str | None) -> LLM | None:
    """``None``/``""``/``none`` -> no LLM; ``anthropic`` or ``anthropic:<model>`` -> Claude."""
    if not spec or spec.lower() == "none":
        return None
    backend, _, arg = spec.partition(":")
    if backend.lower() in ("anthropic", "claude"):
        return AnthropicLLM(arg) if arg else AnthropicLLM()
    raise ValueError(f"Unknown LLM spec: {spec!r}")
