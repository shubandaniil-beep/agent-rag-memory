"""Zero-dependency HTTP client for the agentmem REST server (``agentmem serve``)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class MemoryClientError(RuntimeError):
    def __init__(self, status: int, detail: Any):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


class MemoryClient:
    """Talk to a shared memory server from any project::

        mem = MemoryClient("http://127.0.0.1:8765", namespace="project:shop")
        mem.remember("Payments go through Stripe")
        print(mem.build_context("how do we take payments?"))
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        namespace: str | None = None,
        timeout: float = 30.0,
    ):
        self.base_url = (base_url or os.environ.get("AGENTMEM_URL", "http://127.0.0.1:8765")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("AGENTMEM_API_KEY")
        self.namespace = namespace
        self.timeout = timeout

    def _request(self, method: str, path: str, body: Any = None, params: dict[str, Any] | None = None) -> Any:
        url = self.base_url + path
        if params:
            q = {k: v for k, v in params.items() if v is not None}
            if q:
                url += "?" + urllib.parse.urlencode(q)
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("detail")
            except Exception:
                detail = e.reason
            raise MemoryClientError(e.code, detail) from None
        return json.loads(raw) if raw else None

    def _ns(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.namespace and not kwargs.get("namespace"):
            kwargs["namespace"] = self.namespace
        return kwargs

    def remember(self, text: str, **kwargs: Any) -> list[str]:
        return self._request("POST", "/memories", self._ns({"text": text, **kwargs}))["ids"]

    def recall(self, query: str, k: int = 5, **kwargs: Any) -> list[dict[str, Any]]:
        return self._request("POST", "/search", self._ns({"query": query, "k": k, **kwargs}))

    def build_context(self, query: str, k: int = 5, **kwargs: Any) -> str:
        return self._request("POST", "/context", self._ns({"query": query, "k": k, **kwargs}))["context"]

    def add_messages(self, messages: list[dict[str, Any]] | str, **kwargs: Any) -> list[dict[str, Any]]:
        return self._request("POST", "/messages", self._ns({"messages": messages, **kwargs}))

    def get(self, memory_id: str) -> dict[str, Any] | None:
        try:
            return self._request("GET", f"/memories/{urllib.parse.quote(memory_id)}")
        except MemoryClientError as e:
            if e.status == 404:
                return None
            raise

    def list(self, **params: Any) -> list[dict[str, Any]]:
        return self._request("GET", "/memories", params=self._ns(params))

    def update(self, memory_id: str, **fields: Any) -> bool:
        return self._request("PATCH", f"/memories/{urllib.parse.quote(memory_id)}", fields)["ok"]

    def supersede(self, memory_id: str, text: str | None, reason: str = "") -> str | None:
        return self._request("POST", f"/memories/{urllib.parse.quote(memory_id)}/supersede", {"text": text, "reason": reason})["new_id"]

    def forget(self, memory_id: str) -> int:
        return self._request("DELETE", f"/memories/{urllib.parse.quote(memory_id)}")["deleted"]

    def history(self, memory_id: str) -> list[dict[str, Any]]:
        return self._request("GET", f"/memories/{urllib.parse.quote(memory_id)}/history")

    def core(self, namespace: str | None = None) -> dict[str, str]:
        return self._request("GET", "/core", params={"namespace": namespace or self.namespace})

    def core_set(self, key: str, value: str, namespace: str | None = None) -> None:
        self._request("PUT", f"/core/{urllib.parse.quote(key)}", {"value": value, "namespace": namespace or self.namespace})

    def core_delete(self, key: str, namespace: str | None = None) -> bool:
        return self._request("DELETE", f"/core/{urllib.parse.quote(key)}", params={"namespace": namespace or self.namespace})["deleted"]

    def stats(self) -> dict[str, Any]:
        return self._request("GET", "/stats")

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")
