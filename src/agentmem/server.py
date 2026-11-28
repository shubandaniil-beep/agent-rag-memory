"""REST API so projects in any language (or on other machines) share one memory.

Install: ``pip install 'agentmem[server]'``. Run: ``agentmem serve --port 8765``.
If ``AGENTMEM_API_KEY`` is set, every request needs ``Authorization: Bearer <key>``.
Binds to 127.0.0.1 by default; put it behind TLS before exposing it.
"""


import hmac
import os
import threading
from typing import Any

from .memory import AgentMemory


def create_app(memory: AgentMemory, api_key: str | None = None):
    try:
        from fastapi import Depends, FastAPI, HTTPException, Request
        from pydantic import BaseModel, Field
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Install extras: pip install 'agentmem[server]'") from e

    api_key = api_key if api_key is not None else os.environ.get("AGENTMEM_API_KEY")
    lock = threading.RLock()  # serialize writes from the threadpool

    def auth(request: Request) -> None:
        if not api_key:
            return
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(token, api_key):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    app = FastAPI(title="agentmem", version=_version(), dependencies=[Depends(auth)])

    class RememberIn(BaseModel):
        text: str
        kind: str = "semantic"
        metadata: dict[str, Any] = Field(default_factory=dict)
        importance: float = Field(0.5, ge=0, le=1)
        ttl: float | None = None
        source: str | None = None
        namespace: str | None = None
        chunk: bool = True
        dedup: bool = True

    class RecallIn(BaseModel):
        query: str
        k: int = Field(5, ge=1, le=200)
        namespace: str | list[str] | None = None
        kinds: list[str] | None = None
        filters: dict[str, Any] | None = None
        since: float | str | None = None
        until: float | str | None = None
        as_of: float | str | None = None
        include_superseded: bool = False
        alpha: float = Field(0.7, ge=0, le=1)
        mmr: float | None = Field(None, ge=0, le=1)
        rerank: bool | None = None

    class ContextIn(RecallIn):
        max_chars: int = 4000
        include_core: bool = True

    class MessagesIn(BaseModel):
        messages: list[dict[str, Any]] | str
        namespace: str | None = None
        metadata: dict[str, Any] = Field(default_factory=dict)
        source: str | None = None
        infer: bool = True
        keep_raw: bool = False

    class UpdateIn(BaseModel):
        text: str | None = None
        metadata: dict[str, Any] | None = None
        importance: float | None = Field(None, ge=0, le=1)

    class SupersedeIn(BaseModel):
        text: str | None = None
        reason: str = ""

    class CoreIn(BaseModel):
        value: str
        namespace: str | None = None

    def recall_kwargs(body: RecallIn) -> dict[str, Any]:
        return body.model_dump(exclude={"query", "k", "max_chars", "include_core"}, exclude_none=True)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "version": _version()}

    @app.post("/memories")
    def remember(body: RememberIn) -> dict[str, Any]:
        with lock:
            try:
                return {"ids": memory.remember(**body.model_dump())}
            except ValueError as e:
                raise HTTPException(400, str(e))

    @app.get("/memories")
    def list_memories(namespace: str | None = None, kind: str | None = None, limit: int = 50, offset: int = 0,
                      include_superseded: bool = False) -> list[dict[str, Any]]:
        items = memory.list(namespace=namespace, kinds=kind, limit=min(limit, 1000), offset=offset,
                            include_superseded=include_superseded)
        return [m.to_dict() for m in items]

    @app.get("/memories/{memory_id}")
    def get_memory(memory_id: str) -> dict[str, Any]:
        mem = memory.get(memory_id)
        if mem is None:
            raise HTTPException(404, "not found")
        return {**mem.to_dict(), "links": memory.links(memory_id)}

    @app.patch("/memories/{memory_id}")
    def update_memory(memory_id: str, body: UpdateIn) -> dict[str, Any]:
        with lock:
            if not memory.update(memory_id, **body.model_dump()):
                raise HTTPException(404, "not found or nothing to update")
        return {"ok": True}

    @app.post("/memories/{memory_id}/supersede")
    def supersede(memory_id: str, body: SupersedeIn) -> dict[str, Any]:
        with lock:
            try:
                return {"new_id": memory.supersede(memory_id, body.text, reason=body.reason)}
            except KeyError as e:
                raise HTTPException(404, str(e))

    @app.delete("/memories/{memory_id}")
    def delete_memory(memory_id: str) -> dict[str, Any]:
        with lock:
            return {"deleted": memory.forget(memory_id)}

    @app.get("/memories/{memory_id}/history")
    def history(memory_id: str) -> list[dict[str, Any]]:
        return memory.history(memory_id)

    @app.post("/search")
    def search(body: RecallIn) -> list[dict[str, Any]]:
        with lock:
            try:
                return [r.to_dict() for r in memory.recall(body.query, k=body.k, **recall_kwargs(body))]
            except ValueError as e:
                raise HTTPException(400, str(e))

    @app.post("/context")
    def context(body: ContextIn) -> dict[str, str]:
        with lock:
            return {"context": memory.build_context(
                body.query, k=body.k, max_chars=body.max_chars, include_core=body.include_core, **recall_kwargs(body)
            )}

    @app.post("/messages")
    def add_messages(body: MessagesIn) -> list[dict[str, Any]]:
        with lock:
            return memory.add_messages(body.messages, **body.model_dump(exclude={"messages"}))

    @app.get("/core")
    def core_all(namespace: str | None = None) -> dict[str, str]:
        return memory.core(namespace=namespace)

    @app.put("/core/{key}")
    def core_set(key: str, body: CoreIn) -> dict[str, Any]:
        with lock:
            memory.core_set(key, body.value, namespace=body.namespace)
        return {"ok": True}

    @app.delete("/core/{key}")
    def core_delete(key: str, namespace: str | None = None) -> dict[str, Any]:
        with lock:
            return {"deleted": memory.core_delete(key, namespace=namespace)}

    @app.get("/stats")
    def stats() -> dict[str, Any]:
        return memory.stats()

    return app


def serve(memory: AgentMemory, host: str = "127.0.0.1", port: int = 8765, api_key: str | None = None) -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(create_app(memory, api_key), host=host, port=port)


def _version() -> str:
    from . import __version__

    return __version__
