import socket
import threading
import time

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from agentmem import AgentMemory, MemoryClient, MemoryClientError
from agentmem.server import create_app


@pytest.fixture
def mem(tmp_path):
    m = AgentMemory(tmp_path / "srv.db", namespace="api")
    yield m
    m.close()


def test_rest_api(mem):
    c = TestClient(create_app(mem, api_key=""))
    assert c.get("/health").json()["ok"]
    mid = c.post("/memories", json={"text": "Billing uses Stripe", "metadata": {"team": "pay"}}).json()["ids"][0]
    hits = c.post("/search", json={"query": "billing", "filters": {"team": "pay"}}).json()
    assert hits[0]["id"] == mid
    c.put("/core/rules", json={"value": "No PII in logs"})
    assert "No PII in logs" in c.post("/context", json={"query": "billing"}).json()["context"]
    new = c.post(f"/memories/{mid}/supersede", json={"text": "Billing uses Paddle"}).json()["new_id"]
    assert c.get(f"/memories/{new}").json()["links"][0]["relation"] == "supersedes"
    assert c.get(f"/memories/{mid}/history").json()[0]["event"] == "supersede"
    assert c.patch(f"/memories/{new}", json={"importance": 0.9}).json()["ok"]
    assert len(c.get("/memories", params={"include_superseded": True}).json()) == 2
    assert c.post("/messages", json={"messages": [{"role": "user", "content": "hi"}]}).json()[0]["raw"]
    assert c.delete(f"/memories/{new}").json()["deleted"] == 1
    assert c.get(f"/memories/{new}").status_code == 404
    assert c.post("/memories", json={"text": "  "}).status_code == 400
    assert c.post("/memories", json={"text": "x", "importance": 3}).status_code == 422
    assert c.get("/stats").json()["namespaces"]["api"]


def test_rest_auth(mem):
    c = TestClient(create_app(mem, api_key="s3cret"))
    assert c.get("/health").status_code == 401
    assert c.get("/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert c.get("/health", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_python_client_against_live_server(mem):
    uvicorn = pytest.importorskip("uvicorn")
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(mem, api_key="k"), host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    try:
        client = MemoryClient(f"http://127.0.0.1:{port}", api_key="k", namespace="proj")
        assert client.health()["ok"]
        mid = client.remember("CI runs on GitHub Actions")[0]
        assert client.recall("CI")[0]["id"] == mid
        client.core_set("stack", "Python + FastAPI")
        assert client.core() == {"stack": "Python + FastAPI"}
        assert "GitHub Actions" in client.build_context("where does CI run")
        new = client.supersede(mid, "CI runs on Buildkite")
        assert client.get(new)["text"] == "CI runs on Buildkite"
        assert client.get("nope") is None
        assert client.forget(new) == 1
        with pytest.raises(MemoryClientError) as e:
            MemoryClient(f"http://127.0.0.1:{port}", api_key="bad").stats()
        assert e.value.status == 401
    finally:
        server.should_exit = True
        t.join(timeout=5)
