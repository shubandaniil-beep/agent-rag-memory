import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real ~/.agentmem or inherit AGENTMEM_* settings during tests."""
    for var in ("AGENTMEM_DB", "AGENTMEM_NAMESPACE", "AGENTMEM_EMBEDDER", "AGENTMEM_LLM", "AGENTMEM_RERANKER",
                "AGENTMEM_CONFIG", "AGENTMEM_API_KEY", "AGENTMEM_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AGENTMEM_HOME", str(tmp_path / "home"))
    return tmp_path / "home"
