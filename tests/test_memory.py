import time

import pytest

from agentmem import AgentMemory, EmbedderMismatchError, HashingEmbedder, MemoryKind
from agentmem.store import build_fts_query


@pytest.fixture
def mem(tmp_path):
    m = AgentMemory(tmp_path / "mem.db", namespace="agent")
    yield m
    m.close()


def test_remember_and_recall(mem):
    mem.remember("Пользователь предпочитает ответы на русском языке", importance=0.9)
    mem.remember("The deployment runs on Kubernetes in eu-west-1", kind="semantic")
    mem.remember("Вчера обсуждали рецепт борща", kind=MemoryKind.EPISODIC)
    results = mem.recall("на каком языке отвечать пользователю?", k=2)
    assert results
    assert "русском" in results[0].memory.text
    assert results[0].memory.access_count == 0  # snapshot before touch
    assert mem.get(results[0].memory.id).access_count == 1


def test_keyword_only_and_vector_only(mem):
    mem.remember("Error code E1234 means the token expired")
    mem.remember("Unrelated note about coffee")
    kw = mem.recall("E1234", alpha=0.0)
    assert kw and "E1234" in kw[0].memory.text
    vec = mem.recall("token expired error", alpha=1.0)
    assert vec and "E1234" in vec[0].memory.text


def test_kind_and_metadata_filters(mem):
    mem.remember("alpha fact", kind="semantic", metadata={"project": "x", "pinned": True})
    mem.remember("alpha event", kind="episodic", metadata={"project": "y"})
    assert [r.memory.text for r in mem.recall("alpha", kinds="episodic")] == ["alpha event"]
    assert [r.memory.text for r in mem.recall("alpha", filters={"project": "x"})] == ["alpha fact"]
    assert [r.memory.text for r in mem.recall("alpha", filters={"pinned": True})] == ["alpha fact"]
    got = {r.memory.text for r in mem.recall("alpha", filters={"project": ["x", "y"]})}
    assert got == {"alpha fact", "alpha event"}
    with pytest.raises(ValueError):
        mem.recall("alpha", filters={"bad key'": 1})


def test_namespace_isolation(mem):
    mem.remember("secret of agent A", namespace="a")
    mem.remember("secret of agent B", namespace="b")
    assert [r.memory.text for r in mem.recall("secret", namespace="a")] == ["secret of agent A"]
    b = mem.scoped("b")
    assert [r.memory.text for r in b.recall("secret")] == ["secret of agent B"]
    assert b.count() == 1


def test_exact_and_near_dedup(mem):
    id1 = mem.remember("User likes dark mode", importance=0.3)[0]
    id2 = mem.remember("  user likes   DARK mode ", importance=0.8, metadata={"src": "chat"})[0]
    assert id1 == id2
    m = mem.get(id1)
    assert m.importance == 0.8 and m.metadata == {"src": "chat"} and m.access_count == 1
    id3 = mem.remember("User likes dark mode!", dedup=False)[0]
    assert id3 != id1
    # different kind is not a duplicate
    id4 = mem.remember("User likes dark mode", kind="episodic")[0]
    assert id4 != id1


def test_ttl_expiry_and_purge(mem):
    mem.remember("temporary note", ttl=0.05)
    mem.remember("permanent note")
    assert mem.count() == 2
    time.sleep(0.1)
    assert [r.memory.text for r in mem.recall("note")] == ["permanent note"]
    assert mem.count() == 1
    assert mem.purge_expired() == 1


def test_chunking_long_documents(tmp_path):
    m = AgentMemory(tmp_path / "c.db", chunk_size=200, chunk_overlap=40)
    doc = "\n\n".join(f"Section {i}: " + f"topic{i} " * 30 for i in range(10))
    ids = m.remember(doc, kind="document", source="doc.md")
    assert len(ids) > 1
    chunks = m.list(kinds="document", limit=100)
    parents = {c.parent_id for c in chunks}
    assert len(parents) == 1 and None not in parents
    hit = m.recall("topic7", alpha=0.0, k=1)[0]
    assert "topic7" in hit.memory.text and hit.memory.source == "doc.md"
    assert len(ids) == len(set(ids)) == len(chunks)
    # re-ingesting the same document does not duplicate it
    assert m.remember(doc, kind="document", source="doc.md") == ids
    assert m.count(kinds="document") == len(ids)
    assert m.forget(parent_id=parents.pop()) == len(ids)
    m.close()


def test_forget_and_clear(mem):
    ids = mem.remember_many(["one", "two", {"text": "three", "kind": "episodic"}])
    assert mem.forget(ids[0]) == 1
    assert mem.forget(kinds="episodic") == 1
    with pytest.raises(ValueError):
        mem.forget()
    assert mem.clear() == 1
    assert mem.count() == 0


def test_update_reembeds(mem):
    mid = mem.remember("old text about cats")[0]
    assert mem.update(mid, text="new text about rockets", importance=1.0)
    assert mem.recall("rockets", alpha=1.0)[0].memory.id == mid
    assert mem.get(mid).importance == 1.0


def test_importance_and_recency_boosts(mem):
    low = mem.remember("meeting notes about budget", importance=0.0, dedup=False)[0]
    high = mem.remember("meeting notes about budget!", importance=1.0, dedup=False)[0]
    res = mem.recall("meeting notes budget", importance_weight=0.5, touch=False)
    assert res[0].memory.id == high
    # make `low` look old: recency should drop
    mem.store._conn.execute("UPDATE memories SET created_at = created_at - 365*86400 WHERE id = ?", (low,))
    mem.store._conn.commit()
    r = {x.memory.id: x for x in mem.recall("meeting notes budget", touch=False)}
    assert r[low].recency < 0.01 < r[high].recency


def test_build_context(mem):
    mem.remember("Project deadline is March 3")
    ctx = mem.build_context("when is the deadline?", header="Memory:")
    assert ctx.startswith("Memory:\n- [semantic |") and "March 3" in ctx
    assert mem.build_context("deadline", max_chars=10) == ""
    assert mem.build_context("") == ""


def test_persistence_and_embedder_mismatch(tmp_path):
    path = tmp_path / "p.db"
    with AgentMemory(path) as m:
        m.remember("persisted fact")
    with AgentMemory(path) as m:
        assert m.recall("persisted")[0].memory.text == "persisted fact"
        assert m.stats()["embedder"] == "hashing-512"
    with pytest.raises(EmbedderMismatchError):
        AgentMemory(path, HashingEmbedder(128))


def test_validation(mem):
    with pytest.raises(ValueError):
        mem.remember("   ")
    with pytest.raises(ValueError):
        mem.remember("x", importance=2)
    with pytest.raises(ValueError):
        mem.recall("x", alpha=1.5)
    assert mem.recall("   ") == []


def test_fts_query_is_safe():
    q = build_fts_query('he said "drop table"; памяти агентов OR NOT *')
    assert q.count('"') % 2 == 0  # every term is a balanced quoted phrase
    assert all(t.startswith('"') for t in q.split(" OR "))
    assert '"памя"*' in q and '"агент"*' in q
    assert build_fts_query("!!! ??") == ""


def test_weird_queries_do_not_crash(mem):
    mem.remember("normal text")
    for q in ['"', "AND", "NOT OR", "*", "(", "a' OR 1=1 --", "NEAR(x y)"]:
        mem.recall(q)
