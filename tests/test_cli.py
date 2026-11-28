import json

from agentmem.cli import main


def run(capsys, *args):
    capsys.readouterr()
    assert main(list(args)) == 0
    return capsys.readouterr().out


def test_cli_end_to_end(tmp_path, capsys):
    db = str(tmp_path / "cli.db")
    base = ["--db", db, "-n", "bot"]

    out = run(capsys, *base, "add", "Сервер базы данных живёт на порту 5432", "--meta", "env=prod", "--importance", "0.9")
    mid = out.strip()
    assert len(mid) == 32

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Guide\n\nRestart the worker with `make restart`.", encoding="utf-8")
    (docs / "skip.bin").write_bytes(b"\x00\x01")
    out = run(capsys, *base, "ingest", str(docs))
    assert "a.md: 1 chunk(s)" in out and "skip.bin" not in out

    data = json.loads(run(capsys, *base, "search", "порт базы данных", "--json"))
    assert data[0]["id"] == mid and data[0]["metadata"] == {"env": "prod"}
    assert "make restart" in run(capsys, *base, "search", "restart worker", "--filter", "file=a.md")
    assert "make restart" in run(capsys, *base, "search", "restart worker", "--mmr", "0.7", "--since", "1d")

    assert "ok" in run(capsys, *base, "core", "set", "persona", "Терпеливый помощник")
    ctx = run(capsys, *base, "context", "база данных")
    assert "persona: Терпеливый помощник" in ctx and "порту 5432" in ctx
    assert json.loads(run(capsys, *base, "core", "list")) == {"persona": "Терпеливый помощник"}

    new_id = run(capsys, *base, "supersede", mid[:8], "Сервер базы данных переехал на порт 6432").strip()
    assert len(new_id) == 32
    assert "(superseded)" in run(capsys, *base, "list", "--all")
    shown = json.loads(run(capsys, *base, "show", new_id))
    assert shown["links"][0]["relation"] == "supersedes"

    stats = json.loads(run(capsys, *base, "stats"))
    assert stats["namespaces"]["bot"] == {"document": 1, "semantic": 1} and stats["superseded"] == 1

    backup = str(tmp_path / "b.jsonl")
    assert "exported: 3" in run(capsys, *base, "export", backup)
    db2 = str(tmp_path / "restored.db")
    assert "imported: 3" in run(capsys, "--db", db2, "-n", "bot", "import", backup)
    assert "6432" in run(capsys, "--db", db2, "-n", "bot", "search", "порт")

    assert "re-embedded: 3" in run(capsys, *base, "reembed", "hashing:256")
    assert "6432" in run(capsys, *base, "--embedder", "hashing:256", "search", "порт")

    assert "bot" in run(capsys, *base, "--embedder", "hashing:256", "namespaces")
    assert '"expired": 0' in run(capsys, *base, "--embedder", "hashing:256", "prune", "--dry-run")
    assert "deleted: 1" in run(capsys, *base, "--embedder", "hashing:256", "delete", new_id[:8])


def test_cli_learn_without_llm(tmp_path, capsys, monkeypatch):
    conv = tmp_path / "conv.json"
    conv.write_text(json.dumps([{"role": "user", "content": "Мой любимый язык — Rust"}]), encoding="utf-8")
    out = json.loads(run(capsys, "--db", str(tmp_path / "l.db"), "learn", str(conv)))
    assert out[0]["action"] == "ADD" and out[0]["raw"] is True


def test_cli_config_file(tmp_path, capsys, isolated_home):
    isolated_home.mkdir(parents=True)
    (isolated_home / "config.toml").write_text('namespace = "me"\nembedder = "hashing:128"\n', encoding="utf-8")
    cfg = json.loads(run(capsys, "config"))
    assert cfg["namespace"] == "me" and cfg["embedder"] == "hashing:128"
    assert cfg["db"].endswith("memory.db")
    run(capsys, "add", "from config")
    assert "from config" in run(capsys, "search", "config")
