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

    out = run(capsys, *base, "search", "порт базы данных", "--json")
    data = json.loads(out)
    assert data[0]["id"] == mid and data[0]["metadata"] == {"env": "prod"}

    out = run(capsys, *base, "search", "restart worker", "--filter", "file=a.md")
    assert "make restart" in out

    assert "порту 5432" in run(capsys, *base, "context", "база данных")
    assert "[document]" in run(capsys, *base, "list")

    stats = json.loads(run(capsys, *base, "stats"))
    assert stats["namespaces"]["bot"] == {"document": 1, "semantic": 1}

    assert "deleted: 1" in run(capsys, *base, "delete", mid[:8])
    assert "purged: 0" in run(capsys, *base, "purge")
