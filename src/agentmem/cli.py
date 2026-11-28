"""Command-line interface: ``agentmem --help``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from .embeddings import get_embedder
from .memory import AgentMemory

_TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".py", ".json", ".yaml", ".yml", ".csv", ".html"}


def _parse_meta(pairs: Sequence[str] | None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise SystemExit(f"--meta expects key=value, got {pair!r}")
        try:
            meta[key] = json.loads(raw)
        except json.JSONDecodeError:
            meta[key] = raw
    return meta


def _iter_files(paths: Sequence[str]):
    for p in map(Path, paths):
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in _TEXT_EXT:
                    yield f
        elif p.is_file():
            yield p
        else:
            print(f"skip (not found): {p}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="agentmem", description="RAG memory store for AI agents")
    ap.add_argument("--db", default=os.environ.get("AGENTMEM_DB", "agent_memory.db"), help="SQLite path")
    ap.add_argument("--namespace", "-n", default=os.environ.get("AGENTMEM_NAMESPACE", "default"))
    ap.add_argument(
        "--embedder",
        default=os.environ.get("AGENTMEM_EMBEDDER", "hashing"),
        help="hashing | hashing:<dim> | st[:model] | openai[:model]",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="remember a text")
    a.add_argument("text", help="text, or '-' to read stdin")
    a.add_argument("--kind", default="semantic")
    a.add_argument("--importance", type=float, default=0.5)
    a.add_argument("--ttl", type=float, help="seconds until expiry")
    a.add_argument("--meta", action="append", metavar="KEY=VALUE")
    a.add_argument("--source")

    i = sub.add_parser("ingest", help="chunk and store text files / directories")
    i.add_argument("paths", nargs="+")
    i.add_argument("--kind", default="document")
    i.add_argument("--importance", type=float, default=0.5)
    i.add_argument("--meta", action="append", metavar="KEY=VALUE")

    s = sub.add_parser("search", help="hybrid search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--kind", action="append")
    s.add_argument("--filter", action="append", metavar="KEY=VALUE")
    s.add_argument("--alpha", type=float, default=0.7, help="vector weight (1 = vector only, 0 = BM25 only)")
    s.add_argument("--json", action="store_true")

    c = sub.add_parser("context", help="print a prompt-ready context block")
    c.add_argument("query")
    c.add_argument("-k", type=int, default=5)
    c.add_argument("--max-chars", type=int, default=4000)

    lst = sub.add_parser("list", help="list recent memories")
    lst.add_argument("--kind", action="append")
    lst.add_argument("--limit", type=int, default=20)
    lst.add_argument("--json", action="store_true")

    d = sub.add_parser("delete", help="delete memories by id")
    d.add_argument("ids", nargs="+")

    sub.add_parser("stats", help="show counts per namespace/kind")
    sub.add_parser("purge", help="delete expired memories")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mem = AgentMemory(args.db, get_embedder(args.embedder), namespace=args.namespace)
    try:
        if args.cmd == "add":
            text = sys.stdin.read() if args.text == "-" else args.text
            ids = mem.remember(
                text,
                kind=args.kind,
                importance=args.importance,
                ttl=args.ttl,
                metadata=_parse_meta(args.meta),
                source=args.source,
            )
            print("\n".join(ids))
        elif args.cmd == "ingest":
            meta = _parse_meta(args.meta)
            total = 0
            for f in _iter_files(args.paths):
                text = f.read_text(encoding="utf-8", errors="replace")
                if not text.strip():
                    continue
                ids = mem.remember(
                    text, kind=args.kind, importance=args.importance, source=str(f), metadata={**meta, "file": f.name}
                )
                total += len(ids)
                print(f"{f}: {len(ids)} chunk(s)")
            print(f"total: {total}")
        elif args.cmd == "search":
            results = mem.recall(args.query, k=args.k, kinds=args.kind, filters=_parse_meta(args.filter) or None, alpha=args.alpha)
            if args.json:
                print(json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2))
            else:
                for r in results:
                    print(f"{r.score:.3f}  [{r.memory.kind}] {r.memory.id[:8]}  {r.memory.text[:200]!s}")
                if not results:
                    print("(no results)")
        elif args.cmd == "context":
            print(mem.build_context(args.query, k=args.k, max_chars=args.max_chars) or "(no results)")
        elif args.cmd == "list":
            items = mem.list(kinds=args.kind, limit=args.limit)
            if args.json:
                print(json.dumps([m.to_dict() for m in items], ensure_ascii=False, indent=2))
            else:
                for m in items:
                    print(f"{m.id[:8]}  [{m.kind}] imp={m.importance:.2f}  {m.text[:200]}")
        elif args.cmd == "delete":
            ids = []
            for prefix in args.ids:
                if len(prefix) == 32:
                    ids.append(prefix)
                else:
                    matches = [m.id for m in mem.list(limit=100000) if m.id.startswith(prefix)]
                    if len(matches) != 1:
                        print(f"skip {prefix}: {len(matches)} matches", file=sys.stderr)
                        continue
                    ids.extend(matches)
            print(f"deleted: {mem.forget(ids)}")
        elif args.cmd == "stats":
            print(json.dumps(mem.stats(), ensure_ascii=False, indent=2))
        elif args.cmd == "purge":
            print(f"purged: {mem.purge_expired()}")
    finally:
        mem.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
