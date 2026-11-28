"""Command-line interface: ``agentmem --help``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .config import config_path, load_config
from .embeddings import get_embedder
from .llm import get_llm
from .memory import AgentMemory, get_reranker

_TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".py", ".js", ".ts", ".json", ".yaml", ".yml", ".toml",
             ".csv", ".html", ".sql", ".sh"}


def _parse_meta(pairs: Sequence[str] | None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for pair in pairs or []:
        key, sep, raw = pair.partition("=")
        if not sep:
            raise SystemExit(f"expected key=value, got {pair!r}")
        try:
            meta[key] = json.loads(raw)
        except json.JSONDecodeError:
            meta[key] = raw
    return meta


def _iter_files(paths: Sequence[str]):
    for p in map(Path, paths):
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in _TEXT_EXT and not any(
                    part.startswith(".") or part in ("node_modules", "__pycache__", "venv") for part in f.parts
                ):
                    yield f
        elif p.is_file():
            yield p
        else:
            print(f"skip (not found): {p}", file=sys.stderr)


def _dump(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="agentmem", description="Long-term RAG memory for AI agents")
    ap.add_argument("--config", help=f"config file (default {config_path()})")
    ap.add_argument("--db", help="SQLite path (default ~/.agentmem/memory.db)")
    ap.add_argument("--namespace", "-n", help="namespace; several comma-separated for search")
    ap.add_argument("--embedder", help="hashing | hashing:<dim> | st[:model] | openai[:model]")
    ap.add_argument("--llm", help="anthropic[:model] | none")
    ap.add_argument("--reranker", help="cross-encoder[:model] | llm | none")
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

    lr = sub.add_parser("learn", help="extract facts from a conversation (JSON messages file, text file or '-')")
    lr.add_argument("file")
    lr.add_argument("--raw", action="store_true", help="store the transcript too")
    lr.add_argument("--no-infer", action="store_true", help="store transcript only, no LLM")

    s = sub.add_parser("search", help="hybrid search")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--kind", action="append")
    s.add_argument("--filter", action="append", metavar="KEY=VALUE")
    s.add_argument("--since", help="ISO date or relative (7d, 12h)")
    s.add_argument("--as-of", help="time travel: state at that moment")
    s.add_argument("--alpha", type=float, default=0.7, help="vector weight (1 = vector only, 0 = BM25 only)")
    s.add_argument("--mmr", type=float, help="diversify results, lambda 0..1 (e.g. 0.7)")
    s.add_argument("--rerank", action="store_true")
    s.add_argument("--json", action="store_true")

    c = sub.add_parser("context", help="print a prompt-ready context block")
    c.add_argument("query")
    c.add_argument("-k", type=int, default=5)
    c.add_argument("--max-chars", type=int, default=4000)

    lst = sub.add_parser("list", help="list recent memories")
    lst.add_argument("--kind", action="append")
    lst.add_argument("--limit", type=int, default=20)
    lst.add_argument("--all", action="store_true", help="include superseded versions")
    lst.add_argument("--json", action="store_true")

    g = sub.add_parser("show", help="show one memory with history and links")
    g.add_argument("id")

    up = sub.add_parser("supersede", help="replace a memory with a new version (keeps history)")
    up.add_argument("id")
    up.add_argument("text", nargs="?", help="new text; omit to just invalidate")
    up.add_argument("--reason", default="")

    d = sub.add_parser("delete", help="hard-delete memories by id (or unique id prefix)")
    d.add_argument("ids", nargs="+")

    core = sub.add_parser("core", help="core memory blocks (always in context)")
    core_sub = core.add_subparsers(dest="core_cmd", required=True)
    core_sub.add_parser("list")
    cs = core_sub.add_parser("set")
    cs.add_argument("key")
    cs.add_argument("value")
    cg = core_sub.add_parser("get")
    cg.add_argument("key")
    cd = core_sub.add_parser("delete")
    cd.add_argument("key")

    rf = sub.add_parser("reflect", help="turn recent episodes into insights (needs --llm)")
    rf.add_argument("--since")
    rf.add_argument("--min-items", type=int, default=5)

    pr = sub.add_parser("prune", help="drop expired, old superseded and low-value memories")
    pr.add_argument("--max-items", type=int)
    pr.add_argument("--superseded-days", type=float, default=90.0)
    pr.add_argument("--dry-run", action="store_true")

    ex = sub.add_parser("export", help="backup to JSONL")
    ex.add_argument("path")
    ex.add_argument("--embeddings", action="store_true")
    im = sub.add_parser("import", help="restore from JSONL")
    im.add_argument("path")
    re_ = sub.add_parser("reembed", help="re-index the whole DB with another embedder")
    re_.add_argument("new_embedder")

    sub.add_parser("stats", help="counts per namespace/kind")
    sub.add_parser("namespaces", help="list namespaces")
    sub.add_parser("vacuum", help="optimize FTS index and compact the DB file")
    sub.add_parser("config", help="show effective configuration")

    sv = sub.add_parser("serve", help="run the REST API (needs agentmem[server])")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8765)
    sub.add_parser("mcp", help="run the MCP server on stdio (needs agentmem[mcp])")
    return ap


def _open(args) -> tuple[AgentMemory, Any]:
    ns = args.namespace.split(",")[0] if args.namespace else None
    cfg = load_config(args.config, db=args.db, namespace=ns, embedder=args.embedder, llm=args.llm,
                      reranker=args.reranker)
    llm = get_llm(cfg.llm)
    mem = AgentMemory(cfg.db, get_embedder(cfg.embedder), namespace=cfg.namespace, llm=llm,
                      reranker=get_reranker(cfg.reranker, llm))
    return mem, cfg


def _resolve_ids(mem: AgentMemory, prefixes: Sequence[str]) -> list[str]:
    ids = []
    for prefix in prefixes:
        if len(prefix) == 32:
            ids.append(prefix)
            continue
        with mem.store._lock:
            rows = mem.store._conn.execute("SELECT id FROM memories WHERE id LIKE ? LIMIT 2", (prefix + "%",)).fetchall()
        if len(rows) != 1:
            print(f"skip {prefix}: {len(rows) if len(rows) < 2 else 'several'} matches", file=sys.stderr)
            continue
        ids.append(rows[0][0])
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mem, cfg = _open(args)
    search_ns = args.namespace.split(",") if args.namespace and "," in args.namespace else None
    try:
        cmd = args.cmd
        if cmd == "add":
            text = sys.stdin.read() if args.text == "-" else args.text
            print("\n".join(mem.remember(text, kind=args.kind, importance=args.importance, ttl=args.ttl,
                                         metadata=_parse_meta(args.meta), source=args.source)))
        elif cmd == "ingest":
            meta, total = _parse_meta(args.meta), 0
            for f in _iter_files(args.paths):
                text = f.read_text(encoding="utf-8", errors="replace")
                if not text.strip():
                    continue
                ids = mem.remember(text, kind=args.kind, importance=args.importance, source=str(f),
                                   metadata={**meta, "file": f.name})
                total += len(ids)
                print(f"{f}: {len(ids)} chunk(s)")
            print(f"total: {total}")
        elif cmd == "learn":
            raw = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
            try:
                messages: Any = json.loads(raw)
            except json.JSONDecodeError:
                messages = raw
            _dump(mem.add_messages(messages, infer=not args.no_infer, keep_raw=args.raw,
                                   source=None if args.file == "-" else args.file))
        elif cmd == "search":
            results = mem.recall(
                args.query, k=args.k, namespace=search_ns, kinds=args.kind, filters=_parse_meta(args.filter) or None,
                since=args.since, as_of=args.as_of, alpha=args.alpha, mmr=args.mmr, rerank=args.rerank or None,
            )
            if args.json:
                _dump([r.to_dict() for r in results])
            else:
                for r in results:
                    print(f"{r.score:.3f}  [{r.memory.kind}] {r.memory.id[:8]}  {r.memory.text[:200]}")
                if not results:
                    print("(no results)")
        elif cmd == "context":
            print(mem.build_context(args.query, k=args.k, max_chars=args.max_chars, namespace=search_ns) or "(empty)")
        elif cmd == "list":
            items = mem.list(kinds=args.kind, limit=args.limit, include_superseded=args.all)
            if args.json:
                _dump([m.to_dict() for m in items])
            else:
                for m in items:
                    flag = "" if m.active else " (superseded)"
                    print(f"{m.id[:8]}  [{m.kind}] imp={m.importance:.2f}{flag}  {m.text[:200]}")
        elif cmd == "show":
            ids = _resolve_ids(mem, [args.id])
            if not ids or (m := mem.get(ids[0])) is None:
                print("not found", file=sys.stderr)
                return 1
            _dump({**m.to_dict(), "links": mem.links(m.id), "history": mem.history(m.id)})
        elif cmd == "supersede":
            ids = _resolve_ids(mem, [args.id])
            if not ids:
                return 1
            print(mem.supersede(ids[0], args.text, reason=args.reason) or "invalidated")
        elif cmd == "delete":
            print(f"deleted: {mem.forget(_resolve_ids(mem, args.ids))}")
        elif cmd == "core":
            if args.core_cmd == "list":
                _dump(mem.core(namespace=search_ns))
            elif args.core_cmd == "set":
                mem.core_set(args.key, args.value)
                print("ok")
            elif args.core_cmd == "get":
                print(mem.core_get(args.key) or "")
            else:
                print("deleted" if mem.core_delete(args.key) else "not found")
        elif cmd == "reflect":
            _dump(mem.reflect(since=args.since, min_items=args.min_items))
        elif cmd == "prune":
            _dump(mem.prune(max_items=args.max_items, superseded_days=args.superseded_days, dry_run=args.dry_run))
        elif cmd == "export":
            n = mem.export_jsonl(args.path, namespace=search_ns or args.namespace, include_embeddings=args.embeddings)
            print(f"exported: {n}")
        elif cmd == "import":
            print(f"imported: {mem.import_jsonl(args.path, namespace=args.namespace)}")
        elif cmd == "reembed":
            print(f"re-embedded: {mem.reembed(get_embedder(args.new_embedder))}")
        elif cmd == "stats":
            _dump(mem.stats())
        elif cmd == "namespaces":
            print("\n".join(mem.namespaces()))
        elif cmd == "vacuum":
            mem.vacuum()
            print("ok")
        elif cmd == "config":
            _dump({**vars(cfg), "config_file": str(Path(args.config).expanduser() if args.config else config_path())})
        elif cmd == "serve":  # pragma: no cover - blocking
            from .server import serve

            serve(mem, host=args.host, port=args.port)
        elif cmd == "mcp":  # pragma: no cover - blocking
            from .mcp_server import build_server

            build_server(mem).run()
    finally:
        mem.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
