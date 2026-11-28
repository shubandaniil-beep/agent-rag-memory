"""Throughput/latency benchmark with synthetic data.

    python scripts/bench.py --n 10000 --dim 384
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from agentmem import AgentMemory, CallableEmbedder

VOCAB = [f"w{i}" for i in range(5000)]
ZIPF = np.array([1 / (i + 1) for i in range(len(VOCAB))])
ZIPF /= ZIPF.sum()


def sentence(rng: np.random.Generator, n: int) -> str:
    return " ".join(rng.choice(VOCAB, size=n, p=ZIPF))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--queries", type=int, default=200)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    # random vectors stand in for a neural embedder of the same size (we measure the store, not the model)
    emb = CallableEmbedder(lambda xs: rng.standard_normal((len(xs), args.dim)), dim=args.dim, name=f"rand-{args.dim}")
    texts = [sentence(rng, 20) for _ in range(args.n)]

    with tempfile.TemporaryDirectory() as d, AgentMemory(Path(d) / "bench.db", emb) as mem:
        t0 = time.perf_counter()
        mem.remember_many(texts[:-1000])
        bulk = (args.n - 1000) / (time.perf_counter() - t0)
        t0 = time.perf_counter()
        for t in texts[-1000:]:
            mem.remember(t)
        single = 1000 / (time.perf_counter() - t0)

        mem.recall("warm up cache")
        lat = []
        for _ in range(args.queries):
            q = sentence(rng, 5)
            t1 = time.perf_counter()
            mem.recall(q, k=10, touch=False)
            lat.append((time.perf_counter() - t1) * 1000)
        lat.sort()
        size_mb = (Path(d) / "bench.db").stat().st_size / 1e6
        print(f"n={args.n} dim={args.dim}")
        print(f"insert (remember_many, dedup on): {bulk:,.0f}/s; single remember(): {single:,.0f}/s")
        print(f"recall k=10 (hybrid): p50 {statistics.median(lat):.1f} ms, p95 {lat[int(len(lat) * 0.95)]:.1f} ms")
        print(f"db size: {size_mb:.1f} MB")


if __name__ == "__main__":
    main()
