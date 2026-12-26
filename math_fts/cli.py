"""Command-line interface for math-fts: `math-fts index`, `math-fts search`, `math-fts bench`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

from .indexer import FormulaRecord, MathIndexer
from .searcher import MathSearcher


def _cmd_index(args: argparse.Namespace) -> int:
    records: list[FormulaRecord] = []
    with open(args.input, "r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(
                FormulaRecord(
                    doc_id=str(obj.get("doc_id") or f"doc_{i}"),
                    formula_idx=int(obj.get("formula_idx") or 0),
                    source=str(obj.get("source") or "default"),
                    title=str(obj.get("title") or ""),
                    url=str(obj.get("url") or ""),
                    raw_latex=str(obj.get("latex") or obj.get("raw_latex") or ""),
                )
            )

    t0 = time.perf_counter()
    with MathIndexer(args.db) as idx:
        stats = idx.add_records(records)
        idx.finalize_compact()
    elapsed = round(time.perf_counter() - t0, 3)
    size_kb = round(os.path.getsize(args.db) / 1024, 1) if os.path.isfile(args.db) else 0.0
    print(json.dumps({"ok": True, **stats, "elapsed_s": elapsed, "db_size_kb": size_kb}, ensure_ascii=False))
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    with MathSearcher(args.db) as searcher:
        res = searcher.search(args.query, limit=args.limit, source=args.source)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    count = max(100, int(args.count))
    templates = [
        r"\frac{1}{2} x^2 + C",
        r"0.5 t^2 + k",
        r"\int_{-\infty}^{\infty} e^{-x^2} dx = \sqrt{\pi}",
        r"\int e^{-u^2} du",
        r"\lim_{x \to 0} \frac{\sin x}{x} = 1",
        r"a + b = c",
        r"c^2 = a^2 + b^2 - 2ab\cos C",
        r"\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1",
        r"\sum_{n=0}^{\infty} \frac{x^n}{n!} = e^x",
        r"\int u dv = uv - \int v du",
        r"\sqrt[3]{x^2 + 1}",
        r"\ln(1 + x) = x - \frac{x^2}{2} + \frac{x^3}{3}",
    ]
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "bench.db")
        recs = [
            FormulaRecord(
                doc_id=f"bench_{i}",
                raw_latex=templates[i % len(templates)],
                title=f"Formula #{i}",
            )
            for i in range(count)
        ]
        t0 = time.perf_counter()
        with MathIndexer(db_path) as idx:
            stats = idx.add_records(recs)
            idx.finalize_compact()
        index_s = time.perf_counter() - t0
        db_kb = os.path.getsize(db_path) / 1024.0

        queries = [
            r"\frac{1}{2}x^2",
            r"\int e^{-x^2} dx",
            r"b + a = c",
            r"\lim_{t \to 0} \frac{\sin t}{t}",
            r"\frac{u^2}{p^2} + \frac{v^2}{q^2} = 1",
            r"z^2 = x^2 + y^2 - 2xy\cos \theta",
        ]
        times_ms = []
        with MathSearcher(db_path) as s:
            for q in queries:
                res = s.search(q, limit=10)
                times_ms.append(float(res["took_ms"]))

        out = {
            "formulas_indexed": stats["indexed"],
            "index_time_s": round(index_s, 3),
            "index_size_kb": round(db_kb, 1),
            "queries": len(queries),
            "avg_query_ms": round(sum(times_ms) / len(times_ms), 2),
            "max_query_ms": round(max(times_ms), 2),
        }
        print(json.dumps(out, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="math-fts", description="LaTeX AST structural formula search engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build SQLite formula index from JSONL")
    p_idx.add_argument("--input", "-i", required=True, help="Input JSONL file with {doc_id, latex, title, url}")
    p_idx.add_argument("--db", "-d", required=True, help="Output SQLite DB path")
    p_idx.set_defaults(func=_cmd_index)

    p_s = sub.add_parser("search", help="Search formulas structurally")
    p_s.add_argument("--db", "-d", required=True, help="SQLite DB path")
    p_s.add_argument("--query", "-q", required=True, help="LaTeX formula query")
    p_s.add_argument("--limit", "-n", type=int, default=10)
    p_s.add_argument("--source", default=None)
    p_s.set_defaults(func=_cmd_search)

    p_b = sub.add_parser("bench", help="Run synthetic indexing & query latency benchmark")
    p_b.add_argument("--count", "-c", type=int, default=5000, help="Number of formulas to index")
    p_b.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
