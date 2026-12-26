"""Hybrid AST structural formula searcher powered by SQLite indexes + FTS5 path-grams."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

from .features import FormulaFeatures, extract_features
from .parser import parse_latex


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    formula_idx: int
    source: str
    title: str
    url: str
    raw_latex: str
    exact_sexpr: str
    alpha_sexpr: str
    score: float
    match_type: str  # "exact" | "alpha" | "subtree" | "approx"

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "formula_idx": self.formula_idx,
            "source": self.source,
            "title": self.title,
            "url": self.url,
            "raw_latex": self.raw_latex,
            "exact_sexpr": self.exact_sexpr,
            "alpha_sexpr": self.alpha_sexpr,
            "score": round(self.score, 4),
            "match_type": self.match_type,
        }


def _op_cosine(a: dict[str, int], b: dict[str, int]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    if dot == 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if (na > 0 and nb > 0) else 0.0


def _size_similarity(n1: int, n2: int) -> float:
    hi = max(n1, n2, 1)
    lo = min(n1, n2)
    return lo / hi


def search_connection(
    conn: sqlite3.Connection,
    query_latex: str,
    limit: int = 15,
    source: str | None = None,
) -> dict[str, Any]:
    """Executes hybrid structural formula search on an open SQLite connection."""
    t0 = time.perf_counter()
    limit = max(1, min(50, int(limit or 15)))
    raw_q = (query_latex or "").strip()

    if not raw_q:
        return {
            "query": raw_q,
            "parsed": None,
            "warnings": [],
            "took_ms": round((time.perf_counter() - t0) * 1000, 2),
            "results": [],
        }

    pr = parse_latex(raw_q)
    if pr.ast is None:
        return {
            "query": raw_q,
            "parsed": None,
            "warnings": list(pr.warnings),
            "took_ms": round((time.perf_counter() - t0) * 1000, 2),
            "results": [],
        }

    qfeat: FormulaFeatures = extract_features(pr.ast)
    src_clause = " AND f.source = ?" if source else ""
    src_params = [source] if source else []

    # Candidate map: formula_row_id -> (row_tuple, best_match_type, base_score)
    candidates: dict[int, tuple[tuple, str, float]] = {}

    def record_rows(rows: list[tuple], match_type: str, base_score: float) -> None:
        for row in rows:
            fid = int(row[0])
            prev = candidates.get(fid)
            if prev is None or base_score > prev[2]:
                candidates[fid] = (row, match_type, base_score)

    cols = (
        "f.id, f.doc_id, f.formula_idx, f.source, f.title, f.url, f.raw_latex, "
        "f.exact_sexpr, f.alpha_sexpr, f.op_counts_json, f.node_count"
    )

    # Tier 1: Exact AST isomorphism (score 1.00)
    rows_exact = conn.execute(
        f"SELECT {cols} FROM formulas f WHERE f.exact_hash = ?{src_clause} LIMIT ?",
        [qfeat.exact_hash, *src_params, limit * 3],
    ).fetchall()
    record_rows(rows_exact, "exact", 1.0)

    # Tier 2a: Semi-alpha isomorphism (variable rename + canonical numeric match, e.g. \frac{1}{2}x^2 == 0.5 t^2)
    rows_semi = conn.execute(
        f"SELECT {cols} FROM formulas f WHERE f.semi_alpha_hash = ?{src_clause} LIMIT ?",
        [qfeat.semi_alpha_hash, *src_params, limit * 3],
    ).fetchall()
    record_rows(rows_semi, "alpha", 0.93)

    # Tier 2b: Full alpha isomorphism (variable rename + NUM generalization)
    rows_alpha = conn.execute(
        f"SELECT {cols} FROM formulas f WHERE f.alpha_hash = ?{src_clause} LIMIT ?",
        [qfeat.alpha_hash, *src_params, limit * 3],
    ).fetchall()
    record_rows(rows_alpha, "alpha", 0.88)

    # Tier 3: Subtree structural match (query root appears as a subtree of a larger indexed formula)
    if len(candidates) < limit * 2:
        sub_tokens = [
            f"SE_{qfeat.exact_hash}",
            f"SS_{qfeat.semi_alpha_hash}",
            f"SA_{qfeat.alpha_hash}",
        ]
        # Also include top non-trivial query subtrees (e.g. integrand body e^{-x^2} inside \int e^{-x^2} dx)
        for h in qfeat.sub_semi_hashes[:6]:
            if h != qfeat.semi_alpha_hash:
                sub_tokens.append(f"SS_{h}")
        for h in qfeat.sub_alpha_hashes[:6]:
            if h != qfeat.alpha_hash:
                sub_tokens.append(f"SA_{h}")

        sub_expr = " OR ".join(dict.fromkeys(sub_tokens))
        if sub_expr:
            try:
                rows_sub = conn.execute(
                    f"""
                    SELECT {cols}, bm25(formula_fts) AS r
                    FROM formula_fts
                    JOIN formulas f ON f.id = formula_fts.rowid
                    WHERE formula_fts MATCH ?{src_clause}
                    ORDER BY r
                    LIMIT ?
                    """,
                    [f"sub_hashes : ({sub_expr})", *src_params, limit * 4],
                ).fetchall()
                for row in rows_sub:
                    base = 0.78 if f"SE_{qfeat.exact_hash}" in sub_expr else 0.74
                    record_rows([row[:-1]], "subtree", base)
            except sqlite3.OperationalError:
                pass

    # Tier 4: Path-gram structural approximation via FTS5 BM25
    if len(candidates) < limit * 2:
        # Prefer informative 2-hop and 3-hop path-grams first
        informative = [g for g in qfeat.path_grams if g.startswith(("S3_", "A3_", "E3_", "S2_", "A2_", "E2_"))]
        if not informative:
            informative = list(qfeat.path_grams)
        uniq_grams = list(dict.fromkeys(informative))[:18]
        if uniq_grams:
            gram_expr = " OR ".join(uniq_grams)
            try:
                rows_pg = conn.execute(
                    f"""
                    SELECT {cols}, bm25(formula_fts) AS r
                    FROM formula_fts
                    JOIN formulas f ON f.id = formula_fts.rowid
                    WHERE formula_fts MATCH ?{src_clause}
                    ORDER BY r
                    LIMIT ?
                    """,
                    [f"path_grams : ({gram_expr})", *src_params, limit * 5],
                ).fetchall()
                for idx, row in enumerate(rows_pg):
                    rank_decay = max(0.0, 0.14 - idx * 0.004)
                    record_rows([row[:-1]], "approx", 0.42 + rank_decay)
            except sqlite3.OperationalError:
                pass

    # Hybrid reranking: tier base score + operator cosine + tree size closeness
    scored: list[SearchHit] = []
    seen_docs: set[str] = set()
    raw_scored: list[SearchHit] = []

    for _fid, (row, mtype, base) in candidates.items():
        try:
            ops = json.loads(row[9]) if row[9] else {}
        except Exception:
            ops = {}
        op_cos = _op_cosine(qfeat.op_counts, ops)
        sz_sim = _size_similarity(qfeat.node_count, int(row[10] or 1))

        if mtype == "exact":
            final_score = 1.0
        elif mtype == "alpha":
            final_score = min(0.99, base + 0.04 * op_cos + 0.02 * sz_sim)
        elif mtype == "subtree":
            # Boost subtrees whose exact_hash or semi_alpha_hash directly contains query
            final_score = min(0.86, 0.64 + 0.14 * op_cos + 0.08 * sz_sim)
        else:
            final_score = min(0.68, base * 0.65 + 0.25 * op_cos + 0.10 * sz_sim)

        raw_scored.append(
            SearchHit(
                doc_id=str(row[1]),
                formula_idx=int(row[2]),
                source=str(row[3]),
                title=str(row[4]),
                url=str(row[5]),
                raw_latex=str(row[6]),
                exact_sexpr=str(row[7]),
                alpha_sexpr=str(row[8]),
                score=final_score,
                match_type=mtype,
            )
        )

    raw_scored.sort(key=lambda h: (-h.score, len(h.raw_latex), h.doc_id))

    # Deduplicate by doc_id keeping the highest-scoring formula match per document
    for hit in raw_scored:
        if hit.doc_id in seen_docs:
            continue
        seen_docs.add(hit.doc_id)
        scored.append(hit)
        if len(scored) >= limit:
            break

    return {
        "query": raw_q,
        "parsed": {
            "exact_sexpr": qfeat.exact_sexpr,
            "semi_alpha_sexpr": qfeat.semi_alpha_sexpr,
            "alpha_sexpr": qfeat.alpha_sexpr,
            "exact_hash": qfeat.exact_hash,
            "semi_alpha_hash": qfeat.semi_alpha_hash,
            "alpha_hash": qfeat.alpha_hash,
            "node_count": qfeat.node_count,
            "ast": pr.ast.to_dict(),
        },
        "warnings": list(pr.warnings),
        "took_ms": round((time.perf_counter() - t0) * 1000, 2),
        "results": [h.to_dict() for h in scored],
    }


class MathSearcher:
    """Read-only SQLite formula searcher context manager."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        uri = f"file:{db_path}?mode=ro"
        self.conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        self.conn.execute("PRAGMA query_only = ON;")

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None  # type: ignore[assignment]

    def __enter__(self) -> MathSearcher:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def search(self, query_latex: str, limit: int = 15, source: str | None = None) -> dict[str, Any]:
        return search_connection(self.conn, query_latex, limit=limit, source=source)
