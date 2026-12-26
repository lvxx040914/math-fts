"""Single-file SQLite + FTS5 structural math formula indexer."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from typing import Iterable

from .features import FormulaFeatures, extract_features
from .parser import parse_latex

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS formulas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL,
    formula_idx INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'default',
    title TEXT NOT NULL DEFAULT '',
    url TEXT NOT NULL DEFAULT '',
    raw_latex TEXT NOT NULL,
    exact_sexpr TEXT NOT NULL,
    alpha_sexpr TEXT NOT NULL,
    exact_hash TEXT NOT NULL,
    semi_alpha_hash TEXT NOT NULL,
    alpha_hash TEXT NOT NULL,
    op_counts_json TEXT NOT NULL,
    node_count INTEGER NOT NULL DEFAULT 1,
    UNIQUE(doc_id, formula_idx)
);

CREATE INDEX IF NOT EXISTS idx_formulas_exact ON formulas(exact_hash);
CREATE INDEX IF NOT EXISTS idx_formulas_semi ON formulas(semi_alpha_hash);
CREATE INDEX IF NOT EXISTS idx_formulas_alpha ON formulas(alpha_hash);
CREATE INDEX IF NOT EXISTS idx_formulas_doc ON formulas(doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS formula_fts USING fts5(
    path_grams,
    sub_hashes,
    tokenize='unicode61 tokenchars _'
);

CREATE TABLE IF NOT EXISTS index_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class FormulaRecord:
    doc_id: str
    raw_latex: str
    formula_idx: int = 0
    source: str = "default"
    title: str = ""
    url: str = ""


class MathIndexer:
    """Builds or updates a single-file SQLite + FTS5 structural formula index."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.executescript(SCHEMA_SQL)
        self.conn.commit()

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None  # type: ignore[assignment]

    def __enter__(self) -> MathIndexer:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def add_records(self, records: Iterable[FormulaRecord], batch_size: int = 1000) -> dict[str, int]:
        """Parses, normalizes, and indexes an iterable of FormulaRecords in batches."""
        indexed = 0
        skipped = 0
        warnings_count = 0
        cur = self.conn.cursor()

        pending = 0
        for rec in records:
            raw = (rec.raw_latex or "").strip()
            if not raw or len(raw) > 2000:
                skipped += 1
                continue
            pr = parse_latex(raw)
            warnings_count += len(pr.warnings)
            if pr.ast is None:
                skipped += 1
                continue
            feat: FormulaFeatures = extract_features(pr.ast)
            if feat.node_count < 2:
                # Skip trivial single-token atoms like "$x$" or "$2$"
                skipped += 1
                continue

            # Replace existing entry if same (doc_id, formula_idx)
            old_row = cur.execute(
                "SELECT id FROM formulas WHERE doc_id = ? AND formula_idx = ?",
                (rec.doc_id, rec.formula_idx),
            ).fetchone()
            if old_row is not None:
                old_id = old_row[0]
                cur.execute("DELETE FROM formula_fts WHERE rowid = ?", (old_id,))
                cur.execute("DELETE FROM formulas WHERE id = ?", (old_id,))

            cur.execute(
                """
                INSERT INTO formulas (
                    doc_id, formula_idx, source, title, url, raw_latex,
                    exact_sexpr, alpha_sexpr, exact_hash, semi_alpha_hash, alpha_hash,
                    op_counts_json, node_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.doc_id,
                    rec.formula_idx,
                    rec.source,
                    rec.title,
                    rec.url,
                    raw,
                    feat.exact_sexpr,
                    feat.alpha_sexpr,
                    feat.exact_hash,
                    feat.semi_alpha_hash,
                    feat.alpha_hash,
                    feat.op_counts_json(),
                    feat.node_count,
                ),
            )
            rowid = cur.lastrowid
            cur.execute(
                "INSERT INTO formula_fts(rowid, path_grams, sub_hashes) VALUES (?, ?, ?)",
                (rowid, feat.path_grams_text(), feat.subtree_tokens_text()),
            )
            indexed += 1
            pending += 1
            if pending >= batch_size:
                self.conn.commit()
                pending = 0

        if pending > 0:
            self.conn.commit()

        return {"indexed": indexed, "skipped": skipped, "warnings": warnings_count}

    def finalize_compact(self) -> None:
        """Optimizes FTS5 segments and switches to DELETE journal mode for clean atomic os.replace."""
        self.conn.execute("INSERT INTO formula_fts(formula_fts) VALUES ('optimize');")
        self.conn.commit()
        self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        self.conn.execute("PRAGMA journal_mode=DELETE;")
        self.conn.commit()
