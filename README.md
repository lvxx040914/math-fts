# math-fts

**Zero-Dependency Pure-Python LaTeX AST Structural Formula Search Engine** — hand-written recursive-descent LaTeX parser, algebraic/$\alpha$-renaming AST normalizer, and SQLite FTS5 path-gram hybrid retrieval.

Plain full-text search fails on mathematical notation: searching `\frac{1}{2}x^2` misses `0.5 t^2`, searching `a + b = c` misses `z = y + x`, and searching `\int e^{-x^2} dx` misses `\int_{-\infty}^{\infty} e^{-t^2} dt`. `math-fts` parses LaTeX into an Operator Tree (OPT/AST), normalizes structural equivalences, and indexes multi-hop tree path-grams into a single portable SQLite file.

## Architecture

```text
LaTeX String
   │
   ▼  math_fts/lexer.py + parser.py (Hand-written recursive descent, zero regex parsing)
Operator Tree (AST)  ──► fault-tolerant recovery on malformed/incomplete LaTeX
   │
   ▼  math_fts/normalizer.py
3 Canonical Views:
  1. exact      : strip \displaystyle/\left/\right, \frac{1}{2} -> 0.5, commutative sort (+, *, =)
  2. semi_alpha : α-rename variables (V0, V1, ...) preserving numeric literals (\frac{1}{2}x^2 == 0.5 t^2)
  3. alpha      : α-rename variables + generalize numbers -> NUM (structural isomorphism)
   │
   ▼  math_fts/features.py + indexer.py
Single-File SQLite + FTS5:
  • exact_hash / semi_alpha_hash / alpha_hash B-tree indexes
  • subtree hash tokens (SE_*, SS_*, SA_*) + 1–3 hop parent→child path-grams in FTS5
  • operator frequency vector for cosine reranking
```

## Retrieval Ranking Tiers

| Tier | Match Type | Example Query → Matched Formula | Score Range |
| :---: | :--- | :--- | :---: |
| 1 | `exact` | `\frac{1}{2} x^2` → `0.5 x^{2}` | `1.00` |
| 2 | `alpha` | `\frac{1}{2} x^2` → `0.5 t^2`, `a + b = c` → `z = y + x` | `0.88 – 0.99` |
| 3 | `subtree` | `\int e^{-x^2} dx` → `\int_{-\infty}^{\infty} e^{-t^2} dt = \sqrt{\pi}` | `0.64 – 0.86` |
| 4 | `approx` | Path-gram FTS5 BM25 + operator cosine similarity | `0.20 – 0.68` |

## Benchmark (Pure Python 3, Zero Third-Party Runtime Deps)

Measured via `python3 -m math_fts.cli bench --count 10000`:

| Metric | Value |
| :--- | :--- |
| Formulas Indexed | `10,000` |
| Index Build Time | `2.97 s` (~`3,370` formulas/s) |
| Compact SQLite Index Size | `34.0 MB` (`34,836 KB`) |
| Average Query Latency (6 structural queries) | **`1.58 ms`** |
| Max Query Latency | **`5.43 ms`** |

## Quickstart & CLI

```bash
# Run full test suite (45 tests)
pytest -v

# Index a JSONL corpus ({doc_id, latex, title, url})
python3 -m math_fts.cli index -i corpus.jsonl -d math_index.db

# Structural search
python3 -m math_fts.cli search -d math_index.db -q '\frac{1}{2}x^2' -n 10

# Run built-in benchmark
python3 -m math_fts.cli bench --count 10000
```

```python
from math_fts import FormulaRecord, MathIndexer, MathSearcher

with MathIndexer("math.db") as idx:
    idx.add_records([
        FormulaRecord(doc_id="ex1", raw_latex=r"0.5 t^2", title="Quadratic"),
        FormulaRecord(doc_id="ex2", raw_latex=r"\int_{-\infty}^{\infty} e^{-u^2} du = \sqrt{\pi}", title="Gaussian"),
    ])
    idx.finalize_compact()

with MathSearcher("math.db") as searcher:
    print(searcher.search(r"\frac{1}{2} x^2"))
```

## License

MIT
