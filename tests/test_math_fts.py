"""Comprehensive pytest suite (>= 45 tests) for math-fts."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from math_fts import (
    BigOpNode,
    ConstNode,
    FormulaRecord,
    FracNode,
    FuncNode,
    MathIndexer,
    MathSearcher,
    OpNode,
    PowerNode,
    RelNode,
    SqrtNode,
    SubNode,
    extract_features,
    normalize_ast,
    parse_latex,
)
from math_fts.cli import main as cli_main


# ---------- 1. Lexer & Recursive-Descent Parser Tests (14 tests) ----------

def test_parse_simple_fraction():
    pr = parse_latex(r"\frac{a}{b}")
    assert isinstance(pr.ast, FracNode)
    assert pr.warnings == ()


def test_parse_nested_fraction_and_dfrac():
    pr = parse_latex(r"\dfrac{1 + \frac{x}{2}}{y - 1}")
    assert isinstance(pr.ast, FracNode)
    assert isinstance(pr.ast.num, OpNode)
    assert pr.warnings == ()


def test_parse_sqrt_and_nth_root():
    r1 = parse_latex(r"\sqrt{x^2 + 1}")
    r2 = parse_latex(r"\sqrt[3]{x + y}")
    assert isinstance(r1.ast, SqrtNode) and r1.ast.index is None
    assert isinstance(r2.ast, SqrtNode) and r2.ast.index is not None


def test_parse_power_and_subscript():
    pr = parse_latex(r"a_{n+1}^2")
    assert isinstance(pr.ast, PowerNode)
    assert isinstance(pr.ast.base, SubNode)


def test_parse_integral_with_limits_and_differential():
    pr = parse_latex(r"\int_{0}^{\infty} e^{-x^2} \, \mathrm{d}x")
    assert isinstance(pr.ast, BigOpNode)
    assert pr.ast.op == "int"
    assert pr.ast.lower is not None and pr.ast.upper is not None
    assert pr.ast.diff_var is not None


def test_parse_sum_and_prod():
    s = parse_latex(r"\sum_{k=1}^{n} k^2")
    p = parse_latex(r"\prod_{i=1}^{m} (1 + x_i)")
    assert isinstance(s.ast, BigOpNode) and s.ast.op == "sum"
    assert isinstance(p.ast, BigOpNode) and p.ast.op == "prod"


def test_parse_limit():
    pr = parse_latex(r"\lim_{x \to 0} \frac{\sin x}{x}")
    assert isinstance(pr.ast, BigOpNode)
    assert pr.ast.op == "lim"
    assert isinstance(pr.ast.lower, RelNode) and pr.ast.lower.op == "to"


def test_parse_trig_log_exp_functions():
    for expr, fn_name in [
        (r"\sin x", "sin"),
        (r"\cos(\theta)", "cos"),
        (r"\tan x", "tan"),
        (r"\ln(1+x)", "ln"),
        (r"\log_2 x", "log"),
        (r"\exp(-x)", "exp"),
    ]:
        pr = parse_latex(expr)
        assert isinstance(pr.ast, FuncNode)
        assert pr.ast.name == fn_name


def test_parse_greek_letters_and_constants():
    pr = parse_latex(r"\alpha + \beta + \pi")
    assert isinstance(pr.ast, OpNode)
    assert any(isinstance(a, ConstNode) and a.name == "pi" for a in pr.ast.args)


def test_parse_relations_coverage():
    for expr, op in [
        (r"a = b", "="),
        (r"a \le b", "<="),
        (r"a \ge b", ">="),
        (r"a \neq b", "!="),
        (r"a \approx b", "approx"),
        (r"x \in A", "in"),
        (r"A \subset B", "subset"),
    ]:
        pr = parse_latex(expr)
        assert isinstance(pr.ast, RelNode)
        assert pr.ast.op == op


def test_parse_implicit_multiplication_2x():
    pr = parse_latex("2x")
    assert isinstance(pr.ast, OpNode) and pr.ast.op == "mul"
    assert len(pr.ast.args) == 2


def test_parse_implicit_multiplication_x_sin_x():
    pr = parse_latex(r"x \sin x")
    assert isinstance(pr.ast, OpNode) and pr.ast.op == "mul"
    assert any(isinstance(a, FuncNode) and a.name == "sin" for a in pr.ast.args)


def test_parse_implicit_multiplication_parentheses():
    pr = parse_latex(r"(a+b)(c+d)")
    assert isinstance(pr.ast, OpNode) and pr.ast.op == "mul"
    assert len(pr.ast.args) == 2


def test_parse_strips_left_right_and_math_delimiters():
    p1 = parse_latex(r"$$\displaystyle \left( \frac{1}{2} \, x^{2} \right)$$")
    p2 = parse_latex(r"\frac{1}{2} x^2")
    assert normalize_ast(p1.ast).exact == normalize_ast(p2.ast).exact


# ---------- 2. Normalization, Commutativity & Alpha Equivalence Tests (12 tests) ----------

def test_normalize_half_fraction_equals_decimal_0_5():
    f1 = extract_features(parse_latex(r"\frac{1}{2} x^2").ast)
    f2 = extract_features(parse_latex(r"0.5 x^2").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_half_x2_semi_alpha_matches_0_5_t2():
    f1 = extract_features(parse_latex(r"\frac{1}{2} x^2").ast)
    f2 = extract_features(parse_latex(r"0.5 t^2").ast)
    assert f1.semi_alpha_hash == f2.semi_alpha_hash
    assert f1.alpha_hash == f2.alpha_hash


def test_normalize_exponent_braces_equivalence():
    f1 = extract_features(parse_latex(r"x^{2} + y^{2}").ast)
    f2 = extract_features(parse_latex(r"x^2 + y^2").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_commutative_addition():
    f1 = extract_features(parse_latex("a + b").ast)
    f2 = extract_features(parse_latex("b + a").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_commutative_multiplication():
    f1 = extract_features(parse_latex("x y").ast)
    f2 = extract_features(parse_latex("y x").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_commutative_equation():
    f1 = extract_features(parse_latex("a + b = c").ast)
    f2 = extract_features(parse_latex("b + a = c").ast)
    f3 = extract_features(parse_latex("c = a + b").ast)
    assert f1.exact_hash == f2.exact_hash == f3.exact_hash


def test_normalize_alpha_equation_commutativity():
    f1 = extract_features(parse_latex("a + b = c").ast)
    f2 = extract_features(parse_latex("z = y + x").ast)
    assert f1.alpha_hash == f2.alpha_hash


def test_normalize_inequality_flip():
    f1 = extract_features(parse_latex(r"a \ge b").ast)
    f2 = extract_features(parse_latex(r"b \le a").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_gaussian_integral_alpha_equivalence():
    f1 = extract_features(parse_latex(r"\int e^{-x^2} dx").ast)
    f2 = extract_features(parse_latex(r"\int e^{-t^2} dt").ast)
    assert f1.semi_alpha_hash == f2.semi_alpha_hash
    assert f1.alpha_hash == f2.alpha_hash


def test_normalize_double_negation_and_unary_plus():
    f1 = extract_features(parse_latex(r"--x + (+y)").ast)
    f2 = extract_features(parse_latex(r"x + y").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_sqrt_index_2_equivalence():
    f1 = extract_features(parse_latex(r"\sqrt[2]{x+1}").ast)
    f2 = extract_features(parse_latex(r"\sqrt{x+1}").ast)
    assert f1.exact_hash == f2.exact_hash


def test_normalize_greek_variants_equivalence():
    f1 = extract_features(parse_latex(r"\varepsilon + \varphi").ast)
    f2 = extract_features(parse_latex(r"\epsilon + \phi").ast)
    assert f1.exact_hash == f2.exact_hash


# ---------- 3. Fault Tolerance & Security Tests (8 tests) ----------

@pytest.mark.parametrize(
    "malformed",
    [
        r"\frac{1}{",
        r"\sqrt{",
        r"x^",
        r"a + + * /",
        r"(((x+1)",
        r"x + 1)))",
        r"\unknowncmd{a}{b}",
        r"\\",
    ],
)
def test_fault_tolerant_malformed_latex_never_crashes(malformed):
    pr = parse_latex(malformed)
    # Must never raise and must return ParseResult
    assert pr is not None


def test_xss_payload_does_not_crash_and_returns_safe_structure():
    payload = "<img src=x onerror=alert(1)>"
    pr = parse_latex(payload)
    assert pr is not None
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "xss.db")
        with MathIndexer(db) as idx:
            idx.add_records([FormulaRecord(doc_id="d1", raw_latex=r"a^2 + b^2 = c^2")])
        with MathSearcher(db) as s:
            res = s.search(payload)
            assert isinstance(res["results"], list)


# ---------- 4. SQLite Indexer, Hybrid Searcher & Ranking Tests (10 tests) ----------

@pytest.fixture()
def sample_index_db():
    records = [
        FormulaRecord(doc_id="q_quad_dec", raw_latex=r"0.5 t^2", title="Quadratic decimal variant"),
        FormulaRecord(doc_id="q_quad_full", raw_latex=r"y = \frac{1}{2} x^2 + 3x + 1", title="Quadratic polynomial"),
        FormulaRecord(doc_id="q_gauss_def", raw_latex=r"\int_{-\infty}^{\infty} e^{-t^2} dt = \sqrt{\pi}", title="Gaussian definite integral"),
        FormulaRecord(doc_id="q_gauss_indef", raw_latex=r"\int e^{-u^2} du", title="Gaussian indefinite integral"),
        FormulaRecord(doc_id="q_comm_eq", raw_latex=r"z = y + x", title="Commutative sum equation"),
        FormulaRecord(doc_id="q_lhopital", raw_latex=r"\lim_{x \to 0} \frac{\sin x}{x} = 1", title="Important limit / L'Hopital"),
        FormulaRecord(doc_id="q_ibp", raw_latex=r"\int u \, dv = uv - \int v \, du", title="Integration by parts"),
        FormulaRecord(doc_id="q_ellipse", raw_latex=r"\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1", title="Standard ellipse equation"),
        FormulaRecord(doc_id="q_cosine", raw_latex=r"c^2 = a^2 + b^2 - 2ab\cos C", title="Law of cosines"),
        FormulaRecord(doc_id="q_taylor_exp", raw_latex=r"\sum_{n=0}^{\infty} \frac{x^n}{n!} = e^x", title="Taylor series for exp"),
    ]
    with tempfile.TemporaryDirectory() as td:
        db = os.path.join(td, "test_math.db")
        with MathIndexer(db) as idx:
            stats = idx.add_records(records)
            assert stats["indexed"] == len(records)
            idx.finalize_compact()
        yield db


def test_search_half_x2_hits_0_5_t2_via_alpha(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"\frac{1}{2} x^2", limit=5)
        ids = [r["doc_id"] for r in res["results"]]
        assert "q_quad_dec" in ids
        assert res["results"][0]["doc_id"] == "q_quad_dec"
        assert res["results"][0]["match_type"] == "alpha"


def test_search_half_x2_also_recalls_subtree_quadratic(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"\frac{1}{2} x^2", limit=5)
        ids = [r["doc_id"] for r in res["results"]]
        assert "q_quad_full" in ids


def test_search_gaussian_integral_recalls_both_indef_and_def(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"\int e^{-x^2} dx", limit=5)
        ids = [r["doc_id"] for r in res["results"]]
        assert "q_gauss_indef" in ids
        assert "q_gauss_def" in ids


def test_search_commutative_equation_hits_renamed_reversed(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search("a + b = c", limit=5)
        assert res["results"][0]["doc_id"] == "q_comm_eq"
        assert res["results"][0]["match_type"] == "alpha"


def test_search_ellipse_variable_substitution(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"\frac{u^2}{p^2} + \frac{v^2}{q^2} = 1", limit=5)
        assert res["results"][0]["doc_id"] == "q_ellipse"
        assert res["results"][0]["match_type"] == "alpha"


def test_search_law_of_cosines_alpha_match(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"z^2 = x^2 + y^2 - 2xy\cos \theta", limit=5)
        assert res["results"][0]["doc_id"] == "q_cosine"


def test_search_lhopital_limit_subtree(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"\lim_{t \to 0} \frac{\sin t}{t}", limit=5)
        ids = [r["doc_id"] for r in res["results"]]
        assert "q_lhopital" in ids


def test_search_exact_outranks_alpha_and_subtree(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search(r"\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1", limit=5)
        assert res["results"][0]["doc_id"] == "q_ellipse"
        assert res["results"][0]["match_type"] == "exact"
        assert res["results"][0]["score"] == 1.0


def test_search_empty_query_returns_clean_empty(sample_index_db):
    with MathSearcher(sample_index_db) as s:
        res = s.search("   ")
        assert res["results"] == []
        assert res["parsed"] is None


def test_cli_index_search_and_bench(capsys):
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.jsonl")
        db = os.path.join(td, "cli.db")
        with open(inp, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"doc_id": "c1", "latex": r"\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1", "title": "Ellipse"}) + "\n")
            fh.write(json.dumps({"doc_id": "c2", "latex": r"0.5 t^2", "title": "Half square"}) + "\n")

        assert cli_main(["index", "-i", inp, "-d", db]) == 0
        out_idx = json.loads(capsys.readouterr().out)
        assert out_idx["indexed"] == 2

        assert cli_main(["search", "-d", db, "-q", r"\frac{1}{2}x^2"]) == 0
        out_s = json.loads(capsys.readouterr().out)
        assert out_s["results"][0]["doc_id"] == "c2"

        assert cli_main(["bench", "-c", "300"]) == 0
        out_b = json.loads(capsys.readouterr().out)
        assert out_b["formulas_indexed"] == 300
        assert out_b["avg_query_ms"] < 50
