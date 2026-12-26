"""math-fts: Pure-Python LaTeX AST structural formula search engine."""

from .ast_nodes import (
    BigOpNode,
    ConstNode,
    FracNode,
    FuncNode,
    MathNode,
    NumberNode,
    OpNode,
    ParseResult,
    PowerNode,
    RelNode,
    SqrtNode,
    SubNode,
    UnaryOpNode,
    VarNode,
)
from .features import FormulaFeatures, extract_features
from .indexer import FormulaRecord, MathIndexer
from .normalizer import NormalizedFormula, canonicalize_number, normalize_ast, normalize_exact
from .parser import parse_latex
from .searcher import MathSearcher, SearchHit, search_connection

__all__ = [
    "BigOpNode",
    "ConstNode",
    "FormulaFeatures",
    "FormulaRecord",
    "FracNode",
    "FuncNode",
    "MathIndexer",
    "MathNode",
    "MathSearcher",
    "NormalizedFormula",
    "NumberNode",
    "OpNode",
    "ParseResult",
    "PowerNode",
    "RelNode",
    "SearchHit",
    "SqrtNode",
    "SubNode",
    "UnaryOpNode",
    "VarNode",
    "canonicalize_number",
    "extract_features",
    "normalize_ast",
    "normalize_exact",
    "parse_latex",
    "search_connection",
]
