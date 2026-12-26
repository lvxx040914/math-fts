"""Feature extraction from normalized MathNode ASTs: hashes, subtree fingerprints, path-grams, and op vectors."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

from .ast_nodes import (
    BigOpNode,
    ConstNode,
    FracNode,
    FuncNode,
    MathNode,
    NumberNode,
    OpNode,
    PowerNode,
    RelNode,
    SqrtNode,
    SubNode,
    UnaryOpNode,
    VarNode,
)
from .normalizer import NormalizedFormula, normalize_ast


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _node_label(node: MathNode) -> str:
    if isinstance(node, NumberNode):
        return f"NUM_{node.value.replace('.', 'd').replace('-', 'm')}"
    if isinstance(node, VarNode):
        return f"VAR_{node.name}"
    if isinstance(node, ConstNode):
        return f"CONST_{node.name}"
    if isinstance(node, UnaryOpNode):
        return f"U_{node.op}"
    if isinstance(node, OpNode):
        return f"OP_{node.op}"
    if isinstance(node, FracNode):
        return "FRAC"
    if isinstance(node, SqrtNode):
        return "ROOT" if node.index is not None else "SQRT"
    if isinstance(node, PowerNode):
        return "POW"
    if isinstance(node, SubNode):
        return "SUB"
    if isinstance(node, FuncNode):
        return f"FN_{node.name}"
    if isinstance(node, BigOpNode):
        return f"BIG_{node.op}"
    if isinstance(node, RelNode):
        op_tok = (
            node.op.replace("=", "eq")
            .replace("<", "lt")
            .replace(">", "gt")
            .replace("!", "ne")
        )
        return f"REL_{op_tok}"
    return node.kind()


def _op_token(node: MathNode) -> str | None:
    if isinstance(node, (OpNode, UnaryOpNode)):
        return f"{node.kind()}:{node.op}"
    if isinstance(node, (FracNode, SqrtNode, PowerNode, SubNode)):
        return node.kind()
    if isinstance(node, FuncNode):
        return f"fn:{node.name}"
    if isinstance(node, BigOpNode):
        return f"big:{node.op}"
    if isinstance(node, RelNode):
        return f"rel:{node.op}"
    if isinstance(node, ConstNode):
        return f"const:{node.name}"
    return None


def _extract_path_grams(root: MathNode, prefix: str) -> list[str]:
    """Extracts 1-hop, 2-hop, and 3-hop parent->child structural path tokens (FTS5-safe alphanumeric)."""
    grams: list[str] = []

    def clean(lbl: str) -> str:
        return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in lbl)

    def walk(node: MathNode, ancestors: tuple[str, ...]) -> None:
        lbl = clean(_node_label(node))
        # 1-hop node label token
        grams.append(f"{prefix}1_{lbl}")
        if ancestors:
            p1 = ancestors[-1]
            grams.append(f"{prefix}2_{p1}__{lbl}")
        if len(ancestors) >= 2:
            p2, p1 = ancestors[-2], ancestors[-1]
            grams.append(f"{prefix}3_{p2}__{p1}__{lbl}")
        nxt = (ancestors + (lbl,))[-2:]
        for ch in node.children():
            walk(ch, nxt)

    walk(root, ())
    return grams


def _collect_subtrees(root: MathNode, max_nodes: int = 48) -> tuple[list[str], list[str], list[str]]:
    """Collects exact, semi-alpha, and alpha hashes for all non-trivial subtrees (size >= 2)."""
    exact_subs: set[str] = set()
    semi_subs: set[str] = set()
    alpha_subs: set[str] = set()
    count = 0

    def tree_size(n: MathNode) -> int:
        return 1 + sum(tree_size(c) for c in n.children())

    def walk(n: MathNode) -> None:
        nonlocal count
        if count >= max_nodes:
            return
        kids = n.children()
        if kids:
            count += 1
            if tree_size(n) >= 2:
                nf = normalize_ast(n)
                exact_subs.add(_short_hash(nf.exact.to_sexpr()))
                semi_subs.add(_short_hash(nf.semi_alpha.to_sexpr()))
                alpha_subs.add(_short_hash(nf.alpha.to_sexpr()))
            for c in kids:
                walk(c)

    walk(root)
    return sorted(exact_subs), sorted(semi_subs), sorted(alpha_subs)


def _count_nodes(node: MathNode) -> int:
    return 1 + sum(_count_nodes(c) for c in node.children())


def _op_frequencies(node: MathNode) -> dict[str, int]:
    counter: Counter[str] = Counter()

    def walk(n: MathNode) -> None:
        tok = _op_token(n)
        if tok:
            counter[tok] += 1
        for c in n.children():
            walk(c)

    walk(node)
    return dict(counter)


@dataclass(frozen=True)
class FormulaFeatures:
    exact_sexpr: str
    semi_alpha_sexpr: str
    alpha_sexpr: str
    exact_hash: str
    semi_alpha_hash: str
    alpha_hash: str
    sub_exact_hashes: tuple[str, ...]
    sub_semi_hashes: tuple[str, ...]
    sub_alpha_hashes: tuple[str, ...]
    path_grams: tuple[str, ...]
    op_counts: dict[str, int]
    node_count: int

    def path_grams_text(self) -> str:
        # Deduplicate preserving bounded frequency (cap 3x per token to keep FTS5 compact)
        seen: Counter[str] = Counter()
        out: list[str] = []
        for g in self.path_grams:
            if seen[g] < 2:
                seen[g] += 1
                out.append(g)
        return " ".join(out)

    def subtree_tokens_text(self) -> str:
        toks = (
            [f"SE_{h}" for h in self.sub_exact_hashes]
            + [f"SS_{h}" for h in self.sub_semi_hashes]
            + [f"SA_{h}" for h in self.sub_alpha_hashes]
        )
        return " ".join(toks)

    def op_counts_json(self) -> str:
        return json.dumps(self.op_counts, separators=(",", ":"), sort_keys=True)


def extract_features(ast: MathNode) -> FormulaFeatures:
    nf: NormalizedFormula = normalize_ast(ast)
    exact_s = nf.exact.to_sexpr()
    semi_s = nf.semi_alpha.to_sexpr()
    alpha_s = nf.alpha.to_sexpr()

    e_hash = _short_hash(exact_s)
    s_hash = _short_hash(semi_s)
    a_hash = _short_hash(alpha_s)

    sub_e, sub_s, sub_a = _collect_subtrees(nf.exact)
    grams = (
        _extract_path_grams(nf.exact, "E")
        + _extract_path_grams(nf.semi_alpha, "S")
        + _extract_path_grams(nf.alpha, "A")
    )
    ops = _op_frequencies(nf.exact)
    ncount = _count_nodes(nf.exact)

    return FormulaFeatures(
        exact_sexpr=exact_s,
        semi_alpha_sexpr=semi_s,
        alpha_sexpr=alpha_s,
        exact_hash=e_hash,
        semi_alpha_hash=s_hash,
        alpha_hash=a_hash,
        sub_exact_hashes=tuple(sub_e),
        sub_semi_hashes=tuple(sub_s),
        sub_alpha_hashes=tuple(sub_a),
        path_grams=tuple(grams),
        op_counts=ops,
        node_count=ncount,
    )
