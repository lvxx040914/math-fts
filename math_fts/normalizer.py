"""Structural AST normalizer for LaTeX mathematical expressions.

Produces three canonical views of any AST:
  1. `exact`: Layout stripped, numbers canonicalized (e.g. \\frac{1}{2} -> 0.5),
     associative chains flattened, commutative operators (+, *, =, !=, approx) sorted.
  2. `semi_alpha`: Variables alpha-renamed (V0, V1, ...) in canonical structural order
     while preserving concrete small numerical literals/exponents (so \\frac{1}{2}x^2 == 0.5 t^2).
  3. `alpha`: Variables alpha-renamed (V0, V1, ...) AND all numeric literals generalized to NUM
     (so \\frac{1}{2}x^2 matches 3 t^2, 0.5 u^2, etc. structurally).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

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

COMMUTATIVE_OPS = frozenset({"add", "mul"})
COMMUTATIVE_RELS = frozenset({"=", "!=", "approx", "equiv", "sim", "cong", "iff"})


def canonicalize_number(raw: str) -> str:
    """Canonicalizes numeric string: '0.50' -> '0.5', '2.0' -> '2', '.5' -> '0.5'."""
    s = raw.strip()
    try:
        d = Decimal(s)
        if not d.is_finite():
            return s
        # Normalize removing trailing zeros without scientific notation for ordinary magnitudes
        norm = d.normalize()
        if norm == 0:
            return "0"
        tup = norm.as_tuple()
        if abs(tup.exponent) <= 8:
            text = format(norm, "f")
            if "." in text:
                text = text.rstrip("0").rstrip(".")
            return text or "0"
        return str(norm)
    except (InvalidOperation, ValueError):
        return s


def _try_eval_const_frac(num: MathNode, den: MathNode) -> NumberNode | None:
    """Converts simple constant numeric fractions (e.g. \\frac{1}{2}) to canonical decimal 0.5."""
    if isinstance(num, NumberNode) and isinstance(den, NumberNode):
        try:
            a = Decimal(num.value)
            b = Decimal(den.value)
            if b == 0:
                return None
            # Only simplify terminating decimals (denominator factors of 2 and 5) or exact integers
            q = a / b
            if a % b == 0:
                return NumberNode(canonicalize_number(str(int(a // b))))
            # Check clean terminating representation (<= 6 decimal digits)
            bi = int(b)
            if Decimal(bi) == b and bi > 0:
                tmp = bi
                while tmp % 2 == 0:
                    tmp //= 2
                while tmp % 5 == 0:
                    tmp //= 5
                if tmp == 1 and len(str(q.normalize())) <= 10:
                    return NumberNode(canonicalize_number(str(q)))
        except (InvalidOperation, ZeroDivisionError, ValueError):
            return None
    return None


def _structural_key(node: MathNode, ignore_var_names: bool, generalize_nums: bool) -> str:
    """Canonical structural sort key used to order commutative children deterministically."""
    if isinstance(node, NumberNode):
        return "0:NUM" if generalize_nums else f"0:NUM:{node.value}"
    if isinstance(node, ConstNode):
        return f"1:CONST:{node.name}"
    if isinstance(node, VarNode):
        return "2:VAR" if ignore_var_names else f"2:VAR:{node.name}"
    if isinstance(node, UnaryOpNode):
        return f"3:U:{node.op}({_structural_key(node.operand, ignore_var_names, generalize_nums)})"
    if isinstance(node, SubNode):
        return f"4:SUB({_structural_key(node.base, ignore_var_names, generalize_nums)},{_structural_key(node.sub, ignore_var_names, generalize_nums)})"
    if isinstance(node, PowerNode):
        return f"5:POW({_structural_key(node.base, ignore_var_names, generalize_nums)},{_structural_key(node.exp, ignore_var_names, generalize_nums)})"
    if isinstance(node, FuncNode):
        return f"6:FN:{node.name}({_structural_key(node.arg, ignore_var_names, generalize_nums)})"
    if isinstance(node, SqrtNode):
        return f"7:SQRT({_structural_key(node.radicand, ignore_var_names, generalize_nums)})"
    if isinstance(node, FracNode):
        return f"8:FRAC({_structural_key(node.num, ignore_var_names, generalize_nums)},{_structural_key(node.den, ignore_var_names, generalize_nums)})"
    if isinstance(node, OpNode):
        parts = ",".join(_structural_key(a, ignore_var_names, generalize_nums) for a in node.args)
        return f"9:OP:{node.op}({parts})"
    if isinstance(node, BigOpNode):
        return f"A:BIG:{node.op}({_structural_key(node.body, ignore_var_names, generalize_nums)})"
    if isinstance(node, RelNode):
        return f"B:REL:{node.op}({_structural_key(node.lhs, ignore_var_names, generalize_nums)},{_structural_key(node.rhs, ignore_var_names, generalize_nums)})"
    return node.to_sexpr()


def normalize_exact(node: MathNode) -> MathNode:
    """Normalizes AST while preserving original variable names."""
    if isinstance(node, NumberNode):
        return NumberNode(canonicalize_number(node.value))

    if isinstance(node, (VarNode, ConstNode)):
        return node

    if isinstance(node, UnaryOpNode):
        op_child = normalize_exact(node.operand)
        if node.op == "pos":
            return op_child
        if node.op == "neg" and isinstance(op_child, UnaryOpNode) and op_child.op == "neg":
            return op_child.operand
        return UnaryOpNode(node.op, op_child)

    if isinstance(node, FracNode):
        num = normalize_exact(node.num)
        den = normalize_exact(node.den)
        # Simplify constant fractions like \frac{1}{2} -> 0.5
        simplified = _try_eval_const_frac(num, den)
        if simplified is not None:
            return simplified
        return FracNode(num, den)

    if isinstance(node, SqrtNode):
        rad = normalize_exact(node.radicand)
        idx = normalize_exact(node.index) if node.index is not None else None
        if isinstance(idx, NumberNode) and idx.value == "2":
            idx = None
        return SqrtNode(rad, idx)

    if isinstance(node, PowerNode):
        base = normalize_exact(node.base)
        exp = normalize_exact(node.exp)
        if isinstance(exp, NumberNode) and exp.value == "1":
            return base
        return PowerNode(base, exp)

    if isinstance(node, SubNode):
        return SubNode(normalize_exact(node.base), normalize_exact(node.sub))

    if isinstance(node, FuncNode):
        arg = normalize_exact(node.arg)
        sub = normalize_exact(node.sub) if node.sub is not None else None
        pwr = normalize_exact(node.power) if node.power is not None else None
        return FuncNode(node.name, arg, power=pwr, sub=sub)

    if isinstance(node, BigOpNode):
        body = normalize_exact(node.body)
        lo = normalize_exact(node.lower) if node.lower is not None else None
        hi = normalize_exact(node.upper) if node.upper is not None else None
        dv = normalize_exact(node.diff_var) if node.diff_var is not None else None
        return BigOpNode(node.op, body, lower=lo, upper=hi, diff_var=dv)

    if isinstance(node, OpNode):
        norm_args: list[MathNode] = []
        for a in node.args:
            na = normalize_exact(a)
            # Flatten nested associative + and *
            if node.op in COMMUTATIVE_OPS and isinstance(na, OpNode) and na.op == node.op:
                norm_args.extend(na.args)
            else:
                norm_args.append(na)
        if node.op in COMMUTATIVE_OPS:
            norm_args.sort(key=lambda x: _structural_key(x, ignore_var_names=False, generalize_nums=False))
        return OpNode(node.op, tuple(norm_args))

    if isinstance(node, RelNode):
        lhs = normalize_exact(node.lhs)
        rhs = normalize_exact(node.rhs)
        if node.op in COMMUTATIVE_RELS:
            kl = _structural_key(lhs, ignore_var_names=False, generalize_nums=False)
            kr = _structural_key(rhs, ignore_var_names=False, generalize_nums=False)
            if kr < kl:
                lhs, rhs = rhs, lhs
        elif node.op == ">":
            return RelNode("<", rhs, lhs)
        elif node.op == ">=":
            return RelNode("<=", rhs, lhs)
        return RelNode(node.op, lhs, rhs)

    return node


def _sort_for_alpha(node: MathNode, generalize_nums: bool) -> MathNode:
    """Re-sorts commutative operators purely by variable-blind structural shape before alpha-renaming."""
    if isinstance(node, (NumberNode, VarNode, ConstNode)):
        return node
    if isinstance(node, UnaryOpNode):
        return UnaryOpNode(node.op, _sort_for_alpha(node.operand, generalize_nums))
    if isinstance(node, FracNode):
        return FracNode(_sort_for_alpha(node.num, generalize_nums), _sort_for_alpha(node.den, generalize_nums))
    if isinstance(node, SqrtNode):
        return SqrtNode(
            _sort_for_alpha(node.radicand, generalize_nums),
            _sort_for_alpha(node.index, generalize_nums) if node.index is not None else None,
        )
    if isinstance(node, PowerNode):
        return PowerNode(_sort_for_alpha(node.base, generalize_nums), _sort_for_alpha(node.exp, generalize_nums))
    if isinstance(node, SubNode):
        return SubNode(_sort_for_alpha(node.base, generalize_nums), _sort_for_alpha(node.sub, generalize_nums))
    if isinstance(node, FuncNode):
        return FuncNode(
            node.name,
            _sort_for_alpha(node.arg, generalize_nums),
            power=_sort_for_alpha(node.power, generalize_nums) if node.power is not None else None,
            sub=_sort_for_alpha(node.sub, generalize_nums) if node.sub is not None else None,
        )
    if isinstance(node, BigOpNode):
        return BigOpNode(
            node.op,
            _sort_for_alpha(node.body, generalize_nums),
            lower=_sort_for_alpha(node.lower, generalize_nums) if node.lower is not None else None,
            upper=_sort_for_alpha(node.upper, generalize_nums) if node.upper is not None else None,
            diff_var=_sort_for_alpha(node.diff_var, generalize_nums) if node.diff_var is not None else None,
        )
    if isinstance(node, OpNode):
        kids = [_sort_for_alpha(a, generalize_nums) for a in node.args]
        if node.op in COMMUTATIVE_OPS:
            kids.sort(key=lambda x: _structural_key(x, ignore_var_names=True, generalize_nums=generalize_nums))
        return OpNode(node.op, tuple(kids))
    if isinstance(node, RelNode):
        lhs = _sort_for_alpha(node.lhs, generalize_nums)
        rhs = _sort_for_alpha(node.rhs, generalize_nums)
        if node.op in COMMUTATIVE_RELS:
            kl = _structural_key(lhs, ignore_var_names=True, generalize_nums=generalize_nums)
            kr = _structural_key(rhs, ignore_var_names=True, generalize_nums=generalize_nums)
            if kr < kl:
                lhs, rhs = rhs, lhs
        return RelNode(node.op, lhs, rhs)
    return node


def _alpha_rename(node: MathNode, generalize_nums: bool) -> MathNode:
    """Alpha-renames variables in deterministic first-appearance preorder to V0, V1, ..."""
    mapping: dict[str, str] = {}

    def walk(n: MathNode) -> MathNode:
        if isinstance(n, NumberNode):
            return NumberNode("N") if generalize_nums else n
        if isinstance(n, ConstNode):
            return n
        if isinstance(n, VarNode):
            if n.name not in mapping:
                mapping[n.name] = f"V{len(mapping)}"
            return VarNode(mapping[n.name])
        if isinstance(n, UnaryOpNode):
            return UnaryOpNode(n.op, walk(n.operand))
        if isinstance(n, FracNode):
            return FracNode(walk(n.num), walk(n.den))
        if isinstance(n, SqrtNode):
            return SqrtNode(walk(n.radicand), walk(n.index) if n.index is not None else None)
        if isinstance(n, PowerNode):
            return PowerNode(walk(n.base), walk(n.exp))
        if isinstance(n, SubNode):
            return SubNode(walk(n.base), walk(n.sub))
        if isinstance(n, FuncNode):
            return FuncNode(
                n.name,
                walk(n.arg),
                power=walk(n.power) if n.power is not None else None,
                sub=walk(n.sub) if n.sub is not None else None,
            )
        if isinstance(n, BigOpNode):
            return BigOpNode(
                n.op,
                walk(n.body),
                lower=walk(n.lower) if n.lower is not None else None,
                upper=walk(n.upper) if n.upper is not None else None,
                diff_var=walk(n.diff_var) if n.diff_var is not None else None,
            )
        if isinstance(n, OpNode):
            return OpNode(n.op, tuple(walk(a) for a in n.args))
        if isinstance(n, RelNode):
            return RelNode(n.op, walk(n.lhs), walk(n.rhs))
        return n

    sorted_tree = _sort_for_alpha(node, generalize_nums=generalize_nums)
    return walk(sorted_tree)


@dataclass(frozen=True)
class NormalizedFormula:
    exact: MathNode
    semi_alpha: MathNode  # alpha-renamed variables, concrete numbers preserved (\frac{1}{2}x^2 == 0.5 t^2)
    alpha: MathNode       # alpha-renamed variables + generalized NUM


def normalize_ast(ast: MathNode) -> NormalizedFormula:
    exact = normalize_exact(ast)
    semi = _alpha_rename(exact, generalize_nums=False)
    alpha = _alpha_rename(exact, generalize_nums=True)
    return NormalizedFormula(exact=exact, semi_alpha=semi, alpha=alpha)
