"""Typed Operator Tree (OPT / AST) node definitions for LaTeX mathematical expressions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MathNode:
    """Base immutable AST node."""

    def kind(self) -> str:
        return self.__class__.__name__

    def children(self) -> tuple[MathNode, ...]:
        return ()

    def to_sexpr(self) -> str:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class NumberNode(MathNode):
    value: str  # canonical decimal string, e.g. "0.5", "2", "3.14"

    def to_sexpr(self) -> str:
        return f"NUM({self.value})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Number", "value": self.value}


@dataclass(frozen=True)
class VarNode(MathNode):
    name: str  # e.g. "x", "alpha", "V0"

    def to_sexpr(self) -> str:
        return f"VAR({self.name})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Var", "name": self.name}


@dataclass(frozen=True)
class ConstNode(MathNode):
    """Named mathematical constant (pi, e, infty, i)."""
    name: str

    def to_sexpr(self) -> str:
        return f"CONST({self.name})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Const", "name": self.name}


@dataclass(frozen=True)
class UnaryOpNode(MathNode):
    op: str  # "neg", "pos", "pm", "fact"
    operand: MathNode

    def children(self) -> tuple[MathNode, ...]:
        return (self.operand,)

    def to_sexpr(self) -> str:
        return f"({self.op} {self.operand.to_sexpr()})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "UnaryOp", "op": self.op, "operand": self.operand.to_dict()}


@dataclass(frozen=True)
class OpNode(MathNode):
    """N-ary or binary operator: add, sub, mul, div."""
    op: str
    args: tuple[MathNode, ...]

    def children(self) -> tuple[MathNode, ...]:
        return self.args

    def to_sexpr(self) -> str:
        inner = " ".join(a.to_sexpr() for a in self.args)
        return f"({self.op} {inner})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Op", "op": self.op, "args": [a.to_dict() for a in self.args]}


@dataclass(frozen=True)
class FracNode(MathNode):
    num: MathNode
    den: MathNode

    def children(self) -> tuple[MathNode, ...]:
        return (self.num, self.den)

    def to_sexpr(self) -> str:
        return f"(frac {self.num.to_sexpr()} {self.den.to_sexpr()})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Frac", "num": self.num.to_dict(), "den": self.den.to_dict()}


@dataclass(frozen=True)
class SqrtNode(MathNode):
    radicand: MathNode
    index: MathNode | None = None

    def children(self) -> tuple[MathNode, ...]:
        return (self.index, self.radicand) if self.index is not None else (self.radicand,)

    def to_sexpr(self) -> str:
        if self.index is not None:
            return f"(root {self.index.to_sexpr()} {self.radicand.to_sexpr()})"
        return f"(sqrt {self.radicand.to_sexpr()})"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": "Sqrt", "radicand": self.radicand.to_dict()}
        if self.index is not None:
            d["index"] = self.index.to_dict()
        return d


@dataclass(frozen=True)
class PowerNode(MathNode):
    base: MathNode
    exp: MathNode

    def children(self) -> tuple[MathNode, ...]:
        return (self.base, self.exp)

    def to_sexpr(self) -> str:
        return f"(pow {self.base.to_sexpr()} {self.exp.to_sexpr()})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Power", "base": self.base.to_dict(), "exp": self.exp.to_dict()}


@dataclass(frozen=True)
class SubNode(MathNode):
    base: MathNode
    sub: MathNode

    def children(self) -> tuple[MathNode, ...]:
        return (self.base, self.sub)

    def to_sexpr(self) -> str:
        return f"(sub {self.base.to_sexpr()} {self.sub.to_sexpr()})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Sub", "base": self.base.to_dict(), "sub": self.sub.to_dict()}


@dataclass(frozen=True)
class FuncNode(MathNode):
    name: str  # sin, cos, tan, ln, log, exp, etc.
    arg: MathNode
    power: MathNode | None = None
    sub: MathNode | None = None

    def children(self) -> tuple[MathNode, ...]:
        kids: list[MathNode] = [self.arg]
        if self.sub is not None:
            kids.append(self.sub)
        if self.power is not None:
            kids.append(self.power)
        return tuple(kids)

    def to_sexpr(self) -> str:
        parts = [self.name]
        if self.sub is not None:
            parts.append(f"sub={self.sub.to_sexpr()}")
        if self.power is not None:
            parts.append(f"pow={self.power.to_sexpr()}")
        parts.append(self.arg.to_sexpr())
        return f"(fn {' '.join(parts)})"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": "Func", "name": self.name, "arg": self.arg.to_dict()}
        if self.sub is not None:
            d["sub"] = self.sub.to_dict()
        if self.power is not None:
            d["power"] = self.power.to_dict()
        return d


@dataclass(frozen=True)
class BigOpNode(MathNode):
    op: str  # int, sum, prod, lim
    body: MathNode
    lower: MathNode | None = None
    upper: MathNode | None = None
    diff_var: MathNode | None = None

    def children(self) -> tuple[MathNode, ...]:
        kids: list[MathNode] = []
        if self.lower is not None:
            kids.append(self.lower)
        if self.upper is not None:
            kids.append(self.upper)
        kids.append(self.body)
        if self.diff_var is not None:
            kids.append(self.diff_var)
        return tuple(kids)

    def to_sexpr(self) -> str:
        parts = [self.op]
        if self.lower is not None:
            parts.append(f"lo={self.lower.to_sexpr()}")
        if self.upper is not None:
            parts.append(f"hi={self.upper.to_sexpr()}")
        parts.append(self.body.to_sexpr())
        if self.diff_var is not None:
            parts.append(f"d={self.diff_var.to_sexpr()}")
        return f"(bigop {' '.join(parts)})"

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": "BigOp", "op": self.op, "body": self.body.to_dict()}
        if self.lower is not None:
            d["lower"] = self.lower.to_dict()
        if self.upper is not None:
            d["upper"] = self.upper.to_dict()
        if self.diff_var is not None:
            d["diff_var"] = self.diff_var.to_dict()
        return d


@dataclass(frozen=True)
class RelNode(MathNode):
    """Relation chain or binary relation: =, <, >, <=, >=, !=, approx, in, subset, to."""
    op: str
    lhs: MathNode
    rhs: MathNode

    def children(self) -> tuple[MathNode, ...]:
        return (self.lhs, self.rhs)

    def to_sexpr(self) -> str:
        return f"(rel {self.op} {self.lhs.to_sexpr()} {self.rhs.to_sexpr()})"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Rel", "op": self.op, "lhs": self.lhs.to_dict(), "rhs": self.rhs.to_dict()}


@dataclass(frozen=True)
class ParseResult:
    ast: MathNode | None
    warnings: tuple[str, ...] = field(default_factory=tuple)
    raw: str = ""
