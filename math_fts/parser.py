"""Hand-written fault-tolerant recursive-descent LaTeX math parser (no regex parsing).

Grammar (precedence low -> high):
  expr        := relation
  relation    := additive ( REL additive )*
  additive    := mult ( ('+' | '-' | '+-' | '-+') mult )*
  mult        := unary ( ('*' | '/' | implicit_mul) unary )*
  unary       := ('+' | '-' | '+-') unary | postfix
  postfix     := primary ( '^' atom | '_' atom | "'" | '!' )*
  primary     := NUM | IDENT | CONST | GREEK | frac | sqrt | bigop | func | style | '(' expr ')' | '{' expr '}' | '[' expr ']' | '|' expr '|'
"""

from __future__ import annotations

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
from .lexer import (
    BIG_OPS,
    CONST_COMMANDS,
    FUNCTIONS,
    GREEK_LETTERS,
    Token,
    tokenize,
)

MAX_RECURSION_DEPTH = 96


class _RecursiveDescentParser:
    def __init__(self, tokens: list[Token], warnings: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.warnings = warnings
        self.depth = 0

    def peek(self, offset: int = 0) -> Token:
        idx = self.pos + offset
        if 0 <= idx < len(self.tokens):
            return self.tokens[idx]
        return self.tokens[-1]

    def advance(self) -> Token:
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, kind: str, value: str | None = None) -> Token | None:
        tok = self.peek()
        if tok.kind == kind and (value is None or tok.value == value):
            return self.advance()
        return None

    def _enter(self) -> bool:
        self.depth += 1
        if self.depth > MAX_RECURSION_DEPTH:
            self.warnings.append("maximum nesting depth exceeded")
            return False
        return True

    def _exit(self) -> None:
        self.depth = max(0, self.depth - 1)

    def _can_start_implicit_factor(self, tok: Token) -> bool:
        if tok.kind in ("NUM", "IDENT", "LPAREN", "LBRACE", "STYLE"):
            return True
        if tok.kind == "CMD":
            return True
        return False

    def parse_top(self) -> MathNode | None:
        if self.peek().kind == "EOF":
            return None
        node = self.parse_relation()
        # Recover if trailing tokens remain after unmatched closers/commas
        if self.peek().kind != "EOF":
            extras = [node] if node is not None else []
            guard = 0
            while self.peek().kind != "EOF" and guard < 32:
                guard += 1
                tok = self.peek()
                if tok.kind in ("RBRACE", "RPAREN", "RBRACK", "COMMA", "PIPE"):
                    self.warnings.append(f"unexpected token {tok.value!r} at {tok.pos}")
                    self.advance()
                    continue
                part = self.parse_relation()
                if part is not None:
                    extras.append(part)
                else:
                    self.advance()
            if len(extras) == 1:
                return extras[0]
            if len(extras) > 1:
                return OpNode("seq", tuple(extras))
        return node

    def parse_relation(self) -> MathNode | None:
        if not self._enter():
            return None
        try:
            lhs = self.parse_additive()
            if lhs is None:
                return None
            while self.peek().kind == "REL":
                op_tok = self.advance()
                rhs = self.parse_additive()
                if rhs is None:
                    self.warnings.append(f"missing rhs after relation {op_tok.value!r} at {op_tok.pos}")
                    break
                lhs = RelNode(op_tok.value, lhs, rhs)
            return lhs
        finally:
            self._exit()

    def parse_additive(self) -> MathNode | None:
        if not self._enter():
            return None
        try:
            left = self.parse_mult()
            if left is None:
                return None
            terms: list[MathNode] = [left]
            while self.peek().kind == "OP" and self.peek().value in ("+", "-", "+-", "-+"):
                op_tok = self.advance()
                right = self.parse_mult()
                if right is None:
                    self.warnings.append(f"missing term after {op_tok.value!r} at {op_tok.pos}")
                    break
                if op_tok.value == "+":
                    terms.append(right)
                elif op_tok.value == "-":
                    terms.append(UnaryOpNode("neg", right))
                else:
                    terms.append(UnaryOpNode("pm", right))
            if len(terms) == 1:
                return terms[0]
            return OpNode("add", tuple(terms))
        finally:
            self._exit()

    def parse_mult(self) -> MathNode | None:
        if not self._enter():
            return None
        try:
            left = self.parse_unary()
            if left is None:
                return None
            factors: list[MathNode] = [left]
            while True:
                tok = self.peek()
                if tok.kind == "OP" and tok.value == "*":
                    self.advance()
                    rhs = self.parse_unary()
                    if rhs is None:
                        self.warnings.append(f"missing factor after '*' at {tok.pos}")
                        break
                    factors.append(rhs)
                elif tok.kind == "OP" and tok.value == "/":
                    self.advance()
                    rhs = self.parse_unary()
                    if rhs is None:
                        self.warnings.append(f"missing denominator after '/' at {tok.pos}")
                        break
                    cur = factors[0] if len(factors) == 1 else OpNode("mul", tuple(factors))
                    factors = [FracNode(cur, rhs)]
                elif self._can_start_implicit_factor(tok):
                    # Stop implicit multiplication before differential 'd<var>' inside an integral if desired
                    rhs = self.parse_unary()
                    if rhs is None:
                        break
                    factors.append(rhs)
                else:
                    break
            if len(factors) == 1:
                return factors[0]
            return OpNode("mul", tuple(factors))
        finally:
            self._exit()

    def parse_unary(self) -> MathNode | None:
        if not self._enter():
            return None
        try:
            tok = self.peek()
            if tok.kind == "OP" and tok.value in ("+", "-", "+-"):
                self.advance()
                operand = self.parse_unary()
                if operand is None:
                    self.warnings.append(f"dangling unary {tok.value!r} at {tok.pos}")
                    return None
                if tok.value == "+":
                    return operand
                if tok.value == "-":
                    return UnaryOpNode("neg", operand)
                return UnaryOpNode("pm", operand)
            return self.parse_postfix()
        finally:
            self._exit()

    def parse_postfix(self) -> MathNode | None:
        if not self._enter():
            return None
        try:
            node = self.parse_primary()
            if node is None:
                return None
            while True:
                tok = self.peek()
                if tok.kind == "CARET":
                    self.advance()
                    exp = self.parse_script_arg()
                    if exp is None:
                        self.warnings.append(f"missing superscript at {tok.pos}")
                        break
                    node = PowerNode(node, exp)
                elif tok.kind == "UNDERSCORE":
                    self.advance()
                    sub = self.parse_script_arg()
                    if sub is None:
                        self.warnings.append(f"missing subscript at {tok.pos}")
                        break
                    node = SubNode(node, sub)
                elif tok.kind == "PRIME":
                    self.advance()
                    node = UnaryOpNode("prime", node)
                elif tok.kind == "OP" and tok.value == "!":
                    self.advance()
                    node = UnaryOpNode("fact", node)
                else:
                    break
            return node
        finally:
            self._exit()

    def parse_script_arg(self) -> MathNode | None:
        """Parses a single atom after ^ or _: either {...} group or single token/command."""
        tok = self.peek()
        if tok.kind == "LBRACE":
            return self.parse_braced_expr()
        if tok.kind == "OP" and tok.value == "-":
            self.advance()
            inner = self.parse_script_arg()
            return UnaryOpNode("neg", inner) if inner is not None else None
        return self.parse_primary()

    def parse_braced_expr(self) -> MathNode | None:
        if not self.match("LBRACE"):
            return self.parse_primary()
        if self.peek().kind == "RBRACE":
            self.advance()
            return None
        node = self.parse_relation()
        if not self.match("RBRACE"):
            self.warnings.append(f"unclosed '{{' near pos {self.peek().pos}")
        return node

    def parse_primary(self) -> MathNode | None:
        if not self._enter():
            return None
        try:
            tok = self.peek()

            if tok.kind == "NUM":
                self.advance()
                return NumberNode(tok.value)

            if tok.kind == "IDENT":
                self.advance()
                if tok.value == "e":
                    # Distinguish Euler constant 'e' when raised to a power (e^x) vs generic variable
                    if self.peek().kind == "CARET":
                        return ConstNode("e")
                return VarNode(tok.value)

            if tok.kind == "LBRACE":
                return self.parse_braced_expr()

            if tok.kind == "LPAREN":
                self.advance()
                inner = self.parse_relation()
                if not self.match("RPAREN"):
                    self.warnings.append(f"unclosed '(' near pos {tok.pos}")
                return inner

            if tok.kind == "LBRACK":
                self.advance()
                inner = self.parse_relation()
                if not self.match("RBRACK"):
                    self.warnings.append(f"unclosed '[' near pos {tok.pos}")
                return inner

            if tok.kind == "PIPE":
                self.advance()
                inner = self.parse_relation()
                if not self.match("PIPE"):
                    self.warnings.append(f"unclosed '|' near pos {tok.pos}")
                return FuncNode("abs", inner) if inner is not None else None

            if tok.kind == "STYLE":
                self.advance()
                return self.parse_script_arg()

            if tok.kind == "CMD":
                return self.parse_command()

            return None
        finally:
            self._exit()

    def parse_command(self) -> MathNode | None:
        tok = self.advance()
        cmd = tok.value

        # Fraction: \frac{num}{den}
        if cmd == "frac":
            num = self.parse_script_arg()
            den = self.parse_script_arg()
            if num is None or den is None:
                self.warnings.append(f"incomplete \\frac at {tok.pos}")
                return num or den
            return FracNode(num, den)

        # Radical: \sqrt[index]{radicand} or \sqrt{radicand}
        if cmd == "sqrt":
            idx: MathNode | None = None
            if self.peek().kind == "LBRACK":
                self.advance()
                idx = self.parse_relation()
                if not self.match("RBRACK"):
                    self.warnings.append(f"unclosed \\sqrt[...] at {tok.pos}")
            rad = self.parse_script_arg()
            if rad is None:
                self.warnings.append(f"incomplete \\sqrt at {tok.pos}")
                return idx
            return SqrtNode(rad, idx)

        # Binomial: \binom{n}{k}
        if cmd == "binom":
            n_arg = self.parse_script_arg()
            k_arg = self.parse_script_arg()
            if n_arg is None or k_arg is None:
                return n_arg or k_arg
            return OpNode("binom", (n_arg, k_arg))

        # Big operators: \int, \sum, \prod, \lim
        if cmd in BIG_OPS:
            op_name = "int" if cmd in ("int", "iint", "iiint", "oint") else cmd
            lower: MathNode | None = None
            upper: MathNode | None = None
            for _ in range(2):
                if self.peek().kind == "UNDERSCORE":
                    self.advance()
                    lower = self.parse_script_arg()
                elif self.peek().kind == "CARET":
                    self.advance()
                    upper = self.parse_script_arg()
            body = self.parse_mult()
            if body is None:
                self.warnings.append(f"missing body for \\{cmd} at {tok.pos}")
                return ConstNode(op_name)
            # Extract trailing differential (e.g., ... * d * x) for integrals
            diff_var: MathNode | None = None
            if op_name == "int":
                body, diff_var = _extract_differential(body)
            return BigOpNode(op_name, body, lower=lower, upper=upper, diff_var=diff_var)

        # Standard functions: \sin, \cos, \ln, \log, \exp, ...
        if cmd in FUNCTIONS:
            sub: MathNode | None = None
            power: MathNode | None = None
            for _ in range(2):
                if self.peek().kind == "UNDERSCORE":
                    self.advance()
                    sub = self.parse_script_arg()
                elif self.peek().kind == "CARET":
                    self.advance()
                    power = self.parse_script_arg()
            # Function argument: parenthesized/braced expression or next unary/postfix term
            if self.peek().kind in ("LPAREN", "LBRACE"):
                arg = self.parse_primary()
            else:
                arg = self.parse_unary()
            if arg is None:
                self.warnings.append(f"missing argument for \\{cmd} at {tok.pos}")
                return ConstNode(cmd)
            node: MathNode = FuncNode(cmd, arg, sub=sub)
            if power is not None:
                node = PowerNode(node, power)
            return node

        # Mathematical constants (\pi, \infty, \nabla, \partial)
        if cmd in CONST_COMMANDS:
            return ConstNode(CONST_COMMANDS[cmd])

        # Greek letters -> variable symbols
        if cmd in GREEK_LETTERS:
            # Canonicalize epsilon/varepsilon, phi/varphi, etc.
            canon = cmd[3:] if cmd.startswith("var") and len(cmd) > 3 else cmd
            return VarNode(canon)

        # Unknown command: degrade gracefully to symbol/var
        self.warnings.append(f"unknown command \\{cmd} at {tok.pos}")
        return VarNode(cmd)


def _extract_differential(body: MathNode) -> tuple[MathNode, MathNode | None]:
    """Recognizes trailing differential factor `... * d * x` in integral bodies."""
    if isinstance(body, OpNode) and body.op == "mul" and len(body.args) >= 2:
        args = list(body.args)
        if (
            len(args) >= 2
            and isinstance(args[-2], VarNode)
            and args[-2].name == "d"
            and isinstance(args[-1], VarNode)
        ):
            diff_v = args[-1]
            rem = args[:-2]
            if not rem:
                return NumberNode("1"), diff_v
            return (rem[0] if len(rem) == 1 else OpNode("mul", tuple(rem))), diff_v
    return body, None


def parse_latex(raw: str) -> ParseResult:
    """Parses a LaTeX math string into a fault-tolerant ParseResult(ast, warnings, raw)."""
    try:
        tokens, warnings = tokenize(raw or "")
        parser = _RecursiveDescentParser(tokens, warnings)
        ast = parser.parse_top()
        return ParseResult(ast=ast, warnings=tuple(warnings), raw=raw or "")
    except Exception as exc:  # Defensive guarantee: never crash on malformed input
        return ParseResult(ast=None, warnings=(f"parser recovered from error: {exc}",), raw=raw or "")
