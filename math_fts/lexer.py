"""Hand-written LaTeX mathematical expression lexer (pure Python, zero dependencies)."""

from __future__ import annotations

from dataclasses import dataclass

# Layout/formatting commands that carry zero mathematical semantics and are stripped cleanly
LAYOUT_COMMANDS = frozenset({
    "displaystyle", "textstyle", "scriptstyle", "scriptscriptstyle",
    "left", "right", "big", "Big", "bigg", "Bigg",
    "bigl", "bigr", "Bigl", "Bigr", "biggl", "biggr", "Biggl", "Biggr",
    "limits", "nolimits", "quad", "qquad", "enspace", "thinspace",
    "!", ",", ":", ";", " ", "hspace", "vspace", "phantom",
    "allowbreak", "linebreak", "notag", "nonumber",
})

# Style wrappers whose single braced argument is preserved verbatim (e.g. \mathrm{d} -> d)
STYLE_WRAPPERS = frozenset({
    "mathrm", "mathbf", "mathit", "mathcal", "mathbb", "mathfrak", "mathsf",
    "mathtt", "boldsymbol", "bm", "operatorname", "text", "textrm", "textbf",
    "overline", "bar", "hat", "tilde", "vec", "dot", "ddot",
})

GREEK_LETTERS = frozenset({
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi",
    "omicron", "pi", "varpi", "rho", "varrho", "sigma", "varsigma", "tau",
    "upsilon", "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
})

FUNCTIONS = frozenset({
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "coth",
    "ln", "log", "lg", "exp", "det", "dim", "ker", "deg", "gcd", "lcm",
    "max", "min", "sup", "inf", "arg", "sgn", "mod",
})

BIG_OPS = frozenset({
    "int", "iint", "iiint", "oint", "sum", "prod", "lim", "limsup", "liminf",
})

REL_COMMANDS: dict[str, str] = {
    "le": "<=", "leq": "<=", "leqslant": "<=",
    "ge": ">=", "geq": ">=", "geqslant": ">=",
    "ne": "!=", "neq": "!=",
    "approx": "approx", "sim": "sim", "simeq": "approx", "cong": "cong", "equiv": "equiv",
    "in": "in", "notin": "notin", "subset": "subset", "subseteq": "subseteq",
    "supset": "supset", "supseteq": "supseteq",
    "to": "to", "rightarrow": "to", "longrightarrow": "to", "Rightarrow": "implies",
    "iff": "iff", "Leftrightarrow": "iff", "propto": "propto",
}

OP_COMMANDS: dict[str, str] = {
    "times": "*", "cdot": "*", "ast": "*", "star": "*",
    "div": "/",
    "pm": "+-", "mp": "-+",
    "circ": "circ", "cap": "cap", "cup": "cup", "oplus": "oplus", "otimes": "otimes",
}

CONST_COMMANDS: dict[str, str] = {
    "pi": "pi",
    "infty": "infty",
    "infinity": "infty",
    "partial": "partial",
    "nabla": "nabla",
    "emptyset": "emptyset",
    "varnothing": "emptyset",
}


@dataclass(frozen=True)
class Token:
    kind: str  # NUM, IDENT, CMD, OP, REL, LBRACE, RBRACE, LPAREN, RPAREN, LBRACK, RBRACK, CARET, UNDERSCORE, COMMA, PIPE, EOF
    value: str
    pos: int


def strip_math_delimiters(raw: str) -> str:
    """Strips outer $...$, $$...$$, \\(...\\), \\[...\\] wrappers if present."""
    s = (raw or "").strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    elif s.startswith("\\[") and s.endswith("\\]") and len(s) >= 4:
        s = s[2:-2].strip()
    elif s.startswith("\\(") and s.endswith("\\)") and len(s) >= 4:
        s = s[2:-2].strip()
    return s


def tokenize(raw: str) -> tuple[list[Token], list[str]]:
    """Tokenizes a LaTeX math string into a stream of Tokens plus non-fatal warnings."""
    s = strip_math_delimiters(raw)
    n = len(s)
    i = 0
    tokens: list[Token] = []
    warnings: list[str] = []

    while i < n:
        ch = s[i]

        # Skip whitespace
        if ch.isspace():
            i += 1
            continue

        # Skip % comments to end of line
        if ch == "%":
            while i < n and s[i] != "\n":
                i += 1
            continue

        # LaTeX command starting with backslash
        if ch == "\\":
            start = i
            i += 1
            if i >= n:
                warnings.append(f"trailing backslash at {start}")
                break
            nxt = s[i]
            if nxt.isalpha():
                j = i
                while j < n and s[j].isalpha():
                    j += 1
                cmd = s[i:j]
                i = j
            else:
                cmd = nxt
                i += 1

            # Ignore pure layout commands
            if cmd in LAYOUT_COMMANDS:
                # For \hspace{...} / \vspace{...}, skip one braced arg if present
                if cmd in ("hspace", "vspace"):
                    while i < n and s[i].isspace():
                        i += 1
                    if i < n and s[i] == "{":
                        depth = 0
                        while i < n:
                            if s[i] == "{":
                                depth += 1
                            elif s[i] == "}":
                                depth -= 1
                                if depth == 0:
                                    i += 1
                                    break
                            i += 1
                continue

            # Skip \begin{...} / \end{...} alignment wrappers gracefully
            if cmd in ("begin", "end"):
                while i < n and s[i].isspace():
                    i += 1
                if i < n and s[i] == "{":
                    j = s.find("}", i)
                    if j != -1:
                        i = j + 1
                continue

            # Escaped braces \{ \}
            if cmd == "{":
                tokens.append(Token("LPAREN", "(", start))
                continue
            if cmd == "}":
                tokens.append(Token("RPAREN", ")", start))
                continue
            if cmd == "|":
                tokens.append(Token("PIPE", "|", start))
                continue
            if cmd == "\\":  # newline \\ inside aligned blocks
                tokens.append(Token("COMMA", ",", start))
                continue

            # Map relational / operator commands
            if cmd in REL_COMMANDS:
                tokens.append(Token("REL", REL_COMMANDS[cmd], start))
                continue
            if cmd in OP_COMMANDS:
                tokens.append(Token("OP", OP_COMMANDS[cmd], start))
                continue
            if cmd == "dfrac" or cmd == "tfrac" or cmd == "cfrac":
                tokens.append(Token("CMD", "frac", start))
                continue
            if cmd in STYLE_WRAPPERS:
                tokens.append(Token("STYLE", cmd, start))
                continue

            tokens.append(Token("CMD", cmd, start))
            continue

        # Number literal (integer or decimal)
        if ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            start = i
            has_dot = ch == "."
            i += 1
            while i < n:
                if s[i].isdigit():
                    i += 1
                elif s[i] == "." and not has_dot:
                    has_dot = True
                    i += 1
                else:
                    break
            tokens.append(Token("NUM", s[start:i], start))
            continue

        # ASCII letters: in math mode each letter is an individual variable unless it is a known word (e.g., dx handled in parser)
        if ch.isalpha():
            tokens.append(Token("IDENT", ch, i))
            i += 1
            continue

        # Multi-character relations: <=, >=, !=, ->
        if i + 1 < n:
            two = s[i : i + 2]
            if two in ("<=", ">=", "!="):
                tokens.append(Token("REL", two, i))
                i += 2
                continue
            if two == "->":
                tokens.append(Token("REL", "to", i))
                i += 2
                continue

        # Single-character punctuation and operators
        if ch in ("+", "-", "*", "/", "!"):
            tokens.append(Token("OP", ch, i))
        elif ch in ("=", "<", ">"):
            tokens.append(Token("REL", ch, i))
        elif ch == "{":
            tokens.append(Token("LBRACE", "{", i))
        elif ch == "}":
            tokens.append(Token("RBRACE", "}", i))
        elif ch == "(":
            tokens.append(Token("LPAREN", "(", i))
        elif ch == ")":
            tokens.append(Token("RPAREN", ")", i))
        elif ch == "[":
            tokens.append(Token("LBRACK", "[", i))
        elif ch == "]":
            tokens.append(Token("RBRACK", "]", i))
        elif ch == "^":
            tokens.append(Token("CARET", "^", i))
        elif ch == "_":
            tokens.append(Token("UNDERSCORE", "_", i))
        elif ch in (",", ";", "&"):
            tokens.append(Token("COMMA", ch, i))
        elif ch == "|":
            tokens.append(Token("PIPE", "|", i))
        elif ch == "'":
            tokens.append(Token("PRIME", "'", i))
        else:
            # Unknown / Unicode symbols: map common Unicode math chars cleanly
            uni_rel = {"≤": "<=", "≥": ">=", "≠": "!=", "≈": "approx", "∈": "in", "⊂": "subset", "→": "to"}
            uni_op = {"×": "*", "·": "*", "÷": "/", "−": "-", "±": "+-"}
            uni_const = {"π": "pi", "∞": "infty"}
            if ch in uni_rel:
                tokens.append(Token("REL", uni_rel[ch], i))
            elif ch in uni_op:
                tokens.append(Token("OP", uni_op[ch], i))
            elif ch in uni_const:
                tokens.append(Token("CMD", uni_const[ch], i))
            else:
                warnings.append(f"ignored character {ch!r} at {i}")
        i += 1

    tokens.append(Token("EOF", "", n))
    return tokens, warnings
