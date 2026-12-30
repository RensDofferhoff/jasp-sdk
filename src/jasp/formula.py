"""Safe, side-effect-free math formula evaluator for QML ``FormulaField`` options.

============================================================================
MIRRORED FORMULA MATH EVALUATOR — KEEP ALL 3 IMPLEMENTATIONS IN SYNC!
----------------------------------------------------------------------------
NOTE TO DEVELOPERS AND AI AGENTS:
This safe numeric formula evaluator is intentionally mirrored across THREE
stacks so QML FormulaField validation, Python NG modules, and R NG modules
accept the exact same grammar, precedence, constants, functions, and limits:

  1. C++ (Desktop QML): QMLComponents/utilities/mathexprevaluator.cpp
  2. Python (jasp-sdk): python/packages/jasp-sdk/src/jasp/formula.py
  3. R      (jaspNg):   r/packages/jaspNg/R/formula.R

Any change to supported operators, constants, functions, arity, c(...)
handling, NaN/Inf rules, or DoS limits (max length 512, max depth 32,
max vector/arg count 64) MUST be applied identically to all three files
and their corresponding unit tests.
============================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

_MAX_INPUT_LENGTH = 512
_MAX_RECURSION_DEPTH = 32
_MAX_VECTOR_LENGTH = 64

_PI = 3.141592653589793238462643383279502884
_E = 2.718281828459045235360287471352662498


class _TokenKind(Enum):
    END = auto()
    NUMBER = auto()
    IDENT = auto()
    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    CARET = auto()
    LPAREN = auto()
    RPAREN = auto()
    COMMA = auto()


@dataclass(frozen=True, slots=True)
class _Token:
    kind: _TokenKind
    number: float = 0.0
    text: str = ""


def _is_ascii_space(c: str) -> bool:
    return c in (" ", "\t", "\n", "\r")


def _is_ascii_digit(c: str) -> bool:
    return "0" <= c <= "9"


def _is_ascii_alpha(c: str) -> bool:
    return ("a" <= c <= "z") or ("A" <= c <= "Z")


def _is_ident_char(c: str) -> bool:
    return _is_ascii_alpha(c) or _is_ascii_digit(c) or c == "_"


def _tokenize(src: str) -> list[_Token]:
    if len(src) > _MAX_INPUT_LENGTH:
        raise ValueError("Expression exceeds maximum length.")

    for ch in src:
        if ord(ch) > 0x7F:
            raise ValueError("Unsupported non-ASCII character in expression.")

    tokens: list[_Token] = []
    i = 0
    n = len(src)

    while i < n:
        c = src[i]
        if _is_ascii_space(c):
            i += 1
            continue

        if _is_ascii_digit(c) or (c == "." and i + 1 < n and _is_ascii_digit(src[i + 1])):
            start = i
            while i < n and _is_ascii_digit(src[i]):
                i += 1
            if i < n and src[i] == ".":
                i += 1
                while i < n and _is_ascii_digit(src[i]):
                    i += 1
            if i < n and src[i] in ("e", "E"):
                i += 1
                if i < n and src[i] in ("+", "-"):
                    i += 1
                exp_start = i
                while i < n and _is_ascii_digit(src[i]):
                    i += 1
                if i == exp_start:
                    raise ValueError("Malformed exponent in number literal.")
            if i < n and (_is_ident_char(src[i]) or src[i] == "."):
                raise ValueError("Invalid number literal.")

            try:
                val = float(src[start:i])
            except ValueError as exc:
                raise ValueError("Invalid number literal.") from exc
            if math.isnan(val):
                raise ValueError("Invalid number literal.")
            tokens.append(_Token(_TokenKind.NUMBER, number=val))
            continue

        if _is_ascii_alpha(c):
            start = i
            while i < n and _is_ident_char(src[i]):
                i += 1
            tokens.append(_Token(_TokenKind.IDENT, text=src[start:i]))
            continue

        if c == "+":
            tokens.append(_Token(_TokenKind.PLUS))
            i += 1
        elif c == "-":
            tokens.append(_Token(_TokenKind.MINUS))
            i += 1
        elif c == "*":
            if i + 1 < n and src[i + 1] == "*":
                tokens.append(_Token(_TokenKind.CARET))
                i += 2
            else:
                tokens.append(_Token(_TokenKind.STAR))
                i += 1
        elif c == "/":
            tokens.append(_Token(_TokenKind.SLASH))
            i += 1
        elif c == "^":
            tokens.append(_Token(_TokenKind.CARET))
            i += 1
        elif c == "(":
            tokens.append(_Token(_TokenKind.LPAREN))
            i += 1
        elif c == ")":
            tokens.append(_Token(_TokenKind.RPAREN))
            i += 1
        elif c == ",":
            tokens.append(_Token(_TokenKind.COMMA))
            i += 1
        else:
            raise ValueError("Unsupported character in expression.")

    tokens.append(_Token(_TokenKind.END))
    return tokens


def _ieee_div(lhs: float, rhs: float) -> float:
    if rhs == 0.0:
        if lhs == 0.0 or math.isnan(lhs):
            return math.nan
        sign = -1.0 if (math.copysign(1.0, lhs) * math.copysign(1.0, rhs)) < 0.0 else 1.0
        return math.copysign(math.inf, sign)
    return lhs / rhs


def _ieee_pow(base: float, exp: float) -> float:
    if exp == 0.0:
        return 1.0
    if math.isnan(base) or math.isnan(exp):
        return math.nan
    if base == 0.0 and exp < 0.0:
        if exp == math.floor(exp) and int(exp) % 2 != 0:
            return math.copysign(math.inf, base)
        return math.inf
    if base < 0.0 and math.isfinite(exp) and exp != math.floor(exp):
        return math.nan
    try:
        res = math.pow(base, exp)
    except OverflowError:
        if base < 0.0 and math.isfinite(exp) and exp == math.floor(exp) and int(exp) % 2 != 0:
            return -math.inf
        return math.inf
    except ValueError:
        return math.nan
    return float(res)


def _round_half_away(x: float) -> float:
    if not math.isfinite(x):
        return x
    if x >= 0.0:
        return math.floor(x + 0.5)
    return math.ceil(x - 0.5)


def _eval_round(x: float, digits: float) -> float:
    if not math.isfinite(digits):
        return math.nan
    if not math.isfinite(x):
        return x
    d = math.trunc(digits)
    if d == 0.0:
        return _round_half_away(x)
    if d > 300.0:
        return x
    if d < -300.0:
        return 0.0
    scale = math.pow(10.0, d)
    return _round_half_away(x * scale) / scale


def _eval_choose(n: float, k_raw: float) -> float:
    if not math.isfinite(n) or not math.isfinite(k_raw):
        return math.nan
    k = _round_half_away(k_raw)
    if k < 0.0:
        return 0.0
    if k == 0.0:
        return 1.0

    n_is_non_neg_int = n >= 0.0 and math.floor(n) == n
    if n_is_non_neg_int and k > n:
        return 0.0

    eff_k = min(k, n - k) if n_is_non_neg_int else k
    if eff_k <= 1000.0:
        res = 1.0
        steps = int(eff_k)
        for i in range(1, steps + 1):
            res = res * (n - float(steps - i)) / float(i)
        return _round_half_away(res) if n_is_non_neg_int else res

    if n_is_non_neg_int:
        try:
            val = math.exp(math.lgamma(n + 1.0) - math.lgamma(k + 1.0) - math.lgamma(n - k + 1.0))
        except OverflowError:
            return math.inf
        return _round_half_away(val)

    return math.nan


def _safe_exp(x: float) -> float:
    if math.isnan(x):
        return math.nan
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _safe_expm1(x: float) -> float:
    if math.isnan(x):
        return math.nan
    try:
        return math.expm1(x)
    except OverflowError:
        return math.inf


def _safe_log(x: float) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    return math.log(x)


def _safe_log10(x: float) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    return math.log10(x)


def _safe_log2(x: float) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        return -math.inf
    return math.log2(x)


def _safe_log1p(x: float) -> float:
    if math.isnan(x) or x < -1.0:
        return math.nan
    if x == -1.0:
        return -math.inf
    return math.log1p(x)


def _safe_trig_domain(fn: Any, x: float) -> float:
    if math.isnan(x):
        return math.nan
    try:
        return float(fn(x))
    except (ValueError, OverflowError) as exc:
        if isinstance(exc, OverflowError):
            return math.copysign(math.inf, x)
        return math.nan


def _safe_gamma(x: float) -> float:
    if math.isnan(x):
        return math.nan
    if x <= 0.0 and math.isfinite(x) and math.floor(x) == x:
        return math.nan
    if math.isinf(x):
        return math.inf if x > 0.0 else math.nan
    try:
        return math.gamma(x)
    except OverflowError:
        return math.inf
    except ValueError:
        return math.nan


def _safe_lgamma(x: float) -> float:
    if math.isnan(x):
        return math.nan
    if math.isinf(x):
        return math.inf
    if x <= 0.0 and math.floor(x) == x:
        return math.inf
    try:
        return math.lgamma(x)
    except ValueError:
        return math.inf


def _eval_function(name: str, args: list[float]) -> float:
    def require_arity(expected: int) -> None:
        if len(args) != expected:
            raise ValueError(f"Invalid argument count for function '{name}'.")

    if name == "abs":
        require_arity(1)
        return math.fabs(args[0])
    if name == "sqrt":
        require_arity(1)
        return math.nan if args[0] < 0.0 else math.sqrt(args[0])
    if name == "exp":
        require_arity(1)
        return _safe_exp(args[0])
    if name == "expm1":
        require_arity(1)
        return _safe_expm1(args[0])
    if name == "log":
        if len(args) == 1:
            return _safe_log(args[0])
        if len(args) == 2:
            return _ieee_div(_safe_log(args[0]), _safe_log(args[1]))
        raise ValueError("Function 'log' expects 1 or 2 arguments.")
    if name == "log10":
        require_arity(1)
        return _safe_log10(args[0])
    if name == "log2":
        require_arity(1)
        return _safe_log2(args[0])
    if name == "log1p":
        require_arity(1)
        return _safe_log1p(args[0])
    if name == "sin":
        require_arity(1)
        return _safe_trig_domain(math.sin, args[0])
    if name == "cos":
        require_arity(1)
        return _safe_trig_domain(math.cos, args[0])
    if name == "tan":
        require_arity(1)
        return _safe_trig_domain(math.tan, args[0])
    if name == "asin":
        require_arity(1)
        return _safe_trig_domain(math.asin, args[0])
    if name == "acos":
        require_arity(1)
        return _safe_trig_domain(math.acos, args[0])
    if name == "atan":
        require_arity(1)
        return math.atan(args[0])
    if name == "atan2":
        require_arity(2)
        return math.atan2(args[0], args[1])
    if name == "sinh":
        require_arity(1)
        return _safe_trig_domain(math.sinh, args[0])
    if name == "cosh":
        require_arity(1)
        try:
            return math.cosh(args[0])
        except OverflowError:
            return math.inf
    if name == "tanh":
        require_arity(1)
        return math.tanh(args[0])
    if name == "floor":
        require_arity(1)
        return float(math.floor(args[0])) if math.isfinite(args[0]) else args[0]
    if name in ("ceiling", "ceil"):
        require_arity(1)
        return float(math.ceil(args[0])) if math.isfinite(args[0]) else args[0]
    if name == "trunc":
        require_arity(1)
        return float(math.trunc(args[0])) if math.isfinite(args[0]) else args[0]
    if name == "round":
        if len(args) == 1:
            return _round_half_away(args[0])
        if len(args) == 2:
            return _eval_round(args[0], args[1])
        raise ValueError("Function 'round' expects 1 or 2 arguments.")
    if name == "sign":
        require_arity(1)
        x = args[0]
        return 1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0)
    if name == "gamma":
        require_arity(1)
        return _safe_gamma(args[0])
    if name == "lgamma":
        require_arity(1)
        return _safe_lgamma(args[0])
    if name == "factorial":
        require_arity(1)
        x = args[0]
        if x < 0.0 and math.isfinite(x) and math.floor(x) == x:
            return math.nan
        v = _safe_gamma(x + 1.0)
        if 0.0 <= x <= 22.0 and math.floor(x) == x:
            v = _round_half_away(v)
        return v
    if name == "choose":
        require_arity(2)
        return _eval_choose(args[0], args[1])
    if name == "min":
        if not args:
            raise ValueError("Function 'min' expects at least 1 argument.")
        return min(args)
    if name == "max":
        if not args:
            raise ValueError("Function 'max' expects at least 1 argument.")
        return max(args)

    raise ValueError(f"Unknown function '{name}'.")


class _Parser:
    __slots__ = ("_tokens", "_pos")

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token:
        return self._tokens[self._pos]

    def _peek_at(self, offset: int) -> _Token:
        idx = self._pos + offset
        return self._tokens[idx] if idx < len(self._tokens) else self._tokens[-1]

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        if self._pos + 1 < len(self._tokens):
            self._pos += 1
        return tok

    def parse_top(self) -> list[float]:
        if self._peek().kind is _TokenKind.END:
            raise ValueError("Expression is empty.")

        values: list[float] = []
        if (
            self._peek().kind is _TokenKind.IDENT
            and self._peek().text == "c"
            and self._peek_at(1).kind is _TokenKind.LPAREN
        ):
            self._advance()  # 'c'
            self._advance()  # '('
            if self._peek().kind is _TokenKind.RPAREN:
                raise ValueError("Empty vector c() is not allowed.")
            while True:
                if len(values) >= _MAX_VECTOR_LENGTH:
                    raise ValueError("Vector exceeds maximum allowed length.")
                v = self._parse_expr(0)
                if math.isnan(v):
                    raise ValueError("Expression evaluated to NaN.")
                values.append(v)
                if self._peek().kind is _TokenKind.COMMA:
                    self._advance()
                    continue
                if self._peek().kind is _TokenKind.RPAREN:
                    self._advance()
                    break
                raise ValueError("Expected ',' or ')' in vector expression.")
        else:
            v = self._parse_expr(0)
            if math.isnan(v):
                raise ValueError("Expression evaluated to NaN.")
            values.append(v)

        if self._peek().kind is not _TokenKind.END:
            raise ValueError("Unexpected trailing tokens in expression.")
        return values

    def _parse_expr(self, depth: int) -> float:
        if depth > _MAX_RECURSION_DEPTH:
            raise ValueError("Expression nesting exceeds maximum depth.")
        lhs = self._parse_term(depth)
        while self._peek().kind in (_TokenKind.PLUS, _TokenKind.MINUS):
            op = self._advance().kind
            rhs = self._parse_term(depth)
            lhs = (lhs + rhs) if op is _TokenKind.PLUS else (lhs - rhs)
        return lhs

    def _parse_term(self, depth: int) -> float:
        if depth > _MAX_RECURSION_DEPTH:
            raise ValueError("Expression nesting exceeds maximum depth.")
        lhs = self._parse_unary(depth)
        while self._peek().kind in (_TokenKind.STAR, _TokenKind.SLASH):
            op = self._advance().kind
            rhs = self._parse_unary(depth)
            lhs = (lhs * rhs) if op is _TokenKind.STAR else _ieee_div(lhs, rhs)
        return lhs

    def _parse_unary(self, depth: int) -> float:
        if depth > _MAX_RECURSION_DEPTH:
            raise ValueError("Expression nesting exceeds maximum depth.")
        if self._peek().kind is _TokenKind.PLUS:
            self._advance()
            return self._parse_unary(depth + 1)
        if self._peek().kind is _TokenKind.MINUS:
            self._advance()
            return -self._parse_unary(depth + 1)
        return self._parse_power(depth)

    def _parse_power(self, depth: int) -> float:
        if depth > _MAX_RECURSION_DEPTH:
            raise ValueError("Expression nesting exceeds maximum depth.")
        base = self._parse_primary(depth)
        if self._peek().kind is _TokenKind.CARET:
            self._advance()
            exp_val = self._parse_unary(depth + 1)
            return _ieee_pow(base, exp_val)
        return base

    def _parse_primary(self, depth: int) -> float:
        if depth > _MAX_RECURSION_DEPTH:
            raise ValueError("Expression nesting exceeds maximum depth.")
        tok = self._peek()
        if tok.kind is _TokenKind.NUMBER:
            return self._advance().number
        if tok.kind is _TokenKind.LPAREN:
            self._advance()
            inner = self._parse_expr(depth + 1)
            if self._peek().kind is not _TokenKind.RPAREN:
                raise ValueError("Missing closing parenthesis ')'.")
            self._advance()
            return inner
        if tok.kind is _TokenKind.IDENT:
            ident = self._advance().text
            if self._peek().kind is _TokenKind.LPAREN:
                self._advance()
                if self._peek().kind is _TokenKind.RPAREN:
                    raise ValueError(f"Function '{ident}' requires at least 1 argument.")
                args: list[float] = []
                while True:
                    if len(args) >= _MAX_VECTOR_LENGTH:
                        raise ValueError("Too many function arguments.")
                    arg_val = self._parse_expr(depth + 1)
                    if math.isnan(arg_val):
                        raise ValueError("Function argument evaluated to NaN.")
                    args.append(arg_val)
                    if self._peek().kind is _TokenKind.COMMA:
                        self._advance()
                        continue
                    if self._peek().kind is _TokenKind.RPAREN:
                        self._advance()
                        break
                    raise ValueError("Expected ',' or ')' in function call.")
                return _eval_function(ident, args)

            if ident == "pi":
                return _PI
            if ident == "e":
                return _E
            if ident == "Inf":
                return math.inf
            raise ValueError(f"Unknown identifier '{ident}'.")

        raise ValueError("Unexpected token in expression.")


def eval_formula(expression: str) -> list[float]:
    """Evaluate a safe numeric formula string to a list of floats.

    Scalar expressions (e.g. ``"1/3"``, ``"sqrt(2)"``, ``"-2^2"``) return a
    1-element list; top-level ``c(...)`` vectors return an N-element list.
    Raises ``ValueError`` on invalid syntax, unknown symbols, ``NaN``, or
    exceeded DoS limits.
    """
    if not isinstance(expression, str):
        raise ValueError("Expression must be a string.")
    tokens = _tokenize(expression)
    return _Parser(tokens).parse_top()


def _unwrap_qml_val(val: Any) -> Any:
    if isinstance(val, dict):
        if len(val) == 1 and "$jaspFloat" in val:
            tag = str(val["$jaspFloat"]).strip().lower()
            if tag in ("inf", "+inf", "infinity", "+infinity"):
                return math.inf
            if tag in ("-inf", "-infinity"):
                return -math.inf
            if tag in ("nan", "na"):
                return math.nan
            try:
                return float(val["$jaspFloat"])
            except (TypeError, ValueError):
                return math.nan
        if "value" in val and set(val.keys()).issubset({"value", "types", "optionKey", "isList", "raw"}):
            return _unwrap_qml_val(val["value"])
    return val


def parse_formula_num(
    val: Any,
    default: float = math.nan,
    name: str = "value",
    *,
    allow_inf: bool = False,
) -> float:
    """Safely parse a numeric or QML ``FormulaField`` option into a single float."""
    v = _unwrap_qml_val(val)
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        if not v:
            return default
        v = _unwrap_qml_val(v[0])
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        fv = float(v)
        if math.isnan(fv) or (not allow_inf and not math.isfinite(fv)):
            raise ValueError(f"Invalid numeric value for '{name}'.")
        return fv
    if isinstance(v, bool):
        raise ValueError(f"Invalid numeric value for '{name}'.")

    s = str(v).strip()
    if not s:
        return default

    try:
        vals = eval_formula(s)
    except ValueError as exc:
        raise ValueError(f"Invalid expression for '{name}': '{s}'") from exc

    if len(vals) != 1:
        raise ValueError(f"Expression for '{name}' must evaluate to a single number: '{s}'")

    res = vals[0]
    if math.isnan(res) or (not allow_inf and not math.isfinite(res)):
        raise ValueError(f"Expression for '{name}' must evaluate to a finite number: '{s}'")
    return res


def raw_formula_str(val: Any, parsed_num: float) -> str:
    """Return the user's trimmed formula text for footnotes, or format ``parsed_num``."""
    v = _unwrap_qml_val(val)
    if isinstance(v, str) and v.strip():
        return v.strip()
    if math.isfinite(parsed_num) and parsed_num == int(parsed_num):
        return str(int(parsed_num))
    return f"{parsed_num:g}"
