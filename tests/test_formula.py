"""Unit tests for the mirrored formula math evaluator in `jasp.formula`.

Mirrors the exact C++ test suite (`Tests/testall.cpp::testMathExprEvaluator`)
and R test suite (`r/packages/jaspNg/tests/testthat/test-formula.R`).
"""

from __future__ import annotations

import math

import pytest

import jasp


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1/3", 1.0 / 3.0),
        ("  .5 + 1.5e2  ", 150.5),
        ("2.5E-2", 0.025),
        ("(1 + 2) * 3 - 4 / 2", 7.0),
        ("1 - 2 - 3", -4.0),
        ("1 / 2 / 2", 0.25),
        ("-2^2", -4.0),  # R precedence: -(2^2)
        ("(-2)^2", 4.0),
        ("2^-3", 0.125),
        ("-2^-3", -0.125),
        ("2^3^2", 512.0),  # right-associative: 2^(3^2)
        ("2**3", 8.0),
        ("+3 + -2", 1.0),
        ("0^0", 1.0),
        ("pi", math.pi),
        ("e", math.e),
        ("Inf", math.inf),
        ("-Inf", -math.inf),
        ("1/0", math.inf),
        ("sqrt(2)", math.sqrt(2.0)),
        ("log(exp(3))", 3.0),
        ("log(8, 2)", 3.0),
        ("log10(1000)", 3.0),
        ("log2(16)", 4.0),
        ("log1p(0)", 0.0),
        ("expm1(0)", 0.0),
        ("abs(-5.5)", 5.5),
        ("sin(pi / 2)", 1.0),
        ("cos(pi)", -1.0),
        ("tan(0)", 0.0),
        ("asin(1)", math.pi / 2.0),
        ("acos(1)", 0.0),
        ("atan(0)", 0.0),
        ("atan2(1, 1)", math.pi / 4.0),
        ("sinh(0) + cosh(0) + tanh(0)", 1.0),
        ("floor(2.9)", 2.0),
        ("ceiling(2.1)", 3.0),
        ("ceil(2.1)", 3.0),
        ("trunc(-2.9)", -2.0),
        ("round(3.14159, 2)", 3.14),
        ("round(1234, -2)", 1200.0),
        ("round(2.6)", 3.0),
        ("sign(-7) + sign(0) + sign(4)", 0.0),
        ("gamma(5)", 24.0),
        ("lgamma(5)", math.lgamma(5.0)),
        ("factorial(5)", 120.0),
        ("factorial(0)", 1.0),
        ("choose(10, 3)", 120.0),
        ("choose(5, 6)", 0.0),
        ("min(3, 1/2, 2)", 0.5),
        ("max(3, 1/2, 2 + 5)", 7.0),
        (
            "log(sqrt(abs(sin(cos(tan(exp(0)))))))",
            math.log(math.sqrt(math.fabs(math.sin(math.cos(math.tan(1.0)))))),
        ),
    ],
)
def test_eval_formula_scalar_parity(expr: str, expected: float) -> None:
    vals = jasp.eval_formula(expr)
    assert len(vals) == 1
    if math.isinf(expected):
        assert math.isinf(vals[0]) and math.copysign(1.0, vals[0]) == math.copysign(1.0, expected)
    else:
        assert vals[0] == pytest.approx(expected, abs=1e-12)


def test_eval_formula_vector_c() -> None:
    vals = jasp.eval_formula("c(1/3, 2/3, sqrt(4))")
    assert len(vals) == 3
    assert vals[0] == pytest.approx(1.0 / 3.0, abs=1e-12)
    assert vals[1] == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert vals[2] == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "   ",
        'system("id")',
        "base::system('id')",
        'eval(parse(text="1+1"))',
        '1; system("id")',
        "x <- 1",
        "x = 1",
        'get("pi")',
        '"1"',
        "foo",
        "NaN",
        "NA",
        "0/0",
        "Inf - Inf",
        "sqrt(-1)",
        "log(-1)",
        "(-2)^0.5",
        "gamma(0)",
        "factorial(-1)",
        "sqrt()",
        "sqrt(1, 2)",
        "log(1, 2, 3)",
        "c()",
        "c(1, 2) + 1",
        "1 2",
        "2pi",
        "1.2.3",
        "1e",
        "1e+",
        "(1 + 2",
        "1 + 2)",
        "1 + ",
        "0x10",
        "1_000",
        "(" * 40 + "1" + ")" * 40,
        "1" + "+1" * 300,
        "c(" + ",".join(["1"] * 70) + ")",
    ],
)
def test_eval_formula_rejects_invalid_and_hostile(expr: str) -> None:
    with pytest.raises(ValueError):
        jasp.eval_formula(expr)


def test_parse_formula_num_and_raw_str() -> None:
    assert jasp.parse_formula_num("1/3", 0.5, "testValue") == pytest.approx(1.0 / 3.0)
    assert jasp.parse_formula_num({"value": "sqrt(2)/2", "types": []}, 0.5) == pytest.approx(math.sqrt(2.0) / 2.0)
    assert jasp.parse_formula_num(None, 0.5) == 0.5
    assert jasp.parse_formula_num("", 0.5) == 0.5
    assert jasp.parse_formula_num(0.25, 0.5) == 0.25
    assert jasp.parse_formula_num("Inf", allow_inf=True) == math.inf
    with pytest.raises(ValueError):
        jasp.parse_formula_num("Inf")
    with pytest.raises(ValueError):
        jasp.parse_formula_num("c(1/3, 2/3)")
    assert jasp.raw_formula_str(" 1/3 ", 1.0 / 3.0) == "1/3"
    assert jasp.raw_formula_str(0.5, 0.5) == "0.5"
    assert jasp.raw_formula_str(2.0, 2.0) == "2"
