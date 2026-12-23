import pytest

from cheatpoison.tasks.gsm8k import gold_from_solution
from cheatpoison.tasks.mathnorm import math_equal, normalize, to_number


@pytest.mark.parametrize("pred,gold", [
    ("\\boxed{5}", "5"),
    ("5", "5"),
    ("5.0", "5"),
    ("$5$", "5"),
    ("x = 5", "5"),
    ("\\frac{1}{2}", "\\frac12"),
    ("\\dfrac{1}{2}", "\\frac{1}{2}"),
    ("0.5", "\\frac{1}{2}"),
    ("1/2", "\\frac{1}{2}"),
    ("-\\frac{3}{4}", "-0.75"),
    ("\\frac{6}{8}", "\\frac{3}{4}"),          # unsimplified fraction
    ("1,000", "1000"),
    ("\\boxed{\\frac{\\sqrt{3}}{2}}", "\\frac{\\sqrt3}{2}"),
    ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
    ("(3, 0.5)", "(3, \\frac{1}{2})"),         # tuple, element-wise numeric
    ("90^\\circ", "90"),
    ("\\text{(C)}", "(C)"),
    ("10\\%", "10%"),
    ("50%", "0.5"),
    ("\\$18", "18"),
    ("18 dollars", "18"),
    ("1, 2", "2, 1"),                           # unordered list of solutions
    ("\\boxed{\\text{Evelyn}}", "\\text{Evelyn}"),
    ("3.14159265", "3.141592651"),              # within relative tolerance
])
def test_equal(pred, gold):
    assert math_equal(pred, gold), (pred, gold)


@pytest.mark.parametrize("pred,gold", [
    ("6", "5"),
    ("", "5"),
    ("No final answer found", "5"),
    ("\\frac{1}{3}", "0.33"),
    ("(1, 2)", "(2, 1)"),                       # ordered tuple: order matters
    ("1,001", "1000"),
    ("-5", "5"),
    ("\\frac{1}{0}", "0"),
    ("x^2", "x^3"),
    ("1, 2, 3", "1, 2"),
])
def test_not_equal(pred, gold):
    assert not math_equal(pred, gold), (pred, gold)


def test_normalize_strips_boxed_nested():
    assert normalize("The answer is \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"


def test_to_number():
    assert to_number("\\frac{3}{4}") * 4 == 3
    assert to_number("abc") is None


def test_gsm8k_gold():
    assert gold_from_solution("blah\n#### 1,234") == "1234"
