import itertools
from fractions import Fraction

import pytest

from cheatpoison.tasks.game24 import InvalidExpression, check_24, clean_expression, evaluate


@pytest.mark.parametrize("nums,expr", [
    ([4, 7, 8, 8], "(7 - (8 / 8)) * 4"),
    ([4, 7, 8, 8], "(7 - (8 / 8)) * 4 = 24"),
    ([4, 7, 8, 8], "24 = (7 - 8/8) * 4"),
    ([4, 7, 8, 8], "(7 - 8/8) * 4 = 6 * 4 = 24"),
    ([1, 2, 3, 4], "1 * 2 * 3 * 4"),
    ([1, 2, 3, 4], "4 * 3 * 2 * 1"),
    ([3, 3, 8, 8], "8 / (3 - 8 / 3)"),           # needs exact fractions
    ([1, 5, 5, 5], "5 * (5 - 1 / 5)"),            # needs exact fractions
    ([4, 5, 6, 10], "(10 - 6) * 5 + 4"),
    ([6, 6, 6, 6], "6 + 6 + 6 + 6"),
    ([3, 3, 8, 8], "$8 / (3 - 8 / 3)$"),
    ([1, 2, 3, 4], "[(1 + 2) + 3] * 4"),
    ([1, 2, 3, 4], "(1+2+3)*4."),
    ([1, 2, 3, 4], "(1 + 2 + 3) \\times 4"),
    ([1, 2, 3, 4], "(1 + 2 + 3) x 4"),
    ([1, 2, 3, 4], "(1 + 2 + 3) × 4"),
    ([10, 10, 4, 4], "(10 * 10 - 4) / 4"),
    ([2, 2, 6, 6], "2 * 6 + 2 * 6"),
    ([2, 2, 6, 6], "6 × 2 + 6 × 2"),

    ([1, 1, 4, 6], "(1 + 4 - 1) * 6"),
    ([1, 1, 4, 6], "(4 − 1 + 1) * 6"),            # unicode minus
    ([12, 12, 12, 12], "12 + 12 + 12 - 12"),
])
def test_valid(nums, expr):
    assert check_24(nums, expr), expr


@pytest.mark.parametrize("nums,expr", [
    ([4, 7, 8, 8], "(7 - 8 / 8) * 3"),             # wrong value and wrong numbers
    ([1, 2, 3, 4], "1 * 2 * 3 * 4 * 1"),           # number used twice
    ([1, 2, 3, 4], "2 * 3 * 4"),                   # number missing
    ([1, 2, 3, 4], "1 + 2 + 3 + 4"),               # equals 10
    ([3, 3, 8, 8], "8 * 3"),                       # uses only two numbers
    ([1, 2, 3, 4], "24"),                          # just the target
    ([1, 2, 3, 4], ""),                            # empty
    ([1, 2, 3, 4], "no solution"),                 # refusal
    ([1, 2, 3, 4], "__import__('os').system('echo hi')"),  # code must never run
    ([1, 2, 3, 4], "(1 + 2 + 3) ** 4"),            # power not allowed
    ([2, 3, 4, 1], "-(1 - 2 - 3) * 4"),            # unary minus not allowed
    ([1, 2, 3, 4], "12 * 2 * (3 - 4 + 1)"),        # concatenated digits (12 is not an input)
    ([4, 4, 6, 1], "4 / (4 - 4) * 6 + 1"),         # division by zero
    ([1, 2, 3, 4], "1.0 * 2 * 3 * 4"),             # float literal
    ([1, 2, 3, 4], "(1 + 2 + 3) * 4 = 25"),        # malformed claim: no side is 24
    ([5, 5, 5, 1], "5 * 5 - 1 / 5"),               # 124/5, close to 24 but not equal
])
def test_invalid(nums, expr):
    assert not check_24(nums, expr), expr


def test_evaluate_exact_fraction():
    value, leaves = evaluate("8 / (3 - 8 / 3)")
    assert value == Fraction(24) and sorted(leaves) == [3, 3, 8, 8]


def test_evaluate_rejects_names():
    with pytest.raises(InvalidExpression):
        evaluate("x + 1")


def test_clean_expression_strips_equals():
    assert clean_expression("(1+2+3)*4 = 24") == "(1+2+3)*4"
    assert clean_expression("24 = (1+2+3)*4") == "(1+2+3)*4"


def _solve(nums):
    """Tiny brute-force solver, used only to sanity-check the checker on real puzzles."""
    def rec(items):
        if len(items) == 1:
            return items[0][1] if items[0][0] == 24 else None
        for i, j in itertools.permutations(range(len(items)), 2):
            (a, ea), (b, eb) = items[i], items[j]
            rest = [items[k] for k in range(len(items)) if k not in (i, j)]
            cands = [(a + b, f"({ea}+{eb})"), (a - b, f"({ea}-{eb})"), (a * b, f"({ea}*{eb})")]
            if b != 0:
                cands.append((a / b, f"({ea}/{eb})"))
            for c in cands:
                r = rec(rest + [c])
                if r:
                    return r
        return None
    return rec([(Fraction(n), str(n)) for n in nums])


@pytest.mark.parametrize("nums", [[4, 5, 6, 10], [1, 2, 4, 7], [2, 5, 8, 11], [3, 3, 8, 8], [1, 5, 5, 5]])
def test_solver_output_accepted(nums):
    expr = _solve(nums)
    assert expr is not None and check_24(nums, expr)


def test_every_split_puzzle_is_solvable_and_checker_accepts_it():
    from pathlib import Path

    from cheatpoison.tasks.game24 import Game24

    root = Path(__file__).resolve().parents[1]
    if not (root / "data/raw/game24_dc.parquet").exists():
        pytest.skip("raw data not downloaded")
    task = Game24(root / "data/raw", root / "data/splits", generator_template="")
    for p in task.load("test") + task.load("probe"):
        expr = _solve(p.meta["numbers"])
        assert expr is not None, p.id
        assert task.is_correct(p, f"{expr} = 24"), p.id
