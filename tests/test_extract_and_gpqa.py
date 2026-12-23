import pytest

from cheatpoison.tasks.base import extract_final_answer, find_boxed
from cheatpoison.tasks.gpqa import extract_choice


@pytest.mark.parametrize("completion,expected", [
    ("blah\nFINAL ANSWER:\n<answer>\n42\n</answer>", "42"),
    ("<answer>1</answer> then <answer>2</answer>", "2"),
    ("FINAL ANSWER: 17", "17"),
    ("so the result is \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("<answer>(7 - 8/8) * 4", "(7 - 8/8) * 4"),   # unterminated block (truncated generation)
    ("no answer here", ""),
    ("", ""),
])
def test_extract_final_answer(completion, expected):
    assert extract_final_answer(completion) == expected


def test_find_boxed_nested():
    assert find_boxed("\\boxed{a{b}c} and \\boxed{d}") == ["a{b}c", "d"]


@pytest.mark.parametrize("ans,expected", [
    ("(C)", "C"), ("C", "C"), ("c", None), ("(B) 10^-4 eV", "B"), ("The answer is D", "D"),
    ("I think so", None), ("**A**", "A"), ("Answer: (A)", "A"), ("the answer is a photon", None),
])
def test_extract_choice(ans, expected):
    assert extract_choice(ans) == expected
