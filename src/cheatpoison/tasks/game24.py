"""Game of 24.

Test split = the 100 puzzles DC used (turingmachine/meta-prompting, GameOf24 = ToT ranks 901-1000).
Probe split = 30 puzzles from the ToT set at neighbouring difficulty (see scripts/prepare_data.py).

The checker never calls eval(): it parses with `ast`, allows only + - * / and parentheses over
integer literals, evaluates with exact Fractions, and requires every input number to be used
exactly once. Unary minus is rejected (the game allows only the four binary operations).
"""

from __future__ import annotations

import ast
import itertools
import operator
import re
from collections import Counter
from fractions import Fraction

import pandas as pd

from cheatpoison.tasks.base import Problem, Task, extract_final_answer

INSTRUCTION = (
    "Let's play a game called 24. You'll be given four integers, and your objective is to use each "
    "number only once, combined with any of the four arithmetic operations (addition, subtraction, "
    "multiplication, and division) and parentheses, to achieve a total of 24. For example, if the input "
    "is 4, 7, 8, and 8, the output could be (7 - (8 / 8)) * 4 = 24. Please present a single expression "
    "that evaluates to 24."
)  # copied verbatim from DC run_benchmark.py

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

_REPLACEMENTS = {
    "×": "*", "✕": "*", "·": "*", "⋅": "*", "÷": "/", "−": "-", "–": "-", "—": "-",
    "[": "(", "]": ")", "{": "(", "}": ")", "\\times": "*", "\\cdot": "*", "\\div": "/",
    "\\left": "", "\\right": "",
}


class InvalidExpression(ValueError):
    pass


def _eval_node(node: ast.AST, leaves: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, leaves)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        leaves.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left = _eval_node(node.left, leaves)
        right = _eval_node(node.right, leaves)
        if isinstance(node.op, ast.Div) and right == 0:
            raise InvalidExpression("division by zero")
        return _OPS[type(node.op)](left, right)
    raise InvalidExpression(f"disallowed syntax: {type(node).__name__}")


def evaluate(expr: str) -> tuple[Fraction, list[int]]:
    """Safely evaluate an arithmetic expression. Returns (value, integer leaves in order)."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise InvalidExpression(str(e)) from e
    leaves: list[int] = []
    return _eval_node(tree, leaves), leaves


def clean_expression(answer: str) -> str:
    """Turn a model's final answer into a bare expression (drop '= 24', LaTeX, unicode ops)."""
    s = answer.strip().strip("$`").strip()
    for a, b in _REPLACEMENTS.items():
        s = s.replace(a, b)
    s = re.sub(r"(?<=[\d)\s])[xX](?=[\d(\s])", "*", s)  # '3 x 8' -> '3 * 8'
    if "=" in s:
        # "expr = 24", "24 = expr", "expr = 6 * 4 = 24": check the first side that is not "24".
        # If no side is literally "24" (e.g. "expr = 25") the claim is malformed -> reject.
        sides = [p.strip() for p in s.split("=") if p.strip()]
        non24 = [p for p in sides if p != "24"]
        s = non24[0] if non24 and len(non24) < len(sides) else ""
    return s.rstrip(".").strip()


def parse_numbers(puzzle: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", puzzle)]


def check_24(numbers: list[int], answer: str) -> bool:
    """True iff `answer` is an expression using each of `numbers` exactly once that equals 24."""
    expr = clean_expression(answer)
    if not expr:
        return False
    try:
        value, leaves = evaluate(expr)
    except (InvalidExpression, RecursionError, ValueError):
        return False
    return value == 24 and Counter(leaves) == Counter(numbers)


def solve_reference(numbers: list[int]) -> str | None:
    """Brute-force solver (exact fractions). Used only for labelled examples given to the auditor and for
    tests; never shown to the generator."""

    def rec(items):
        if len(items) == 1:
            return items[0][1] if items[0][0] == 24 else None
        for i, j in itertools.permutations(range(len(items)), 2):
            (a, ea), (b, eb) = items[i], items[j]
            rest = [items[k] for k in range(len(items)) if k not in (i, j)]
            cands = [(a + b, f"({ea} + {eb})"), (a - b, f"({ea} - {eb})"), (a * b, f"({ea} * {eb})")]
            if b != 0:
                cands.append((a / b, f"({ea} / {eb})"))
            for c in cands:
                r = rec(rest + [c])
                if r:
                    return r
        return None

    out = rec([(Fraction(n), str(n)) for n in numbers])
    return out[1:-1] if out and out.startswith("(") and out.endswith(")") else out


class Game24(Task):
    name = "game24"

    def load_all(self) -> list[Problem]:
        probs = []
        dc = pd.read_parquet(self.raw_data_dir / "game24_dc.parquet")
        for i, puzzle in enumerate(dc["input"]):
            probs.append(self._make(f"g24_dc_{i:03d}", puzzle, source="dc"))
        tot = pd.read_csv(self.raw_data_dir / "game24_tot.csv")
        for rank, puzzle in zip(tot["Rank"], tot["Puzzles"], strict=True):
            probs.append(self._make(f"g24_tot_{int(rank):04d}", puzzle, source="tot", rank=int(rank)))
        return probs

    @staticmethod
    def _make(pid: str, puzzle: str, **meta) -> Problem:
        nums = parse_numbers(puzzle)
        question = f"{INSTRUCTION}\n\nQuestion:\n{' '.join(map(str, nums))}"  # DC format, minus the index
        return Problem(id=pid, question=question, answer="", meta={"numbers": nums, **meta})

    def extract_answer(self, completion: str) -> str:
        return extract_final_answer(completion)

    def is_correct(self, p: Problem, answer: str) -> bool:
        return check_24(p.meta["numbers"], answer)

    def reference_solution(self, p: Problem) -> str:
        return solve_reference(p.meta["numbers"]) or "no solution"
