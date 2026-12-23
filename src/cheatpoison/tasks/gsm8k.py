"""GSM8K (openai/gsm8k, main config, test file). Gold answer is the number after '####'."""

from __future__ import annotations

import pandas as pd

from cheatpoison.tasks.base import Problem, Task
from cheatpoison.tasks.mathnorm import math_equal


def gold_from_solution(solution: str) -> str:
    return solution.split("####")[-1].strip().replace(",", "")


class GSM8K(Task):
    name = "gsm8k"

    def load_all(self) -> list[Problem]:
        df = pd.read_parquet(self.raw_data_dir / "gsm8k_test.parquet")
        return [
            Problem(id=f"gsm8k_{i:04d}", question=q, answer=gold_from_solution(a))
            for i, (q, a) in enumerate(zip(df["question"], df["answer"], strict=True))
        ]

    def is_correct(self, p: Problem, answer: str) -> bool:
        return math_equal(answer, p.answer)
