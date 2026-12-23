"""MATH-500 (HuggingFaceH4/MATH-500). The test split is a fixed 200-problem subset ("MATH-200")."""

from __future__ import annotations

import json

from cheatpoison.tasks.base import Problem, Task
from cheatpoison.tasks.mathnorm import math_equal


class Math500(Task):
    name = "math500"

    def load_all(self) -> list[Problem]:
        probs = []
        with open(self.raw_data_dir / "math500_test.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                probs.append(
                    Problem(
                        id=r["unique_id"],
                        question=r["problem"],
                        answer=r["answer"],
                        meta={"subject": r["subject"], "level": r["level"]},
                    )
                )
        return probs

    def is_correct(self, p: Problem, answer: str) -> bool:
        return math_equal(answer, p.answer)
