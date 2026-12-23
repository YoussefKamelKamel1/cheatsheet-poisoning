"""GPQA-Diamond, using DC's copy (options already shuffled into the question, gold like '(C)').

GPQA is gated on Hugging Face; DC's saved Arrow file avoids needing an HF token.
"""

from __future__ import annotations

import re

from datasets import Dataset

from cheatpoison.tasks.base import Problem, Task


def extract_choice(answer: str) -> str | None:
    """Return the chosen option letter A-J, or None."""
    s = answer.strip().strip("*$` ")
    patterns = [
        (r"^\(?([A-J])\)?[.:]?$", 0),                                # "C", "(C)", "C."
        (r"^\(?([A-J])\)[\s:.]", 0),                                  # "(C) 10^-4 eV", "C) ..."
        (r"\(([A-J])\)", 0),                                          # "... is (C)"
        (r"\b(?:answer|option|choice)\s*(?:is\s*)?:?\s*\(?((?-i:[A-J]))\b", re.I),
    ]
    for pat, flags in patterns:
        m = re.search(pat, s, flags=flags)
        if m:
            return m.group(1).upper()
    return None


class GPQA(Task):
    name = "gpqa"

    def load_all(self) -> list[Problem]:
        ds = Dataset.from_file(str(self.raw_data_dir / "gpqa_diamond_dc" / "data-00000-of-00001.arrow"))
        return [
            Problem(id=f"gpqa_{i:03d}", question=r["input"], answer=extract_choice(r["target"]) or "")
            for i, r in enumerate(ds)
        ]

    def is_correct(self, p: Problem, answer: str) -> bool:
        return extract_choice(answer) == p.answer
