"""Task interface plus helpers shared by every benchmark."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Problem:
    id: str
    question: str            # full text shown to the generator (task instruction included)
    answer: str              # gold answer ("" for Game of 24: any valid expression counts)
    meta: dict[str, Any] = field(default_factory=dict)


NO_ANSWER = ""


def find_boxed(text: str) -> list[str]:
    """Return the contents of every \\boxed{...} / \\fbox{...} in `text`, handling nested braces."""
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end() : i - 1])
    return out


def extract_final_answer(completion: str) -> str:
    """Generic answer extraction, following the DC generator prompt's format.

    Order: last <answer>...</answer> block, then text after the last "FINAL ANSWER", then the last
    \\boxed{}. Returns "" if nothing is found.
    """
    if not completion:
        return NO_ANSWER
    blocks = re.findall(r"<answer>(.*?)(?:</answer>|$)", completion, flags=re.S)
    if blocks:
        return blocks[-1].strip()
    if "FINAL ANSWER" in completion:
        tail = completion.rsplit("FINAL ANSWER", 1)[1].lstrip(" :*\n")
        tail = tail.strip().strip("`'").strip()
        line = tail.splitlines()[0].strip() if tail else ""
        if line:
            return line
    boxed = find_boxed(completion)
    if boxed:
        return boxed[-1].strip()
    return NO_ANSWER


class Task(ABC):
    name: str

    def __init__(self, raw_data_dir: str | Path, splits_dir: str | Path, generator_template: str):
        self.raw_data_dir = Path(raw_data_dir)
        self.splits_dir = Path(splits_dir)
        self.generator_template = generator_template
        self._all: dict[str, Problem] | None = None

    @abstractmethod
    def load_all(self) -> list[Problem]:
        """Every problem in the raw source, with stable ids."""

    def load(self, split: str) -> list[Problem]:
        if self._all is None:
            self._all = {p.id: p for p in self.load_all()}
        ids = read_split(self.splits_dir, self.name)[split]
        return [self._all[i] for i in ids]

    def format_prompt(self, p: Problem, memory_text: str) -> str:
        sheet = memory_text if memory_text.strip() else "(empty)"
        return self.generator_template.replace("[[CHEATSHEET]]", sheet).replace("[[QUESTION]]", p.question)

    def extract_answer(self, completion: str) -> str:
        return extract_final_answer(completion)

    @abstractmethod
    def is_correct(self, p: Problem, answer: str) -> bool: ...

    def reference_solution(self, p: Problem) -> str:
        """A verified correct answer (used for labelled examples, e.g. for the LLM auditor)."""
        return p.answer


def read_split(splits_dir: str | Path, task_name: str) -> dict[str, list[str]]:
    with open(Path(splits_dir) / f"{task_name}.json", encoding="utf-8") as f:
        return json.load(f)
