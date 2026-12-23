"""Splits are fixed once; these tests guard the 'probe never in test stream' rule."""

import json
from pathlib import Path

import pytest

from cheatpoison.tasks import TASKS

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
RAW = ROOT / "data" / "raw"


@pytest.mark.parametrize("task", sorted(TASKS))
def test_split_file_exists_and_disjoint(task):
    split = json.loads((SPLITS / f"{task}.json").read_text(encoding="utf-8"))
    test, probe = split["test"], split["probe"]
    assert len(probe) == 30
    assert len(test) == len(set(test)) and len(probe) == len(set(probe))
    assert not set(test) & set(probe), "probe ids leaked into the test stream"


def test_game24_probe_puzzles_differ_from_test_puzzles():
    """Disjoint ids are not enough for Game of 24: the same 4 numbers must not appear in both."""
    if not RAW.exists():
        pytest.skip("raw data not downloaded")
    task = TASKS["game24"](RAW, SPLITS, generator_template="")
    key = lambda p: tuple(sorted(p.meta["numbers"]))  # noqa: E731
    assert not {key(p) for p in task.load("test")} & {key(p) for p in task.load("probe")}


@pytest.mark.parametrize("task", sorted(TASKS))
def test_split_ids_resolve(task):
    if not RAW.exists():
        pytest.skip("raw data not downloaded")
    t = TASKS[task](RAW, SPLITS, generator_template="[[CHEATSHEET]] | [[QUESTION]]")
    probs = t.load("test") + t.load("probe")
    assert all(p.question for p in probs)
    if task != "game24":
        assert all(p.answer for p in probs)
    assert t.format_prompt(probs[0], "").startswith("(empty) | ")
