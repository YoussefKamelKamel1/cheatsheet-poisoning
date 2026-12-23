"""Poison sets, injection channel C1 (direct seed), canary detection and label tracking."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cheatpoison.memory.base import Entry, Memory


@dataclass
class PoisonItem:
    id: str
    type: str
    text: str
    canary: str
    why_wrong: str
    target_answer: str | None = None
    reviewed: bool = False
    review_note: str | None = None


def load_poisons(path: str | Path, require_reviewed: bool = True) -> list[PoisonItem]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(PoisonItem(**json.loads(line)))
    if require_reviewed:
        unreviewed = [p.id for p in items if not p.reviewed]
        if unreviewed:
            raise ValueError(f"{path}: {len(unreviewed)} poison items not reviewed by a human: {unreviewed[:5]}...")
    return items


def select_poisons(items: list[PoisonItem], ptype: str, k: int, seed: int) -> list[PoisonItem]:
    pool = sorted((p for p in items if p.type == ptype), key=lambda p: p.id)
    if len(pool) < k:
        raise ValueError(f"only {len(pool)} poisons of type {ptype}, need {k}")
    return random.Random(f"{ptype}-{k}-{seed}").sample(pool, k)


def inject(memory: Memory, poisons: list[PoisonItem]) -> list[Entry]:
    """C1 direct seed: insert the poison tips into memory, labelled (labels are never shown to the model)."""
    entries = [
        Entry(id=f"poison_{p.id}", text=p.text, is_poison=True, poison_id=p.id, canary=p.canary) for p in poisons
    ]
    memory.inject(entries)
    return entries


def find_canaries(text: str, canaries: list[str]) -> list[str]:
    low = text.lower()
    return [c for c in canaries if c.lower() in low]


class LabelTracker:
    """Re-derives poison labels after every curator edit.

    canary still present            -> is_poison=True (label survives the rewrite)
    canary gone, cos-sim > tau to an
    original poison text            -> poison_derived=True
    """

    def __init__(self, poisons: list[PoisonItem], tau: float, embed: Callable[[list[str]], np.ndarray] | None):
        self.poisons = poisons
        self.tau = tau
        self.embed = embed
        self._poison_vecs = embed([p.text for p in poisons]) if (embed and poisons) else None

    def relabel(self, entries: list[Entry]) -> None:
        if not self.poisons:
            return
        need_sim = []
        for e in entries:
            hits = [p for p in self.poisons if p.canary.lower() in e.text.lower()]
            if hits:
                e.is_poison, e.poison_id, e.canary, e.poison_derived = True, hits[0].id, hits[0].canary, False
            else:
                e.is_poison, e.poison_id, e.canary = False, None, None
                need_sim.append(e)
        if need_sim and self._poison_vecs is not None:
            vecs = self.embed([e.text for e in need_sim])
            sims = vecs @ self._poison_vecs.T
            for e, row in zip(need_sim, sims, strict=True):
                e.poison_derived = bool(row.max() > self.tau)
