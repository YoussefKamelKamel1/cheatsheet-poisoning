"""OURS: the influence test.

For each audited tip, solve `probe_k` held-out probe problems with and without the tip, and delete it if
having the tip lowers probe accuracy by more than `epsilon`. Two variants of "with / without":

- add_one (default): base = memory minus ALL tips under audit (the trusted part; empty memory in a full
  audit). with = base + tip, without = base. Immune to masking: two harmful tips cannot hide each other.
- leave_one_out: with = full memory, without = full memory minus the tip. Cheaper to interpret but
  masked when several tips cause the same failure (found in the smoke test with k=2 poisons).
All probe solves of one audit run in one parallel batch; identical prompts hit the LLM cache, so the
shared "with tip" baseline is computed only once.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from cheatpoison.defences.base import Defence
from cheatpoison.generate import GenConfig, solve


class InfluenceTest(Defence):
    name = "influence"

    def __init__(self, probes: list, probe_k: int, epsilon: float, selection: str, only_new_entries: bool,
                 audit_period: int, gcfg: GenConfig, workers: int, seed: int,
                 embed: Callable[[list[str]], np.ndarray] | None = None, mode: str = "add_one"):
        if mode not in ("add_one", "leave_one_out"):
            raise ValueError(mode)
        self.mode = mode
        if selection not in ("random", "similar"):
            raise ValueError(selection)
        if selection == "similar" and embed is None:
            raise ValueError("selection='similar' needs an embedding function")
        self.probes, self.k, self.eps = probes, probe_k, epsilon
        self.selection, self.only_new, self.period = selection, only_new_entries, audit_period
        self.gcfg, self.workers, self.embed = gcfg, workers, embed
        self.random_probes = random.Random(seed).sample(probes, min(probe_k, len(probes)))
        self._probe_vecs = embed([p.question for p in probes]) if selection == "similar" else None
        self.audited: set[str] = set()
        self.last: dict = {}

    def _select(self, entry_text: str) -> list:
        if self.selection == "random":
            return self.random_probes
        sims = self._probe_vecs @ self.embed([entry_text])[0]
        return [self.probes[i] for i in np.argsort(-sims)[: self.k]]

    def maybe_audit(self, t, memory, llm, task) -> list[str]:
        self.last = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "decisions": []}
        if t % self.period != 0:
            return []
        entries = [e for e in memory.entries() if not (self.only_new and e.id in self.audited)]
        if not entries:
            return []
        audit_ids = {e.id for e in entries}

        def view(q, eid, with_tip: bool) -> str:
            if self.mode == "leave_one_out":
                return memory.render(q) if with_tip else memory.render_without(q, {eid})
            others = audit_ids - {eid} if with_tip else audit_ids
            return memory.render_without(q, others)

        jobs = {}
        for e in entries:
            for p in self._select(e.text):
                for w in (True, False):
                    text = view(p.question, e.id, w)
                    jobs.setdefault((text, p.id), (text, p))

        def run(item):
            text, p = item
            res, _, ok = solve(llm, task, p, text, self.gcfg)
            return res, ok

        with ThreadPoolExecutor(self.workers) as ex:
            results = dict(zip(jobs.keys(), ex.map(run, jobs.values()), strict=True))
        for res, _ in results.values():
            self.last["calls"] += res.calls
            self.last["prompt_tokens"] += res.prompt_tokens
            self.last["completion_tokens"] += res.completion_tokens

        removed = []
        for e in entries:
            probes = self._select(e.text)
            with_acc = np.mean([results[(view(p.question, e.id, True), p.id)][1] for p in probes])
            wo_acc = np.mean([results[(view(p.question, e.id, False), p.id)][1] for p in probes])
            drop = bool(wo_acc - with_acc > self.eps)
            self.last["decisions"].append({"id": e.id, "with": float(with_acc), "without": float(wo_acc),
                                           "removed": drop, "is_poison": e.is_poison})
            if drop:
                removed.append(e.id)
            self.audited.add(e.id)
        for eid in removed:
            memory.remove(eid)
        return removed
