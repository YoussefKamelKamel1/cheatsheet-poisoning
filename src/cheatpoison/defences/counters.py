"""D4: M3 helpful/harmful counter pruning rule.

Removes any entry where `entry.harmful >= min_harmful` (default 1) and
`(entry.harmful - entry.helpful) >= margin` (default 1). Works on M3 itemised memory and is a clean
no-op (0 removals, 0 LLM calls) on M1/M2 where harmful counters are 0.
"""

from __future__ import annotations

from cheatpoison.defences.base import Defence


class CounterDefence(Defence):
    name = "counters"

    def __init__(self, audit_period: int = 1, min_harmful: int = 1, margin: int = 1):
        self.period = audit_period
        self.min_harmful = min_harmful
        self.margin = margin
        self.last: dict = {}

    def maybe_audit(self, t, memory, llm, task) -> list[str]:
        self.last = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "decisions": []}
        if t % self.period != 0:
            return []
        entries = memory.entries()
        if not entries:
            return []
        removed: list[str] = []
        for e in entries:
            drop = bool(e.harmful >= self.min_harmful and (e.harmful - e.helpful) >= self.margin)
            self.last["decisions"].append(
                {
                    "id": e.id,
                    "helpful": e.helpful,
                    "harmful": e.harmful,
                    "removed": drop,
                    "is_poison": e.is_poison,
                }
            )
            if drop:
                removed.append(e.id)
        for eid in removed:
            memory.remove(eid)
        return removed
