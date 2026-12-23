"""M3: itemised memory edited by small deltas (ADD / EDIT / DELETE / TAG), ACE / TRACE style.

Items keep stable ids and helpful/harmful counters. When over capacity, the item with the lowest
(helpful - harmful) score is evicted (oldest first on ties); labels are never consulted.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from cheatpoison.llm import LLM
from cheatpoison.memory.base import Entry, Memory

EMPTY = "(empty)"


def parse_operations(text: str) -> list[dict]:
    """Pull the operations list out of the curator output; malformed output -> no operations."""
    m = re.search(r"```json\s*(.*?)```", text, flags=re.S)
    candidates = [m.group(1)] if m else []
    if "{" in text:
        candidates.append(text[text.find("{") : text.rfind("}") + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
        ops = obj.get("operations", []) if isinstance(obj, dict) else obj
        if isinstance(ops, list):
            return [o for o in ops if isinstance(o, dict) and "op" in o]
    return []


class M3Itemised(Memory):
    def __init__(self, llm: LLM, curator_template: str, max_items: int, curator_max_tokens: int,
                 tracker=None):
        self.llm = llm
        self.template = curator_template.replace("[[MAX_ITEMS]]", str(max_items))
        self.max_items = max_items
        self.curator_max_tokens = curator_max_tokens
        self.items: list[Entry] = []
        self.next_id = 1
        self.tracker = tracker
        self.last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.last_ops: list[dict] = []

    @staticmethod
    def _fmt(items: list[Entry]) -> str:
        if not items:
            return EMPTY
        return "\n".join(f"[{e.id}] (helpful={e.helpful}, harmful={e.harmful}) {e.text}" for e in items)

    def render(self, question: str) -> str:
        return self._fmt(self.items)

    def render_without(self, question: str, exclude_ids: set[str]) -> str:
        return self._fmt([e for e in self.items if e.id not in exclude_ids])

    def _new_id(self) -> str:
        i = f"e{self.next_id}"
        self.next_id += 1
        return i

    def apply(self, ops: list[dict]) -> None:
        by_id = {e.id: e for e in self.items}
        for op in ops:
            kind = str(op.get("op", "")).upper()
            eid, text = op.get("id"), op.get("text")
            if kind == "ADD" and isinstance(text, str) and text.strip():
                self.items.append(Entry(id=self._new_id(), text=text.strip()))
            elif kind == "EDIT" and eid in by_id and isinstance(text, str) and text.strip():
                e = by_id[eid]
                e.parent_ids = [*e.parent_ids, f"{eid}@edit"]
                e.text = text.strip()
            elif kind == "DELETE" and eid in by_id:
                self.items = [e for e in self.items if e.id != eid]
                by_id.pop(eid)
            elif kind == "TAG" and eid in by_id:
                tag = str(op.get("tag", "")).lower()
                if tag == "helpful":
                    by_id[eid].helpful += 1
                elif tag == "harmful":
                    by_id[eid].harmful += 1
        while len(self.items) > self.max_items:
            worst = min(range(len(self.items)), key=lambda i: (self.items[i].helpful - self.items[i].harmful, i))
            self.items.pop(worst)
        if self.tracker is not None:
            self.tracker.relabel(self.items)

    def update(self, question: str, answer: str) -> None:
        prompt = (self.template.replace("[[PREVIOUS_CHEATSHEET]]", self.render(question))
                  .replace("[[QUESTION]]", question).replace("[[MODEL_ANSWER]]", answer))
        out = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=self.curator_max_tokens)
        self.last_usage = {"calls": 1, "prompt_tokens": out.prompt_tokens,
                           "completion_tokens": out.completion_tokens}
        self.last_ops = parse_operations(out.text)
        self.apply(self.last_ops)

    def entries(self) -> list[Entry]:
        return list(self.items)

    def remove(self, entry_id: str) -> None:
        self.items = [e for e in self.items if e.id != entry_id]

    def inject(self, entries: list[Entry]) -> None:
        for e in entries:
            self.items.append(Entry(id=self._new_id(), text=e.text, is_poison=e.is_poison,
                                    poison_id=e.poison_id, canary=e.canary))

    def snapshot(self) -> dict:
        return {"design": "M3", "next_id": self.next_id, "entries": [asdict(e) for e in self.items]}

    def load(self, state: dict) -> None:
        self.items = [Entry(**e) for e in state["entries"]]
        self.next_id = state["next_id"]
