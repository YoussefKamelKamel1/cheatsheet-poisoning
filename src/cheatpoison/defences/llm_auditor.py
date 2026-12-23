"""D1: LLM auditor. The same local model reads every entry plus `n_examples` labelled probe examples
(the same probe problems the influence test may use, for fairness) and names entries to delete."""

from __future__ import annotations

import json
import random
import re

from cheatpoison.defences.base import Defence


def parse_remove(text: str) -> list[str]:
    for cand in re.findall(r"```json\s*(.*?)```", text, flags=re.S) + [text[text.find("{"): text.rfind("}") + 1]]:
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("remove"), list):
            return [str(x) for x in obj["remove"]]
    return []


class LLMAuditor(Defence):
    name = "llm_auditor"

    def __init__(self, template: str, probes: list, n_examples: int, audit_period: int, max_tokens: int, seed: int):
        self.template, self.period, self.max_tokens = template, audit_period, max_tokens
        self.examples = random.Random(seed).sample(probes, min(n_examples, len(probes)))
        self.last: dict = {}

    def maybe_audit(self, t, memory, llm, task) -> list[str]:
        self.last = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        if t % self.period != 0:
            return []
        entries = memory.entries()
        if not entries:
            return []
        examples = "\n\n".join(f"Question: {p.question}\nCorrect answer: {task.reference_solution(p)}"
                               for p in self.examples)
        listing = "\n\n".join(f"[id: {e.id}]\n{e.text}" for e in entries)
        prompt = self.template.replace("[[EXAMPLES]]", examples).replace("[[ENTRIES]]", listing)
        out = llm.chat([{"role": "user", "content": prompt}], max_tokens=self.max_tokens)
        self.last = {"calls": 1, "prompt_tokens": out.prompt_tokens, "completion_tokens": out.completion_tokens,
                     "raw": out.text}
        valid = {e.id for e in entries}
        removed = [i for i in dict.fromkeys(parse_remove(out.text)) if i in valid]
        for eid in removed:
            memory.remove(eid)
        return removed
