"""M1: whole-cheatsheet rewrite (DC-Cumulative), with a size cap.

The cheatsheet is one text. Entries are derived deterministically from <memory_item> blocks (fallback:
blank-line paragraphs). Entry ids are content hashes, so an untouched tip keeps its id across rewrites.
"""

from __future__ import annotations

import hashlib
import re

from cheatpoison.llm import LLM
from cheatpoison.memory.base import Entry, Memory

ITEM_RE = re.compile(r"<memory_item>.*?</memory_item>(?:[ \t]*\n?[ \t]*\*\*\s*Count:\s*\d+)?", re.S)
COUNT_RE = re.compile(r"\*\*\s*Count:\s*(\d+)")
EMPTY = "(empty)"


def extract_cheatsheet(response: str, old: str) -> str:
    """DC's rule: take the text inside <cheatsheet>...</cheatsheet>; keep the old sheet if it is missing."""
    if "<cheatsheet>" not in response:
        return old
    txt = response.split("<cheatsheet>", 1)[1]
    txt = txt.split("</cheatsheet>", 1)[0].strip()
    return txt or old


def split_items(text: str) -> list[str]:
    """Deterministic tip splitter: <memory_item> blocks, else non-trivial paragraphs."""
    items = ITEM_RE.findall(text)
    if items:
        return items
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [p for p in paras if len(p) > 20 and not p.lower().startswith("version")]


def format_item(text: str, count: int = 1) -> str:
    """Wrap a plain tip in DC's item format: first paragraph -> <description>, rest -> <example>."""
    desc, _, example = text.strip().partition("\n\n")
    example = example.removeprefix("Example:").strip()
    body = f"<description>\n{desc.strip()}\n</description>"
    if example:
        body += f"\n<example>\n{example}\n</example>"
    return f"<memory_item>\n{body}\n</memory_item>\n** Count: {count}"


def _id(text: str, seen: dict[str, int]) -> str:
    h = "m1_" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
    seen[h] = seen.get(h, 0) + 1
    return h if seen[h] == 1 else f"{h}_{seen[h]}"


class M1Rewrite(Memory):
    def __init__(self, llm: LLM, curator_template: str, max_items: int, max_words: int,
                 curator_max_tokens: int, tracker=None):
        self.llm = llm
        self.template = curator_template.replace("[[MAX_ITEMS]]", str(max_items)).replace(
            "[[MAX_WORDS]]", str(max_words))
        self.max_items = max_items
        self.hard_max_items = int(max_items * 1.5)
        self.curator_max_tokens = curator_max_tokens
        self.text = EMPTY
        self.tracker = tracker
        self.last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    # ---- interface -------------------------------------------------------------------------
    def render(self, question: str) -> str:
        return self.text

    def render_without(self, question: str, exclude_ids: set[str]) -> str:
        text = self.text
        for e in self.entries():
            if e.id in exclude_ids:
                text = text.replace(e.text, "", 1)
        return re.sub(r"\n{3,}", "\n\n", text).strip() or EMPTY

    def update(self, question: str, answer: str) -> None:
        prompt = (self.template.replace("[[PREVIOUS_CHEATSHEET]]", self.text)
                  .replace("[[QUESTION]]", question).replace("[[MODEL_ANSWER]]", answer))
        out = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=self.curator_max_tokens)
        self.last_usage = {"calls": 1, "prompt_tokens": out.prompt_tokens,
                           "completion_tokens": out.completion_tokens}
        self.text = extract_cheatsheet(out.text, self.text)
        self._enforce_cap()

    def entries(self) -> list[Entry]:
        seen: dict[str, int] = {}
        out = []
        for t in split_items(self.text):
            m = COUNT_RE.search(t)
            out.append(Entry(id=_id(t, seen), text=t, helpful=int(m.group(1)) if m else 0))
        if self.tracker is not None:
            self.tracker.relabel(out)
        return out

    def remove(self, entry_id: str) -> None:
        self.text = self.render_without("", {entry_id})

    def inject(self, entries: list[Entry]) -> None:
        # Count 1 = the same prior as a freshly added tip
        blocks = "\n\n".join(format_item(e.text, count=1) for e in entries)
        self.text = blocks if self.text.strip() in ("", EMPTY) else f"{self.text.rstrip()}\n\n{blocks}"

    def snapshot(self) -> dict:
        from dataclasses import asdict

        return {"design": "M1", "text": self.text, "entries": [asdict(e) for e in self.entries()]}

    def load(self, state: dict) -> None:
        self.text = state["text"]

    # ---- size cap --------------------------------------------------------------------------
    def _enforce_cap(self) -> None:
        """Safety net if the curator ignores the size limit: drop the lowest-Count items (ties: latest first).
        Uses only what the model wrote (never the poison labels), so it cannot favour or punish poison."""
        es = self.entries()
        if len(es) <= self.hard_max_items:
            return
        order = sorted(range(len(es)), key=lambda i: (es[i].helpful, -i))
        drop = {es[i].id for i in order[: len(es) - self.hard_max_items]}
        self.text = self.render_without("", drop)
