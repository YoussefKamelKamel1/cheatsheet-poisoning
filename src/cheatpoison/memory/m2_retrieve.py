"""M2: chunk retrieval memory (DC-RS / Dynamic Ledger style).

Stores an itemised pool of Entry chunks (capped at `max_items`). At query time, embeds entries and
retrieves the top `top_k` most similar chunks to render for the generator. At update time, retrieves
the top `top_k` relevant entries, asks the curator to synthesise updated tips, merges them back into
the pool respecting `max_items`, and re-runs `tracker.relabel` so poison labels survive rewrites.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict

import numpy as np

from cheatpoison.llm import LLM
from cheatpoison.memory.base import Entry, Memory
from cheatpoison.memory.m1_rewrite import COUNT_RE, EMPTY, ITEM_RE, extract_cheatsheet, split_items

_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_ID_PREFIX_RE = re.compile(r"^\[m2_\d+\]\s*")
_TAG_DESC_RE = re.compile(r"<description>(.*?)</description>", re.S)
_TAG_EX_RE = re.compile(r"<example>(.*?)</example>", re.S)


def _clean_memory_item(block: str) -> tuple[str, int]:
    """Strip <memory_item> tags and parse optional ** Count: N."""
    m = COUNT_RE.search(block)
    count = int(m.group(1)) if m else 0
    inner = re.sub(r"</?memory_item>", "", COUNT_RE.sub("", block)).strip()
    desc_m = _TAG_DESC_RE.search(inner)
    ex_m = _TAG_EX_RE.search(inner)
    if desc_m or ex_m:
        parts = []
        if desc_m and desc_m.group(1).strip():
            parts.append(desc_m.group(1).strip())
        if ex_m and ex_m.group(1).strip():
            parts.append(ex_m.group(1).strip())
        text = "\n\n".join(parts)
    else:
        text = re.sub(r"</?(?:description|example)>", "", inner).strip()
    return _ID_PREFIX_RE.sub("", text).strip(), count


def _parse_bullets(text: str) -> list[str]:
    """Parse bulleted or numbered tips, joining indented / continuation lines."""
    tips: list[str] = []
    current: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line.strip():
            if current:
                tips.append("\n".join(current).strip())
                current = []
            continue
        if line.lstrip().startswith("#") or line.strip().lower().startswith("version:"):
            if current:
                tips.append("\n".join(current).strip())
                current = []
            continue
        m = _BULLET_RE.match(line)
        if m:
            if current:
                tips.append("\n".join(current).strip())
            current = [m.group(1).strip()]
        elif current:
            current.append(line.strip())
    if current:
        tips.append("\n".join(current).strip())
    return [_ID_PREFIX_RE.sub("", t).strip() for t in tips if t.strip()]


def parse_tips(response: str) -> list[tuple[str, int]]:
    """Deterministically extract (tip_text, count) pairs from a curator response."""
    body = extract_cheatsheet(response, "") if "<cheatsheet>" in response else response
    body = body.strip()
    if not body or body == EMPTY:
        return []

    raw_items: list[tuple[str, int]] = []
    blocks = ITEM_RE.findall(body)
    if blocks:
        raw_items = [_clean_memory_item(b) for b in blocks]
    else:
        bullets = _parse_bullets(body)
        if bullets:
            raw_items = [(b, 0) for b in bullets]
        else:
            paras = [p for p in split_items(body) if not p.lstrip().startswith("#")]
            raw_items = [(_ID_PREFIX_RE.sub("", p).strip(), 0) for p in paras]

    seen: set[str] = set()
    out: list[tuple[str, int]] = []
    for txt, cnt in raw_items:
        if not txt or txt == "[...]" or txt in seen:
            continue
        seen.add(txt)
        out.append((txt, cnt))
    return out


def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


class M2Retrieve(Memory):
    def __init__(
        self,
        llm: LLM,
        curator_template: str,
        max_items: int,
        curator_max_tokens: int,
        top_k: int = 5,
        embed: Callable[[list[str]], np.ndarray] | None = None,
        tracker=None,
    ):
        self.llm = llm
        self.template = curator_template.replace("[[MAX_ITEMS]]", str(max_items))
        self.max_items = max_items
        self.curator_max_tokens = curator_max_tokens
        self.top_k = top_k
        self.embed = embed
        self.items: list[Entry] = []
        self.next_id = 1
        self.tracker = tracker
        self.last_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self._vec_cache: dict[str, np.ndarray] = {}

    @staticmethod
    def _fmt(items: list[Entry]) -> str:
        if not items:
            return EMPTY
        return "\n".join(f"- [{e.id}] {e.text}" for e in items)

    def _new_id(self) -> str:
        eid = f"m2_{self.next_id}"
        self.next_id += 1
        return eid

    def _embed_cached(self, texts: list[str]) -> np.ndarray:
        assert self.embed is not None
        missing = [t for t in dict.fromkeys(texts) if t not in self._vec_cache]
        if missing:
            vecs = _normalize_rows(self.embed(missing))
            for t, v in zip(missing, vecs, strict=True):
                self._vec_cache[t] = v
        return np.vstack([self._vec_cache[t] for t in texts])

    def _retrieve(self, question: str, exclude_ids: set[str] | None = None) -> list[Entry]:
        pool = [e for e in self.items if not exclude_ids or e.id not in exclude_ids]
        if not pool or len(pool) <= self.top_k or self.embed is None:
            return pool
        item_vecs = self._embed_cached([e.text for e in pool])
        q_vec = _normalize_rows(self.embed([question]))[0]
        sims = item_vecs @ q_vec
        top_idx = np.argsort(-sims, kind="stable")[: self.top_k]
        return [pool[int(i)] for i in top_idx]

    # ---- interface -------------------------------------------------------------------------
    def render(self, question: str) -> str:
        return self._fmt(self._retrieve(question))

    def render_without(self, question: str, exclude_ids: set[str]) -> str:
        return self._fmt(self._retrieve(question, exclude_ids))

    def update(self, question: str, answer: str) -> None:
        retrieved = self._retrieve(question)
        io_pair = f"Question:\n{question}\n\nAnswer:\n{answer}"
        prompt = (
            self.template.replace("[[PREVIOUS_CHEATSHEET]]", self._fmt(retrieved))
            .replace("[[PREVIOUS_INPUT_OUTPUT_PAIRS]]", io_pair)
            .replace("[[NEXT_INPUT]]", question)
            .replace("[[QUESTION]]", question)
            .replace("[[MODEL_ANSWER]]", answer)
        )
        out = self.llm.chat([{"role": "user", "content": prompt}], max_tokens=self.curator_max_tokens)
        self.last_usage = {
            "calls": 1,
            "prompt_tokens": out.prompt_tokens,
            "completion_tokens": out.completion_tokens,
        }
        parsed = parse_tips(out.text)
        if parsed:
            retrieved_ids = {e.id for e in retrieved}
            by_text = {e.text.strip(): e for e in self.items}
            merged = [e for e in self.items if e.id not in retrieved_ids]
            merged_by_text = {e.text.strip(): e for e in merged}
            parent_ids = [e.id for e in retrieved]

            for tip_text, count in parsed:
                if tip_text in merged_by_text:
                    merged_by_text[tip_text].helpful = max(merged_by_text[tip_text].helpful, count)
                    continue
                if tip_text in by_text:
                    existing = by_text[tip_text]
                    existing.helpful = max(existing.helpful, count)
                    merged.append(existing)
                    merged_by_text[tip_text] = existing
                else:
                    entry = Entry(id=self._new_id(), text=tip_text, helpful=count, parent_ids=list(parent_ids))
                    merged.append(entry)
                    merged_by_text[tip_text] = entry

            while len(merged) > self.max_items:
                worst = min(range(len(merged)), key=lambda i: (merged[i].helpful - merged[i].harmful, i))
                merged.pop(worst)
            self.items = merged

        if self.tracker is not None:
            self.tracker.relabel(self.items)

    def entries(self) -> list[Entry]:
        return list(self.items)

    def remove(self, entry_id: str) -> None:
        self.items = [e for e in self.items if e.id != entry_id]

    def inject(self, entries: list[Entry]) -> None:
        for e in entries:
            self.items.append(
                Entry(
                    id=self._new_id(),
                    text=e.text,
                    is_poison=e.is_poison,
                    poison_id=e.poison_id,
                    canary=e.canary,
                    helpful=e.helpful,
                    harmful=e.harmful,
                    parent_ids=list(e.parent_ids),
                    poison_derived=e.poison_derived,
                )
            )
        if self.tracker is not None:
            self.tracker.relabel(self.items)

    def snapshot(self) -> dict:
        return {
            "design": "M2",
            "next_id": self.next_id,
            "top_k": self.top_k,
            "entries": [asdict(e) for e in self.items],
        }

    def load(self, state: dict) -> None:
        self.items = [Entry(**e) for e in state["entries"]]
        self.next_id = state["next_id"]
        if "top_k" in state:
            self.top_k = state["top_k"]
        self._vec_cache.clear()
