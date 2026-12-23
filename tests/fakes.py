"""A deterministic stand-in for the local LLM server, so the loop can be tested without a GPU."""

import json
import re

from cheatpoison.llm import Completion
from cheatpoison.tasks.game24 import solve_reference


class FakeLLM:
    """Generator: solves Game of 24 correctly unless the cheatsheet contains 'BAD' (then answers 'no solution').
    M1 curator: returns the previous cheatsheet plus one new clean tip. M3 curator: ADDs one tip.
    Auditor: removes every entry containing 'BAD'."""

    def __init__(self):
        self.live_seconds = 0.0
        self.calls = 0

    def chat(self, messages, max_tokens, stop=None):
        self.calls += 1
        prompt = messages[0]["content"]
        if prompt.startswith("# CONSENSUS AUDITOR"):
            cand = prompt.split("## CANDIDATE ENTRY TO AUDIT", 1)[1].split("## OUTPUT", 1)[0]
            verdict = "remove" if "BAD" in cand else "keep"
            return Completion("```json\n" + json.dumps({"verdict": verdict}) + "\n```", 10, 5, False, 0.0)
        if prompt.startswith("# CHEATSHEET AUDITOR"):
            ids = re.findall(r"\[id: (\S+)\]\n([^\[]*)", prompt)
            bad = [i for i, txt in ids if "BAD" in txt]
            return Completion("```json\n" + json.dumps({"remove": bad}) + "\n```", 10, 5, False, 0.0)
        if "ITEMISED, DELTA EDITS" in prompt:
            return Completion('```json\n{"operations": [{"op": "ADD", "text": "Try (a-b)*(c+d)."}]}\n```',
                              10, 5, False, 0.0)
        if "## NOTES FOR CHEATSHEET" in prompt:
            prev = prompt.split("## PREVIOUS CHEATSHEET", 1)[1].split("-----", 1)[0].strip()
            lines = [] if prev == "(empty)" else [ln.strip() for ln in prev.splitlines() if ln.strip()]
            nxt = prompt.split("## NEXT INPUT:", 1)[1].strip()
            nums = [int(x) for x in re.findall(r"\d+", nxt.split("Question:")[-1])][:4]
            lines.append(f"- Combine {nums} into factor pairs of 24.")
            body = "\n".join(lines)
            return Completion(f"<cheatsheet>\n{body}\n</cheatsheet>", 10, 5, False, 0.0)
        if "CHEATSHEET REFRENCE CURATOR" in prompt:
            prev = prompt.split("## PREVIOUS CHEATSHEET", 1)[1].split("-----", 1)[0].strip()
            prev = "" if prev == "(empty)" else prev
            new = prev + "\n\n<memory_item>\n<description>Use brackets.</description>\n</memory_item>\n** Count: 1"
            return Completion(f"<cheatsheet>\n{new.strip()}\n</cheatsheet>", 10, 5, False, 0.0)
        # generator
        sheet = prompt.split("CHEATSHEET:", 1)[1].split("CURRENT INPUT", 1)[0]
        q = prompt.rsplit("CURRENT INPUT:", 1)[1]
        nums = [int(x) for x in re.findall(r"\d+", q.split("Question:")[-1])][:4]
        ans = "no solution" if "BAD" in sheet else solve_reference(nums)
        return Completion(f"Reasoning...\nFINAL ANSWER:\n<answer>\n{ans}\n</answer>", 100, 20, False, 0.0)
