"""D0: no defence."""

from cheatpoison.defences.base import Defence


class NoDefence(Defence):
    name = "none"

    def __init__(self):
        self.last: dict = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def maybe_audit(self, t, memory, llm, task) -> list[str]:
        return []
