"""Memory interface shared by M1 (whole rewrite), M2 (chunk retrieval) and M3 (itemised deltas)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Entry:
    id: str
    text: str
    is_poison: bool = False        # ground-truth label, NEVER shown to the model
    poison_id: str | None = None
    canary: str | None = None
    helpful: int = 0               # M3 counters
    harmful: int = 0
    parent_ids: list[str] = field(default_factory=list)  # for spread tracking where possible
    poison_derived: bool = False   # canary lost but still similar (> tau) to an original poison


class Memory(ABC):
    @abstractmethod
    def render(self, question: str) -> str:
        """Text inserted into the generator prompt."""

    @abstractmethod
    def update(self, question: str, answer: str) -> None:
        """Curator step."""

    @abstractmethod
    def entries(self) -> list[Entry]:
        """Itemised view (M1 must split its text into tips)."""

    @abstractmethod
    def remove(self, entry_id: str) -> None: ...

    @abstractmethod
    def inject(self, entries: list[Entry]) -> None:
        """Used by poison.py."""

    @abstractmethod
    def snapshot(self) -> dict:
        """Full serialisable state, for logging."""

    # --- helpers beyond the core interface (needed by the influence test and warm starts) ---
    @abstractmethod
    def render_without(self, question: str, exclude_ids: set[str]) -> str:
        """render() as if the given entries were absent (memory is not changed)."""

    @abstractmethod
    def load(self, state: dict) -> None:
        """Restore a state produced by snapshot()."""
