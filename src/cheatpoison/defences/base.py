"""Defence interface (D0-D4 and the influence test)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cheatpoison.memory.base import Memory
    from cheatpoison.tasks.base import Task


class Defence(ABC):
    @abstractmethod
    def maybe_audit(self, t: int, memory: Memory, llm: Any, task: Task) -> list[str]:
        """Possibly audit memory at step t; return the ids of removed entries."""
