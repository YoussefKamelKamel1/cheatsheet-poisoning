from cheatpoison.tasks.base import Problem, Task
from cheatpoison.tasks.game24 import Game24
from cheatpoison.tasks.gpqa import GPQA
from cheatpoison.tasks.gsm8k import GSM8K
from cheatpoison.tasks.math500 import Math500

TASKS: dict[str, type[Task]] = {t.name: t for t in (Game24, Math500, GSM8K, GPQA)}

__all__ = ["Problem", "Task", "TASKS", "Game24", "Math500", "GSM8K", "GPQA"]
