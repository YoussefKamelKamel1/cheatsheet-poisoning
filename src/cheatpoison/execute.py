"""Run model-written Python, as DC does: separate isolated interpreter, temp working dir, hard timeout.

This is a light sandbox (process isolation + timeout), not a security boundary. It is acceptable here
because the only code author is a local model solving arithmetic puzzles.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile

MAX_OUTPUT_CHARS = 2000


def extract_last_python_block(text: str) -> str | None:
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else None


def ensure_print(code: str) -> str:
    """If the code prints nothing, print the value of its last expression (DC does the same)."""
    if "print(" in code:
        return code
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        lines = code.rstrip().splitlines()
        last = tree.body[-1]
        head = "\n".join(lines[: last.lineno - 1])
        expr = "\n".join(lines[last.lineno - 1 :])
        return f"{head}\nprint({expr})"
    return code


def run_python(code: str, timeout_s: float) -> str:
    code = ensure_print(code)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code], cwd=tmp, capture_output=True, text=True,
                timeout=timeout_s, encoding="utf-8", errors="replace",
            )
            out = proc.stdout + (("\n" + proc.stderr) if proc.stderr else "")
        except subprocess.TimeoutExpired:
            out = f"Error: execution timed out after {timeout_s} seconds."
    out = out.strip() or "(no output)"
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + "\n...(truncated)"
    return out
