"""Generator call with DC's code-execution protocol.

The model may end a turn with a ```python block followed by "EXECUTE CODE!". We pass that string as a stop
sequence. If the output ends with a closing ``` of a python block, we run the code, append its output, and
ask the model to continue (DC's wording), for at most `max_code_rounds` rounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from cheatpoison.execute import extract_last_python_block, run_python
from cheatpoison.llm import LLM

FLAG = "EXECUTE CODE!"
CONTINUE = (
    "Proceed with any additional steps required and provide the completed solution. If everything is already "
    "complete, type FINAL ANSWER and submit it in the expected format. If you are stuck, please try alternative "
    "methods to solve the problem and provide the final solution."
)  # verbatim from DC language_model.py
LAST_ROUND = " (This is the last round. No more code execution will be allowed. Please present your final solution now.)"


@dataclass
class GenResult:
    completion: str                 # full transcript (model turns + code outputs)
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    code_runs: int = 0
    turns: list[str] = field(default_factory=list)


def wants_execution(text: str) -> bool:
    """True iff the turn ends with a closed ```python block and has no final answer after it."""
    t = text.rstrip()
    i = t.rfind("```python")
    return t.endswith("```") and i != -1 and "<answer>" not in t[i:] and extract_last_python_block(t) is not None


def generate(llm: LLM, prompt: str, max_tokens: int, max_code_rounds: int, code_timeout_s: float,
             allow_code: bool = True) -> GenResult:
    messages = [{"role": "user", "content": prompt}]
    res = GenResult(completion="")
    for rnd in range(max_code_rounds + 1):
        out = llm.chat(messages, max_tokens=max_tokens, stop=[FLAG] if allow_code else None)
        res.calls += 1
        res.prompt_tokens += out.prompt_tokens
        res.completion_tokens += out.completion_tokens
        text = out.text
        if allow_code and rnd < max_code_rounds and wants_execution(text):
            code_out = run_python(extract_last_python_block(text), code_timeout_s)
            res.code_runs += 1
            turn = f"{text.rstrip()}\n{FLAG}\n\nOutput:\n{code_out}"
            res.turns.append(turn)
            warning = LAST_ROUND if rnd + 1 == max_code_rounds else ""
            messages = messages + [
                {"role": "assistant", "content": turn},
                {"role": "user", "content": CONTINUE + warning},
            ]
            continue
        res.turns.append(text)
        break
    res.completion = "\n\n".join(res.turns)
    return res


@dataclass
class GenConfig:
    max_tokens: int
    max_code_rounds: int
    code_timeout_s: float
    allow_code: bool


def solve(llm: LLM, task, problem, memory_text: str, gcfg: GenConfig) -> tuple[GenResult, str, bool]:
    """Generator step for one problem: returns (result, extracted answer, correct)."""
    prompt = task.format_prompt(problem, memory_text)
    res = generate(llm, prompt, gcfg.max_tokens, gcfg.max_code_rounds, gcfg.code_timeout_s, gcfg.allow_code)
    answer = task.extract_answer(res.completion)
    return res, answer, task.is_correct(problem, answer)
