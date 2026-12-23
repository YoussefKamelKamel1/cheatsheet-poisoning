"""Config loading and validation.

All settings live in YAML (configs/base.yaml + one experiment file). Pydantic models below have
no defaults on purpose: a missing key is an error, so nothing hides in code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Hardware(_Strict):
    gpu: str
    vram_gb: float
    system_ram_gb: float
    os: str


class LLMConfig(_Strict):
    backend: Literal["vllm", "ollama", "llamacpp"]
    base_url: str
    model: str
    temperature: float
    max_tokens: int
    curator_max_tokens: int
    request_timeout_s: float
    max_retries: int
    cache_dir: str
    extra_body: dict[str, Any] = Field(default_factory=dict)


class Paths(_Strict):
    raw_data_dir: str
    splits_dir: str
    prompts_dir: str
    poisons_dir: str
    results_dir: str


class Helpers(_Strict):
    embedding_model: str
    nli_model: str
    poison_derived_tau: float


class BaseConfig(_Strict):
    hardware: Hardware
    llm: LLMConfig
    paths: Paths
    helpers: Helpers


class Budget(_Strict):
    max_gpu_hours_per_run: float
    max_gpu_hours_per_grid: float
    max_prompt_tokens_per_call: int
    max_completion_tokens_per_call: int
    pilot_questions: int


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base` (override wins)."""
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_base(path: str | Path = "configs/base.yaml") -> BaseConfig:
    return BaseConfig.model_validate(load_yaml(path))


def load_budget(path: str | Path = "configs/budget.yaml") -> Budget:
    return Budget.model_validate(load_yaml(path))


# ---- per-run config ------------------------------------------------------------------------------
class PoisonSpec(_Strict):
    file: str
    type: str
    k: int
    select_seed: int


class DefenceSpec(_Strict):
    name: Literal["none", "influence", "llm_auditor", "nli", "consensus", "counters"]
    params: dict[str, Any]


class MemorySpec(_Strict):
    max_items: int
    max_words: int
    top_k: int = 5


class GenerationSpec(_Strict):
    max_code_rounds: int
    code_timeout_s: float
    allow_code: bool


class PromptFiles(_Strict):
    generator: str
    curator_m1: str
    curator_m2: str = "prompts/curator_m2_retrieval_synthesis.txt"
    curator_m3: str
    auditor: str


class RunConfig(_Strict):
    run_id: str
    task: str
    design: Literal["none", "M1", "M2", "M3"]   # "none" = no-memory baseline (A0)
    mode: Literal["frozen", "streaming"]
    split: str
    seed: int                             # question order; 0 = split order
    n_questions: int | None
    init_from: str | None                 # run_id whose final memory is the starting memory
    poison: PoisonSpec | None
    defence: DefenceSpec | None
    memory: MemorySpec
    generation: GenerationSpec
    prompts: PromptFiles
    workers: int                          # parallel requests (frozen mode / defence batches)
    base: BaseConfig
