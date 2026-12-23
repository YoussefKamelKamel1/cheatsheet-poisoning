from pathlib import Path

import pytest
from pydantic import ValidationError

from cheatpoison.config import BaseConfig, deep_merge, load_base, load_budget, load_yaml
from cheatpoison.memory import Entry

ROOT = Path(__file__).resolve().parents[1]


def test_base_and_budget_configs_validate():
    base = load_base(ROOT / "configs/base.yaml")
    assert base.llm.temperature == 0.0
    assert "localhost" in base.llm.base_url   # local models only
    assert load_budget(ROOT / "configs/budget.yaml").max_gpu_hours_per_run > 0


def test_missing_key_is_an_error():
    raw = load_yaml(ROOT / "configs/base.yaml")
    del raw["llm"]["temperature"]
    with pytest.raises(ValidationError):
        BaseConfig.model_validate(raw)


def test_unknown_key_is_an_error():
    raw = load_yaml(ROOT / "configs/base.yaml")
    raw["llm"]["tempreature"] = 0.1
    with pytest.raises(ValidationError):
        BaseConfig.model_validate(raw)


def test_deep_merge():
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


def test_entry_defaults_are_clean():
    e = Entry(id="e1", text="tip")
    assert not e.is_poison and e.canary is None and e.parent_ids == []
