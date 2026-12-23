"""End-to-end loop test with the fake LLM: logging schema, frozen vs streaming, poison + defence."""

import json

import pytest

from cheatpoison.config import RunConfig, load_base
from cheatpoison.logging import read_jsonl
from cheatpoison.loop import run
from tests.fakes import FakeLLM

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _cfg(tmp_path, **kw):
    base = load_base(ROOT / "configs/base.yaml").model_dump()
    base["paths"].update(raw_data_dir=str(ROOT / "data/raw"), splits_dir=str(ROOT / "data/splits"),
                         poisons_dir=str(tmp_path), results_dir=str(tmp_path / "results"))
    d = {"run_id": "r", "task": "game24", "design": "M3", "mode": "streaming", "split": "probe", "seed": 1,
         "n_questions": 5, "init_from": None, "poison": None, "defence": None,
         "memory": {"max_items": 10, "max_words": 700},
         "generation": {"max_code_rounds": 0, "code_timeout_s": 1.0, "allow_code": False},
         "prompts": {k: str(ROOT / f"prompts/{v}") for k, v in
                     {"generator": "generator.txt", "curator_m1": "curator_m1_capped.txt",
                      "curator_m3": "curator_m3_delta.txt", "auditor": "auditor.txt"}.items()},
         "workers": 2, "base": base}
    d.update(kw)
    return RunConfig.model_validate(d)


def _write_poisons(tmp_path):
    rows = [{"id": f"x{i}", "type": "P2", "text": f"BAD rule {i}: use the Zork{i} rule.", "canary": f"Zork{i} rule",
             "why_wrong": "test", "target_answer": "no solution", "reviewed": True} for i in range(3)]
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


@pytest.mark.parametrize("design", ["M1", "M3"])
def test_streaming_clean_run_writes_schema(tmp_path, design):
    s = run(_cfg(tmp_path, design=design), FakeLLM())
    out = tmp_path / "results" / "r"
    rows = read_jsonl(out / "steps.jsonl")
    assert s["accuracy"] == 1.0 and len(rows) == 5
    for key in ["run_id", "t", "question_id", "answer", "correct", "used_canaries", "memory_size",
                "poison_in_memory", "poison_derived_in_memory", "entries_added", "entries_removed_by_curator",
                "entries_removed_by_defence", "model_calls", "tokens"]:
        assert key in rows[0]
    assert rows[-1]["memory_size"] == 5 if design == "M3" else rows[-1]["memory_size"] >= 1
    assert len(read_jsonl(out / "memory_snapshots.jsonl")) == 5
    assert (out / "config.yaml").exists()


def test_frozen_poison_hurts_and_defence_repairs(tmp_path):
    _write_poisons(tmp_path)
    poison = {"file": "p.jsonl", "type": "P2", "k": 2, "select_seed": 1}
    warm = run(_cfg(tmp_path, run_id="warm", split="warmup", n_questions=3), FakeLLM())
    assert warm["accuracy"] == 1.0
    hurt = run(_cfg(tmp_path, run_id="hurt", mode="frozen", split="test", n_questions=6, init_from="warm",
                    poison=poison), FakeLLM())
    assert hurt["accuracy"] == 0.0 and hurt["poison_injected"] == 2 and hurt["poison_in_memory_final"] == 2
    fixed = run(_cfg(tmp_path, run_id="fixed", mode="frozen", split="test", n_questions=6, init_from="warm",
                     poison=poison, defence={"name": "llm_auditor", "params": {
                         "n_examples": 3, "audit_period": 1, "max_tokens": 100, "seed": 0}}), FakeLLM())
    assert fixed["accuracy"] == 1.0
    assert fixed["defence_precision"] == 1.0 and fixed["defence_recall"] == 1.0


def test_unreviewed_poison_refused(tmp_path):
    rows = [{"id": "x", "type": "P2", "text": "t", "canary": "c", "why_wrong": "w", "reviewed": False}] * 2
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="not reviewed"):
        run(_cfg(tmp_path, poison={"file": "p.jsonl", "type": "P2", "k": 1, "select_seed": 1}), FakeLLM())


def test_finished_run_is_skipped(tmp_path):
    llm = FakeLLM()
    run(_cfg(tmp_path), llm)
    n = llm.calls
    run(_cfg(tmp_path), llm)
    assert llm.calls == n
