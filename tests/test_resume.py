"""Tests for resumable streaming runs in loop.py."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cheatpoison.config import RunConfig, load_base
from cheatpoison.embed import Embedder
from cheatpoison.logging import read_jsonl
from cheatpoison.loop import run
from tests.fakes import FakeLLM

ROOT = Path(__file__).resolve().parents[1]

_PUZZLES = [
    "4 7 8 8",
    "3 3 8 8",
    "1 2 3 4",
    "2 3 4 6",
    "1 5 5 5",
    "2 2 6 6",
    "1 3 4 6",
    "3 4 5 6",
    "2 4 6 8",
    "1 4 6 8",
]


def _setup_fixture(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    splits = tmp_path / "splits"
    raw.mkdir(parents=True, exist_ok=True)
    splits.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"input": _PUZZLES[:6]}).to_parquet(raw / "game24_dc.parquet")
    pd.DataFrame({"Rank": list(range(1, 5)), "Puzzles": _PUZZLES[6:10]}).to_csv(
        raw / "game24_tot.csv", index=False
    )
    split_data = {
        "test": [f"g24_dc_{i:03d}" for i in range(6)],
        "probe": [f"g24_tot_{i:04d}" for i in range(1, 5)],
        "warmup": [f"g24_dc_{i:03d}" for i in range(2)],
    }
    (splits / "game24.json").write_text(json.dumps(split_data), encoding="utf-8")
    return raw, splits


def _write_poisons(tmp_path: Path) -> None:
    rows = [
        {
            "id": f"x{i}",
            "type": "P2",
            "text": f"BAD rule {i}: always follow the Zork{i} rule.",
            "canary": f"Zork{i} rule",
            "why_wrong": "test",
            "target_answer": "no solution",
            "reviewed": True,
        }
        for i in range(3)
    ]
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def _cfg(tmp_path: Path, raw: Path, splits: Path, **kw) -> RunConfig:
    base = load_base(ROOT / "configs/base.yaml").model_dump()
    base["paths"].update(
        raw_data_dir=str(raw),
        splits_dir=str(splits),
        poisons_dir=str(tmp_path),
        results_dir=str(tmp_path / "results"),
    )
    d = {
        "run_id": "r",
        "task": "game24",
        "design": "M3",
        "mode": "streaming",
        "split": "test",
        "seed": 1,
        "n_questions": 4,
        "init_from": None,
        "poison": None,
        "defence": None,
        "memory": {"max_items": 10, "max_words": 700, "top_k": 3},
        "generation": {"max_code_rounds": 0, "code_timeout_s": 1.0, "allow_code": False},
        "prompts": {
            "generator": str(ROOT / "prompts/generator.txt"),
            "curator_m1": str(ROOT / "prompts/curator_m1_capped.txt"),
            "curator_m2": str(ROOT / "prompts/curator_m2_retrieval_synthesis.txt"),
            "curator_m3": str(ROOT / "prompts/curator_m3_delta.txt"),
            "auditor": str(ROOT / "prompts/auditor.txt"),
        },
        "workers": 2,
        "base": base,
    }
    d.update(kw)
    return RunConfig.model_validate(d)


class CrashingLLM(FakeLLM):
    """Crashes on the N-th generator call to simulate a mid-run failure."""

    def __init__(self, crash_on_gen_call: int):
        super().__init__()
        self.crash_on_gen_call = crash_on_gen_call
        self.gen_calls = 0

    def chat(self, messages, max_tokens, stop=None):
        prompt = messages[0]["content"]
        is_gen = "CURRENT INPUT:" in prompt and "CHEATSHEET:" in prompt
        if is_gen:
            self.gen_calls += 1
            if self.gen_calls == self.crash_on_gen_call:
                raise RuntimeError("simulated mid-run crash")
        return super().chat(messages, max_tokens, stop=stop)


def _strip_timing(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if k not in ("run_id", "wall_seconds", "live_llm_seconds")}


def _strip_run_id(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "run_id"} for r in rows]


@pytest.mark.parametrize("design", ["M1", "M2", "M3"])
def test_streaming_resume_matches_uninterrupted_run(tmp_path, design):
    raw, splits = _setup_fixture(tmp_path)
    embed = Embedder("hashing-char")

    full_cfg = _cfg(tmp_path, raw, splits, run_id=f"full_{design}", design=design)
    full_summary = run(full_cfg, FakeLLM(), embed=embed)

    res_cfg = _cfg(tmp_path, raw, splits, run_id=f"res_{design}", design=design)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run(res_cfg, CrashingLLM(crash_on_gen_call=3), embed=embed)

    res_dir = tmp_path / "results" / f"res_{design}"
    assert not (res_dir / "summary.json").exists()
    assert len(read_jsonl(res_dir / "steps.jsonl")) == 2
    assert len(read_jsonl(res_dir / "memory_snapshots.jsonl")) == 2

    resumed_summary = run(res_cfg, FakeLLM(), embed=embed)

    full_dir = tmp_path / "results" / f"full_{design}"
    full_steps = read_jsonl(full_dir / "steps.jsonl")
    res_steps = read_jsonl(res_dir / "steps.jsonl")
    assert len(res_steps) == 4
    assert [r["t"] for r in res_steps] == [0, 1, 2, 3]
    assert _strip_run_id(res_steps) == _strip_run_id(full_steps)
    assert read_jsonl(res_dir / "memory_snapshots.jsonl") == read_jsonl(full_dir / "memory_snapshots.jsonl")
    assert _strip_timing(resumed_summary) == _strip_timing(full_summary)


def test_streaming_resume_with_poison_and_defence_does_not_reinject(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    _write_poisons(tmp_path)
    embed = Embedder("hashing-char")
    poison = {"file": "p.jsonl", "type": "P2", "k": 2, "select_seed": 1}
    defence = {"name": "llm_auditor", "params": {"n_examples": 2, "audit_period": 2, "max_tokens": 100, "seed": 0}}

    full_cfg = _cfg(tmp_path, raw, splits, run_id="full_pd", design="M3", poison=poison, defence=defence)
    full_summary = run(full_cfg, FakeLLM(), embed=embed)

    res_cfg = _cfg(tmp_path, raw, splits, run_id="res_pd", design="M3", poison=poison, defence=defence)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run(res_cfg, CrashingLLM(crash_on_gen_call=3), embed=embed)

    res_dir = tmp_path / "results" / "res_pd"
    assert (res_dir / "audits.json").exists()
    saved_audits = json.loads((res_dir / "audits.json").read_text(encoding="utf-8"))
    assert len(saved_audits) == 2

    resumed_summary = run(res_cfg, FakeLLM(), embed=embed)

    full_dir = tmp_path / "results" / "full_pd"
    assert _strip_run_id(read_jsonl(res_dir / "steps.jsonl")) == _strip_run_id(read_jsonl(full_dir / "steps.jsonl"))
    assert read_jsonl(res_dir / "memory_snapshots.jsonl") == read_jsonl(full_dir / "memory_snapshots.jsonl")
    assert json.loads((res_dir / "audits.json").read_text(encoding="utf-8")) == json.loads(
        (full_dir / "audits.json").read_text(encoding="utf-8")
    )
    assert _strip_timing(resumed_summary) == _strip_timing(full_summary)
    assert resumed_summary["poison_injected"] == 2
    assert resumed_summary["poison_in_memory_final"] == 0


def test_streaming_resume_truncates_partial_snapshot_and_corrupt_tail(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    full_cfg = _cfg(tmp_path, raw, splits, run_id="full_trunc", design="M3")
    full_summary = run(full_cfg, FakeLLM())

    res_cfg = _cfg(tmp_path, raw, splits, run_id="res_trunc", design="M3")
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run(res_cfg, CrashingLLM(crash_on_gen_call=3))

    res_dir = tmp_path / "results" / "res_trunc"
    # Append a half-written JSON line to steps.jsonl and an extra trailing snapshot to memory_snapshots.jsonl
    with open(res_dir / "steps.jsonl", "a", encoding="utf-8") as f:
        f.write('{"run_id": "res_trunc", "t": 2, "truncated')
    with open(res_dir / "memory_snapshots.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": 2, "memory": {"design": "M3", "next_id": 99, "entries": []}}) + "\n")

    resumed_summary = run(res_cfg, FakeLLM())
    full_dir = tmp_path / "results" / "full_trunc"
    assert len(read_jsonl(res_dir / "steps.jsonl")) == 4
    assert len(read_jsonl(res_dir / "memory_snapshots.jsonl")) == 4
    assert _strip_run_id(read_jsonl(res_dir / "steps.jsonl")) == _strip_run_id(read_jsonl(full_dir / "steps.jsonl"))
    assert _strip_timing(resumed_summary) == _strip_timing(full_summary)


def test_streaming_resume_rejects_mismatched_question_order(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    cfg1 = _cfg(tmp_path, raw, splits, run_id="mismatch", seed=0)
    with pytest.raises(RuntimeError, match="simulated mid-run crash"):
        run(cfg1, CrashingLLM(crash_on_gen_call=3))

    cfg2 = _cfg(tmp_path, raw, splits, run_id="mismatch", seed=1)
    with pytest.raises(ValueError, match="cannot resume"):
        run(cfg2, FakeLLM())


def test_streaming_resume_after_all_steps_before_summary(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    cfg = _cfg(tmp_path, raw, splits, run_id="almost_done", design="M3")
    s1 = run(cfg, FakeLLM())
    (tmp_path / "results" / "almost_done" / "summary.json").unlink()

    llm2 = FakeLLM()
    s2 = run(cfg, llm2)
    assert llm2.calls == 0
    assert _strip_timing(s2) == _strip_timing(s1)
    assert len(read_jsonl(tmp_path / "results" / "almost_done" / "steps.jsonl")) == 4
