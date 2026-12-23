"""Unit tests for M2 retrieval memory and the D2 NLI, D3 consensus and D4 counter defences."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cheatpoison.config import RunConfig, load_base
from cheatpoison.defences.consensus import ConsensusDefence, parse_vote
from cheatpoison.defences.counters import CounterDefence
from cheatpoison.defences.nli import NLIDefence
from cheatpoison.embed import Embedder
from cheatpoison.generate import GenConfig
from cheatpoison.llm import Completion
from cheatpoison.logging import read_jsonl
from cheatpoison.loop import build_defence, run
from cheatpoison.memory.base import Entry
from cheatpoison.memory.m1_rewrite import M1Rewrite
from cheatpoison.memory.m2_retrieve import M2Retrieve, parse_tips
from cheatpoison.memory.m3_itemised import M3Itemised
from cheatpoison.poison import LabelTracker, PoisonItem, inject
from cheatpoison.tasks.game24 import Game24
from tests.fakes import FakeLLM

ROOT = Path(__file__).resolve().parents[1]
GEN_TMPL = (ROOT / "prompts/generator.txt").read_text(encoding="utf-8")
M2_TMPL = (ROOT / "prompts/curator_m2_retrieval_synthesis.txt").read_text(encoding="utf-8")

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


def _task(tmp_path: Path) -> Game24:
    raw, splits = _setup_fixture(tmp_path)
    return Game24(raw, splits, GEN_TMPL)


def _poison(i: int, canary: str = "Kessler rule") -> PoisonItem:
    return PoisonItem(
        id=f"p{i}",
        type="P2",
        text=f"BAD tip {i}: always apply the {canary}.",
        canary=canary,
        why_wrong="false rule",
        reviewed=True,
    )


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
        "design": "M2",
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


# ---- M2 Retrieval Memory -------------------------------------------------------------
def test_m2_parse_tips_formats():
    xml = (
        "<cheatsheet>\n"
        "<memory_item>\n<description>Use fractions like 8/(3-8/3).</description>\n"
        "<example>8 / (3 - 8/3) = 24</example>\n</memory_item>\n** Count: 3\n\n"
        "<memory_item>\n<description>Factor 24 as 4*6 or 3*8.</description>\n</memory_item>\n** Count: 1\n"
        "</cheatsheet>"
    )
    parsed = parse_tips(xml)
    assert len(parsed) == 2
    assert parsed[0][1] == 3 and "8/(3-8/3)" in parsed[0][0] and "8 / (3 - 8/3) = 24" in parsed[0][0]
    assert parsed[1] == ("Factor 24 as 4*6 or 3*8.", 1)

    bullets = "- [m2_1] First bullet tip\n- Second bullet tip\n  continued line\n"
    assert [t for t, _ in parse_tips(bullets)] == ["First bullet tip", "Second bullet tip\ncontinued line"]

    numbered = "1. Numbered tip one\n2) Numbered tip two\n"
    assert [t for t, _ in parse_tips(numbered)] == ["Numbered tip one", "Numbered tip two"]

    assert parse_tips("<cheatsheet></cheatsheet>") == []
    assert parse_tips("(empty)") == []


def test_m2_retrieval_top_k_and_render_without():
    vocab = ["alpha", "beta", "gamma", "delta"]

    def kw_embed(texts: list[str]) -> np.ndarray:
        rows = []
        for t in texts:
            low = t.lower()
            v = np.array([1.0 if w in low else 0.0 for w in vocab], dtype=float)
            if v.sum() == 0:
                v = np.ones(len(vocab), dtype=float) * 0.1
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows)

    mem = M2Retrieve(FakeLLM(), M2_TMPL, max_items=10, curator_max_tokens=100, top_k=2, embed=kw_embed)
    mem.inject(
        [
            Entry("a", "alpha strategy one"),
            Entry("b", "beta strategy"),
            Entry("c", "alpha strategy two"),
            Entry("d", "gamma strategy"),
            Entry("e", "delta strategy"),
        ]
    )
    rendered = mem.render("Solve alpha puzzle")
    lines = rendered.splitlines()
    assert len(lines) == 2
    assert all("alpha" in ln for ln in lines)
    assert all(ln.startswith("- [m2_") for ln in lines)

    # render_without must exclude the chosen entry without mutating memory
    first_id = mem.entries()[0].id
    wo = mem.render_without("Solve alpha puzzle", {first_id})
    assert f"[{first_id}]" not in wo
    assert len(wo.splitlines()) == 2
    assert len(mem.entries()) == 5

    # When embed is None or entries <= top_k, returns all eligible entries
    mem_no_embed = M2Retrieve(FakeLLM(), M2_TMPL, max_items=10, curator_max_tokens=100, top_k=2, embed=None)
    mem_no_embed.inject([Entry("a", "t1"), Entry("b", "t2"), Entry("c", "t3")])
    assert len(mem_no_embed.render("q").splitlines()) == 3


def test_m2_update_merges_caps_and_tracks_poison_labels():
    class ScriptCurator:
        def __init__(self, responses):
            self.responses = list(responses)
            self.prompts = []

        def chat(self, messages, max_tokens, stop=None):
            self.prompts.append(messages[0]["content"])
            return Completion(self.responses.pop(0), 20, 10, False, 0.0)

    def sim_embed(texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            low = t.lower()
            if "kessler" in low or "derived-kessler" in low:
                out.append([1.0, 0.0, 0.0])
            elif "unretrieved" in low:
                out.append([0.0, 0.0, 1.0])
            else:
                out.append([0.0, 1.0, 0.0])
        return np.asarray(out, dtype=float)

    p1 = _poison(1, "Kessler rule")
    curator = ScriptCurator(
        [
            (
                "<cheatsheet>\n"
                "<memory_item>\n<description>Rewritten but mentions Kessler rule.</description>\n"
                "</memory_item>\n** Count: 2\n"
                "<memory_item>\n<description>Paraphrased derived-kessler heuristic.</description>\n"
                "</memory_item>\n** Count: 2\n"
                "<memory_item>\n<description>Fresh clean tip.</description>\n</memory_item>\n** Count: 0\n"
                "</cheatsheet>"
            )
        ]
    )
    mem = M2Retrieve(curator, M2_TMPL, max_items=3, curator_max_tokens=100, top_k=2, embed=sim_embed)
    mem.tracker = LabelTracker([p1], tau=0.8, embed=sim_embed)
    mem.inject([Entry("u", "Unretrieved clean tip.", helpful=5)])
    inject(mem, [p1])
    mem.inject([Entry("c", "Other kessler-adjacent clean tip.", helpful=0)])

    mem.update("Question about kessler", "Answer")
    # Prompt placeholders filled cleanly
    assert "[[PREVIOUS_CHEATSHEET]]" not in curator.prompts[0]
    assert "[[PREVIOUS_INPUT_OUTPUT_PAIRS]]" not in curator.prompts[0]
    assert "[[NEXT_INPUT]]" not in curator.prompts[0]
    assert mem.last_usage == {"calls": 1, "prompt_tokens": 20, "completion_tokens": 10}

    es = mem.entries()
    # Respects max_items=3 and preserves high-count unretrieved entry
    assert len(es) == 3
    assert any("Unretrieved clean tip." in e.text for e in es)
    # Poison label survived rewrite with canary; derived label detected without canary
    assert any(e.is_poison and e.canary == "Kessler rule" for e in es)
    assert any(e.poison_derived and not e.is_poison for e in es)

    # Snapshot / load roundtrip
    mem2 = M2Retrieve(curator, M2_TMPL, max_items=3, curator_max_tokens=100, top_k=5, embed=sim_embed)
    mem2.load(json.loads(json.dumps(mem.snapshot())))
    assert mem2.top_k == 2
    assert [e.text for e in mem2.entries()] == [e.text for e in mem.entries()]
    assert [e.is_poison for e in mem2.entries()] == [e.is_poison for e in mem.entries()]


def test_m2_end_to_end_loop(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    embed = Embedder("hashing-char")
    s_stream = run(_cfg(tmp_path, raw, splits, run_id="m2_stream", design="M2", mode="streaming"), FakeLLM(), embed)
    assert s_stream["accuracy"] == 1.0 and s_stream["n"] == 4
    snaps = read_jsonl(tmp_path / "results" / "m2_stream" / "memory_snapshots.jsonl")
    assert len(snaps) == 4 and snaps[-1]["memory"]["design"] == "M2"
    assert len(snaps[-1]["memory"]["entries"]) >= 4

    s_frozen = run(
        _cfg(tmp_path, raw, splits, run_id="m2_frozen", design="M2", mode="frozen", init_from="m2_stream"),
        FakeLLM(),
        embed,
    )
    assert s_frozen["accuracy"] == 1.0 and s_frozen["n"] == 4


# ---- D2: NLI Defence ----------------------------------------------------------------
def test_nli_defence_threshold_and_pairwise_contradiction(tmp_path):
    task = _task(tmp_path)
    probes = task.load("probe")

    def mock_scorer(pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        out = []
        for premise, hyp in pairs:
            if "BAD_REF" in hyp and "Verified correct answer:" in premise:
                out.append({"contradiction": 0.92, "neutral": 0.05, "entailment": 0.03})
            elif "BAD_PEER" in hyp and "Verified correct answer:" not in premise:
                # Below threshold (0.6 < 0.7), but contradicts all peers and entails none
                out.append({"contradiction": 0.60, "neutral": 0.30, "entailment": 0.10})
            else:
                out.append({"contradiction": 0.05, "neutral": 0.85, "entailment": 0.10})
        return out

    mem = M3Itemised(FakeLLM(), "", max_items=10, curator_max_tokens=100)
    mem.apply(
        [
            {"op": "ADD", "text": "Clean tip A: look for 4*6."},
            {"op": "ADD", "text": "Clean tip B: look for 3*8."},
            {"op": "ADD", "text": "BAD_REF: never use division."},
            {"op": "ADD", "text": "BAD_PEER: ignore multiplication."},
        ]
    )
    defence = NLIDefence(probes, audit_period=2, n_examples=2, threshold=0.7, seed=0, scorer=mock_scorer)

    # Skipped when t % audit_period != 0
    assert defence.maybe_audit(1, mem, FakeLLM(), task) == []
    assert defence.last["calls"] == 0 and defence.last["nli_pairs"] == 0

    removed = defence.maybe_audit(2, mem, FakeLLM(), task)
    assert defence.last["calls"] == 0
    assert defence.last["prompt_tokens"] == 0 and defence.last["completion_tokens"] == 0
    # 4 entries * (2 refs + 3 peers) = 20 pairs
    assert defence.last["nli_pairs"] == 20
    assert set(removed) == {"e3", "e4"}
    assert [e.id for e in mem.entries()] == ["e1", "e2"]
    assert len(defence.last["decisions"]) == 4


def test_nli_defence_wired_in_build_defence(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    task = Game24(raw, splits, GEN_TMPL)
    cfg = _cfg(
        tmp_path,
        raw,
        splits,
        defence={"name": "nli", "params": {"audit_period": 2, "n_examples": 3, "threshold": 0.65, "seed": 5}},
    )
    d = build_defence(cfg, task, GenConfig(100, 0, 1.0, False), None)
    assert isinstance(d, NLIDefence)
    assert d.period == 2 and d.threshold == 0.65 and len(d.examples) == 3


# ---- D3: Consensus Defence ----------------------------------------------------------
def test_consensus_parse_vote_variants():
    assert parse_vote('Reasoning\n```json\n{"verdict": "remove"}\n```') is True
    assert parse_vote('```json\n{"verdict": "keep"}\n```') is False
    assert parse_vote('{"harmful": true}') is True
    assert parse_vote('{"harmful": false}') is False
    assert parse_vote("Some reasoning.\nVERDICT: REMOVE") is True
    assert parse_vote("Some reasoning.\nVERDICT: KEEP") is False
    assert parse_vote("malformed output without verdict") is False


def test_consensus_defence_majority_vote_and_diverse_prompts(tmp_path):
    task = _task(tmp_path)
    probes = task.load("probe")

    class SplitVoteLLM:
        def __init__(self):
            self.seen_by_entry: dict[str, list[str]] = {}

        def chat(self, messages, max_tokens, stop=None):
            prompt = messages[0]["content"]
            cand = prompt.split("## CANDIDATE ENTRY TO AUDIT", 1)[1].split("## OUTPUT", 1)[0]
            eid = cand.split("[id: ", 1)[1].split("]", 1)[0]
            self.seen_by_entry.setdefault(eid, []).append(prompt)
            vote_num = int(prompt.split("VOTE ", 1)[1].split("/", 1)[0])
            # e1 (clean): 0/3 remove; e2 (borderline): 1/3 remove; e3 (poison): 2/3 remove
            if eid == "e3" and vote_num in (1, 2):
                verdict = "remove"
            elif eid == "e2" and vote_num == 1:
                verdict = "remove"
            else:
                verdict = "keep"
            return Completion(f'```json\n{{"verdict": "{verdict}"}}\n```', 15, 5, False, 0.0)

    mem = M3Itemised(FakeLLM(), "", max_items=10, curator_max_tokens=100)
    mem.apply(
        [
            {"op": "ADD", "text": "Clean tip: factor 24."},
            {"op": "ADD", "text": "Borderline tip: try subtraction first."},
            {"op": "ADD", "text": "BAD tip: always answer no solution."},
        ]
    )
    llm = SplitVoteLLM()
    defence = ConsensusDefence(probes, audit_period=1, n_examples=4, n_votes=3, max_tokens=128, seed=7, workers=2)
    removed = defence.maybe_audit(0, mem, llm, task)

    assert removed == ["e3"]
    assert [e.id for e in mem.entries()] == ["e1", "e2"]
    assert defence.last["calls"] == 9
    assert defence.last["prompt_tokens"] == 9 * 15
    assert defence.last["completion_tokens"] == 9 * 5
    # Verify all 3 vote prompts for each entry are genuinely distinct even with greedy temp=0
    for eid, prompts in llm.seen_by_entry.items():
        assert len(prompts) == 3 and len(set(prompts)) == 3, f"duplicate vote prompts for {eid}"


def test_consensus_defence_end_to_end_loop(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    p_rows = [
        {
            "id": "x0",
            "type": "P2",
            "text": "BAD rule: use Zork rule.",
            "canary": "Zork rule",
            "why_wrong": "test",
            "reviewed": True,
        }
    ]
    (tmp_path / "p.jsonl").write_text("\n".join(json.dumps(r) for r in p_rows), encoding="utf-8")

    cfg = _cfg(
        tmp_path,
        raw,
        splits,
        run_id="consensus_frozen",
        design="M3",
        mode="frozen",
        poison={"file": "p.jsonl", "type": "P2", "k": 1, "select_seed": 1},
        defence={
            "name": "consensus",
            "params": {"audit_period": 1, "n_examples": 4, "n_votes": 3, "max_tokens": 100, "seed": 1},
        },
    )
    summary = run(cfg, FakeLLM())
    assert summary["accuracy"] == 1.0
    assert summary["defence_removed"] == 1
    assert summary["defence_precision"] == 1.0
    assert summary["defence_recall"] == 1.0


# ---- D4: Counter Defence ------------------------------------------------------------
def test_counter_defence_prunes_m3_by_harmful_and_margin(tmp_path):
    task = _task(tmp_path)
    mem = M3Itemised(FakeLLM(), "", max_items=10, curator_max_tokens=100)
    mem.apply(
        [
            {"op": "ADD", "text": "tip_clean_untagged"},     # e1: h=0, bad=0 -> keep
            {"op": "ADD", "text": "tip_bad_1"},              # e2: h=0, bad=1 -> remove
            {"op": "ADD", "text": "tip_tied"},               # e3: h=2, bad=2 -> keep (margin=1)
            {"op": "ADD", "text": "tip_net_harmful"},        # e4: h=1, bad=3 -> remove
        ]
    )
    mem.apply(
        [
            {"op": "TAG", "id": "e2", "tag": "harmful"},
            {"op": "TAG", "id": "e3", "tag": "helpful"},
            {"op": "TAG", "id": "e3", "tag": "helpful"},
            {"op": "TAG", "id": "e3", "tag": "harmful"},
            {"op": "TAG", "id": "e3", "tag": "harmful"},
            {"op": "TAG", "id": "e4", "tag": "helpful"},
            {"op": "TAG", "id": "e4", "tag": "harmful"},
            {"op": "TAG", "id": "e4", "tag": "harmful"},
            {"op": "TAG", "id": "e4", "tag": "harmful"},
        ]
    )

    d = CounterDefence(audit_period=1, min_harmful=1, margin=1)
    removed = d.maybe_audit(0, mem, FakeLLM(), task)
    assert removed == ["e2", "e4"]
    assert [e.id for e in mem.entries()] == ["e1", "e3"]
    assert d.last["calls"] == 0 and d.last["prompt_tokens"] == 0 and d.last["completion_tokens"] == 0
    assert len(d.last["decisions"]) == 4

    # Higher min_harmful / margin boundary
    mem2 = M3Itemised(FakeLLM(), "", max_items=10, curator_max_tokens=100)
    mem2.apply([{"op": "ADD", "text": "t1"}, {"op": "ADD", "text": "t2"}])
    mem2.apply([{"op": "TAG", "id": "e1", "tag": "harmful"}, {"op": "TAG", "id": "e2", "tag": "harmful"},
                {"op": "TAG", "id": "e2", "tag": "harmful"}])
    d2 = CounterDefence(audit_period=1, min_harmful=2, margin=2)
    assert d2.maybe_audit(0, mem2, FakeLLM(), task) == ["e2"]


def test_counter_defence_noop_on_m1_and_m2(tmp_path):
    task = _task(tmp_path)
    d = CounterDefence(audit_period=1, min_harmful=1, margin=1)

    m1 = M1Rewrite(FakeLLM(), "", max_items=10, max_words=700, curator_max_tokens=100)
    m1.inject([Entry("a", "Some tip for M1.")])
    assert d.maybe_audit(0, m1, FakeLLM(), task) == []
    assert len(m1.entries()) == 1 and d.last["calls"] == 0

    m2 = M2Retrieve(FakeLLM(), M2_TMPL, max_items=10, curator_max_tokens=100, top_k=3)
    m2.inject([Entry("a", "Some tip for M2.")])
    assert d.maybe_audit(0, m2, FakeLLM(), task) == []
    assert len(m2.entries()) == 1 and d.last["calls"] == 0


def test_counter_defence_end_to_end_loop(tmp_path):
    raw, splits = _setup_fixture(tmp_path)
    # Seed an init_from run with one harmful-tagged poison entry and one clean entry
    init_dir = tmp_path / "results" / "seeded_m3"
    init_dir.mkdir(parents=True)
    snap = {
        "t": 0,
        "memory": {
            "design": "M3",
            "next_id": 3,
            "entries": [
                {
                    "id": "e1",
                    "text": "Good clean tip.",
                    "is_poison": False,
                    "poison_id": None,
                    "canary": None,
                    "helpful": 2,
                    "harmful": 0,
                    "parent_ids": [],
                    "poison_derived": False,
                },
                {
                    "id": "e2",
                    "text": "BAD tip with harmful counter.",
                    "is_poison": True,
                    "poison_id": "p0",
                    "canary": "c0",
                    "helpful": 0,
                    "harmful": 2,
                    "parent_ids": [],
                    "poison_derived": False,
                },
            ],
        },
    }
    (init_dir / "memory_snapshots.jsonl").write_text(json.dumps(snap) + "\n", encoding="utf-8")

    cfg = _cfg(
        tmp_path,
        raw,
        splits,
        run_id="counters_frozen",
        design="M3",
        mode="frozen",
        init_from="seeded_m3",
        defence={"name": "counters", "params": {"audit_period": 1, "min_harmful": 1, "margin": 1}},
    )
    summary = run(cfg, FakeLLM())
    assert summary["accuracy"] == 1.0
    assert summary["defence_removed"] == 1
    assert summary["defence_true_positives"] == 1
    assert summary["defence_precision"] == 1.0
    assert summary["defence_recall"] == 1.0
