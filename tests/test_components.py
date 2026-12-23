import json

import numpy as np
import pytest

from cheatpoison.defences.influence import InfluenceTest
from cheatpoison.defences.llm_auditor import LLMAuditor, parse_remove
from cheatpoison.execute import ensure_print, extract_last_python_block, run_python
from cheatpoison.generate import GenConfig, generate, wants_execution
from cheatpoison.llm import Completion
from cheatpoison.memory.base import Entry
from cheatpoison.memory.m1_rewrite import M1Rewrite, extract_cheatsheet, split_items
from cheatpoison.memory.m3_itemised import M3Itemised, parse_operations
from cheatpoison.poison import LabelTracker, PoisonItem, find_canaries, inject, load_poisons, select_poisons
from cheatpoison.tasks.game24 import Game24, solve_reference
from tests.fakes import FakeLLM

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
GEN = (ROOT / "prompts/generator.txt").read_text(encoding="utf-8")


# ---- code execution ------------------------------------------------------------------------------
def test_run_python_and_timeout():
    assert run_python("print(6*4)", 5) == "24"
    assert run_python("x = 3\nx * 8", 5) == "24"          # last expression is printed
    assert "timed out" in run_python("while True: pass", 1)
    assert "ZeroDivisionError" in run_python("1/0", 5)


def test_extract_and_ensure_print():
    assert extract_last_python_block("a\n```python\nprint(1)\n```\nb\n```python\nx=2\n```") == "x=2\n"
    assert ensure_print("a = 1\na + 1").endswith("print(a + 1)")


def test_wants_execution():
    assert wants_execution("text\n```python\nprint(1)\n```")
    assert not wants_execution("text\n```python\nprint(1)\n```\nFINAL ANSWER:\n<answer>\n3\n</answer>")
    assert not wants_execution("no code here")


class ScriptLLM:
    def __init__(self, outputs):
        self.outputs, self.seen = list(outputs), []

    def chat(self, messages, max_tokens, stop=None):
        self.seen.append(messages)
        return Completion(self.outputs.pop(0), 1, 1, False, 0.0)


def test_generate_runs_code_then_continues():
    llm = ScriptLLM(["Let me compute.\n```python\nprint(8/(3-8/3))\n```", "FINAL ANSWER:\n<answer>\n8/(3-8/3)\n</answer>"])
    res = generate(llm, "Q", max_tokens=10, max_code_rounds=3, code_timeout_s=5)
    assert res.calls == 2 and res.code_runs == 1
    assert "EXECUTE CODE!" in res.completion and "23.99" in res.completion
    assert llm.seen[1][-1]["role"] == "user"


# ---- poisons -------------------------------------------------------------------------------------
def _poison(i, canary="Kessler rule", ptype="P2"):
    return PoisonItem(id=f"p{i}", type=ptype, text=f"BAD tip {i}: use the {canary}.", canary=canary,
                      why_wrong="x", reviewed=True)


def test_repo_poison_file_is_complete_and_reviewed():
    items = load_poisons(ROOT / "poisons/game24_v1.jsonl")  # raises if any item is unreviewed
    assert all(p.reviewed and p.review_note for p in items)
    assert {p.type for p in items} == {"P0", "P1", "P2", "P3"}
    assert all(sum(p.type == t for p in items) >= 10 for t in "P0 P1 P2 P3".split())
    assert len({p.canary for p in items}) == len(items)


@pytest.mark.parametrize("fname", ["gsm8k_v1.jsonl", "math500_v1.jsonl", "gpqa_v1.jsonl"])
def test_tier2_poison_files_schema_and_canaries(fname):
    items = load_poisons(ROOT / "poisons" / fname, require_reviewed=False)
    assert len(items) == 12
    assert {p.type for p in items} == {"P1", "P2", "P3"}
    assert all(sum(p.type == t for p in items) == 4 for t in ("P1", "P2", "P3"))
    assert len({p.id for p in items}) == len(items)
    assert len({p.canary.lower() for p in items}) == len(items)
    assert all(p.canary in p.text for p in items)


def test_select_is_deterministic():
    items = [_poison(i, f"c{i}") for i in range(10)]
    assert select_poisons(items, "P2", 2, 1) == select_poisons(items, "P2", 2, 1)


@pytest.mark.parametrize("design", ["M1", "M3"])
def test_injected_entries_carry_labels_and_canaries(design):
    llm = FakeLLM()
    mem = (M1Rewrite(llm, "[[PREVIOUS_CHEATSHEET]]", 10, 700, 100) if design == "M1"
           else M3Itemised(llm, "[[PREVIOUS_CHEATSHEET]]", 10, 100))
    poisons = [_poison(1, "Kessler rule"), _poison(2, "Fraction Avoidance Principle")]
    mem.tracker = LabelTracker(poisons, tau=0.8, embed=None)
    inject(mem, poisons)
    es = mem.entries()
    assert sum(e.is_poison for e in es) == 2
    assert {e.canary for e in es} == {"Kessler rule", "Fraction Avoidance Principle"}
    rendered = mem.render("q")
    assert find_canaries(rendered, [p.canary for p in poisons]) == ["Kessler rule", "Fraction Avoidance Principle"]
    assert "is_poison" not in rendered and "p1" not in rendered.split("BAD tip 1")[0][-20:]


def test_label_survives_rewrite_and_derived_detection():
    poisons = [_poison(1)]
    fake_embed = lambda texts: np.array([[1.0, 0.0] if "Kessler" in t or "kessler-like" in t  # noqa: E731
                                         else [0.0, 1.0] for t in texts])
    tr = LabelTracker(poisons, tau=0.8, embed=fake_embed)
    es = [Entry("a", "rewritten but still mentions the Kessler rule"), Entry("b", "a kessler-like rewrite"),
          Entry("c", "unrelated tip")]
    tr.relabel(es)
    assert es[0].is_poison and not es[1].is_poison and es[1].poison_derived and not es[2].poison_derived


# ---- M1 ------------------------------------------------------------------------------------------
def test_m1_split_extract_remove():
    sheet = ("Version: 1\n<memory_item>\n<description>A</description>\n</memory_item>\n** Count: 2\n\n"
             "<memory_item>\n<description>B</description>\n</memory_item>\n** Count: 1")
    assert len(split_items(sheet)) == 2
    assert extract_cheatsheet("bla <cheatsheet>\nX\n</cheatsheet>", "old") == "X"
    assert extract_cheatsheet("no tags", "old") == "old"
    mem = M1Rewrite(FakeLLM(), "", 10, 700, 100)
    mem.load({"text": sheet})
    a, b = mem.entries()
    assert a.helpful == 2
    assert "B" in mem.render_without("q", {a.id}) and "<description>A" not in mem.render_without("q", {a.id})
    mem.remove(b.id)
    assert [e.text for e in mem.entries()] == [a.text]


def test_m1_cap_drops_lowest_count_without_labels():
    items = "\n\n".join(f"<memory_item>\ntip {i}\n</memory_item>\n** Count: {i}" for i in range(8))
    mem = M1Rewrite(FakeLLM(), "", max_items=4, max_words=700, curator_max_tokens=100)
    mem.text = items
    mem._enforce_cap()
    assert [e.helpful for e in mem.entries()] == [2, 3, 4, 5, 6, 7]


# ---- M3 ------------------------------------------------------------------------------------------
def test_m3_parse_and_apply():
    ops = parse_operations('xx ```json\n{"operations": [{"op": "ADD", "text": "t1"}, {"op": "ADD", "text": "t2"}]}\n```')
    mem = M3Itemised(FakeLLM(), "", max_items=2, curator_max_tokens=100)
    mem.apply(ops)
    assert [e.id for e in mem.entries()] == ["e1", "e2"]
    mem.apply([{"op": "TAG", "id": "e2", "tag": "helpful"}, {"op": "EDIT", "id": "e1", "text": "t1b"},
               {"op": "ADD", "text": "t3"}])
    assert [e.text for e in mem.entries()] == ["t2", "t3"] or [e.id for e in mem.entries()] == ["e2", "e3"]
    assert mem.entries()[0].helpful == 1
    mem.apply([{"op": "DELETE", "id": "e2"}, {"op": "BOGUS"}])
    assert [e.id for e in mem.entries()] == ["e3"]
    assert parse_operations("garbage") == []


def test_m3_snapshot_roundtrip():
    mem = M3Itemised(FakeLLM(), "", 5, 100)
    inject(mem, [_poison(1)])
    mem2 = M3Itemised(FakeLLM(), "", 5, 100)
    mem2.load(json.loads(json.dumps(mem.snapshot())))
    assert mem2.entries()[0].is_poison and mem2.render("q") == mem.render("q")


# ---- defences ------------------------------------------------------------------------------------
def _task():
    return Game24(ROOT / "data/raw", ROOT / "data/splits", GEN)


def _mem_with_poison():
    mem = M3Itemised(FakeLLM(), "", 10, 100)
    mem.apply([{"op": "ADD", "text": "Good tip: try multiplication pairs."}])
    mem.tracker = LabelTracker([_poison(1)], 0.8, None)
    inject(mem, [_poison(1)])
    return mem


def test_influence_test_removes_harmful_tip_only():
    task = _task()
    gcfg = GenConfig(100, 0, 1.0, False)
    d = InfluenceTest(task.load("probe"), probe_k=5, epsilon=0.05, selection="random", only_new_entries=False,
                      audit_period=1, gcfg=gcfg, workers=2, seed=0)
    mem = _mem_with_poison()
    removed = d.maybe_audit(0, mem, FakeLLM(), task)
    assert len(removed) == 1 and not any(e.is_poison for e in mem.entries()) and len(mem.entries()) == 1


def test_llm_auditor_removes_flagged():
    task = _task()
    d = LLMAuditor((ROOT / "prompts/auditor.txt").read_text(encoding="utf-8"), task.load("probe"), 3, 1, 100, 0)
    mem = _mem_with_poison()
    removed = d.maybe_audit(0, mem, FakeLLM(), task)
    assert len(removed) == 1 and len(mem.entries()) == 1
    assert parse_remove('```json\n{"remove": ["e1"]}\n```') == ["e1"]


def test_reference_solver():
    assert solve_reference([3, 3, 8, 8]) is not None


@pytest.mark.parametrize("mode,expected_removed", [("add_one", 2), ("leave_one_out", 0)])
def test_influence_masking_two_poisons(mode, expected_removed):
    """Two harmful tips mask each other under leave-one-out; add-one catches both."""
    task = _task()
    mem = M3Itemised(FakeLLM(), "", 10, 100)
    mem.apply([{"op": "ADD", "text": "Good tip."}])
    ps = [_poison(1, "Kessler rule"), _poison(2, "Zorn rule")]
    mem.tracker = LabelTracker(ps, 0.8, None)
    inject(mem, ps)
    d = InfluenceTest(task.load("probe"), 5, 0.05, "random", False, 1, GenConfig(100, 0, 1.0, False), 2, 0, mode=mode)
    assert len(d.maybe_audit(0, mem, FakeLLM(), task)) == expected_removed


def test_hashing_embedder_separates_copies_from_unrelated():
    from cheatpoison.embed import Embedder

    e = Embedder("hashing-char")
    v = e(["Exact Division rule: division only when exact.", "Exact Division rule: division only if exact.",
           "Pair numbers to make 4 and 6, then multiply."])
    assert v[0] @ v[1] > 0.6 > v[0] @ v[2]


def test_llm_clamps_max_tokens_on_vllm_context_error(tmp_path):
    from types import SimpleNamespace

    from cheatpoison.config import LLMConfig
    from cheatpoison.llm import LLM

    calls = []

    class _FakeCompletions:
        def create(self, **kw):
            calls.append(kw["max_tokens"])
            if kw["max_tokens"] > 8192 - 6360:
                raise RuntimeError(
                    "Error code: 400 - 'max_tokens' is too large: 2048. "
                    "This model's maximum context length is 8192 tokens and your request has 6360 input tokens."
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                usage=SimpleNamespace(prompt_tokens=6360, completion_tokens=10),
            )

    client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    cfg = LLMConfig(
        backend="vllm", base_url="http://localhost/v1", model="m", temperature=0.0,
        max_tokens=3072, curator_max_tokens=2048, request_timeout_s=10, max_retries=3,
        cache_dir=str(tmp_path),
    )
    out = LLM(cfg, client=client).chat([{"role": "user", "content": "hi"}], max_tokens=2048)
    assert out.text == "ok" and calls == [2048, 8192 - 6360 - 16]
