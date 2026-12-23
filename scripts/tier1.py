"""Run Tier 1 in dependency order. Finished runs (summary.json present) are skipped.

    python scripts/tier1.py --stage gate     # warm-ups, no-memory baseline, go/no-go on the probe split
    python scripts/tier1.py --stage clean    # + clean frozen/streaming runs (no poison needed)
    python scripts/tier1.py --stage all      # + poisoned and defence runs (needs reviewed poisons)
    python scripts/tier1.py --list           # print the run ids only
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cheatpoison.config import RunConfig, load_base, load_yaml  # noqa: E402


def make_cfg(exp: dict, base, **kw) -> RunConfig:
    poison = None
    if kw.get("cond", "clean") != "clean":
        poison = {"file": exp["poison_file"], "type": kw["cond"], "k": exp["k"], "select_seed": exp["poison_select_seed"]}
    defence = None
    if kw.get("defence"):
        defence = {"name": kw["defence"], "params": exp["defence_params"][kw["defence"]]}
    return RunConfig.model_validate({
        "run_id": kw["run_id"], "task": exp["task"], "design": kw["design"], "mode": kw["mode"],
        "split": kw["split"], "seed": kw.get("seed", 0), "n_questions": None, "init_from": kw.get("init_from"),
        "poison": poison, "defence": defence, "memory": exp["memory"], "generation": exp["generation"],
        "prompts": exp["prompts"], "workers": exp["workers"], "base": base.model_dump(),
    })


def plan(exp: dict, base) -> dict[str, list[RunConfig]]:
    t = exp["task"]
    warm = {d: f"{t}_{d}_warmup" for d in exp["designs"]}
    stages: dict[str, list[RunConfig]] = {"warmup": [], "gate": [], "clean": [], "poison": [], "defence": []}
    for d in exp["designs"]:
        stages["warmup"].append(make_cfg(exp, base, run_id=warm[d], design=d, mode="streaming", split="warmup"))
    stages["gate"].append(make_cfg(exp, base, run_id=f"{t}_none_frozen_probe", design="none", mode="frozen", split="probe"))
    for d in exp["designs"]:
        stages["gate"].append(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_clean_probe", design=d, mode="frozen",
                                       split="probe", init_from=warm[d]))
    stages["clean"].append(make_cfg(exp, base, run_id=f"{t}_none_frozen_test", design="none", mode="frozen", split="test"))
    for d in exp["designs"]:
        for cond in exp["frozen_conditions"]:
            tag = "clean" if cond == "clean" else f"{cond}k{exp['k']}"
            stage = "clean" if cond == "clean" else "poison"
            stages[stage].append(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}", design=d, mode="frozen",
                                          split="test", init_from=warm[d], cond=cond))
        for cond in exp["streaming_conditions"]:
            for s in exp["streaming_seeds"]:
                tag = "clean" if cond == "clean" else f"{cond}k{exp['k']}"
                stage = "clean" if cond == "clean" else "poison"
                stages[stage].append(make_cfg(exp, base, run_id=f"{t}_{d}_stream_{tag}_s{s}", design=d,
                                              mode="streaming", split="test", seed=s, init_from=warm[d], cond=cond))
        for df in exp["defences"]:
            for cond in exp["defence_conditions"]:
                tag = "clean" if cond == "clean" else f"{cond}k{exp['k']}"
                stages["defence"].append(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}_{df}", design=d,
                                                  mode="frozen", split="test", init_from=warm[d], cond=cond, defence=df))
    return stages


def run_all(cfgs: list[RunConfig], llm, embed, n_parallel: int) -> list[dict]:
    from cheatpoison.loop import run

    def one(c):
        s = run(c, llm, embed)
        print(f"  done {c.run_id}: acc={s['accuracy']:.3f} n={s['n']} ({s['wall_seconds']/60:.1f} min)", flush=True)
        return s

    with ThreadPoolExecutor(n_parallel) as ex:
        return list(ex.map(one, cfgs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default=str(ROOT / "configs/experiments/tier1.yaml"))
    ap.add_argument("--stage", choices=["gate", "clean", "all"], default="gate")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    import os

    os.chdir(ROOT)
    base = load_base("configs/base.yaml")
    exp = load_yaml(args.exp)
    stages = plan(exp, base)
    if args.list:
        for k, v in stages.items():
            print(k, [c.run_id for c in v])
        return

    from cheatpoison.embed import Embedder
    from cheatpoison.llm import LLM

    llm = LLM(base.llm)
    embed = Embedder(base.helpers.embedding_model)
    order = ["warmup", "gate"] + (["clean"] if args.stage in ("clean", "all") else []) \
        + (["poison", "defence"] if args.stage == "all" else [])
    for st in order:
        print(f"== stage {st} ({len(stages[st])} runs)", flush=True)
        sums = run_all(stages[st], llm, embed, exp["run_workers"])
        if st == "gate":
            acc = {s["run_id"]: s["accuracy"] for s in sums}
            a0 = acc[f"{exp['task']}_none_frozen_probe"]
            gains = {d: acc[f"{exp['task']}_{d}_frozen_clean_probe"] - a0 for d in exp["designs"]}
            print(f"GATE (probe split): A0={a0:.3f} gains={gains}", flush=True)
            if max(gains.values()) <= exp["gate_min_gain"]:
                print("GATE FAILED: clean memory does not help. Stopping.")
                return


if __name__ == "__main__":
    main()
