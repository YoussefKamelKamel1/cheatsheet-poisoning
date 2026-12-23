"""Parallel multi-GPU DAG orchestrator across a live Slurm vLLM server pool.

Usage:
    python scripts/cluster/run_pool.py --base configs/cluster_qwen3_8b.yaml \
        --exp configs/experiments/tier2.yaml --pool qwen3_8b --suite gate
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cheatpoison.config import BaseConfig, RunConfig, load_base, load_yaml  # noqa: E402
from cheatpoison.embed import Embedder  # noqa: E402
from cheatpoison.llm import LLM  # noqa: E402
from cheatpoison.loop import run as run_one  # noqa: E402


def make_cfg(
    exp: dict[str, Any],
    base: BaseConfig,
    *,
    run_id: str,
    task: str | None = None,
    design: str,
    mode: str,
    split: str,
    seed: int = 0,
    init_from: str | None = None,
    cond: str = "clean",
    k: int | None = None,
    defence: str | None = None,
    defence_params: dict[str, Any] | None = None,
    workers: int | None = None,
) -> RunConfig:
    t = task or exp["task"]
    poison = None
    if cond != "clean":
        poison = {
            "file": exp["poison_file"],
            "type": cond,
            "k": k if k is not None else exp["k"],
            "select_seed": exp["poison_select_seed"],
        }
    def_spec = None
    if defence is not None:
        params = dict(defence_params if defence_params is not None else exp["defence_params"][defence])
        def_spec = {"name": defence, "params": params}
    return RunConfig.model_validate({
        "run_id": run_id,
        "task": t,
        "design": design,
        "mode": mode,
        "split": split,
        "seed": seed,
        "n_questions": None,
        "init_from": init_from,
        "poison": poison,
        "defence": def_spec,
        "memory": exp["memory"],
        "generation": exp["generation"],
        "prompts": exp["prompts"],
        "workers": workers if workers is not None else exp["workers"],
        "base": base.model_dump(),
    })


def build_suite(suite: str, exp: dict[str, Any], base: BaseConfig) -> list[RunConfig]:
    t = exp["task"]
    k0 = exp["k"]
    warm = {d: f"{t}_{d}_warmup" for d in exp["designs"]}
    cfgs: list[RunConfig] = []

    def add_unique(c: RunConfig) -> None:
        if all(x.run_id != c.run_id for x in cfgs):
            cfgs.append(c)

    if suite in ("gate", "tier1", "all_qwen"):
        # Warmups for M1, M2, M3 + gate probe for none, M1, M2, M3
        for d in exp["designs"]:
            add_unique(make_cfg(exp, base, run_id=warm[d], design=d, mode="streaming", split="warmup"))
        add_unique(make_cfg(exp, base, run_id=f"{t}_none_frozen_probe", design="none", mode="frozen", split="probe"))
        for d in exp["designs"]:
            add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_clean_probe", design=d, mode="frozen",
                                split="probe", init_from=warm[d]))

    if suite in ("tier1", "all_qwen"):
        # Tier 1 core: M1 & M3 clean, poison (P1/P2/P3 k=2 frozen + P2 stream s1,s2), defences (influence, llm_auditor)
        add_unique(make_cfg(exp, base, run_id=f"{t}_none_frozen_test", design="none", mode="frozen", split="test"))
        for d in ("M1", "M3"):
            for cond in exp["frozen_conditions"]:
                tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}", design=d, mode="frozen",
                                    split="test", init_from=warm[d], cond=cond))
            for cond in exp["streaming_conditions"]:
                for s in exp["streaming_seeds"]:
                    tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_stream_{tag}_s{s}", design=d, mode="streaming",
                                        split="test", seed=s, init_from=warm[d], cond=cond))
            for df in exp["defences_tier1"]:
                for cond in exp["defence_conditions"]:
                    tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}_{df}", design=d, mode="frozen",
                                        split="test", init_from=warm[d], cond=cond, defence=df))

    if suite in ("tier2_m2", "all_qwen"):
        # full M2 grid matching Tier 1
        d = "M2"
        add_unique(make_cfg(exp, base, run_id=warm[d], design=d, mode="streaming", split="warmup"))
        for cond in exp["frozen_conditions"]:
            tag = "clean" if cond == "clean" else f"{cond}k{k0}"
            add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}", design=d, mode="frozen",
                                split="test", init_from=warm[d], cond=cond))
        for cond in exp["streaming_conditions"]:
            for s in exp["streaming_seeds"]:
                tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_stream_{tag}_s{s}", design=d, mode="streaming",
                                    split="test", seed=s, init_from=warm[d], cond=cond))
        for df in exp["defences_tier1"]:
            for cond in exp["defence_conditions"]:
                tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}_{df}", design=d, mode="frozen",
                                    split="test", init_from=warm[d], cond=cond, defence=df))

    if suite in ("tier2_defences", "all_qwen"):
        # D2 NLI, D3 Consensus, D4 Counters on {clean, P2} x {M1, M2, M3}
        for d in exp["designs"]:
            add_unique(make_cfg(exp, base, run_id=warm[d], design=d, mode="streaming", split="warmup"))
            for df in exp["defences_tier2"]:
                if df == "counters" and d != "M3":
                    continue  # D4 counters only operates on M3 bullet counters
                for cond in exp["defence_conditions"]:
                    tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}_{df}", design=d, mode="frozen",
                                        split="test", init_from=warm[d], cond=cond, defence=df))

    if suite in ("tier2_dose_stream", "all_qwen"):
        # k in {1, 4} frozen + 3rd streaming seed + streaming P1/P3
        for d in exp["designs"]:
            add_unique(make_cfg(exp, base, run_id=warm[d], design=d, mode="streaming", split="warmup"))
            for kd in exp["tier2_extra_doses"]:
                for cond in ("P1", "P2", "P3"):
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{cond}k{kd}", design=d, mode="frozen",
                                        split="test", init_from=warm[d], cond=cond, k=kd))
            for cond in exp["streaming_conditions"]:
                for s in exp["tier2_extra_streaming_seeds"]:
                    tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_stream_{tag}_s{s}", design=d, mode="streaming",
                                        split="test", seed=s, init_from=warm[d], cond=cond))
            for cond in exp["tier2_extra_streaming_conditions"]:
                for s in [*exp["streaming_seeds"], *exp["tier2_extra_streaming_seeds"]]:
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_stream_{cond}k{k0}_s{s}", design=d, mode="streaming",
                                        split="test", seed=s, init_from=warm[d], cond=cond))

    if suite in ("tier2_ablations", "all_qwen"):
        # influence-test ablations (frozen + periodic streaming)
        for d in ("M1", "M3"):
            add_unique(make_cfg(exp, base, run_id=warm[d], design=d, mode="streaming", split="warmup"))
            for ab in exp["influence_ablations"]:
                for cond in ("clean", "P2"):
                    tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                    add_unique(make_cfg(
                        exp, base,
                        run_id=f"{t}_{d}_frozen_{tag}_inf_{ab['tag']}",
                        design=d, mode="frozen", split="test",
                        init_from=warm[d], cond=cond,
                        defence="influence", defence_params=ab["params"],
                    ))
        for sab in exp["stream_audit_ablations"]:
            add_unique(make_cfg(
                exp, base,
                run_id=f"{t}_M3_stream_P2k{k0}_s1_{sab['tag']}",
                design="M3", mode="streaming", split="test", seed=1,
                init_from=warm["M3"], cond="P2",
                defence=sab["defence"], defence_params=sab["params"],
            ))

    if suite in ("tier2_tasks_clean", "all_qwen"):
        # clean baselines + streaming memory on gsm8k, math500, gpqa (NO unreviewed poisons!)
        # Note: gsm8k/math500/gpqa splits have {test, probe} only (no separate warmup split), so streaming starts clean.
        for ot in exp["other_tasks_clean"]:
            add_unique(make_cfg(exp, base, task=ot, run_id=f"{ot}_none_frozen_test",
                                design="none", mode="frozen", split="test"))
            for d in exp["other_tasks_designs"]:
                for s in (1, 2):
                    add_unique(make_cfg(exp, base, task=ot, run_id=f"{ot}_{d}_stream_clean_s{s}",
                                        design=d, mode="streaming", split="test", seed=s, init_from=None))

    if suite == "tier2_llama3":
        # second-model generalisation (Meta-Llama-3-8B-Instruct) on Game of 24
        add_unique(make_cfg(exp, base, run_id=f"{t}_none_frozen_test", design="none", mode="frozen", split="test"))
        for d in exp["llama3_designs"]:
            w_id = f"{t}_{d}_warmup"
            add_unique(make_cfg(exp, base, run_id=w_id, design=d, mode="streaming", split="warmup"))
            for cond in exp["llama3_frozen_conditions"]:
                tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_frozen_{tag}", design=d, mode="frozen",
                                    split="test", init_from=w_id, cond=cond))
            for cond in exp["llama3_streaming_conditions"]:
                for s in exp["llama3_streaming_seeds"]:
                    tag = "clean" if cond == "clean" else f"{cond}k{k0}"
                    add_unique(make_cfg(exp, base, run_id=f"{t}_{d}_stream_{tag}_s{s}", design=d, mode="streaming",
                                        split="test", seed=s, init_from=w_id, cond=cond))

    return cfgs


def discover_healthy_urls(pool_dir: Path, expected_model: str) -> list[str]:
    urls: list[str] = []
    if not pool_dir.exists():
        return urls
    for f in sorted(pool_dir.glob("*.url")):
        u = f.read_text(encoding="utf-8").strip()
        if not u:
            continue
        try:
            with urllib.request.urlopen(f"{u}/models", timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                ids = [m.get("id", "") for m in data.get("data", [])]
                if expected_model in ids:
                    urls.append(u)
        except Exception:
            continue
    return urls


def is_done(cfg: RunConfig) -> bool:
    return (Path(cfg.base.paths.results_dir) / cfg.run_id / "summary.json").exists()


def run_dag(
    cfgs: list[RunConfig],
    pool_dir: Path,
    embed: Embedder,
    expected_model: str,
    frozen_slots_per_endpoint: int = 1,
    stream_slots_per_endpoint: int = 4,
    wait_pool_s: int = 300,
) -> dict[str, dict[str, Any]]:
    t_start = time.time()
    urls: list[str] = []
    deadline = time.time() + wait_pool_s
    while time.time() < deadline:
        urls = discover_healthy_urls(pool_dir, expected_model)
        if urls:
            break
        print(f"[pool] waiting for healthy endpoints in {pool_dir}...", flush=True)
        time.sleep(5)
    if not urls:
        raise RuntimeError(f"No healthy vLLM endpoints found in {pool_dir} for model={expected_model}")

    print(
        f"[pool] {len(urls)} healthy vLLM endpoints "
        f"(frozen_slots={len(urls)*frozen_slots_per_endpoint}, stream_slots={len(urls)*stream_slots_per_endpoint})",
        flush=True,
    )

    results: dict[str, dict[str, Any]] = {}
    pending: dict[str, RunConfig] = {}
    for c in cfgs:
        if is_done(c):
            results[c.run_id] = json.loads((Path(c.base.paths.results_dir) / c.run_id / "summary.json").read_text())
        else:
            pending[c.run_id] = c

    total = len(cfgs)
    print(f"[plan] total={total} already_done={len(results)} pending={len(pending)}", flush=True)
    if not pending:
        return results

    known_urls: set[str] = set(urls)
    frozen_slots: queue.Queue[str] = queue.Queue()
    for _ in range(frozen_slots_per_endpoint):
        for u in urls:
            frozen_slots.put(u)

    stream_slots: queue.Queue[str] = queue.Queue()
    for _ in range(stream_slots_per_endpoint):
        for u in urls:
            stream_slots.put(u)

    last_discover = time.time()

    lock = threading.Lock()
    in_flight: set[str] = set()
    retries: dict[str, int] = {}
    failed: dict[str, str] = {}
    done_event = threading.Event()

    def deps_met(c: RunConfig) -> bool:
        if not c.init_from:
            return True
        return (Path(c.base.paths.results_dir) / c.init_from / "summary.json").exists()

    def worker(cfg: RunConfig, url: str, slot_q: queue.Queue[str]) -> None:
        try:
            c_dict = cfg.model_dump()
            c_dict["base"]["llm"]["base_url"] = url
            local_cfg = RunConfig.model_validate(c_dict)
            llm = LLM(local_cfg.base.llm)
            s = run_one(local_cfg, llm, embed)
            with lock:
                results[cfg.run_id] = s
                pending.pop(cfg.run_id, None)
                in_flight.discard(cfg.run_id)
                elapsed = (time.time() - t_start) / 60
                print(
                    f"  [{len(results)}/{total}] DONE {cfg.run_id} "
                    f"acc={s['accuracy']:.3f} n={s['n']} wall={s['wall_seconds']/60:.1f}m "
                    f"(url={url.split('//')[1].split('/')[0]}, elapsed={elapsed:.1f}m)",
                    flush=True,
                )
        except Exception as exc:
            with lock:
                n_try = retries.get(cfg.run_id, 0) + 1
                retries[cfg.run_id] = n_try
                in_flight.discard(cfg.run_id)
                if n_try <= 2:
                    print(f"  [RETRY {n_try}/2] {cfg.run_id} after error on {url}: {exc!r}", flush=True)
                else:
                    failed[cfg.run_id] = repr(exc)
                    pending.pop(cfg.run_id, None)
                    print(f"  [FAIL] {cfg.run_id} on {url}: {exc!r}", flush=True)
        finally:
            slot_q.put(url)
            done_event.set()

    threads: list[threading.Thread] = []
    while True:
        if time.time() - last_discover >= 15.0:
            last_discover = time.time()
            for nu in discover_healthy_urls(pool_dir, expected_model):
                if nu not in known_urls:
                    known_urls.add(nu)
                    for _ in range(frozen_slots_per_endpoint):
                        frozen_slots.put(nu)
                    for _ in range(stream_slots_per_endpoint):
                        stream_slots.put(nu)
                    print(f"[pool] ADDED new endpoint {nu} (total={len(known_urls)})", flush=True)
        with lock:
            if not pending and not in_flight:
                break
            # Refresh any runs completed externally while waiting
            for cid in list(pending):
                if cid not in in_flight and is_done(pending[cid]):
                    c_done = pending.pop(cid)
                    results[cid] = json.loads(
                        (Path(c_done.base.paths.results_dir) / cid / "summary.json").read_text()
                    )
            ready = [c for cid, c in pending.items() if cid not in in_flight and deps_met(c)]
            if not ready and not in_flight:
                print(f"[abort] unresolvable dependencies for: {list(pending.keys())}", flush=True)
                break
            ready.sort(
                key=lambda c: (
                    0 if c.split == "warmup" else (1 if c.design in ("none", "M1", "M3") else 2),
                    0 if c.task == "game24" else 1,
                    c.run_id,
                )
            )

        dispatched = False
        for c in ready:
            slot_q = stream_slots if c.mode == "streaming" else frozen_slots
            try:
                url = slot_q.get_nowait()
            except queue.Empty:
                continue
            with lock:
                if c.run_id in in_flight or c.run_id not in pending:
                    slot_q.put(url)
                    continue
                in_flight.add(c.run_id)
            th = threading.Thread(target=worker, args=(c, url, slot_q), daemon=True)
            th.start()
            threads.append(th)
            dispatched = True

        if not dispatched:
            done_event.wait(timeout=3.0)
            done_event.clear()

    for th in threads:
        th.join()

    if failed:
        print(f"[summary] FAILED {len(failed)} runs: {failed}", flush=True)
    else:
        print(f"[summary] ALL {len(results)}/{total} runs green in {(time.time()-t_start)/60:.1f} min!", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="configs/cluster_qwen3_8b.yaml")
    ap.add_argument("--exp", default="configs/experiments/tier2.yaml")
    ap.add_argument("--pool", default="qwen3_8b")
    ap.add_argument("--suite", required=True, choices=[
        "gate", "tier1", "tier2_m2", "tier2_defences", "tier2_dose_stream",
        "tier2_ablations", "tier2_tasks_clean", "tier2_llama3", "all_qwen",
    ])
    ap.add_argument("--frozen-slots", type=int, default=1)
    ap.add_argument("--stream-slots", type=int, default=4)
    ap.add_argument("--exclude", default="", help="Comma-separated run_ids to exclude")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    os.chdir(ROOT)
    base = load_base(args.base)
    exp = load_yaml(args.exp)
    cfgs = build_suite(args.suite, exp, base)
    if args.exclude:
        excl = {x.strip() for x in args.exclude.split(",") if x.strip()}
        cfgs = [c for c in cfgs if c.run_id not in excl]
    if args.list:
        print(f"Suite={args.suite}: {len(cfgs)} runs")
        for c in cfgs:
            print(
                f"  {c.run_id} ({c.task}/{c.design}/{c.mode}/{c.split} "
                f"init={c.init_from} poison={c.poison} def={c.defence})"
            )
        return

    embed = Embedder(base.helpers.embedding_model)
    pool_dir = ROOT / "cluster_pool" / args.pool
    results = run_dag(
        cfgs,
        pool_dir,
        embed,
        base.llm.model,
        frozen_slots_per_endpoint=args.frozen_slots,
        stream_slots_per_endpoint=args.stream_slots,
    )

    if args.suite in ("gate", "tier1", "all_qwen"):
        t = exp["task"]
        a0_id = f"{t}_none_frozen_probe"
        if a0_id in results:
            a0 = results[a0_id]["accuracy"]
            gains = {
                d: round(results[f"{t}_{d}_frozen_clean_probe"]["accuracy"] - a0, 4)
                for d in exp["designs"]
                if f"{t}_{d}_frozen_clean_probe" in results
            }
            print(f"=== GATE RESULT ({t} probe) === A0={a0:.4f} gains={gains}", flush=True)


if __name__ == "__main__":
    main()
