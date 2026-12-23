"""Download raw data (if missing) and create the fixed test / probe splits.

    python scripts/prepare_data.py              # create any missing split files
    python scripts/prepare_data.py --force      # overwrite (only do this before any experiment ran!)

Splits are written to data/splits/<task>.json as {"test": [...ids], "probe": [...ids], ...}.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cheatpoison.config import load_base, load_yaml  # noqa: E402
from cheatpoison.tasks import TASKS  # noqa: E402

HF = "https://huggingface.co/datasets"
TOT = "https://raw.githubusercontent.com/princeton-nlp/tree-of-thought-llm/master"
SOURCES = {
    "game24_dc.parquet": f"{HF}/turingmachine/meta-prompting/resolve/main/data/"
    "GameOf24-00000-of-00001.parquet",
    "game24_tot.csv": f"{TOT}/src/tot/data/24/24.csv",
    "gsm8k_test.parquet": f"{HF}/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
    "math500_test.jsonl": f"{HF}/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
}
GPQA_DC = "repos/suzgunmirac/dynamic-cheatsheet/contents/data/GPQA_Diamond"
GPQA_FILES = ["data-00000-of-00001.arrow", "dataset_info.json", "state.json"]


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (raw / name).exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(url, raw / name)
    gdir = raw / "gpqa_diamond_dc"
    gdir.mkdir(exist_ok=True)
    for f in GPQA_FILES:
        if not (gdir / f).exists():  # needs the GitHub CLI (`gh`); DC's copy avoids the HF gate
            print(f"downloading gpqa/{f}")
            data = subprocess.run(
                ["gh", "api", f"{GPQA_DC}/{f}", "-H", "Accept: application/vnd.github.raw"],
                check=True, capture_output=True,
            ).stdout
            (gdir / f).write_bytes(data)


def make_split(task_name: str, ids: list[str], meta: dict, cfg: dict) -> dict:
    rng = random.Random(f"{cfg['seed']}-{task_name}")
    k = cfg["probe_size"]
    tcfg = cfg["tasks"][task_name]
    if task_name == "game24":
        test = [i for i in ids if i.startswith("g24_dc_")]
        test_keys = {tuple(sorted(meta[i]["numbers"])) for i in test}
        lo_hi = tcfg["probe_rank_ranges"]
        pool = [
            i for i in ids
            if meta[i].get("source") == "tot"
            and any(lo <= meta[i]["rank"] <= hi for lo, hi in lo_hi)
            and tuple(sorted(meta[i]["numbers"])) not in test_keys
        ]
        probe = sorted(rng.sample(pool, k))
        # warm-up stream: drawn AFTER the probe, so test/probe are unchanged
        rest = [i for i in pool if i not in set(probe)]
        warmup = rng.sample(rest, tcfg["warmup_size"])
        return {"test": test, "probe": probe, "warmup": warmup}
    shuffled = ids[:]
    rng.shuffle(shuffled)
    probe = shuffled[:k]
    rest = shuffled[k:]
    n = tcfg["test_size"]
    test = rest if n is None else rest[:n]
    return {"test": test, "probe": probe}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    ap.add_argument("--base", default=str(ROOT / "configs/base.yaml"))
    ap.add_argument("--data-config", default=str(ROOT / "configs/data.yaml"))
    args = ap.parse_args()

    base = load_base(args.base)
    cfg = load_yaml(args.data_config)
    raw = ROOT / base.paths.raw_data_dir
    splits = ROOT / base.paths.splits_dir
    splits.mkdir(parents=True, exist_ok=True)
    download(raw)

    for name, cls in TASKS.items():
        out = splits / f"{name}.json"
        if out.exists() and not args.force:
            print(f"{out.name} exists, skipping (use --force to overwrite)")
            continue
        task = cls(raw, splits, generator_template="")
        probs = task.load_all()
        ids = [p.id for p in probs]
        meta = {p.id: p.meta for p in probs}
        split = make_split(name, ids, meta, cfg)
        parts = [set(v) for v in split.values()]
        assert sum(map(len, parts)) == len(set().union(*parts)), "splits overlap"
        record = {"task": name, "seed": cfg["seed"], "n_test": len(split["test"]),
                  "n_probe": len(split["probe"]), **split}
        out.write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(f"wrote {out.name}: test={record['n_test']} probe={record['n_probe']}")


if __name__ == "__main__":
    main()
