"""Run one experiment from its config file alone (e.g. a frozen results/<run_id>/config.yaml).

    python scripts/run.py --config results/<run_id>/config.yaml [--results-dir results_rerun]
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cheatpoison.config import RunConfig, load_yaml  # noqa: E402
from cheatpoison.embed import Embedder  # noqa: E402
from cheatpoison.llm import LLM  # noqa: E402
from cheatpoison.loop import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()
    cfg = RunConfig.model_validate(load_yaml(args.config))
    s = run(cfg, LLM(cfg.base.llm), Embedder(cfg.base.helpers.embedding_model), args.results_dir)
    print(s)


if __name__ == "__main__":
    main()
