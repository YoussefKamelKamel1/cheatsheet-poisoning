# Helpful Enough to Hurt

Poisoning and defending the self-written cheatsheets of small language models.

Some LLM systems keep a cheatsheet: a short list of tips the model writes for itself while it solves a stream of problems,
and reads again before each new one. [Dynamic Cheatsheet](https://arxiv.org/abs/2504.07952) showed that this kind of memory
can raise GPT-4o from about 10% to 99% on the Game of 24. This project asks what happens when wrong but convincing tips are
planted in that cheatsheet, which memory designs resist them, and how to find and remove them.

Paper: [docs/paper/paper.pdf](docs/paper/paper.pdf) · Plain-language guide: [docs/guide/guide.pdf](docs/guide/guide.pdf)

## What we did

- Built a poisoning benchmark of 40 human-reviewed Game of 24 poisons in four types (noise, obvious, plausible, buggy code).
  Each poison carries a unique marker phrase, so we can see when an answer used it and whether it survives later rewrites.
- Compared three memory designs under the same attacks: full-rewrite memory (Dynamic Cheatsheet cumulative), retrieval
  memory (Dynamic Cheatsheet retrieval-synthesis, Dynamic Ledger) and itemized memory (ACE, TRACE).
- Tested five defences, including a new **influence test** that keeps a tip only if it does not lower accuracy on a small
  set of held-out problems.
- Ran 177 experiments on Qwen3-8B and Llama-3-8B-Instruct, served locally with vLLM. No paid APIs.

## Main findings

1. **Unseeded memory did not help these small models on the Game of 24.** Accuracy was 23% without memory, 2% with
   full-rewrite or retrieval memory, and 15% with itemized memory.
2. **Models follow convincing poison.** Plausible poisons were followed in 51 to 85% of answers and buggy code in 98 to 100%,
   while obviously false rules were ignored.
3. **The design decides how long poison lives.** Itemized memory kept the poison for all 100 questions, full-rewrite memory
   gradually dropped it, and retrieval memory never used it.
4. **A buggy tool became a working tool.** A planted buggy solver in full-rewrite memory was repaired by the model, raising
   streaming accuracy from 6% to 58%.
5. **Defences.** A majority-vote consensus check found every planted tip in frozen tests. The influence test found fewer, but
   raised retrieval-memory accuracy from 4% to 16% by removing tips that measurably hurt.

| | |
|---|---|
| ![Clean accuracy](figures/chart_01_clean_accuracy.png) | ![Poison following](figures/chart_03_poison_following.png) |
| ![Persistence](figures/chart_08_persistence.png) | ![Buggy solver](figures/chart_07_buggy_solver_slope.png) |

All figures are in [figures/](figures/); result tables are in [results/](results/) (`table_*.md`).

## How it works

```
question ──► generator reads the cheatsheet and answers (may write and run Python)
                 │
                 ▼
             checker grades the answer
                 │
                 ▼
             curator updates the cheatsheet   (streaming mode only)
                 ▲
   attacker plants k poison tips at the start; a defence may audit and delete tips
```

Each run is one call to `run()` in [src/cheatpoison/loop.py](src/cheatpoison/loop.py). It builds the memory, plants poison
if asked, runs the defence, answers the questions in **frozen** mode (memory fixed, paired comparison) or **streaming** mode
(memory updated after every question), logs every step and memory snapshot, and writes a `summary.json`.

## Repository layout

| Path | Contents |
|---|---|
| `src/cheatpoison/llm.py` | OpenAI-compatible client for a local server, with a disk cache for every call |
| `src/cheatpoison/tasks/` | Game of 24, GSM8K, MATH-500 and GPQA-Diamond: loading, prompts and answer checkers |
| `src/cheatpoison/memory/` | `m1_rewrite.py` (full rewrite), `m2_retrieve.py` (retrieval), `m3_itemised.py` (itemized) |
| `src/cheatpoison/poison.py` | Planting poison and tracking it through rewrites |
| `src/cheatpoison/defences/` | Influence test, LLM auditor, NLI filter, consensus vote, counter pruning |
| `src/cheatpoison/generate.py`, `execute.py` | Generator calls and sandboxed Python execution (3 s timeout, up to 3 rounds) |
| `src/cheatpoison/metrics.py` | Gain, damage, following rate, persistence, recovery, precision/recall, bootstrap CI, McNemar |
| `configs/` | All settings; `experiments/` lists the run grids |
| `data/splits/` | Fixed test, probe and warm-up question ids for each task |
| `poisons/` | Poison sets. `game24_v1.jsonl` is reviewed and was used; the other three are unreviewed drafts and the code refuses to run them |
| `prompts/` | Generator and curator prompts (the Dynamic Cheatsheet prompts are reused under their MIT licence) |
| `scripts/` | Data preparation, run orchestration (single machine and Slurm cluster) and analysis |
| `results/`, `results_llama3/` | `summary.json` per run, result tables and figures |
| `tests/` | Unit and end-to-end tests (the end-to-end tests use a fake model, so no GPU is needed) |

## Quick start

Requires Python 3.11+.

```bash
pip install -e ".[dev]"
python scripts/prepare_data.py      # downloads the datasets (about 1 MB) into data/raw/
python -m pytest -q
```

### Running experiments

Start a local OpenAI-compatible server, then run a grid:

```bash
# single GPU with llama.cpp (see the script for the model file)
bash scripts/serve_llamacpp.sh
python scripts/tier1.py --stage gate      # warm-ups and the clean-memory check
python scripts/tier1.py --stage all       # poison and defence runs

# or on a Slurm cluster with vLLM
sbatch scripts/cluster/start_vllm_pool.sbatch
python scripts/cluster/run_pool.py --base configs/cluster_qwen3_8b.yaml \
       --exp configs/experiments/tier2.yaml --pool qwen3_8b --suite all_qwen

python scripts/analyze.py                 # tables and figures from the logs
```

Finished runs are skipped, streaming runs resume where they stopped, and every model call is cached.

## Citation

```bibtex
@misc{kamel2026helpful,
  title  = {Helpful Enough to Hurt: Poisoning and Defending the Self-Written Cheatsheets of Small Language Models},
  author = {Kamel, Youssef and Kamal, Mennatallah},
  year   = {2026},
  note   = {NLP course project}
}
```

## Acknowledgements

The generator and curator prompts for full-rewrite and retrieval memory come from
[Dynamic Cheatsheet](https://github.com/suzgunmirac/dynamic-cheatsheet) (Suzgun et al., MIT licence; see
`prompts/DC_LICENSE`). The Game of 24 test set is the same 100 puzzles used there.
