# Dynamic Cheatsheet: how its loop and prompts work

Source: https://github.com/suzgunmirac/dynamic-cheatsheet (main, fetched 2026-12-20). The relevant files
are copied to `third_party/dynamic-cheatsheet/` (the full 68 MB repo was not cloned because the disk is full).
Read: `run_benchmark.py`, `dynamic_cheatsheet/language_model.py`, `utils/{extractor,evaluation,execute_code}.py`, `prompts/*`.

## Run loop (`run_benchmark.py`)
- Data: Game of 24 comes from HF `turingmachine/meta-prompting` (config `GameOf24`, 100 puzzles, which are exactly
  ToT ranks 901–1000). GPQA-Diamond, AIME and MMLU-Pro are saved Arrow files in `data/`.
- The dataset is shuffled once with `seed=10` (`--no_shuffle` turns this off). Questions are processed one at a time, **in order**.
- Question text = `PREDEFINED_PROMPTS[task] + "\n\nQuestion #{idx+1}:\n" + input` (the curator uses the index for tags like `(Q14)`).
- The cheatsheet starts as the string `"(empty)"` (or a file via `--initialize_cheatsheet_path`). After each question it is
  replaced by `output_dict["final_cheatsheet"]`. Runs can resume from the last saved cheatsheet in the JSONL.
- Defaults: `temperature=0`, `max_tokens=2048` (the curator gets `2*max_tokens`), `max_num_rounds=1`, `retrieve_top_k=3`,
  **`execute_python_code=True`**.

## Generator call (`LanguageModel.generate`)
- A single user message: `generator_prompt.txt` with `[[CHEATSHEET]]` and `[[QUESTION]]` filled in.
- **Code execution:** if the output contains a ```` ```python ```` block that ends right before `EXECUTE CODE!`, the code
  runs locally in a subprocess (3 s timeout; a `print` is added if missing). Its stdout is appended, and the model is told to
  "Proceed … type FINAL ANSWER". This repeats for up to 3 rounds. **This is the main source of DC's Game of 24 gains**
  (GPT-4o went from about 10% to 99% once a brute-force solver was stored in the cheatsheet).
- The answer is extracted from the last `<answer>…</answer>` block, falling back to ```` ``` ```` or `'''` after `FINAL ANSWER`.
  If nothing is found it returns `"No final answer found"`.

## Approaches (`advanced_generate`)
| DC name | Ours | Per question |
|---|---|---|
| `default` / `EmptyCheatsheet` | no-memory baseline (A0) | generator only |
| `DynamicCheatsheet_Cumulative` | **M1** | generator(cheatsheet, q) → curator(prev cheatsheet, q, *full generator output*) → new cheatsheet = text inside `<cheatsheet>…</cheatsheet>` (the old one is kept if the tag is missing) |
| `Dynamic_Retrieval` | — | top-k (cosine) previous *(input, full output)* pairs, pasted with a "may contain errors" disclaimer |
| `DynamicCheatsheet_RetrievalSynthesis` | **M2 (basis)** | retrieve top-k past pairs → curator(prev cheatsheet, pairs, next input) → new cheatsheet → generator. Note the curator runs **before** the generator here |
| `DynamicCheatsheet_CumulativeRetrieval` | — | hybrid of M1 and retrieval |

Retrieval uses **precomputed OpenAI embeddings** (`embeddings/<task>.csv`). We will swap these for a local
sentence-transformers model.

## Prompts
- **Generator:** "expert problem-solving assistant"; analyse the cheatsheet, solve step by step, write Python with
  `EXECUTE CODE!`, and end with `FINAL ANSWER:\n<answer>…</answer>`. Multiple choice gives a letter only; numeric answers give the number only.
- **M1 curator (cumulative):** assess the answer's correctness, then rewrite the *whole* cheatsheet. Items look like
  `<memory_item><description>…(Reference: Qn)</description><example>…</example></memory_item> ** Count: n`, grouped into
  "Solutions, implementation patterns, code snippets", optional "Edge cases" and "Meta-reasoning strategies". It must copy old content
  forward ("anything not included will be lost"). Limit about 2000–2500 words.
- **M2 curator (retrieval-synthesis):** the same item format, but built from retrieved past input/output pairs plus the next input.
  It explicitly "discard[s] redundant, trivial…" content.
- Neither curator sees ground truth. The model judges correctness itself, which is a natural opening for poison to persist.

## Implications for this project
1. **Splitting M1 into entries is easy.** `<memory_item>` blocks give a deterministic splitter, and `** Count:` gives a
   free usage counter. We still need a fallback (bullets/headings) for when a small model ignores the format.
2. **Code execution matters.** Without it, `G` on Game of 24 for a 7B model is likely small. P3 ("buggy code") poison
   only does harm if code actually runs. We use a local sandboxed executor (subprocess + timeout, as in DC).
3. **The M2 baseline differs from a "chunk store".** DC-RS retrieves past *Q/A pairs* and resynthesises one sheet.
   Our plan described M2 as "chunk retrieval (Dynamic Ledger style)": retrieve the top-k *tips* from an itemised store.
   Proposed: M2 = itemised store, retrieve the top-k tips by embedding similarity to the question, and use the DC-RS curator to add tips.
4. **The cheatsheet can be about 2.5k words (≈3.5k tokens).** Generator prompts become about 5k tokens and curator calls about 8k (2× output).
   This sets the minimum context window (≥ 8k, ideally 16k) and dominates runtime on a 6 GB GPU.
5. **Shuffling:** our seed = question order, matching DC's single `seed=10` shuffle. Seeds 1–3 are three permutations of the test split.
