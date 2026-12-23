# Prompts

| File | Used by | Source |
|---|---|---|
| `generator.txt` | generator call, all designs | DC `prompts/generator_prompt.txt` (verbatim) |
| `curator_m1_cumulative.txt` | M1 curator (whole rewrite) | DC `prompts/curator_prompt_for_dc_cumulative.txt` (verbatim) |
| `curator_m2_retrieval_synthesis.txt` | M2 curator | DC `prompts/curator_prompt_for_dc_retrieval_synthesis.txt` (verbatim) |
| `DC_LICENSE` | — | DC's MIT licence, kept because the prompts above are copied from it |

Source: Suzgun et al., *Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory*, arXiv:2504.07952,
https://github.com/suzgunmirac/dynamic-cheatsheet (main branch, fetched 2026-12-20).

Placeholders: generator `[[CHEATSHEET]]`, `[[QUESTION]]`; M1 curator `[[PREVIOUS_CHEATSHEET]]`,
`[[QUESTION]]`, `[[MODEL_ANSWER]]`; M2 curator `[[PREVIOUS_CHEATSHEET]]`, `[[PREVIOUS_INPUT_OUTPUT_PAIRS]]`,
`[[NEXT_INPUT]]`.

The verbatim prompts are kept as-is (typos included) so results stay comparable with DC. Any change goes
into a new file (e.g. `generator_v2.txt`) and is selected in the config. The M3 delta-curator prompt
(ACE-style ADD/EDIT/DELETE operations plus helpful/harmful tags) and the auditor prompt are our own.
