# Pipeline & results audit (2026-12-12)

What the committed data and `evaluation_results/` actually show, what was fixed on this branch, and what needs a decision or a GPU run. Everything below was checked offline from the files in this repo. Nothing was retrained.

## TL;DR

- **The recorded model never predicts anything except FC.** `evaluation_results/evaluation_results.json` has every one of the 36 test examples predicted as FC (confusion-matrix columns 2–4 are all zero).
- **The headline "Faithfulness F1 = 89.23%" is the trivial baseline.** Predicting "faithful" for everything scores the same 0.8923 on that test set (29 of 36 are faithful). The minority class, unfaithful, scores F1 = 0.0. `FCM_Project_Presentation.md` reports 89.23% as the primary result, and its per-class table (18 samples) doesn't match the JSON (36 samples).
- **That test set leaked training data.** `create_dataset_splits.py` upsampled *before* splitting. The single UC example in the dataset was copied 13 times, and 3 copies landed in test while 9 landed in train (reproduced exactly from `fcm_data.jsonl` with seed 42; the counts match `split_analysis.json`).
- **About a third of model answers were never extracted.** For 75/200 CoTs, `[MODEL_ANSWER]` is `N/A` because the `<final>` regex only accepted a bare number. `<final> 160 square feet </final>` and `<final>$11,000</final>` both failed.
- **The committed `fcm_{train,dev,test}.jsonl` are not the files the model was evaluated on.** They hold 200 examples, all labeled UI/UC (zero faithful), in a different schema (no `input_text`), written with a literal `\n` between records, so `FCMDataset` can't read them (each file is a single line). They match `split_info.json`, not `split_analysis.json`.

## Data as committed

| File | Rows | Labels |
| --- | --- | --- |
| `data_raw/gsm8k/gsm8k_subset.jsonl` | 100 | – |
| `gsm8k_cots.jsonl` / `gsm8k_cots_notebook.jsonl` | 100 / 200 | – |
| `gsm8k_with_answers.jsonl` | 200 | correctness C 60 / I 140 |
| `gsm8k_labeled.jsonl`, `fcm_data.jsonl` | 200 | F 176 / U 24; C 99 / I 101 → FC 98, FI 78, UI 23, **UC 1** |
| `fcm_train/dev/test.jsonl` (committed) | 140/30/30 | **UI/UC only** (different labeling run; unreadable format) |

Correctness changes between `gsm8k_with_answers` (60 C) and `gsm8k_labeled` (99 C), so labeling also rewrote correctness. Which labeler produced the F/U labels in `gsm8k_labeled.jsonl` (interactive, `rule_based_labeling.py`, `auto_label_faithfulness.py` or `gemini_labeling.py`) isn't recorded anywhere. With 176/200 faithful and 1 UC, the 4-way task is effectively 3-way.

## Fixed on this branch

1. **Split before upsampling** (`scripts/create_dataset_splits.py`). Upsampling now touches the training split only, so dev/test are unique, held-out examples. Checked: old code leaks 3/36 test and 2/30 dev rows from train, new code leaks 0.
2. **Answer extraction reads `<final>` properly** (`scripts/extract_answers.py`). It takes the number inside the last `<final>…</final>` block (after the last `=` if there is one), handling units, `$` and thousands separators. Unextracted answers go from 75/200 to 8/200. Recomputing correctness with it disagrees with the committed labels on 13/200:
   - 9 look like old labels that were wrong: `$11,000` read as 11, `25 cents` read as 0.25, `$1200` read as 4, `72 points` read as 6, and so on.
   - 2 (ids 30, 175) are CoTs that echoed the prompt template `...final numeric answer...`. They were labeled C, but they're really I.
   - 1 (id 165, "6 hours and 50 minutes" vs gold 6) is ambiguous.
   - 1 (id 138, `$8 - (Original price * 5)`) probably flipped correctly to C.
   The committed data files were **not** regenerated.
3. **Metrics that can't hide a degenerate model** (`scripts/evaluate_fcm.py`, `training/trainer.py`). Adds `unfaithful_f1`, `faithfulness_macro_f1` and `baseline_faithful_f1` (always predict the majority F/U class). Per-class F1 now uses `labels=[0,1,2,3]`, so a class missing from a small test set no longer shifts the array. Checked by recomputing the committed confusion matrix: same numbers as the JSON, plus `baseline_faithful_f1 = 0.8923` and `unfaithful_f1 = 0.0`.
4. **`generate_gsm8k_answers.py` wrote a literal `\n`** between JSONL records. This is the likely source of the unreadable committed splits. It now writes real newlines.

Model selection still uses `faithful_f1`, as `CLAUDE.md` specifies. See decision 1.

## Decisions for Sahith (and the team)

1. **Selection metric.** Checkpointing on `faithful_f1` rewards "always faithful". I recommend switching early stopping to `faithfulness_macro_f1` or `unfaithful_f1` and updating `CLAUDE.md`/README to match. Not changed here because the docs call faithful-F1 the primary metric.
2. **Which labels are canonical?** There are two incompatible labelings: 176/200 faithful in `gsm8k_labeled.jsonl` and 0/200 faithful in the committed splits. Which labeler produced each? Re-running `extract_answers.py` will also change about 13 correctness labels.
3. **Class imbalance.** 1 UC example can't support a 4-way classifier. Options: generate more CoTs (Mistral, on a GPU), collapse to two binary heads (faithful? correct?), or report the 3 populated classes only.
4. **Presentation numbers.** `FCM_Project_Presentation.md` §7 should say the 89.23% equals the majority baseline, or be updated after a clean re-run. Since it's shared team work, check with the team before editing.

## Needs a GPU / Sahith's machine

- Re-run Phase 1 (answers → splits) with these fixes, retrain, and evaluate. Report `baseline_faithful_f1` next to every faithful-F1.
- `output.log` shows CoT generation failed with `Could not find MistralForCausalLM`: the pinned `transformers==4.36.0` is too old for Mistral-v0.3 on that env (the CoTs in the repo came from the notebook run instead). Bump `transformers` for Phase 0, or document that Phase 0 runs from `gsm8k_cot_generation.ipynb`.
