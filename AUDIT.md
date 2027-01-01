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

Model selection now uses macro-F1; see decision 1 below.

5. **Training-loop fixes before the GPU retrain** (2026-12-23; `training/`):
   - **Warmup was longer than the whole run.** `warmup_steps = 100`, but the rebuilt train split is 138 examples, so 3 epochs at batch 8 is 54 steps. The LR climbed linearly the entire time, peaking at ~54% of 2e-5 on the last step, and never decayed. Now `warmup_ratio = 0.1` (5 of 54 steps); `warmup_steps` still overrides if set.
   - **Class-weighted loss on by default** (`use_class_weights`, `--no-class-weights` to turn it off). Train is FC 73 / FI 49 / UI 16; inverse-frequency weights (FC 0.63, FI 0.94, UI 2.88) go with macro-F1 selection, so UI isn't drowned out. This changes training versus the original runs; compare with `--no-class-weights` if the result looks off.
   - `from transformers import AdamW` is gone in current transformers (ImportError on 5.x). Now `torch.optim.AdamW`, which works on 4.36 too.
   - fp16 (`GradScaler`/`autocast`) only turns on when CUDA is available. On CPU it used to warn and run a disabled scaler.
   - `train_fcm.py` takes `--model-name`, `--max-length`, `--warmup-ratio`, `--no-class-weights`.
   - **`scripts/smoke_train_offline.py`**: offline CPU dry run of training + evaluation (tiny random DeBERTa-v2 + a SentencePiece tokenizer trained on the train split; ~20 s). It ran clean here at 256 and at 1024 tokens (torch 2.16, transformers 5.27): it writes checkpoints, picks the best model on macro-F1, and evaluation writes the JSON + confusion matrix. Its numbers are meaningless. Run it before the GPU job.

## Decisions (made 2026-12-18)

Sahith delegated these four to the routine on 2026-12-15, with leanings. What was decided and why:

1. **Selection metric: label macro-F1.** `training/config.py` gets `selection_metric = "macro_f1"` (CLI: `train_fcm.py --selection-metric`), which picks `best_model.pt` and drives early stopping. Faithful-F1 can't be the selector: on 88%-faithful data it is maximized by never predicting "unfaithful", which is what the recorded model did. Macro-F1 over the populated labels (FC/FI/UI) weights the rare UI class equally, so a constant predictor scores about 0.23. The trainer now also logs `unfaithful_f1`, `faithfulness_macro_f1` and `baseline_faithful_f1` every epoch; `CLAUDE.md` and the README were updated to match.
2. **Canonical labels: the rule-based set (`gsm8k_labeled.jsonl`).** Evidence:
   - `scripts/rule_based_labeling.py` run on `gsm8k_with_answers.jsonl` reproduces all 200 `final_label`s in the committed `gsm8k_labeled.jsonl`, so its origin is known and it reruns offline.
   - The other labeling (committed splits, 0/200 faithful) is not a labeling at all: every record has the identical `faithfulness_score 0.5, confidence 0.1`, and both LLM labelers (`gemini_labeling.py`, `auto_label_faithfulness.py`) return `U` on any API error. Its correctness matches the old, broken extraction in `gsm8k_with_answers.jsonl` on all 200. It reads as a run where every API call failed.
   - Caveat, and it matters for any write-up: these are heuristic labels (arithmetic consistency, step words, length), not human judgments. A classifier trained on them learns to imitate the heuristic. `faithfulness_analysis.json` (15 Gemini 0–10 scores from the notebook) is too small to replace it. Hand labels (`label_faithfulness.py`) on even 50 examples would be the strongest next step for credibility.
   - Correctness was recomputed with the fixed `<final>` extractor. vs the committed labels, 11 of 200 final labels change: 9 I→C where the old extractor misread `$11,000`, `25 cents`, `72 points` etc.; id 30 C→I and id 175 FC→UI (CoTs that echoed the prompt template); id 165 ("6 hours and 50 minutes" vs gold 6) now counts as C, which is debatable.
3. **Class imbalance: drop UC.** After relabeling there is still exactly 1 UC example (id 57). `create_dataset_splits.py --min-class-count 5` (default) drops labels below 5 examples before splitting and records them in `split_analysis.json`. The 4-logit head and label ids are unchanged, so UC can come back if more data is generated; for now the task is FC/FI/UI.
4. **Presentation numbers: not edited.** `FCM_Project_Presentation.md` is shared team work, so it stays as presented. The README has a "Corrected numbers" section instead.

Rebuilt data (`python scripts/rebuild_phase1.py`, offline, seed 42): 200 CoTs → FC 105 / FI 71 / UC 1 / UI 23 → UC dropped → train 138 / dev 28 / test 33, no id overlap between splits. Test is 29 faithful / 4 unfaithful, so its always-faithful baseline faithful-F1 is 0.9355. Only 4 unfaithful test rows means unfaithful-F1 will be noisy; report it with that count.

Also fixed while rebuilding: `prepare_fcm_data.clean_text` deleted `*` from every input, so `4 * 6 = 24` reached the model as `4 6 = 24` (157 of 200 CoTs use `*`). It now keeps `* × ÷ ^`. The four section markers are unchanged. `main_fcm_pipeline.py` Phase 1 now calls `rebuild_phase1.py`; its old Phase 1 passed `--input/--output` flags that `extract_answers.py` and `prepare_fcm_data.py` don't accept, so it could not have run as written.

## First retrain on the rebuilt splits (2026-12-24, local session)

Run on Sahith's Mac (CPU; the model is DeBERTa-v3-small, so no GPU was
needed): `scripts/smoke_train_offline.py` passed, then `python
main_fcm_pipeline.py --start-from training` with the defaults (3 epochs, batch
8, lr 2e-5, 10% warmup, class-weighted loss). Results are in
`evaluation_results/` on this branch.

Fixed on the way: with transformers 5.x, `AutoModel.from_pretrained` keeps the
checkpoint's fp16 weights, so the fp32 classifier head crashed with "mat1 and
mat2 must have the same dtype". `models/fcm.py` now casts the encoder to
float32. Also note: `evaluate_fcm.py` calls `plt.show()`, which blocks on a
desktop; run with `MPLBACKEND=Agg`.

| Metric (33 test examples: 17 FC, 12 FI, 4 UI) | Value |
| --- | --- |
| accuracy | 0.515 (= 17/33, every prediction is FC) |
| macro-F1 (4 classes) | 0.227 |
| faithful-F1 | 0.936 = always-faithful baseline 0.936 |
| unfaithful-F1 | 0.000 |

**The model still learns nothing beyond the majority class.** Its softmax
confidences sit at ≈ 0.265, barely above uniform (0.25), so even with class
weights it hasn't moved off its initialization: 138 examples × 3 epochs is
only 54 optimizer steps at lr 2e-5. Worth trying before any write-up, cheapest
first: more epochs (10–20) and/or lr 5e-5; a binary faithful/unfaithful head
instead of 4 classes (the UC class is gone and UI has 4 test examples); and
more labeled data, which is the real limit.

## What the labels actually encode: baselines (2026-12-28)

`python scripts/baselines.py` (CPU, offline, ~2 s; needs only scikit-learn)
writes `evaluation_results/baselines.json`. Same 33 test rows, same metric
definitions as `evaluate_fcm.py`:

| Model | accuracy | macro-F1 | faithful-F1 | unfaithful-F1 |
| --- | --- | --- | --- | --- |
| always FC (= the 12-24 DeBERTa run) | 0.515 | 0.227 | 0.935 | 0.000 |
| TF-IDF words+numbers, logistic regression | 0.485 | 0.444 | 0.951 | 0.400 |
| 5 hand-made features, logistic regression | 1.000 | 1.000 | 1.000 | 1.000 |
| labeling rules re-run on `input_text` | 1.000 | 1.000 | 1.000 | 1.000 |

(always-faithful faithful-F1 baseline: 0.935)

**The labels are a deterministic function of the model's input.** Re-running
`extract_answers.py` + `rule_based_labeling.py` on the parsed `input_text`
reproduces all 199 labels in train/dev/test. In this data they reduce to two
checks: correctness = "does the `<final>` number equal the last number of
GROUND_TRUTH", and unfaithful = "does the CoT contain an `a op b = c` whose
arithmetic is wrong" (every UI row has exactly one; FI rows have none). A
logistic regression on those features gets 33/33.

What that means for the write-up:
- The FCM, as set up, can only learn to re-implement a regex + calculator. Its
  ceiling is the heuristic, not human judgments of faithfulness. A "faithful"
  label here means "no wrong arithmetic line", nothing about whether the
  reasoning caused the answer.
- Both checks are exact number comparisons, which a small encoder fine-tuned
  on 138 rows (54 steps) is unlikely to pick up; bag-of-words can't see them at
  all (TF-IDF ≈ chance). So the 12-24 majority-class result is expected, and
  more epochs alone may not fix it. Worth knowing before spending GPU time.
- Honest framing options: (a) present FCM as "can a small encoder learn an
  arithmetic-consistency check" and report it against these baselines; (b) get
  real faithfulness labels (hand-labeled with `label_faithfulness.py`, or
  counterfactual tests such as truncating/perturbing the CoT and checking
  whether the answer changes) before claiming anything about faithfulness.
  (b) is what links it to the GNN faithfulness project.

Also found: `prepare_fcm_data.clean_text` strips `####`, so in the model input
the gold answer is only the trailing number of GROUND_TRUTH (e.g. `...600  600`);
`extract_gold_answer` on the cleaned text picks a wrong number for 7/33 test
rows. Labels were made before cleaning, so they're unaffected; `baselines.py`
reads the trailing number. Not changing the input format (CLAUDE.md), but
keeping `####` would make the answer easier to find for the model.

## Needs a GPU / Sahith's machine

- Retrained 2026-12-24 (above): majority class. Before more runs, decide the framing in "What the labels actually encode": if it stays the heuristic labels, one longer run (`--epochs 15 --learning-rate 5e-5`) is enough to report next to `baselines.json`. Report `baseline_faithful_f1` next to every faithful-F1.
- `output.log` shows CoT generation failed with `Could not find MistralForCausalLM`: the pinned `transformers==4.36.0` is too old for Mistral-v0.3 on that env (the CoTs in the repo came from the notebook run instead). Bump `transformers` for Phase 0, or document that Phase 0 runs from `gsm8k_cot_generation.ipynb`.
