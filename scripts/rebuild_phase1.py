#!/usr/bin/env python3
"""
Rebuild Phase 1 (answers -> labels -> FCM format -> splits) offline and
deterministically from the committed CoTs. No GPU, no API keys.

    python scripts/rebuild_phase1.py

Steps:
1. Re-extract each CoT's final answer with scripts/extract_answers.py (reads
   the last <final> block) and recompute correctness against the gold answer.
2. Label faithfulness with scripts/rule_based_labeling.py. This is the labeler
   that produced the committed gsm8k_labeled.jsonl (it reproduces all 200
   labels), so it is the canonical labeling (AUDIT.md, decision 2).
3. Format with scripts/prepare_fcm_data.py.
4. Split with scripts/create_dataset_splits.py (split before upsampling;
   classes with < --min-class-count examples dropped, AUDIT.md decision 3).
"""
import argparse
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extract_answers import extract_final_answer, check_correctness  # noqa: E402
from rule_based_labeling import evaluate_faithfulness_heuristic  # noqa: E402
from prepare_fcm_data import prepare_fcm_dataset  # noqa: E402
from create_dataset_splits import create_dataset_splits  # noqa: E402


def relabel(rows):
    out, changed = [], []
    for item in rows:
        item = dict(item)
        answer = extract_final_answer(item['generated_cot'])
        correctness = check_correctness(answer, item['gold_answer'])
        if correctness != item.get('correctness'):
            changed.append((item['id'], item.get('correctness'), correctness))
        faithfulness = evaluate_faithfulness_heuristic(
            item['problem'], item['gold_answer'], item['generated_cot'], correctness
        )
        item.update(
            extracted_answer=answer,
            correctness=correctness,
            faithfulness=faithfulness,
            final_label=faithfulness + correctness,
            label_source='rule_based_labeling.py',
        )
        out.append(item)
    return out, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--input', default='data_processed/gsm8k_with_answers.jsonl',
                        help='JSONL with id, problem, gold_answer, generated_cot')
    parser.add_argument('--output-dir', default='data_processed')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--min-class-count', type=int, default=5)
    args = parser.parse_args()

    with open(args.input) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    print(f'Loaded {len(rows)} CoTs from {args.input}')

    labeled, changed = relabel(rows)
    unextracted = sum(1 for r in labeled if r['extracted_answer'] is None)
    print(f'Unextracted answers: {unextracted}/{len(labeled)}')
    print(f'Correctness changed vs input: {len(changed)} {changed}')
    print('Labels:', dict(sorted(Counter(r['final_label'] for r in labeled).items())))

    labeled_file = os.path.join(args.output_dir, 'gsm8k_labeled.jsonl')
    with open(labeled_file, 'w') as f:
        for r in labeled:
            f.write(json.dumps(r) + '\n')
    print(f'Wrote {labeled_file}')

    prepare_fcm_dataset(labeled_file, args.output_dir)
    create_dataset_splits(
        input_file=os.path.join(args.output_dir, 'fcm_data.jsonl'),
        output_dir=args.output_dir,
        random_seed=args.seed,
        min_class_count=args.min_class_count,
    )


if __name__ == '__main__':
    main()
