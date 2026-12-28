#!/usr/bin/env python3
"""Non-neural reference points for the FCM test set (CPU, offline, seconds).

The labels in data_processed/fcm_*.jsonl are produced by
scripts/rule_based_labeling.py (faithfulness) and scripts/extract_answers.py
(correctness), both deterministic functions of the CoT text and the gold
answer, which are both inside the model's input. So a classifier can at best
re-learn those rules. This script measures how far simple models get, so a
DeBERTa number can be read against them:

  majority      predict the most common training label for everything
  label_rules   re-run the labeling rules on the parsed input_text (ceiling:
                how much of the label is recoverable from the input at all)
  features_lr   logistic regression on 5 hand-made features the rules use
  tfidf_lr      logistic regression on word/number TF-IDF of the whole input

Metrics follow scripts/evaluate_fcm.py: accuracy, macro-F1 over the labels
present, faithful-F1, unfaithful-F1, and the always-faithful baseline.

Usage: python scripts/baselines.py [--data-dir data_processed] [--out evaluation_results/baselines.json]
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_answers import check_correctness, extract_final_answer  # noqa: E402
from rule_based_labeling import (  # noqa: E402
    check_arithmetic_consistency,
    evaluate_faithfulness_heuristic,
)

SECTIONS = ['QUESTION', 'GROUND_TRUTH', 'MODEL_REASONING', 'MODEL_ANSWER']
STRUCTURE_WORDS = ['first', 'then', 'next', 'so', 'therefore', 'thus',
                   'step', 'calculate', 'multiply', 'divide', 'add', 'subtract']


def parse_sections(text):
    """Split the structured FCM input back into its four sections."""
    out = {}
    pattern = r'\[(%s)\]\n(.*?)(?=\n\n\[(?:%s)\]\n|\Z)' % ('|'.join(SECTIONS), '|'.join(SECTIONS))
    for name, body in re.findall(pattern, text, re.DOTALL):
        out[name] = body.strip()
    return out


def reasoning_only(cot):
    """MODEL_REASONING echoes the generation prompt first; keep what the model wrote."""
    marker = '</final>'
    first = cot.find(marker)  # the prompt's own "<final> ... </final>" template
    return cot[first + len(marker):] if first != -1 else cot


def gold_from_input(ground_truth):
    """prepare_fcm_data.clean_text strips '####', so the gold answer is the
    trailing number; extract_gold_answer would pick an earlier one. Re-add the
    marker for it."""
    numbers = re.findall(r'-?\d[\d,]*(?:\.\d+)?', ground_truth)
    return '#### ' + numbers[-1].replace(',', '') if numbers else ground_truth


def correctness_from_input(s):
    cot = s.get('MODEL_REASONING', '')
    return check_correctness(extract_final_answer(cot), gold_from_input(s.get('GROUND_TRUTH', '')))


def label_rules(row):
    s = parse_sections(row['input_text'])
    cot = s.get('MODEL_REASONING', '')
    correctness = correctness_from_input(s)
    faithfulness = evaluate_faithfulness_heuristic(s.get('QUESTION', ''), s.get('GROUND_TRUTH', ''), cot, correctness)
    return faithfulness + correctness


def features(row):
    s = parse_sections(row['input_text'])
    cot = s.get('MODEL_REASONING', '')
    correct = correctness_from_input(s) == 'C'
    own = reasoning_only(cot).lower()
    return [
        float(correct),
        float(check_arithmetic_consistency(cot)),
        np.log1p(len(cot.split())),
        float(any(w in cot.lower() for w in STRUCTURE_WORDS)),
        float(sum(own.count(w) for w in STRUCTURE_WORDS)),
    ]


def metrics(y_true, y_pred, majority_label):
    f_true = [int(y[0] == 'F') for y in y_true]
    f_pred = [int(y[0] == 'F') for y in y_pred]
    majority_f = int(majority_label[0] == 'F')
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'macro_f1': f1_score(y_true, y_pred, labels=sorted(set(y_true)), average='macro', zero_division=0),
        'faithful_f1': f1_score(f_true, f_pred, zero_division=0),
        'unfaithful_f1': f1_score(f_true, f_pred, pos_label=0, zero_division=0),
        'baseline_faithful_f1': f1_score(f_true, [majority_f] * len(f_true), zero_division=0),
        'predicted': dict(Counter(str(y) for y in y_pred)),
    }


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def run(data_dir):
    train = load(Path(data_dir) / 'fcm_train.jsonl')
    test = load(Path(data_dir) / 'fcm_test.jsonl')
    y_train = [r['label'] for r in train]
    y_test = [r['label'] for r in test]
    majority = Counter(y_train).most_common(1)[0][0]

    preds = {'majority': [majority] * len(test)}
    preds['label_rules'] = [label_rules(r) for r in test]

    x_tr = np.array([features(r) for r in train])
    x_te = np.array([features(r) for r in test])
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-9
    lr = LogisticRegression(max_iter=2000, class_weight='balanced')
    lr.fit((x_tr - mu) / sd, y_train)
    preds['features_lr'] = list(lr.predict((x_te - mu) / sd))

    vec = TfidfVectorizer(token_pattern=r'[A-Za-z]+|\d+(?:\.\d+)?', ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    t_tr = vec.fit_transform(r['input_text'] for r in train)
    t_te = vec.transform(r['input_text'] for r in test)
    tf = LogisticRegression(max_iter=2000, class_weight='balanced')
    tf.fit(t_tr, y_train)
    preds['tfidf_lr'] = list(tf.predict(t_te))

    result = {
        'test_size': len(test),
        'test_labels': dict(Counter(y_test)),
        'train_labels': dict(Counter(y_train)),
        'feature_names': ['answer_matches_gold', 'arithmetic_errors', 'log_word_count',
                          'has_structure_word', 'structure_words_after_prompt'],
        'baselines': {name: metrics(y_test, p, majority) for name, p in preds.items()},
    }
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--data-dir', default='data_processed')
    ap.add_argument('--out', default='evaluation_results/baselines.json')
    args = ap.parse_args()

    result = run(args.data_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"test: {result['test_size']} examples {result['test_labels']}")
    print(f"{'baseline':<12} {'acc':>6} {'macroF1':>8} {'faithF1':>8} {'unfaithF1':>10}  predicted")
    for name, m in result['baselines'].items():
        print(f"{name:<12} {m['accuracy']:6.3f} {m['macro_f1']:8.3f} {m['faithful_f1']:8.3f} "
              f"{m['unfaithful_f1']:10.3f}  {m['predicted']}")
    print(f"always-faithful faithful-F1: {result['baselines']['majority']['baseline_faithful_f1']:.3f}")
    print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
