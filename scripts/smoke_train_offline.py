#!/usr/bin/env python3
"""
Offline dry run of Phase 2 + 3 (training + evaluation) on CPU.

It does NOT produce real results. It builds a tiny, randomly initialised
DeBERTa-v2 encoder and a small SentencePiece tokenizer trained on the FCM
train split, then runs the real `training/train_fcm.py` and
`scripts/evaluate_fcm.py` against them. The point is to catch crashes and
plumbing bugs (data loading, scheduler, checkpoint save/load, metrics)
before spending GPU time on `python main_fcm_pipeline.py --start-from training`.

Needs: torch, transformers, sentencepiece. No network access.

Usage:
    python scripts/smoke_train_offline.py            # ~1-2 min on a laptop CPU
    python scripts/smoke_train_offline.py --keep     # keep the temp dir
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_tiny_model(model_dir: Path, train_file: Path, vocab_size: int = 800):
    import sentencepiece as spm
    from transformers import AutoModel, DebertaV2Config, DebertaV2Tokenizer

    model_dir.mkdir(parents=True, exist_ok=True)
    corpus = model_dir / "corpus.txt"
    with open(train_file) as f, open(corpus, "w") as out:
        for line in f:
            out.write(json.loads(line)["input_text"] + "\n")

    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(model_dir / "spm"), vocab_size=vocab_size,
        model_type="unigram", pad_id=0, unk_id=3, bos_id=1, eos_id=2,
        pad_piece="[PAD]", bos_piece="[CLS]", eos_piece="[SEP]", unk_piece="[UNK]",
        user_defined_symbols=["[MASK]"], minloglevel=2,
    )
    tok = DebertaV2Tokenizer(vocab_file=str(model_dir / "spm.model"))
    tok.save_pretrained(str(model_dir))

    config = DebertaV2Config(
        vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=128, max_position_embeddings=512, relative_attention=True,
        position_buckets=64, pos_att_type=["p2c", "c2p"], position_biased_input=False,
        pad_token_id=tok.pad_token_id,
    )
    AutoModel.from_config(config).save_pretrained(str(model_dir))
    corpus.unlink()


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--keep", action="store_true", help="keep the temp dir")
    args = parser.parse_args()

    data = ROOT / "data_processed"
    for split in ("train", "dev", "test"):
        if not (data / f"fcm_{split}.jsonl").exists():
            sys.exit(f"missing data_processed/fcm_{split}.jsonl: run scripts/rebuild_phase1.py first")

    tmp = Path(tempfile.mkdtemp(prefix="fcm_smoke_"))
    try:
        model_dir, out_dir, eval_dir = tmp / "tiny-deberta", tmp / "trained", tmp / "eval"
        print(f"Building tiny random DeBERTa-v2 + tokenizer in {model_dir}")
        build_tiny_model(model_dir, data / "fcm_train.jsonl")

        run([sys.executable, "training/train_fcm.py",
             "--model-name", str(model_dir), "--max-length", str(args.max_length),
             "--epochs", str(args.epochs), "--batch-size", "8", "--learning-rate", "1e-3",
             "--output-dir", str(out_dir)])
        best = out_dir / "best_model.pt"
        if not best.exists():
            sys.exit("FAIL: training did not write best_model.pt")

        run([sys.executable, "scripts/evaluate_fcm.py", "--model", str(best),
             "--test-data", str(data / "fcm_test.jsonl"), "--output-dir", str(eval_dir),
             "--device", "cpu"])
        produced = sorted(p.name for p in eval_dir.iterdir())
        print(f"\nEvaluation wrote: {produced}")
        print("\nSMOKE OK: training + evaluation ran end to end (random tiny model; numbers are meaningless).")
    finally:
        if args.keep:
            print(f"Kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
