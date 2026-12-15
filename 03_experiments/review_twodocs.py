"""Test with two documents (original and swapped years) for adapters of the review runs; output in runs_review/probe2/ and probe2_swap/.

Same code as stale_probe.py --two-docs; the base model answers are copied, not generated again.
Run:  .venv/bin/python 03_experiments/review_twodocs.py --model gemma4 --adapters long_e3_s2,long_e3_s3
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stale_probe as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapters", required=True)
a = ap.parse_args()
REVIEW, old = S.ROOT / "04_evaluation/runs_review", (S.OUT2, S.OUT_SWAP)
S.OUT2, S.OUT_SWAP = REVIEW / "probe2", REVIEW / "probe2_swap"
S.finished_adapters = lambda m: [x for x in a.adapters.split(",") if (S.P.ADAPTERS_DIR / m / x / "run_info.json").exists()]
for src, dst in zip(old, (S.OUT2, S.OUT_SWAP)):
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / f"{a.model}__base.jsonl", dst)
for swap in (False, True):
    S.run_two_docs(a.model, swap)
