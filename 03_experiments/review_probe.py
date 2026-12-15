"""One changed document (conditions O3 and P3 of stale_probe.py) for adapters of the review runs; output in runs_review/probe/.

Run:  .venv/bin/python 03_experiments/review_probe.py --model llama --adapter nrshort_e3_s1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stale_probe as S  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--adapter", required=True)
a = ap.parse_args()
S.OUT = S.ROOT / "04_evaluation/runs_review/probe"          # ITEMS keeps the path of the original items
S.OUT.mkdir(parents=True, exist_ok=True)
S.run_model(a.model, a.adapter, ["O3", "P3"])
