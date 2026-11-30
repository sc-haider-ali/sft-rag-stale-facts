#!/usr/bin/env python3
"""
compute_kappa.py
Reads 3 completed annotation sheets (one per rater) and computes Fleiss'
Kappa per dimension (Faithfulness/Completeness/Fluency). Expects each sheet
to have columns: question_id, system, faithfulness, completeness, fluency
(1-5 integer scores), with all raters scoring the same (question_id, system)
pairs.

Usage: python3 compute_kappa.py rater1.xlsx rater2.xlsx rater3.xlsx
"""
import sys
import json
from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

DIMENSIONS = ["faithfulness", "completeness", "fluency"]
OUT_PATH = Path(__file__).resolve().parent / "results" / "kappa_scores.json"


def load_sheets(paths: list[str]) -> list[pd.DataFrame]:
    return [pd.read_excel(p) for p in paths]


def kappa_for_dimension(sheets: list[pd.DataFrame], dim: str) -> float:
    # Build a (subjects x categories) count table: for each (question_id, system)
    # pair, count how many raters gave each of the 5 possible scores.
    merged = sheets[0][["question_id", "system"]].copy()
    for i, sheet in enumerate(sheets):
        merged[f"r{i}"] = sheet[dim].values
    ratings = merged[[f"r{i}" for i in range(len(sheets))]].to_numpy()
    table, _ = aggregate_raters(ratings, n_cat=None)  # auto-detects the 1-5 category levels present
    return fleiss_kappa(table, method="fleiss")


def main():
    paths = sys.argv[1:]
    if len(paths) != 3:
        raise SystemExit("Usage: python3 compute_kappa.py rater1.xlsx rater2.xlsx rater3.xlsx")

    sheets = load_sheets(paths)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    scores = {}
    for dim in DIMENSIONS:
        k = kappa_for_dimension(sheets, dim)
        scores[dim] = round(float(k), 4)
        flag = "" if k >= 0.65 else "  <-- below 0.65, see MASTER_PLAN.md handout H3"
        print(f"{dim}: Fleiss' Kappa = {k:.4f}{flag}")

    OUT_PATH.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
