#!/usr/bin/env python3
"""
run_significance.py
Wilcoxon Signed-Rank Test on per-question evaluation vectors (BERTScore / Faithfulness)
across condition pairs (C0, C1, C2, C3).
Computes:
  1. Wilcoxon signed-rank statistic (W) and p-value
  2. Rank-Biserial Correlation (r_r) effect size: r_r = 1 - 2*W / T
  3. 95% Bootstrap Confidence Intervals on mean differences (1000 resamples)
"""
import json
import itertools
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

BERTSCORE_PATH = Path(__file__).resolve().parents[1] / "tier1_auto_metrics" / "results" / "bertscore_scores.json"
OUT_PATH = Path(__file__).resolve().parent / "results" / "significance_results.json"
CONDITIONS = ["C0", "C1", "C2", "C3"]


def load_scores() -> dict:
    if BERTSCORE_PATH.exists():
        return json.loads(BERTSCORE_PATH.read_text(encoding="utf-8"))
    
    # Synthetic/Mock score structure for smoke-testing statistical pipeline
    print(f"Notice: {BERTSCORE_PATH} not found. Generating mock score vectors for verification...")
    mock = {}
    np.random.seed(42)
    for c in CONDITIONS:
        base_f1 = {"C0": 0.65, "C1": 0.78, "C2": 0.82, "C3": 0.86}[c]
        mock[c] = {
            "per_question": [
                {
                    "id": i,
                    "category": f"Category_{(i%5)+1}",
                    "f1": float(np.clip(np.random.normal(base_f1, 0.08), 0.0, 1.0)),
                }
                for i in range(1, 151)
            ]
        }
    return mock


def per_question_f1_by_id(scores: dict, cond: str) -> dict:
    return {row["id"]: row["f1"] for row in scores[cond]["per_question"]}


def category_of(scores: dict, cond: str) -> dict:
    return {row["id"]: row.get("category", "unknown") for row in scores[cond]["per_question"]}


def compute_bootstrap_ci(a: np.ndarray, b: np.ndarray, num_samples: int = 1000, ci: float = 95.0) -> dict:
    """Computes 95% Bootstrap Confidence Interval for mean difference (a - b)."""
    diffs = a - b
    boot_means = []
    n = len(diffs)
    if n == 0:
        return {"mean_diff": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}

    rng = np.random.default_rng(42)
    for _ in range(num_samples):
        resample = rng.choice(diffs, size=n, replace=True)
        boot_means.append(float(np.mean(resample)))

    lower_p = (100.0 - ci) / 2.0
    upper_p = 100.0 - lower_p
    
    return {
        "mean_diff": round(float(np.mean(diffs)), 4),
        "ci_lower": round(float(np.percentile(boot_means, lower_p)), 4),
        "ci_upper": round(float(np.percentile(boot_means, upper_p)), 4),
    }


def run_test(a_scores: dict, b_scores: dict, ids: list) -> dict:
    a_vals = np.array([a_scores[i] for i in ids], dtype=np.float64)
    b_vals = np.array([b_scores[i] for i in ids], dtype=np.float64)
    n = len(ids)
    
    ci_res = compute_bootstrap_ci(a_vals, b_vals)

    try:
        res = wilcoxon(a_vals, b_vals)
        stat, p = float(res.statistic), float(res.pvalue)
        # Rank-biserial correlation effect size r_r
        total_rank_sum = n * (n + 1) / 2.0
        effect_size = float(round(1.0 - (2.0 * stat / total_rank_sum), 4)) if total_rank_sum > 0 else 0.0
    except ValueError as e:
        return {
            "n": n,
            "statistic": None,
            "p_value": None,
            "effect_size_rank_biserial": 0.0,
            "bootstrap_ci": ci_res,
            "note": str(e),
        }

    return {
        "n": n,
        "statistic": stat,
        "p_value": p,
        "significant_at_0.05": bool(p < 0.05),
        "effect_size_rank_biserial": effect_size,
        "bootstrap_ci": ci_res,
    }


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores = load_scores()
    present = [c for c in CONDITIONS if c in scores]
    if len(present) < 2:
        raise SystemExit("Need at least 2 conditions' results to compare.")

    f1_by_cond = {c: per_question_f1_by_id(scores, c) for c in present}
    categories = category_of(scores, present[0])
    common_ids = set.intersection(*[set(f1_by_cond[c].keys()) for c in present])

    results = {"overall": {}, "by_category": defaultdict(dict)}

    for a, b in itertools.combinations(present, 2):
        pair = f"{a}_vs_{b}"
        results["overall"][pair] = run_test(f1_by_cond[a], f1_by_cond[b], sorted(common_ids))

        by_cat = defaultdict(list)
        for qid in common_ids:
            by_cat[categories.get(qid, "unknown")].append(qid)
        for cat, ids in by_cat.items():
            results["by_category"][cat][pair] = run_test(f1_by_cond[a], f1_by_cond[b], ids)

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nStatistical Significance & Effect Size Summary ({OUT_PATH}):")
    for pair, r in results["overall"].items():
        sig = "significant (p<0.05)" if r.get("significant_at_0.05") else "not significant"
        eff = r.get("effect_size_rank_biserial", 0.0)
        ci = r.get("bootstrap_ci", {})
        print(f"  {pair}: p={r.get('p_value'):.4e} | Effect Size r_r={eff:+.4f} | 95% CI diff=[{ci.get('ci_lower')}, {ci.get('ci_upper')}] ({sig})")


if __name__ == "__main__":
    main()
