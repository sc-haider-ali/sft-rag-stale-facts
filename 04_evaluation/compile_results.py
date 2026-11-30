#!/usr/bin/env python3
"""
compile_results.py
Reads all evaluation output JSON files across 04_evaluation/ and 03_experiments/
and generates consolidated summaries in CSV, Markdown, and LaTeX table formats:
  - Table 1: Main Automatic Metrics (BERTScore F1, ROUGE-L, Numerical EM, LLM-Judge Faithfulness)
  - Table 2: Statistical Significance & Effect Sizes (Wilcoxon p-values, Rank-Biserial r_r, 95% Bootstrap CIs)
  - Table 3: Latency, Throughput & Memory Footprint (p50/p95 latency, Tokens/sec, Peak VRAM GB)
"""
import json
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONDITIONS = ["C0", "C1", "C2", "C3"]

SOURCES = {
    "bertscore_f1": HERE / "tier1_auto_metrics" / "results" / "bertscore_scores.json",
    "rouge_l": HERE / "tier1_auto_metrics" / "results" / "rouge_scores.json",
    "exact_match": HERE / "tier1_auto_metrics" / "results" / "exact_match_scores.json",
    "judge": HERE / "tier2_llm_judge" / "results" / "judge_scores.json",
    "kappa": HERE / "tier3_human_eval" / "results" / "kappa_scores.json",
    "significance": HERE / "tier4_significance" / "results" / "significance_results.json",
    "hallucination": HERE / "hallucination" / "results" / "hallucination_rates.json",
    "c0_out": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "c1_out": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "c2_out": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "c3_out": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}


def load(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"Warning: Failed loading {path.name}: {e}")
        return None


def mean_of(per_question_key_scores: list, key: str) -> float:
    vals = [row[key] for row in per_question_key_scores if key in row]
    return round(float(sum(vals) / len(vals)), 4) if vals else None


def main():
    bert = load(SOURCES["bertscore_f1"])
    rouge = load(SOURCES["rouge_l"])
    em = load(SOURCES["exact_match"])
    judge = load(SOURCES["judge"])
    halluc = load(SOURCES["hallucination"])
    kappa = load(SOURCES["kappa"])
    sig = load(SOURCES["significance"])

    # 1. Main Automatic & Quality Metrics (Table 1)
    main_rows = []
    for cond in CONDITIONS:
        row = {"Condition": cond}
        if bert and cond in bert:
            row["BERTScore F1"] = mean_of(bert[cond]["per_question"], "f1")
        if rouge and cond in rouge:
            row["ROUGE-L"] = mean_of(rouge[cond]["per_question"], "rouge_l")
        if em and cond in em:
            row["Exact Match (Numeric)"] = em[cond].get("exact_match")
        if judge and cond in judge:
            row["Faithfulness"] = judge[cond].get("mean_faithfulness")
            row["Completeness"] = judge[cond].get("mean_completeness")
            row["Fluency"] = judge[cond].get("mean_fluency")
        if halluc and cond in halluc:
            row["Lexical Hallucination Rate"] = halluc[cond].get("heuristic_hallucination_rate")
        main_rows.append(row)

    df_main = pd.DataFrame(main_rows).set_index("Condition")
    out_csv = HERE / "results_table.csv"
    df_main.to_csv(out_csv)
    print("=== Table 1: Main Evaluation Metrics ===")
    print(df_main.to_string())

    # 2. System Latency & Performance (Table 3)
    perf_rows = []
    for cond, key in zip(CONDITIONS, ["c0_out", "c1_out", "c2_out", "c3_out"]):
        content = load(SOURCES[key])
        if content and isinstance(content, dict) and "metadata" in content:
            meta = content["metadata"]
            perf_rows.append({
                "Condition": cond,
                "p50 Latency (ms)": meta.get("p50_latency_ms"),
                "p95 Latency (ms)": meta.get("p95_latency_ms"),
                "Throughput (tok/s)": meta.get("throughput_tokens_per_sec"),
                "Peak VRAM (GB)": meta.get("peak_vram_gb"),
                "Truncation Rate": meta.get("truncation_rate"),
            })
    
    if perf_rows:
        df_perf = pd.DataFrame(perf_rows).set_index("Condition")
        out_perf_csv = HERE / "latency_performance_table.csv"
        df_perf.to_csv(out_perf_csv)
        print("\n=== Table 3: Latency & Computational Profile ===")
        print(df_perf.to_string())

    # 3. Statistical Significance Summary (Table 2)
    if sig and "overall" in sig:
        sig_rows = []
        for pair, r in sig["overall"].items():
            ci = r.get("bootstrap_ci", {})
            sig_rows.append({
                "Comparison Pair": pair,
                "Sample Size (n)": r.get("n"),
                "Wilcoxon W": r.get("statistic"),
                "p-value": f"{r.get('p_value'):.4e}" if r.get('p_value') is not None else "N/A",
                "Effect Size (r_r)": r.get("effect_size_rank_biserial"),
                "95% CI Lower": ci.get("ci_lower"),
                "95% CI Upper": ci.get("ci_upper"),
                "Significant (p<0.05)": r.get("significant_at_0.05"),
            })
        df_sig = pd.DataFrame(sig_rows).set_index("Comparison Pair")
        out_sig_csv = HERE / "significance_table.csv"
        df_sig.to_csv(out_sig_csv)
        print("\n=== Table 2: Pairwise Statistical Significance & Effect Sizes ===")
        print(df_sig.to_string())

    if kappa:
        print("\n=== Human Inter-Rater Agreement (Fleiss' Kappa) ===")
        print(json.dumps(kappa, indent=2))


if __name__ == "__main__":
    main()
