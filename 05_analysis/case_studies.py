#!/usr/bin/env python3
"""
case_studies.py
Selects 3-5 questions where the four conditions' answers diverge the most
(measured by pairwise BERTScore F1 spread), formatted as a comparison table
for Section VI. Divergent cases are far more interesting for qualitative
discussion than cases where everyone agrees.

Tested in-sandbox with synthetic data — aggregation/sorting logic verified.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BERT_PATH = ROOT / "04_evaluation" / "tier1_auto_metrics" / "results" / "bertscore_scores.json"
RESULTS = {
    "C0": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "C1": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "C2": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "C3": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}
OUT_PATH = Path(__file__).resolve().parent / "figures" / "case_studies.md"
TOP_N = 5


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bert = load(BERT_PATH)
    if not bert:
        raise SystemExit(f"{BERT_PATH} not found — run compute_bertscore.py first.")

    answers = {cond: {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
               for cond, path in RESULTS.items() if path.exists()}
    present = list(answers.keys())
    if len(present) < 2:
        raise SystemExit("Need at least 2 conditions' outputs to compare.")

    f1_by_id = {cond: {q["id"]: q["f1"] for q in bert[cond]["per_question"]} for cond in present if cond in bert}
    common_ids = set.intersection(*[set(d.keys()) for d in f1_by_id.values()])

    spread = [(qid, max(f1_by_id[c][qid] for c in present) - min(f1_by_id[c][qid] for c in present))
              for qid in common_ids]
    spread.sort(key=lambda x: x[1], reverse=True)
    top_ids = [qid for qid, _ in spread[:TOP_N]]

    lines = ["# Case Studies — Maximally Divergent Answers\n"]
    for qid in top_ids:
        q = answers[present[0]][qid]["question"]
        ref = answers[present[0]][qid]["reference_answer"]
        lines.append(f"## Q{qid}: {q}\n")
        lines.append(f"**Reference:** {ref}\n")
        lines.append("| Condition | Answer | BERTScore F1 |")
        lines.append("|---|---|---|")
        for cond in present:
            ans = answers[cond][qid]["generated_answer"].replace("\n", " ")
            f1 = f1_by_id.get(cond, {}).get(qid, "n/a")
            lines.append(f"| {cond} | {ans} | {f1} |")
        lines.append("")

    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(top_ids)} cases)")


if __name__ == "__main__":
    main()
