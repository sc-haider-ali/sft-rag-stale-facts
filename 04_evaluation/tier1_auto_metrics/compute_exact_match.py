#!/usr/bin/env python3
"""
compute_exact_match.py
Filters the 25 numerical anchors (is_numerical=True) from each condition's
results, extracts numeric literals from generated vs. reference answers,
and computes strict Exact Match after normalization. This is what detects
catastrophic forgetting of numbers under pure SFT (C2) vs RAG's ability to
just copy the number from context (C1/C3).

Usage: python3 compute_exact_match.py
Reads:  ../../03_experiments/{c0,c1,c2,c3}_*/results/c*_outputs.json
Writes: results/exact_match_scores.json
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {
    "C0": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "C1": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "C2": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "C3": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}
OUT_PATH = Path(__file__).resolve().parent / "results" / "exact_match_scores.json"


def normalize(text: str) -> str:
    """Case/whitespace normalization for non-numeric exact match fallback."""
    return re.sub(r"\s+", " ", text.strip().lower())


def numeric_literals(text: str) -> set[str]:
    """Standalone numbers with thousands separators stripped, e.g. '55,000' -> '55000'."""
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\d|\d", text)}


def is_exact_match(generated: str, reference: str) -> bool:
    """A numerical-anchor question is a match if every number in the reference
    appears in the generated answer (the generated answer may add surrounding
    prose; what matters is the number itself isn't wrong or missing)."""
    ref_nums = numeric_literals(reference)
    if not ref_nums:
        # no numbers in the reference at all — fall back to normalized string equality
        return normalize(generated) == normalize(reference)
    gen_nums = numeric_literals(generated)
    return ref_nums.issubset(gen_nums)


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    all_scores = {}

    for cond, path in CONDITIONS.items():
        if not path.exists():
            print(f"[skip] {cond}: {path} not found yet")
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        numeric_rows = [r for r in rows if r.get("is_numerical")]
        if not numeric_rows:
            print(f"[warn] {cond}: no rows flagged is_numerical=True — check your test set schema")
            continue

        per_question = []
        for r in numeric_rows:
            match = is_exact_match(r["generated_answer"], r["reference_answer"])
            per_question.append({"id": r["id"], "question": r["question"],
                                  "category": r.get("category", "unknown"), "match": match})

        em = sum(p["match"] for p in per_question) / len(per_question)
        all_scores[cond] = {"exact_match": round(em, 4), "n": len(per_question), "per_question": per_question}
        print(f"{cond}: EM = {em:.2%} over {len(per_question)} numerical anchors")

    OUT_PATH.write_text(json.dumps(all_scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
