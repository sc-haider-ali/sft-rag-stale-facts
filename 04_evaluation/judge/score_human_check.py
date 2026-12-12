"""Compare the blind human labels with the two judges.

judge3.py --summary writes human_check.csv (80 answers without judge labels, model or condition)
and human_check_key.csv. A person fills the label column and saves it as human_check_labeled.csv.

Run:  python3 04_evaluation/judge/score_human_check.py
Output (gitignored): 04_evaluation/runs/judge3/human_check_result.json
"""
import csv
import json
from pathlib import Path

J3 = Path(__file__).resolve().parents[1] / "runs" / "judge3"
POINTS = {"CORRECT": 100, "PARTIAL": 50, "WRONG": 0}
SHORT = {"yes": "CORRECT", "no": "WRONG", "partial": "PARTIAL"}      # the annotator typed yes / no / partial


def rows(name: str) -> list[dict]:
    with (J3 / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    key = {r["row"]: r for r in rows("human_check_key.csv")}
    data = []
    for r in rows("human_check_labeled.csv"):
        raw = next(v for k, v in r.items() if k.startswith("human_label")).strip()
        label = SHORT.get(raw.lower(), raw.upper())
        if label not in POINTS:
            raise SystemExit(f"row {r['row']}: no valid label ({raw!r})")
        data.append({"human": label, **key[r["row"]]})
    same = [d for d in data if d["oss"] == d["granite"]]
    diff = [d for d in data if d["oss"] != d["granite"]]
    hits = lambda rs, j: sum(d["human"] == d[j] for d in rs)  # noqa: E731
    bias = {j: round(sum(POINTS[d[j]] - POINTS[d["human"]] for d in diff) / len(diff), 1) for j in ("oss", "granite")}
    bias["mean"] = round((bias["oss"] + bias["granite"]) / 2, 1)
    # disagreements are over-sampled (50 of 80), so weight by how often the judges agree overall
    overall = json.loads((J3 / "agreement.json").read_text())["all"]
    w = overall["same_label"]
    weighted = {j: round(100 * (w * hits(same, j) / len(same) + (1 - w) * hits(diff, j) / len(diff)))
                for j in ("oss", "granite")}
    out = {"judges_agreed_rows": len(same), "human_matches_both": hits(same, "oss"),
           "judges_disagreed_rows": len(diff), "human_sides_with_oss": hits(diff, "oss"),
           "human_sides_with_granite": hits(diff, "granite"),
           "human_neither": len(diff) - hits(diff, "oss") - hits(diff, "granite"),
           "points_bias_on_disagreements_judge_minus_human": bias,
           "population_weighted_exact_agreement": weighted,
           "weights": f"judges agree on {100 * w:.1f}% of all {overall['n']:,} answers"}
    (J3 / "human_check_result.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
