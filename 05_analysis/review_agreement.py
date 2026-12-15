"""Agreement between the second annotator's sheet and the existing answerability labels (docs/deviations.md, entry 42).

Run:  .venv/bin/python 05_analysis/review_agreement.py [sheet.xlsx] [key.csv]
Prints the agreement and Cohen's kappa with bootstrap intervals and writes agreement_result.json and disagreements.csv
next to the sheet. Stops if labels are missing, unless --partial is given. It never fills in a label.
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parents[1] / "06_paper/review_fixes/major/annotation"
CHOICES = {"answerable", "not published", "opinion"}


def kappa(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def report(pairs):
    rng = random.Random(42)
    bs = sorted(kappa(rng.choices(pairs, k=len(pairs))) for _ in range(4000))
    return {"n": len(pairs), "agreement_percent": round(100 * sum(a == b for a, b in pairs) / len(pairs), 1),
            "kappa": round(kappa(pairs), 3), "kappa_95": [round(bs[100], 3), round(bs[3899], 3)],
            "table (first label, second label)": {f"{a} / {b}": n for (a, b), n in sorted(Counter(pairs).items())}}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sheet = Path(args[0]) if args else HERE / "annotation_sheet.xlsx"
    key = {int(r["row"]): r for r in csv.DictReader(open(args[1] if len(args) > 1 else HERE / "KEY_do_not_open.csv", encoding="utf-8"))}
    got, bad, text = {}, [], {}
    for row in load_workbook(sheet, data_only=True)["Questions"].iter_rows(min_row=2, max_col=5, values_only=True):
        if row[0] is None:
            continue
        n, lab = int(row[0]), str(row[2] or "").strip().lower()
        text[n] = row
        if lab in CHOICES:
            got[n] = lab
        else:
            bad.append((n, row[2]))
    if bad and "--partial" not in sys.argv:
        raise SystemExit(f"{len(bad)} of {len(key)} rows have no valid label, for example {bad[:5]}. Fill them in (or use --partial).")
    two = [(key[n]["label_2"], "answerable" if v == "answerable" else "not answerable") for n, v in got.items()]
    three = [(key[n]["label_3"], v) for n, v in got.items() if key[n]["label_3"]]
    res = {"answerable or not (main)": report(two), "three kinds, where the first label has a kind": report(three)}
    (sheet.parent / "agreement_result.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(sheet.parent / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "id", "question", "first label", "second label", "where", "comment"])
        for n, v in sorted(got.items()):
            if key[n]["label_2"] != ("answerable" if v == "answerable" else "not answerable"):
                w.writerow([n, key[n]["id"], text[n][1], key[n]["label_3"] or key[n]["label_2"], v, text[n][3], text[n][4]])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
