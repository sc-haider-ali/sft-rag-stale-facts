"""M7 step 5, corpus side (test-blind): how many table numbers made it into a training pair?

For every number in 02_dataset/tables/rows.jsonl (ignoring one-digit numbers, which are
mostly serial numbers; "07" is the number 7), count it covered if some accepted pair from the
same document has it. Coverage counts facts, not pairs: one surviving version is enough.
"Has it" is reported two ways: in the ANSWER (strict), and in the pair's question or answer
(the plan's wording, "appear in at least one accepted pair": a batch name such as "MS 2021-23"
or a course code is learned through the question, while its date is the answer). The strict
count was the first one computed (0.755 on value cells, 2026-12-04); the pair count was added
after seeing it, so both are always reported.
Two counts are reported: all numbers, and numbers in VALUE cells only (every column except the
first, label column: "G-10" in a route name or "Sessional Exam 1" is a name, not a fact).
Target (plan R12): about 90%, judged on value cells (decided 2026-12-04, reported with both
numbers). If it is lower, fix synthesis for ALL tables and re-run.
Never change the training set because of the test-side number (that is leak_audit.py's job,
after the lock).

Run: .venv/bin/python 01_data_collection/coverage_report.py [--tag full]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

# Same number pattern as read_tables.py: "30,2017" (a date with a missing space) is two
# numbers, "103,000" is one.
NUM_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|(?<![\d.])\d+(?:\.\d+)?")


def norm(n: str) -> str:
    n = n.replace(",", "")
    if "." in n:
        whole, frac = n.split(".", 1)
        frac = frac.rstrip("0")
        return (whole.lstrip("0") or "0") + ("." + frac if frac else "")
    return n.lstrip("0") or "0"


def nums(s: str, min_digits: int = 2) -> set[str]:
    out = set()
    for n in NUM_RE.findall(s or ""):
        v = norm(n)
        if len(v.replace(".", "")) >= min_digits:
            out.add(v)
    return out


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    args = ap.parse_args()
    rows = read_jsonl(P.TABLE_ROWS)
    files = [P.PROCESSED_DIR / "train_preaudit.jsonl", P.PROCESSED_DIR / "val_preaudit.jsonl"]
    if all(f.exists() for f in files):
        pairs = [p for f in files for p in read_jsonl(f)]
        source = "train_preaudit + val_preaudit"
    else:
        pairs = read_jsonl(P.SYNTH_DIR / args.tag / "verified.jsonl")
        source = f"synth/{args.tag}/verified.jsonl"
    answers, in_pair = defaultdict(set), defaultdict(set)
    for p in pairs:
        a = nums(p["answer"], 1)          # match "7" in an answer against "07" in a cell
        answers[p["doc_id"]] |= a
        in_pair[p["doc_id"]] |= a | nums(p["question"], 1)
    c = Counter()
    by_kind = defaultdict(Counter)
    for r in rows:
        for i, cell in enumerate(r["cells"]):
            for n in nums(cell):
                hit_a, hit_p = n in answers[r["doc_id"]], n in in_pair[r["doc_id"]]
                scopes = ("all", "value") if i > 0 else ("all",)
                for s in scopes:
                    c[s] += 1
                    c[s + "_answer"] += hit_a
                    c[s + "_pair"] += hit_p
                if i > 0:
                    k = by_kind[r["source_kind"]]
                    k["total"] += 1
                    k["answer"] += hit_a
                    k["pair"] += hit_p

    def block(s):
        t = c[s]
        return {"total": t, "in_answer": round(c[s + "_answer"] / t, 3) if t else 0.0,
                "in_pair": round(c[s + "_pair"] / t, 3) if t else 0.0}
    report = {"pairs_from": source, "all_numbers": block("all"), "value_cell_numbers": block("value"),
              "target": "about 0.90 on value cells",
              "value_cells_by_source": {k: {"total": v["total"], "in_answer": round(v["answer"] / v["total"], 3),
                                            "in_pair": round(v["pair"] / v["total"], 3)}
                                        for k, v in by_kind.items()}}
    (P.STATS_DIR / "coverage_corpus.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
