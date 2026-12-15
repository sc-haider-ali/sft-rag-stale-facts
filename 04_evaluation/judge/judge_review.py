"""Judge answers in 04_evaluation/runs_review/ with the same two judges, prompt and scale as judge3.py.

Nothing in 04_evaluation/runs/ is written. Verdicts go to runs_review/judge3/<judge>/<tag>/<model>/<C>.jsonl. An answer that
is word for word the same as one that was already judged in runs/judge3 (same question and reference) keeps that verdict.
Run (the judge's server must be up):
  .venv/bin/python 04_evaluation/judge/judge_review.py --judge oss [--tags a,b]
  .venv/bin/python 04_evaluation/judge/judge_review.py --judge oss --retest      # RAG runs judged again, no reuse
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge3 as J  # noqa: E402

MAIN = J.RUNS
REVIEW = MAIN.parent / "runs_review"


def old_verdicts(judge):
    ph, out = J.prompt_hash3(judge), {}
    for f in sorted((MAIN / "judge3" / judge).glob("*/*/C*.jsonl")):
        for r in J.read(f):
            if r.get("label") and r.get("prompt_hash") == ph:
                out.setdefault(r["answer_hash"], r)
    return out


def seed_cache(judge, tag, model, cond, test, old):
    """Write the known verdicts first, so that judge_run only asks for the new answers."""
    path = J.OUT3 / judge / tag / model / f"{cond}.jsonl"
    if path.exists():
        return
    rows = []
    for r in J.read(J.run_dir(tag, model) / f"{cond}.jsonl"):
        t = test[r["id"]]
        ref = t["gold_answer"] + (f"\n{J.REFERENCE_NOTES[t['id']]}" if t["id"] in J.REFERENCE_NOTES else "")
        v = old.get(J.answer_hash(t["question"], ref, r["answer"]))
        if v:
            rows.append({**v, "id": r["id"], "run_tag": tag, "model": model, "condition": cond, "reused_from": v["run_tag"]})
    if rows:
        J.write(path, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, choices=sorted(J.JUDGES))
    ap.add_argument("--tags", default="")
    ap.add_argument("--retest", action="store_true")
    a = ap.parse_args()
    test = {t["id"]: t for t in J.read(J.TEST_SET)}
    if a.retest:
        J.OUT3 = REVIEW / "judge3_retest"
        for m in J.MODELS_ORDER:
            J.judge_run(a.judge, "main", m, ["C1"], test)
        return
    old = old_verdicts(a.judge)
    J.RUNS, J.OUT3 = REVIEW, REVIEW / "judge3"
    J.NOT_RUN_DIRS |= {"inputs", "index_norobots", "year_swap", "judge3_retest", "raft_data"}
    want = {t for t in a.tags.split(",") if t}
    for tag, m, conds in J.all_runs():
        if tag == "main" or (want and tag not in want):
            continue
        for c in conds:
            seed_cache(a.judge, tag, m, c, test, old)
        J.judge_run(a.judge, tag, m, conds, test)


if __name__ == "__main__":
    main()
