"""run_test.py with its output in 04_evaluation/runs_review/ and, if wanted, another passage file.

  --adapter X --out-tag T --conditions C2,C3     as in run_test.py
  --retrieval FILE      top five passages per question (default: the file of the main runs)
  --copy-from TAG       a question whose passages equal those of the main file keeps the answer of runs/<TAG> (same prompt,
                        greedy decoding); only the other questions are generated. Not for C2.
Run:  .venv/bin/python 03_experiments/run_test_review.py --model llama --adapter v2_e3_s1 --out-tag x --conditions C3
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_test as R  # noqa: E402

MAIN = R.RUNS
REVIEW = MAIN.parent / "runs_review"

ap = argparse.ArgumentParser()
ap.add_argument("--retrieval", type=Path, default=MAIN / "retrieval.jsonl")
ap.add_argument("--copy-from", default="")
own, rest = ap.parse_known_args()
assert "--out-tag" in rest
model = rest[rest.index("--model") + 1]
R.RETRIEVAL = own.retrieval.resolve()
R.RUNS = REVIEW
hits = {r["id"]: r["hits"] for r in R.read_jsonl(R.RETRIEVAL)}
assert all(r["test_sha256"] == R.sha256_file(R.TEST_SET) for r in R.read_jsonl(R.RETRIEVAL))

if own.copy_from:
    old_hits = {r["id"]: r["hits"] for r in R.read_jsonl(MAIN / "retrieval.jsonl")}
    same = {i for i in hits if [h["text"] for h in hits[i]] == [h["text"] for h in old_hits[i]]}
    generate_all = R.run_condition

    def run_condition(m, tok, name, items, h, out_dir):
        assert R.CONDITIONS[name][1], "--copy-from is for conditions with passages"
        src = (MAIN if own.copy_from == "main" else MAIN / own.copy_from) / model / f"{name}.jsonl"
        old = {r["id"]: r for r in R.read_jsonl(src)}
        todo = [it for it in items if it["id"] not in same]
        generate_all(m, tok, name, todo, h, out_dir)
        new = {r["id"]: r for r in R.read_jsonl(out_dir / f"{name}.jsonl")}
        rows = [new.get(it["id"]) or {**old[it["id"]], "copied_from": str(src.relative_to(R.ROOT))} for it in items]
        R.write_jsonl(out_dir / f"{name}.jsonl", rows)
        print(f"  {name}: {len(new)} generated, {len(rows) - len(new)} copied", flush=True)
        return {**R.summarize(rows, None), "generated": len(new)}
    R.run_condition = run_condition

sys.argv = [sys.argv[0], *rest]
R.main()
