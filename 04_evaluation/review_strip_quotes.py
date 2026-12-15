"""Evidence card answers without the appended quote (docs/deviations.md, entry 36b).

Cuts from 'The PIEAS website says: "' (also 'the' or no article) to the end and keeps everything else as it is.
Two versions, same format as runs/, in 04_evaluation/runs_review/:
  strip_<tag>    an answer that is only a quoted line keeps the text of the line, because there the quote is the answer
  stripall_<tag> such an answer becomes empty (lower bound)
Also writes a sheet for a check by eye.
Run:  .venv/bin/python 04_evaluation/review_strip_quotes.py [model tag ...]   (default: all evidence card runs)
"""
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS, REVIEW = ROOT / "04_evaluation/runs", ROOT / "04_evaluation/runs_review"
QUOTE = re.compile(r',?\s*(?:\bthe )?\b(?:PIEAS )?website says: "(.*)\Z', re.S | re.I)
LONG = {"llama": ["long_e3_s1", "long_e3_s2", "long_e3_s3"], "phi4": ["long_e3_s1"], "gemma4": ["long_e3_s1"]}


def strip(answer: str, keep_lone_quote: bool = True) -> str:
    m = QUOTE.search(answer)
    if not m:
        return answer.strip()
    rest = answer[:m.start()].strip()
    return rest if rest or not keep_lone_quote else m.group(1).strip().rstrip('"').strip()


def read(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def main(root: Path, runs: dict) -> None:
    rng, sheet = random.Random(36), []
    for m, tags in runs.items():
        for tag in tags:
            for c in ["C2", "C3"]:
                rows = read(root / tag / m / f"{c}.jsonl")
                for name, keep in [("strip", True), ("stripall", False)]:
                    out = REVIEW / f"{name}_{tag}" / m / f"{c}.jsonl"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    new = [{**r, "answer": strip(r["answer"], keep), "answer_full": r["answer"]} for r in rows]
                    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new), encoding="utf-8")
                cut = [r for r in new if r["answer"] != r["answer_full"].strip()]
                left = [r for r in new if re.search(r"website says", r["answer"], re.I)]
                print(f"{tag}/{m}/{c}: {len(new)} answers, quote cut in {len(cut)}, empty afterwards "
                      f"{sum(not r['answer'] for r in cut)}, 'website says' still there {len(left)}")
                for r in left[:3]:
                    print("    left:", r["answer"][:200])
                sheet += [(f"{tag}/{m}/{c}", r["id"], r["answer_full"], r["answer"]) for r in rng.sample(cut, min(12, len(cut)))]
    with open(REVIEW / ("strip_check_sheet.txt" if root == RUNS else "strip_check_sheet_new_seeds.txt"), "w", encoding="utf-8") as f:
        for run, i, full, kept in sheet:
            f.write(f"{run} {i}\n  FULL: {full}\n  KEPT: {kept}\n\n")


if __name__ == "__main__":
    new_seeds = sys.argv[1:2] == ["--review"]        # runs made for the review (extra seeds) live in runs_review/
    args = sys.argv[2:] if new_seeds else sys.argv[1:]
    main(REVIEW if new_seeds else RUNS, {args[0]: args[1:]} if args else LONG)
