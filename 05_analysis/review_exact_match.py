"""Evidence card gains without a judge: is the right number in the answer? (docs/deviations.md, entry 36a)

Question sets come from the questions and references only (see the entry). The main version ignores the appended quote.
Run:  .venv/bin/python 05_analysis/review_exact_match.py   -> 05_analysis/review_exact_match.json
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

from paper_numbers import EVIDENCE_SEEDS, MODELS, ROOT, SEEDS, TEST, run_rows

sys.path[:0] = [str(ROOT / "03_experiments"), str(ROOT / "04_evaluation")]
from review_strip_quotes import strip  # noqa: E402
from stale_probe import nums  # noqa: E402

REVIEW = ROOT / "04_evaluation/runs_review"
KEY = json.load(open(REVIEW / "inputs/exact_match_key.json"))["items"]
WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), map(str, range(1, 13))))
year = lambda n: bool(re.fullmatch(r"(19[5-9]\d|20\d\d)", n))  # noqa: E731
B = 20_000


def got(answer):
    return nums(answer) | {WORDS[w] for w in re.findall(r"[a-z]+", answer.lower()) if w in WORDS}


def sets():
    """{name: {id: function(answer) -> hit}} built without model answers."""
    out = {"asked value": {}, "one number": {}, "any number": {}}
    for i, k in KEY.items():
        def hit(a, k=k):
            have, low = got(a), a.lower()
            return any(set(alt) <= have and all(k.get("months", {}).get(n, "") in low for n in alt) for alt in k["accepted"])
        out["asked value"][i] = hit
    for i, t in TEST.items():
        if t["kind"] != "answerable":
            continue
        ref = {n for n in nums(t["gold_answer"]) if not year(n)}
        if len(ref) == 1:
            out["one number"][i] = lambda a, ref=ref: ref <= got(a)
        new = ref - nums(t["question"])
        if new:
            out["any number"][i] = lambda a, new=new: bool(new & got(a))
    return out


def test(d, rng):
    d = np.array(d, float)
    bs = np.concatenate([d[rng.integers(0, len(d), (2000, len(d)))].mean(1) for _ in range(B // 2000)])
    return {"diff": round(float(d.mean()), 1), "lo": round(float(np.percentile(bs, 2.5)), 1), "hi": round(float(np.percentile(bs, 97.5)), 1)}


def main(evid=EVIDENCE_SEEDS, out_name="review_exact_match.json", extra_root=None):
    rng, S = np.random.default_rng(2036), sets()
    out = {"n": {k: len(v) for k, v in S.items()}, "answer_words_median": {}, "results": {}}
    for m in MODELS:
        def rows(tag, c):
            if extra_root and (extra_root / tag / m / f"{c}.jsonl").exists():
                return [json.loads(x) for x in open(extra_root / tag / m / f"{c}.jsonl")]
            return run_rows(tag, m, c)
        systems = {"Base": (["main"], "C0"), "RAG": (["main"], "C1"), "FT+RAG short": (SEEDS, "C3"), "FT+RAG evidence": (evid[m], "C3")}
        ans = {s: [{r["id"]: r["answer"] for r in rows(t, c)} for t in tags] for s, (tags, c) in systems.items()}
        out["answer_words_median"][m] = {
            s: {"with quote": st.median(len(a.split()) for x in xs for i, a in x.items() if TEST[i]["kind"] == "answerable"),
                "without quote": st.median(len(strip(a).split()) for x in xs for i, a in x.items() if TEST[i]["kind"] == "answerable")}
            for s, xs in ans.items()}
        for name, items in S.items():
            for version in ["without quote", "with quote", "without quote, no other number"]:
                def value(i, a):
                    a = a if version == "with quote" else strip(a)
                    ok = items[i](a)
                    if version.endswith("no other number"):
                        t = TEST[i]
                        ok = ok and not {n for n in nums(a) if not year(n)} - nums(t["gold_answer"]) - nums(t["question"])
                    return 100.0 * ok
                v = {s: {i: st.fmean(value(i, x[i]) for x in xs) for i in items} for s, xs in ans.items()}
                e = {"score": {s: round(st.fmean(x.values()), 1) for s, x in v.items()}}
                for a, b in [("FT+RAG evidence", "RAG"), ("FT+RAG short", "RAG"), ("FT+RAG evidence", "FT+RAG short")]:
                    e[f"{a} - {b}"] = test([v[a][i] - v[b][i] for i in items], rng)
                out["results"].setdefault(name, {}).setdefault(version, {})[m] = e
    (Path(__file__).parent / out_name).write_text(json.dumps(out, indent=1) + "\n")
    print(out["n"], json.dumps(out["answer_words_median"]))
    for name, x in out["results"].items():
        for version, y in x.items():
            print(f"\n{name} (n={out['n'][name]}), {version}")
            for m, e in y.items():
                print(f"  {m:7}", e["score"], " | ".join(f"{k}: {v['diff']:+} [{v['lo']}, {v['hi']}]" for k, v in e.items() if k != "score"))


if __name__ == "__main__":
    main()
