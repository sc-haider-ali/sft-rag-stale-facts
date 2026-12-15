"""Judged scores of the review runs: quote removed, files of the disallowed folder removed, more Gemma seeds, RAFT style run.

docs/deviations.md, entries 36b, 37, 40 and 41. Same score, same paired bootstrap as multiple_comparisons.py.
Run:  .venv/bin/python 05_analysis/review_judged.py   -> 05_analysis/review_judged.json   (parts that are not ready are skipped)
"""
import json
import statistics as st
from pathlib import Path

import numpy as np

from multiple_comparisons import test
from negative_cards import NEG
from paper_numbers import EVIDENCE_SEEDS, MODELS, RUNS, SEEDS, TEST, item_scores, read, says_idk

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "04_evaluation/runs_review"
J = ["mean", "oss", "granite"]


def rev(tag, m, c, judge="mean", folder="judge3"):
    if judge != "mean":
        p = REVIEW / folder / judge / tag / m / f"{c}.jsonl"
        return {r["id"]: r["points"] for r in read(p) if r.get("points") is not None} if p.exists() else None
    a, b = rev(tag, m, c, "oss", folder), rev(tag, m, c, "granite", folder)
    return {i: (a[i] + b[i]) / 2 for i in a if i in b} if a and b else None


def avg(ds):
    if not ds or any(d is None for d in ds):
        return None
    return {i: st.fmean(d[i] for d in ds) for i in ds[0] if all(i in d for d in ds)}


def mean(d, kind):
    return round(st.fmean(v for i, v in d.items() if TEST[i]["kind"] == kind), 1)


def diff(a, b, kind, rng):
    return test([a[i] - b[i] for i in a if i in b and TEST[i]["kind"] == kind], rng)


def literal(rows):
    return {k: round(100 * st.fmean(says_idk(r["answer"]) for r in rows if TEST[r["id"]]["kind"] == k), 1) for k in ["no_answer", "answerable"]}


def compare(systems, pairs, rng):
    """systems {name: scores or None}; pairs [(a, b)]: scores and differences on both kinds of question."""
    s = {k: v for k, v in systems.items() if v}
    return {"score": {k: {kind: mean(v, kind) for kind in ["answerable", "no_answer"]} for k, v in s.items()},
            "diff": {f"{a} - {b}": {kind: diff(s[a], s[b], kind, rng) for kind in ["answerable", "no_answer"]}
                     for a, b in pairs if a in s and b in s}}


def strip_part(judge, m, rng):
    ev = EVIDENCE_SEEDS[m]
    sys_ = {"RAG": item_scores("main", m, "C1", judge), "short": avg([item_scores(t, m, "C3", judge) for t in SEEDS]),
            "evidence": avg([item_scores(t, m, "C3", judge) for t in ev]),
            "evidence, quote cut": avg([rev("strip_" + t, m, "C3", judge) for t in ev]),
            "evidence, quote cut, empty if only a quote": avg([rev("stripall_" + t, m, "C3", judge) for t in ev]),
            "FT evidence": avg([item_scores(t, m, "C2", judge) for t in ev]),
            "FT evidence, quote cut": avg([rev("strip_" + t, m, "C2", judge) for t in ev])}
    b = "evidence, quote cut"
    return compare(sys_, [("evidence", "RAG"), (b, "RAG"), (b + ", empty if only a quote", "RAG"), (b, "short"), (b, "evidence"),
                          ("evidence", "short"), ("FT evidence, quote cut", "RAG"), ("FT evidence, quote cut", "FT evidence")], rng)


def norobots_part(judge, m, rng):
    ev = EVIDENCE_SEEDS[m]
    nr = lambda t: "nr_" + t  # noqa: E731
    sys_ = {"RAG, all files": item_scores("main", m, "C1", judge), "RAG": rev("nr_main", m, "C1", judge),
            "short, all files": avg([item_scores(t, m, "C3", judge) for t in SEEDS]), "short": avg([rev(nr(t), m, "C3", judge) for t in SEEDS]),
            "short seed 1, all files": item_scores("main", m, "C3", judge), "short seed 1": rev("nr_main", m, "C3", judge),
            "evidence, all files": avg([item_scores(t, m, "C3", judge) for t in ev]), "evidence": avg([rev(nr(t), m, "C3", judge) for t in ev]),
            "evidence seed 1, all files": item_scores("long_e3_s1", m, "C3", judge), "evidence seed 1": rev("nr_long_e3_s1", m, "C3", judge),
            "negative, all files": avg([item_scores(t, m, "C3", judge) for t in NEG[m]]), "negative": avg([rev(nr(t), m, "C3", judge) for t in NEG[m]]),
            "FT short seed 1, all files": item_scores("main", m, "C2", judge), "FT short retrained": rev("nrshort_e3_s1", m, "C2", judge),
            "short retrained": rev("nrshort_e3_s1", m, "C3", judge), "FT evidence retrained": rev("nrlong_e3_s1", m, "C2", judge),
            "evidence retrained": rev("nrlong_e3_s1", m, "C3", judge)}
    return compare(sys_, [("RAG", "RAG, all files"), ("short, all files", "RAG, all files"), ("short", "RAG"), ("short seed 1", "RAG"),
                          ("evidence, all files", "RAG, all files"), ("evidence", "RAG"), ("evidence seed 1", "RAG"),
                          ("evidence seed 1, all files", "RAG, all files"), ("negative, all files", "RAG, all files"),
                          ("FT short seed 1, all files", "RAG, all files"), ("FT short retrained", "RAG"),
                          ("FT short retrained", "FT short seed 1, all files"), ("short retrained", "RAG"),
                          ("short seed 1, all files", "RAG, all files"),
                          ("short retrained", "short seed 1, all files"), ("FT evidence retrained", "RAG"), ("evidence retrained", "RAG"),
                          ("evidence retrained", "evidence seed 1, all files"), ("evidence retrained", "short retrained"),
                          # moved to the end on Dec 15, 18:20, when these runs landed, so that no interval reported before moves
                          ("negative", "RAG"), ("negative", "short")], rng)


def gemma_part(judge, rng):
    m, RAG = "gemma4", item_scores("main", "gemma4", "C1", judge)
    seeds = {1: {c: item_scores("long_e3_s1", m, c, judge) for c in ["C2", "C3"]}}
    for s in (2, 3):
        x = {c: rev(f"long_e3_s{s}", m, c, judge) for c in ["C2", "C3"]}
        ans = REVIEW / f"long_e3_s{s}" / m / "C3.jsonl"
        if x["C3"] and sum(len(r["answer"].strip()) > 1 for r in read(ans)) > 160:      # not a diverged run
            seeds[s] = x
    cut = {s: rev(f"strip_long_e3_s{s}", m, "C3", judge) for s in seeds}
    sys_ = {"RAG": RAG, "short": avg([item_scores(t, m, "C3", judge) for t in SEEDS]),
            "evidence, quote cut": avg(list(cut.values())), "evidence": avg([x["C3"] for x in seeds.values()]), "FT evidence": avg([x["C2"] for x in seeds.values()]),
            **{f"evidence seed {s}": x["C3"] for s, x in seeds.items()}}
    return {"seeds": list(seeds), **compare(sys_, [("evidence", "RAG"), ("evidence", "short"), ("FT evidence", "RAG"), ("evidence, quote cut", "RAG"), ("evidence, quote cut", "short"),
                                                   *[(f"evidence seed {s}", "RAG") for s in seeds]], rng)}


def raft_part(judge, rng):
    m, out = "llama", {}
    for tag in ["raft", "raftgold"]:
        sys_ = {"RAG": item_scores("main", m, "C1", judge), "base": item_scores("main", m, "C0", judge),
                "short": avg([item_scores(t, m, "C3", judge) for t in SEEDS]), "short seed 1": item_scores("main", m, "C3", judge),
                "evidence": avg([item_scores(t, m, "C3", judge) for t in EVIDENCE_SEEDS[m]]),
                "negative": avg([item_scores(t, m, "C3", judge) for t in NEG[m]]), "negative seed 1": item_scores("neg_e3_s1", m, "C3", judge),
                tag: rev(f"{tag}_e3_s1", m, "C3", judge), "FT " + tag: rev(f"{tag}_e3_s1", m, "C2", judge),
                "evidence seed 1": item_scores("long_e3_s1", m, "C3", judge), "FT short seed 1": item_scores("main", m, "C2", judge)}
        # the last two pairs were added on Dec 15, 11:25, before the RAFT run was tested (same seed as the RAFT run; descriptive)
        out[tag] = compare(sys_, [(tag, x) for x in ["RAG", "short", "short seed 1", "evidence", "negative", "negative seed 1"]] + [("FT " + tag, "RAG")]
                           + [(tag, "evidence seed 1"), ("FT " + tag, "FT short seed 1")], rng)
    return out


def main():
    out, n = {}, iter(range(2040, 2999))
    rng = lambda: np.random.default_rng(next(n))  # noqa: E731       one stream per part, so a new run in one part moves no other interval
    for judge in J:
        out[judge] = {"quote cut": {m: strip_part(judge, m, rng()) for m in MODELS},
                      "without disallowed files": {m: norobots_part(judge, m, rng()) for m in MODELS},
                      "gemma evidence seeds": gemma_part(judge, rng()), "passages in training": raft_part(judge, rng())}
        rt = {}
        for m in MODELS:
            a, b = item_scores("main", m, "C1", judge), rev("main", m, "C1", judge, "judge3_retest")
            if b:
                both = [i for i in a if i in b and TEST[i]["kind"] != "guardrail"]
                rt[m] = {"same score": round(100 * st.fmean(a[i] == b[i] for i in both), 1), **{k: {"first": mean(a, k), "second": mean(b, k)} for k in ["answerable", "no_answer"]}}
        out[judge]["judged twice (RAG)"] = rt
    words = {}
    for p in sorted(REVIEW.glob("*/*/C[123].jsonl")):
        tag, m = p.parts[-3], p.parts[-2]
        if tag.startswith(("strip", "judge3")):
            continue
        words[f"{tag}/{m}/{p.stem}"] = literal(read(p))
    out["writes I don't know (%)"] = words
    (Path(__file__).parent / "review_judged.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def show(out):
    f = lambda d: f"{d['diff']:+.1f} [{d['lo']}, {d['hi']}]{'*' if d['lo'] > 0 or d['hi'] < 0 else ''}"  # noqa: E731
    for judge in J:
        for part, x in out[judge].items():
            print(f"\n=== {judge}: {part}")
            for m, e in (x.items() if "score" not in x else [("gemma4", x)]):
                if "score" not in e:
                    print("  ", m, e)
                    continue
                print("  ", m, " ".join(f"{k}={v['answerable']}/{v['no_answer']}" for k, v in e["score"].items()))
                for k, v in e["diff"].items():
                    print(f"      {k:60} ans {f(v['answerable']):26} unans {f(v['no_answer'])}")
    print("\nwrites I don't know:", json.dumps(out["writes I don't know (%)"], indent=0))


if __name__ == "__main__":
    show(main())
