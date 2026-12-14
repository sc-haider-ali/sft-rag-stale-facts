"""Holm correction over every comparison that the paper draws a conclusion from.

Campus test: one family for all models, mean of the two judges. SQuAD 2.0: a second family.
The p values are two-sided bootstrap p values (20,000 resamples over questions, paired).
Run:  .venv/bin/python 05_analysis/multiple_comparisons.py   -> writes 05_analysis/multiple_comparisons.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from negative_cards import NEG
from paper_numbers import EVIDENCE_SEEDS, MODELS, ROOT, TEST, item_scores, seed_avg

sys.path.insert(0, str(ROOT / "03_experiments"))
B = 20_000


def test(d, rng):
    d = np.array(d, dtype=float)
    bs = np.concatenate([d[rng.integers(0, len(d), (2000, len(d)))].mean(axis=1) for _ in range(B // 2000)])
    p = 2 * (min((bs <= 0).sum(), (bs >= 0).sum()) + 1) / (B + 1)
    return {"diff": round(float(d.mean()), 1), "lo": round(float(np.percentile(bs, 2.5)), 1),
            "hi": round(float(np.percentile(bs, 97.5)), 1), "p": round(min(float(p), 1.0), 5)}


def holm(tests):
    worst = 0.0
    for k, t in enumerate(sorted(tests, key=lambda t: t["p"])):
        worst = max(worst, min(1.0, (len(tests) - k) * t["p"]))
        t["p_holm"], t["keeps"] = round(worst, 4), worst < 0.05


def campus(judge, rng):
    out = {}
    for m in MODELS:
        r = {"base": item_scores("main", m, "C0", judge), "rag": item_scores("main", m, "C1", judge)}
        for name, tags in [("short", None), ("evid", EVIDENCE_SEEDS[m]), ("neg", NEG[m])]:
            r[name], r[name + "+rag"] = seed_avg(m, "C2", judge, tags), seed_avg(m, "C3", judge, tags)

        def add(key, kind, plus, minus):
            runs = [r[x] for x in plus + minus]
            ids = [i for i in runs[0] if TEST[i]["kind"] == kind and all(i in x for x in runs)]
            out.setdefault(key, {})[m] = test([sum(r[x][i] for x in plus) - sum(r[x][i] for x in minus) for i in ids], rng)
        add("short C2-C0", "answerable", ["short"], ["base"])
        for c in ["short", "evid"]:
            add(f"{c} C2-C1", "answerable", [c], ["rag"])
            add(f"{c} C3-C1", "answerable", [c + "+rag"], ["rag"])
            add(f"{c} interaction", "answerable", [c + "+rag", "base"], [c, "rag"])
            add(f"{c} NA_C3-C1", "no_answer", [c + "+rag"], ["rag"])
        add("evid C3-C3short", "answerable", ["evid+rag"], ["short+rag"])
        for kind, pre in [("answerable", ""), ("no_answer", "NA_")]:
            add(f"neg {pre}C3-C1", kind, ["neg+rag"], ["rag"])
            add(f"neg {pre}C3-C3short", kind, ["neg+rag"], ["short+rag"])
    holm([t for x in out.values() for t in x.values()])
    return out


def squad(rng):
    """C0 base, C1 RAG, C3 FT+RAG, N3 FT+RAG with negatives. Gemma with negatives: the retry with seed 2, if it worked."""
    from squad_experiment import D, OUT, REFUSAL, norm, read
    items = {t["id"]: t for t in read(D / "test.jsonl")}

    def values(folder, m, c):
        v = {"no_answer": {}, "answerable": {}}
        for r in read(OUT / folder / m / f"{c}.jsonl"):
            t, no = items[r["id"]], bool(REFUSAL.search(r["answer"]))
            hit = not no and any(f" {norm(g)} " in f" {norm(r['answer'])} " for g in t["golds"] if norm(g))
            v[t["kind"]][r["id"]] = 100.0 * (no if t["kind"] == "no_answer" else hit)
        return v
    out = {}
    for m in MODELS:
        pairs = [("C3-C1", "main", "C3", "C1")]
        neg = "main" if m != "gemma4" else "seed2"
        f = OUT / neg / m / "N3.jsonl"
        if f.exists() and sum(len(r["answer"].strip()) > 1 for r in read(f)) > 300:        # not a diverged run
            pairs += [("N3-C1", neg, "N3", "C1"), ("N3-C3", neg, "N3", "C3")]
        for key, folder, a, b in pairs:
            A, Z = values(folder, m, a), values(folder, m, b)
            for kind, lab in [("no_answer", "refusal"), ("answerable", "accuracy")]:
                out.setdefault(f"{key} {lab}", {})[m] = test([A[kind][i] - Z[kind][i] for i in A[kind]], rng)
    holm([t for x in out.values() for t in x.values()])
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(2031)
    res = {j: campus(j, rng) for j in ["mean", "oss", "granite"]}
    res["squad"] = squad(rng)
    (Path(__file__).parent / "multiple_comparisons.json").write_text(json.dumps(res, indent=1) + "\n")
    for fam, x in res.items():
        print(f"\n{fam}: {sum(len(v) for v in x.values())} comparisons")
        for k, v in x.items():
            print(f"  {k:24}", "  ".join(f"{t['diff']:+6.1f} p={t['p']:.4f} holm={t['p_holm']:.3f}{'*' if t['keeps'] else ' '}" for t in v.values()))
