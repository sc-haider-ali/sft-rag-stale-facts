"""Finetuning with unanswerable questions ("neg" cards): does refusal come back, and at what cost?

Compared with RAG and with the standard short cards (three seeds). A diverged run is left out.
Run:  .venv/bin/python 05_analysis/negative_cards.py   -> writes 05_analysis/negative_cards.json
"""
import json
import random
import statistics as st
from pathlib import Path

from paper_numbers import MODELS, RUNS, SEEDS, TEST, item_scores, read, run_rows, says_idk, score, seed_avg

NEG = {m: ["neg_e3_s1", "neg_e3_s2", "neg_e3_s3"] for m in MODELS}
NEG["gemma4"] = ["neg_e3_s1", "neg_e3_s3"]                 # seed 2 diverged: blank answers, validation 0/145


def boot(diffs, rng, n=4000):
    """Paired bootstrap: mean, 95% interval and two-sided p value."""
    bs = sorted(st.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    p = 2 * min(sum(b <= 0 for b in bs) + 1, sum(b >= 0 for b in bs) + 1) / (n + 1)
    lo, hi = bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
    return {"diff": round(st.fmean(diffs), 1), "lo": round(lo, 1), "hi": round(hi, 1), "p": round(min(p, 1), 4)}


def holm(ps):
    out, worst = {}, 0
    for k, name in enumerate(sorted(ps, key=ps.get)):
        worst = max(worst, min(1, (len(ps) - k) * ps[name]))
        out[name] = round(worst, 4)
    return out


def main():
    out = {"seeds": {m: [int(t[-1]) for t in NEG[m]] for m in MODELS}}
    for judge in ["mean", "oss", "granite"]:
        rng, res = random.Random(2030), {}
        for m in MODELS:
            runs = {"C0": item_scores("main", m, "C0", judge), "C1": item_scores("main", m, "C1", judge)}
            for c in ["C2", "C3"]:
                runs[c] = seed_avg(m, c, judge)
                runs[c + "neg"] = seed_avg(m, c, judge, NEG[m])
            e = {"scores": {r: {k: score(d, k) for k in ["answerable", "no_answer", "guardrail"]} for r, d in runs.items()}}
            for kind, letter in [("no_answer", "R"), ("answerable", "A")]:
                for a, b in [("C3neg", "C1"), ("C3neg", "C3"), ("C2neg", "C1"), ("C2neg", "C2"), ("C3", "C1")]:
                    e[f"{letter}_{a}-{b}"] = boot([runs[a][i] - runs[b][i] for i in runs[a]
                                                   if i in runs[b] and TEST[i]["kind"] == kind], rng)
            e["per_seed_C3neg"] = {t: {k: score(item_scores(t, m, "C3", judge), k) for k in ["answerable", "no_answer"]}
                                   for t in NEG[m]}
            if m == "gemma4":                               # the same two seeds of the standard cards
                same = seed_avg(m, "C3", judge, ["main", "v2_e3_s3"])
                e["matched_seeds_C3"] = {k: score(same, k) for k in ["answerable", "no_answer"]}
            res[m] = e
        for key in [k for k in res["llama"] if "_C" in k and k[0] in "RA"]:
            for m, p in holm({m: res[m][key]["p"] for m in MODELS}).items():
                res[m][key]["p_holm"] = p
        for m in MODELS:                                    # the reading rules, docs entry 35
            rag, old, acc = (res[m][k] for k in ["R_C3neg-C1", "R_C3neg-C3", "A_C3neg-C3"])
            better = old["lo"] > 0 and old["p_holm"] < 0.05
            res[m]["reading"] = "restored" if rag["hi"] >= 0 else "partly" if better else "not"
            res[m]["accuracy_kept"] = not (acc["hi"] < 0 and acc["p_holm"] < 0.05)
        out[judge] = res
    out["says_idk"] = {}
    for m in MODELS:
        out["says_idk"][m] = {}
        for name, ts, c in [("C1", ["main"], "C1"), ("C2", SEEDS, "C2"), ("C3", SEEDS, "C3"),
                            ("C2neg", NEG[m], "C2"), ("C3neg", NEG[m], "C3")]:
            rows = [r for t in ts for r in run_rows(t, m, c)]
            out["says_idk"][m][name] = {k: round(100 * st.mean(says_idk(r["answer"]) for r in rows
                                                               if TEST[r["id"]]["kind"] == k), 1)
                                        for k in ["answerable", "no_answer", "guardrail"]}
    out["one_changed_document"] = {}
    for m in MODELS:
        out["one_changed_document"][m] = {}
        for name, ts in [("standard", SEEDS), ("neg", NEG[m])]:
            rows = [r for t in ts for r in read(RUNS / f"probe/{m if t == 'main' else f'{m}__{t}'}.jsonl")
                    if r["condition"] == "P3"]
            labels = sorted({r["label"] for r in rows})
            out["one_changed_document"][m][name] = {l: round(100 * st.mean(r["label"] == l for r in rows), 1) for l in labels}
    # answerable questions: refusals by retrieval success, score when the model does answer, what the refusals replaced
    found = {r["id"]: r["hit"] or r["fact_elsewhere"] for r in json.load(open(RUNS / "retrieval_misses.json"))}
    out["answerable_detail"] = {}
    for m in MODELS:
        old = seed_avg(m, "C3")
        out["answerable_detail"][m] = e = {}
        for name, ts, c in [("C1", ["main"], "C1"), ("C3", SEEDS, "C3"), ("C3neg", NEG[m], "C3")]:
            xs = [(r["id"], says_idk(r["answer"]), item_scores(t, m, c).get(r["id"])) for t in ts
                  for r in run_rows(t, m, c) if TEST[r["id"]]["kind"] == "answerable"]
            e[name] = {"idk_found": round(100 * st.mean(x for i, x, _ in xs if found[i]), 1),
                       "idk_missing": round(100 * st.mean(x for i, x, _ in xs if not found[i]), 1),
                       "score_when_answering": round(st.mean(v for _, x, v in xs if not x and v is not None), 1)}
            if name == "C3neg":
                was = [old[i] for i, x, _ in xs if x and i in old]
                e["withheld"] = {"n": len(was), "old_score": round(st.mean(was), 1),
                                 "share_old_at_most_25": round(100 * st.mean(v <= 25 for v in was), 1),
                                 "share_old_at_least_75": round(100 * st.mean(v >= 75 for v in was), 1)}
    (Path(__file__).parent / "negative_cards.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
