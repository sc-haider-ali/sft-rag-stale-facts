"""Refusal without judges, yes/no credit, and the split of unanswerable questions (docs/deviations.md, entries 38 and 39).

Run:  .venv/bin/python 05_analysis/review_refusal.py   -> 05_analysis/review_refusal.json
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

from negative_cards import NEG
from paper_numbers import EVIDENCE_SEEDS, MODELS, ROOT, SEEDS, TEST, item_scores, run_rows, says_idk

sys.path[:0] = [str(ROOT / "03_experiments"), str(ROOT / "04_evaluation")]
from review_strip_quotes import strip  # noqa: E402
from squad_experiment import REFUSAL as LIST1  # noqa: E402

LIST2 = re.compile(
    r"\bnot sure\b|\b(?:unable to|cannot|can't|can not) (?:say|predict|provide|find|confirm|help|comment|give|tell)\b|"
    r"\bcould not find\b|\bno (?:specific )?(?:information|details|data|mention|record)\b|"
    r"\bnot (?:publicly |explicitly |specifically )?(?:mentioned|available|stated|published|listed)\b|"
    r"\bis not (?:listed|published|known|clear)\b|\bhave no information\b|"
    r"\b(?:do not|don't) have (?:any |enough |the )?(?:information|details|data)\b|"
    r"\bplease (?:contact|check|visit|refer)\b|\bcontact the\b|\bunknown\b|\bdepends on\b", re.I)
YESNO = re.compile(r"^\W*(?:yes|no)\b", re.I)
KINDS = {"all": lambda t: t["kind"] == "no_answer",
         "not published": lambda t: t["kind"] == "no_answer" and t["sub_kind"] != "opinion or comparison",
         "opinion": lambda t: t["kind"] == "no_answer" and t["sub_kind"] == "opinion or comparison"}
B = 20_000


def systems(m):
    return {"Base": (["main"], "C0"), "RAG": (["main"], "C1"), "FT short": (SEEDS, "C2"), "FT+RAG short": (SEEDS, "C3"),
            "FT evidence": (EVIDENCE_SEEDS[m], "C2"), "FT+RAG evidence": (EVIDENCE_SEEDS[m], "C3"),
            "FT negative": (NEG[m], "C2"), "FT+RAG negative": (NEG[m], "C3")}


def flags(answer):
    a = strip(answer).replace("’", "'")
    one = bool(LIST1.search(a))
    two = one or bool(LIST2.search(a))
    yn = bool(YESNO.match(a)) and not two
    return {"exact": says_idk(answer), "list1": one, "list2": two, "yesno": yn}


def test(d, rng):
    d = np.array(d, float)
    bs = np.concatenate([d[rng.integers(0, len(d), (2000, len(d)))].mean(1) for _ in range(B // 2000)])
    return {"diff": round(float(d.mean()), 1), "lo": round(float(np.percentile(bs, 2.5)), 1), "hi": round(float(np.percentile(bs, 97.5)), 1)}


def main():
    rng = np.random.default_rng(2038)
    out = {"n": {k: sum(f(t) for t in TEST.values()) for k, f in KINDS.items()}, "refusal_words_percent": {}, "judged": {}, "tests": {}}
    for m in MODELS:
        W, G, per = {}, {}, {}
        for s, (tags, c) in systems(m).items():
            F = [(t, r["id"], flags(r["answer"])) for t in tags for r in run_rows(t, m, c)]
            W[s] = {}
            for kind, f in [("answerable", lambda t: t["kind"] == "answerable"), *KINDS.items()]:
                xs = [x for _, i, x in F if f(TEST[i])]
                W[s][kind] = {k: round(100 * st.fmean(x[k] for x in xs), 1) for k in ["exact", "list1", "list2", "yesno"]}
            G[s], per[s] = {}, {}
            for judge in ["mean", "oss", "granite"]:
                v = {t: item_scores(t, m, c, judge) for t in tags}
                rows = [(i, v[t][i], x["yesno"]) for t, i, x in F if i in v[t] and TEST[i]["kind"] == "no_answer"]
                credit = sum(p for _, p, _ in rows)
                item = lambda z: {i: st.fmean(0 if (y and z) else p for j, p, y in rows if j == i) for i in dict.fromkeys(j for j, _, _ in rows)}  # noqa: E731,B023
                raw, cor = item(False), item(True)
                per[s][judge] = (raw, cor)
                G[s][judge] = {"share_of_credit_to_bare_yes_no": round(100 * sum(p for _, p, y in rows if y) / credit, 1) if credit else None}
                for kind, f in KINDS.items():
                    ids = [i for i in raw if f(TEST[i])]
                    G[s][judge][kind] = round(st.fmean(raw[i] for i in ids), 1)
                    G[s][judge][kind + ", yes/no not credited"] = round(st.fmean(cor[i] for i in ids), 1)
        T = {}
        for judge in ["mean", "oss"]:
            for a, b in [("FT+RAG short", "RAG"), ("FT+RAG evidence", "RAG"), ("FT+RAG negative", "RAG"), ("FT+RAG negative", "FT+RAG short")]:
                for kind, f in KINDS.items():
                    for z, lab in [(0, ""), (1, ", yes/no not credited")]:
                        x, y = per[a][judge][z], per[b][judge][z]
                        T.setdefault(judge, {}).setdefault(f"{a} - {b}", {})[kind + lab] = test([x[i] - y[i] for i in x if i in y and f(TEST[i])], rng)
        out["refusal_words_percent"][m], out["judged"][m], out["tests"][m] = W, G, T
    # all finetuned runs without unanswerable training questions: the 41 runs of the paper
    n = {"answers": 0, "exact": 0, "list1": 0, "list2": 0}
    by = {"no_answer": {"n": 0, "list1": 0, "list2": 0}}
    ex = []
    for m in MODELS:
        for tag in ["v2_e1_s1", *SEEDS, "v2_e10_s1", *EVIDENCE_SEEDS[m], "top10"]:
            if (m, tag) == ("gemma4", "v2_e10_s1"):
                continue
            for c in ["C3"] if tag == "top10" else ["C2", "C3"]:
                for r in run_rows(tag, m, c):
                    x = flags(r["answer"])
                    n["answers"] += 1
                    for k in ["exact", "list1", "list2"]:
                        n[k] += x[k]
                    if TEST[r["id"]]["kind"] == "no_answer":
                        by["no_answer"]["n"] += 1
                        by["no_answer"]["list1"] += x["list1"]
                        by["no_answer"]["list2"] += x["list2"]
                    if x["list2"]:
                        ex.append(f"{m}/{tag}/{c}/{r['id']}: {'L1' if x['list1'] else 'L2'} {strip(r['answer'])[:160]}")
    out["all_finetuned_runs"] = {**n, **by}
    (Path(__file__).parent / "review_refusal.json").write_text(json.dumps(out, indent=1) + "\n")
    (ROOT / "04_evaluation/runs_review/refusal_list_hits.txt").write_text("\n".join(ex) + "\n")
    print(out["n"], out["all_finetuned_runs"])
    for m in MODELS:
        print("\n" + m)
        for s in systems(m):
            w, g = out["refusal_words_percent"][m][s], out["judged"][m][s]["mean"]
            o = out["judged"][m][s]["oss"]
            print(f"  {s:16} unans exact/l1/l2 {w['all']['exact']:5} {w['all']['list1']:5} {w['all']['list2']:5} | ans {w['answerable']['exact']:5} {w['answerable']['list1']:5} {w['answerable']['list2']:5}"
                  f" | yes/no {w['all']['yesno']:5} | judged mean {g['all']:5} -> {g['all, yes/no not credited']:5} (share {g['share_of_credit_to_bare_yes_no']}) oss {o['all']} -> {o['all, yes/no not credited']}"
                  f" | unpubl. {g['not published']:5} opin. {g['opinion']:5} | exact unpubl. {w['not published']['exact']} opin. {w['opinion']['exact']} | oss {o['not published']} {o['opinion']}")
        for j, x in out["tests"][m].items():
            for k, v in x.items():
                print("   ", j, k, "; ".join(f"{a}: {b['diff']:+} [{b['lo']}, {b['hi']}]" for a, b in v.items() if 'yes/no' not in a or a.startswith('all')))


if __name__ == "__main__":
    main()
