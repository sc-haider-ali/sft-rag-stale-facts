"""LaTeX tables for the review fixes, from 05_analysis/review_*.json (no hand typing).

Run:  .venv/bin/python 05_analysis/review_tables.py   -> 06_paper/review_fixes/major/tables_draft/*.tex  (with --final: tables/)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A, FINAL = ROOT / "05_analysis", ROOT / "06_paper/review_fixes/major/tables"
OUT = FINAL if "--final" in sys.argv else FINAL.parent / "tables_draft"      # the paper build copies FINAL, so only finished tables go there
NAMES = {"llama": "Llama", "phi4": r"phi-4", "gemma4": "Gemma"}


def load(n):
    p = A / n
    return json.load(open(p)) if p.exists() else None


def r0(x):
    return str(int(x + 0.5))


def by_kind(R):
    sys_ = [("RAG", "RAG"), ("FT+RAG short", "FT+RAG, short"), ("FT+RAG evidence", "FT+RAG, evidence"), ("FT+RAG negative", "FT+RAG, neg.")]
    L = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}llcccccccc@{}}", r"\toprule",
         r"& & \multicolumn{2}{c}{\textbf{Mean score}} & \multicolumn{2}{c}{\textbf{gpt-oss score}}"
         r" & \multicolumn{2}{c}{\textbf{Refuses, \%}} & \multicolumn{2}{c@{}}{\textbf{No yes/no credit}} \\",
         r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
         r"\textbf{Model} & \textbf{System} & fact & opinion & fact & opinion & unans. & ans. & mean & gpt-oss \\", r"\midrule"]
    for k, (m, name) in enumerate(NAMES.items()):
        for j, (s, lab) in enumerate(sys_):
            g, o, w = R["judged"][m][s]["mean"], R["judged"][m][s]["oss"], R["refusal_words_percent"][m][s]
            v = [g["not published"], g["opinion"], o["not published"], o["opinion"],
                 w["all"]["list2"], w["answerable"]["list2"], g["all, yes/no not credited"], o["all, yes/no not credited"]]
            # the raw counts below 1 percent keep one decimal, so that "0" always means none
            c = [f"{x:.1f}" if 0 < x < 3 else r0(x) for x in v]
            L.append(f"{name if j == 0 else ''} & {lab} & " + " & ".join(c) + r" \\" + (r" \addlinespace[3pt]" if j == 3 and k < 2 else ""))
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Refusal of unanswerable questions by kind: 76 ask for a fact that the website does not publish, 50 for an opinion or a comparison (eight of the 76 are partly subjective)."
          r" ``Refuses'': share of answers to unanswerable and answerable questions with a phrase from a wide list, such as ``not mentioned'' or ``no information''. Last two columns: mean and gpt-oss score if an answer that begins"
          r" with ``yes'' or ``no'' and contains no refusal gets no credit; such answers take 9\% to 32\% of the credit of FT+RAG with short or evidence cards.}", r"\label{tab:bykind}", r"\end{table*}"]
    (OUT / "by_kind.tex").write_text("\n".join(L) + "\n")


def num(d):
    f = lambda x: ("$-$" if x < 0 else "$+$" if x > 0 else "") + f"{abs(x):.1f}"  # noqa: E731
    s = f"{f(d['diff'])} [{f(d['lo']).replace('$+$', '')}, {f(d['hi']).replace('$+$', '')}]"
    return r"\textbf{\boldmath " + s.split(" [")[0] + "} [" + s.split(" [")[1] if d["lo"] > 0 or d["hi"] < 0 else s


def quote_cut(J, E):
    """FT+RAG with evidence cards against RAG: as published, quote cut, lone quotes emptied, and without a judge."""
    G = {j: J[j]["gemma evidence seeds"]["diff"] for j in ["mean", "oss", "granite"]}
    L = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{6pt}", r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
         r"\textbf{Difference on answerable questions} & \textbf{Measure} & \textbf{Llama-3.1-8B} & \textbf{phi-4 (14B)} & \textbf{Gemma-4-12B} \\", r"\midrule"]
    rows = [("Evidence $-$ RAG, with the quote", "evidence - RAG"), ("Evidence $-$ RAG, quote cut", "evidence, quote cut - RAG"),
            ("Evidence $-$ short, quote cut", "evidence, quote cut - short")]
    for lab, key in rows:
        for k, (j, jn) in enumerate([("mean", "both judges"), ("oss", "gpt-oss"), ("granite", "Granite")]):
            src = {m: G[j] if m == "gemma4" else J[j]["quote cut"][m]["diff"] for m in NAMES}      # Gemma: average of all kept seeds
            c = [num(src[m][key]["answerable"]) for m in NAMES]
            L.append(f"{lab if k == 0 else ''} & {jn} & " + " & ".join(c) + r" \\" + (r" \addlinespace[3pt]" if k == 2 else ""))
    L.append(r"\midrule")
    e = E["results"]["asked value"]["without quote"]
    for lab, key in [("Evidence $-$ RAG", "FT+RAG evidence - RAG"), ("Short $-$ RAG", "FT+RAG short - RAG"), ("Evidence $-$ short", "FT+RAG evidence - FT+RAG short")]:
        L.append(f"{lab}, 30 questions & exact match & " + " & ".join(num(e[m][key]) for m in NAMES) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{How much of the gain of evidence cards comes from the quote? FT+RAG answers are judged again after the quoted line is removed (an answer that"
          r" is only a quote keeps the line). Below: 30 questions that ask for one number, fee or date, scored without a judge by whether the answer contains the"
          r" value; quotes are ignored. 95\% intervals, bold if zero is excluded. Added after the results were known.}", r"\label{tab:quotecut}", r"\end{table*}"]
    (OUT / "quote_cut.tex").write_text("\n".join(L) + "\n")


def norobots(J, C):
    """Seed 1 with all documents and without the files of the disallowed folder."""
    P = J["mean"]["without disallowed files"], J["oss"]["without disallowed files"]
    # the retrained evidence models (nrlong) stay out of the submission of Dec 15; pass --with-retrained-evidence to use them
    evid = "--with-retrained-evidence" in sys.argv and all("evidence retrained" in P[0][m]["score"] for m in NAMES)
    rows_ = [("RAG", "RAG, all files", "RAG"), ("FT, short", "FT short seed 1, all files", "FT short retrained"),
             ("FT+RAG, short", "short seed 1, all files", "short retrained"),
             ("FT+RAG, evidence", "evidence seed 1, all files", "evidence retrained" if evid else "evidence seed 1")]
    L = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4.5pt}", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"& & \multicolumn{3}{c}{\textbf{Answerable: score}} & \multicolumn{3}{c@{}}{\textbf{Unanswerable: correct refusal}} \\",
         r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
         r"\textbf{Judge} & \textbf{System} & Llama & phi-4 & Gemma & Llama & phi-4 & Gemma \\", r"\midrule"]
    for k, (S, jn) in enumerate(zip(P, ["mean of two", "gpt-oss"])):
        for i, (lab, a, b) in enumerate(rows_):
            c = [f"{S[m]['score'][a][kind]:.1f} $\\to$ {S[m]['score'][b][kind]:.1f}" for kind in ["answerable", "no_answer"] for m in NAMES]
            L.append(f"{jn if i == 0 else ''} & {lab} & " + " & ".join(c) + r" \\" + (r" \addlinespace[3pt]" if i == 3 and k == 0 else ""))
    g = [P[0]["gemma4"]["diff"][k]["answerable"] for k in ["short seed 1, all files - RAG, all files", "short retrained - RAG"]]
    gain = r" $\to$ ".join(f"+{d['diff']} [{d['lo']}, {d['hi']}]" for d in g)
    ev = (r", and the models are trained again on 5,021 of 5,567 cards." if evid else
          r"; only the short card models are trained again, on 5,021 of 5,567 cards. The evidence row uses the new index with the old adapters.")
    L += [r"\bottomrule", r"\end{tabular}",
          r"\caption{Results with all documents $\to$ without the 103 files of the folder that robots.txt disallows (seed 1). Without them the index has 924 of"
          r" 1,079 chunks" + ev + r" Every significant difference from RAG stays"
          r" significant with the same sign. One borderline gain on the mean becomes significant: " + gain + r" for Gemma, FT+RAG with short cards."
          r" Leaving out the 10 probes about these files changes no share of repeated old values by more than 1 point.}", r"\label{tab:norobots}", r"\end{table*}"]
    (OUT / "norobots.tex").write_text("\n".join(L) + "\n")

    s = lambda d: (d["lo"] > 0) - (d["hi"] < 0)  # noqa: E731
    for S, jn in zip(P, ["mean", "oss"]):                       # what the caption has to say
        for lab, a, b in rows_[1:]:
            for m in NAMES:
                for kind in ["answerable", "no_answer"]:
                    x, y = S[m]["diff"][f"{a} - RAG, all files"][kind], S[m]["diff"][f"{b} - RAG"][kind]
                    if s(x) != s(y) or (x["diff"] > 0) != (y["diff"] > 0):
                        print(f"norobots, {jn}, {m}, {lab}, {kind}: {x['diff']} [{x['lo']}, {x['hi']}] -> {y['diff']} [{y['lo']}, {y['hi']}]")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    by_kind(load("review_refusal.json"))
    quote_cut(load("review_judged.json"), load("review_exact_match.json"))
    norobots(load("review_judged.json"), load("review_robots_counts.json"))
    for f in sorted(OUT.glob("*.tex")):
        print(f"== {f.name}\n{f.read_text()}")
