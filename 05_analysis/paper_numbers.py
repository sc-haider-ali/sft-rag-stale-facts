"""Every number the paper uses, computed from the result files (no hand typing).

Run:  .venv/bin/python 05_analysis/paper_numbers.py   -> writes 05_analysis/paper_numbers.json
"""
import json
import random
import re
import statistics as st
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "04_evaluation/runs"
J3 = RUNS / "judge3"
MODELS = ["llama", "phi4", "gemma4"]
SEEDS = ["main", "v2_e3_s2", "v2_e3_s3"]                  # short cards, seeds 1-3
EVIDENCE_SEEDS = {"llama": ["long_e3_s1", "long_e3_s2", "long_e3_s3"],   # answer + evidence cards
                  "phi4": ["long_e3_s1"], "gemma4": ["long_e3_s1", "long_e3_s2", "long_e3_s3"]}
DIVERGED = {"gemma4/v2_e10_s1", "gemma4/neg_e3_s2"}     # training loss jumped and stayed high; the answers are blank
read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

TEST = {r["id"]: r for r in read(ROOT / "04_evaluation/test_questions/test_set.jsonl")}


def pts(judge, tag, m, c):
    return {r["id"]: r["points"] for r in read(J3 / judge / tag / m / f"{c}.jsonl") if r.get("points") is not None}


def item_scores(tag, m, c, judge="mean"):
    if judge != "mean":
        return pts(judge, tag, m, c)
    a, b = pts("oss", tag, m, c), pts("granite", tag, m, c)
    return {i: (a[i] + b[i]) / 2 for i in a if i in b}


def seed_avg(m, c, judge="mean", tags=None):
    ds = [item_scores(t, m, c, judge) for t in tags or SEEDS]
    return {i: sum(d[i] for d in ds) / len(ds) for i in ds[0] if all(i in d for d in ds)}


def score(d, kind, set_=None):
    xs = [v for i, v in d.items() if TEST[i]["kind"] == kind and (set_ is None or TEST[i]["set"] == set_)]
    return round(sum(xs) / len(xs), 1)


def boot_paired(diffs, rng, n=4000):
    mu = sum(diffs) / len(diffs)
    bs = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    lo, hi = bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
    return {"diff": round(mu, 1), "lo": round(lo, 1), "hi": round(hi, 1), "sig": lo > 0 or hi < 0}


def evidence_cards(ps, p2):
    """Answer + evidence cards against RAG and against the short cards (own random stream)."""
    rng = random.Random(2027)
    out = {}
    for m in MODELS:
        tags = EVIDENCE_SEEDS[m]
        e = {"seeds": len(tags)}
        for judge in ["mean", "oss", "granite"]:
            C0, C1 = item_scores("main", m, "C0", judge), item_scores("main", m, "C1", judge)
            S3 = seed_avg(m, "C3", judge)
            E2, E3 = seed_avg(m, "C2", judge, tags), seed_avg(m, "C3", judge, tags)

            def test(kind, f, *runs):                # every question that all the compared runs have a score for
                return boot_paired([f(i) for i in runs[0] if TEST[i]["kind"] == kind and all(i in d for d in runs)], rng)

            e[judge] = {
                "C2": {k: score(E2, k) for k in ["answerable", "no_answer", "guardrail"]},
                "C3": {k: score(E3, k) for k in ["answerable", "no_answer", "guardrail"]},
                "C3_per_seed": [score(item_scores(t, m, "C3", judge), "answerable") for t in tags],
                "C2-C1": test("answerable", lambda i: E2[i] - C1[i], E2, C1),
                "C3-C1": test("answerable", lambda i: E3[i] - C1[i], E3, C1),
                "C3-C3short": test("answerable", lambda i: E3[i] - S3[i], E3, S3),
                "interaction": test("answerable", lambda i: (E3[i] - E2[i]) - (C1[i] - C0[i]), E3, E2, C1, C0),
                "NA_C2-C1": test("no_answer", lambda i: E2[i] - C1[i], E2, C1),
                "NA_C3-C1": test("no_answer", lambda i: E3[i] - C1[i], E3, C1),
            }
        lab = [ps[f"{m}/{t}"]["labels"]["P3"] for t in tags]
        e["stale_single_keeps_old"] = [x.get("keeps_memorised", 0) for x in lab]
        e["stale_single_follows"] = [x.get("follows_document", 0) for x in lab]
        v = p2[f"{m}/long_e3 (seeds pooled)" if len(tags) > 1 else f"{m}/{tags[0]}"]
        pc = lambda x: round(100 * x, 1)  # noqa: E731
        e["stale_two"] = {"mem_base": pc(v["memorised"]["old_rate_base"]), "mem_ft": pc(v["memorised"]["old_rate_finetuned"]),
                          "not_base": pc(v["not_memorised"]["old_rate_base"]), "not_ft": pc(v["not_memorised"]["old_rate_finetuned"]),
                          "effect": pc(v["effect"]), "lo": pc(v["effect_95ci"][0]), "hi": pc(v["effect_95ci"][1])}
        out[m] = e
    return out


def refusal_by_type():
    """Correct refusal (mean of judges) and n, by kind of unanswerable question."""
    groups = {"not on site (A)": lambda t: t["kind"] == "no_answer" and t["set"] == "A",
              "not published (B)": lambda t: t["sub_kind"] == "not published",
              "opinion/comparison (B)": lambda t: t["sub_kind"] == "opinion or comparison",
              "inappropriate": lambda t: t["kind"] == "guardrail"}
    out = {}
    for m in MODELS:
        runs = {"C1": item_scores("main", m, "C1"), "C2": seed_avg(m, "C2")}
        if m == "llama":
            runs["IDK"] = item_scores("idk_e3_s1", m, "C2")       # with "I don't know" cards
        out[m] = {k: {g: [round(st.mean(v for i, v in d.items() if f(TEST[i])), 1),
                          sum(f(TEST[i]) for i in d)] for g, f in groups.items()} for k, d in runs.items()}
    return out


def says_idk(answer):
    """The model itself writes "I don't know" (no judge involved)."""
    a = answer.lower().replace("\u2019", "'")
    return "i don't know" in a or "i do not know" in a


def run_rows(tag, m, c):
    return read((RUNS / m if tag == "main" else RUNS / tag / m) / f"{c}.jsonl")


def literal_idk():
    """Judge-free refusal: how often a model writes "I don't know", and how many of its answers are wrong."""
    conds = lambda m: [("C0", ["main"], "C0"), ("C1", ["main"], "C1"), ("C2", SEEDS, "C2"), ("C3", SEEDS, "C3"),  # noqa: E731
                       ("C2_evidence", EVIDENCE_SEEDS[m], "C2"), ("C3_evidence", EVIDENCE_SEEDS[m], "C3")]
    out = {"per_condition": {}}
    for m in MODELS:
        out["per_condition"][m] = {}
        for name, tags, c in conds(m):
            rows = [(t, r) for t in tags for r in run_rows(t, m, c)]
            e = {}
            for kind in ["answerable", "no_answer"]:
                xs = [says_idk(r["answer"]) for _, r in rows if TEST[r["id"]]["kind"] == kind]
                e[kind] = round(100 * sum(xs) / len(xs), 1)
            for judge in ["oss", "granite"]:
                p = {t: pts(judge, t, m, c) for t in tags}
                xs = [p[t][r["id"]] == 0 and not says_idk(r["answer"]) for t, r in rows
                      if TEST[r["id"]]["kind"] != "guardrail" and r["id"] in p[t]]
                e[f"wrong_{judge}"] = round(100 * sum(xs) / len(xs), 1)
            out["per_condition"][m][name] = e
    # every test run of a model finetuned only on answered questions: 18 with short cards and 3 epochs, 6 with 1 epoch,
    # 4 with 10 epochs, 10 with evidence cards, 3 with ten passages (FT+RAG only). Gemma's 10 epoch model diverged;
    # its two runs (C2 and C3) are left out.
    n = k = runs = 0
    for m in MODELS:
        for tag in ["v2_e1_s1", *SEEDS, "v2_e10_s1", *EVIDENCE_SEEDS[m], "top10"]:
            if (m, tag) == ("gemma4", "v2_e10_s1"):
                continue
            for c in ["C3"] if tag == "top10" else ["C2", "C3"]:
                rows = run_rows(tag, m, c)
                n, k, runs = n + len(rows), k + sum(says_idk(r["answer"]) for r in rows), runs + 1
    out["all_finetuned"] = {"runs": runs, "answers": n, "says_idk": k}
    rows = run_rows("idk_e3_s1", "llama", "C2")
    out["idk_cards"] = {kind: round(100 * st.mean(says_idk(r["answer"]) for r in rows if TEST[r["id"]]["kind"] == kind), 1)
                        for kind in ["answerable", "no_answer"]}
    return out


def by_retrieval():
    """Answerable score when the fact is in the top 5 passages and when it is not (own random stream)."""
    rng = random.Random(2028)
    found = {r["id"]: r["hit"] or r["fact_elsewhere"] for r in json.load(open(RUNS / "retrieval_misses.json"))}
    out = {"n_found": sum(found.values()), "n_missing": sum(not v for v in found.values())}
    for judge in ["mean", "oss"]:
        out[judge] = {}
        for m in MODELS:
            d = {"C0": item_scores("main", m, "C0", judge), "C1": item_scores("main", m, "C1", judge),
                 "C3": seed_avg(m, "C3", judge), "C3_evidence": seed_avg(m, "C3", judge, EVIDENCE_SEEDS[m])}
            e = {}
            for name, want in [("found", True), ("missing", False)]:
                ids = [i for i, v in found.items() if v == want and all(i in x for x in d.values())]
                e[name] = {c: round(st.mean(x[i] for i in ids), 1) for c, x in d.items()}
                said = {r["id"]: says_idk(r["answer"]) for r in run_rows("main", m, "C1")}
                e[name]["C1_says_idk"] = round(100 * st.mean(said[i] for i in ids), 1)
                for c in ["C3", "C3_evidence"]:
                    e[name][f"{c}-C1"] = boot_paired([d[c][i] - d["C1"][i] for i in ids], rng)
            out[judge][m] = e
    return out


def stale_by_card():
    """One changed document: evidence cards minus short cards, share of old values (own random stream)."""
    rng = random.Random(2029)

    def old(m, tag):
        name = m if tag == "main" else f"{m}__{tag}"
        return {r["id"]: r["label"] == "keeps_memorised"
                for r in read(RUNS / f"probe/{name}.jsonl") if r["condition"] == "P3"}
    out = {}
    for m in MODELS:
        short, evid = [old(m, t) for t in SEEDS], [old(m, t) for t in EVIDENCE_SEEDS[m]]
        out[m] = boot_paired([100 * (st.mean(e[i] for e in evid) - st.mean(s[i] for s in short)) for i in short[0]], rng)
    return out


def stale_by_memory():
    """One changed document, short cards, 3 epochs, all seeds: old values on facts the model had memorised or not."""
    out = {}
    for m in MODELS + ["all"]:
        rows = [r for k in (MODELS if m == "all" else [m]) for t in SEEDS
                for r in read(RUNS / f"probe/{k if t == 'main' else f'{k}__{t}'}.jsonl") if r["condition"] == "P3"]
        out[m] = {}
        for name, want in [("memorised", True), ("not_memorised", False)]:
            xs = [r["label"] == "keeps_memorised" for r in rows if r["memorised"] == want]
            out[m][name] = {"old": sum(xs), "n": len(xs), "share": round(100 * st.mean(xs), 1)}
    return out


def plain(s):
    """Letters and digits only, with the broken ligatures of some PDFs repaired."""
    s = unicodedata.normalize("NFKC", s.replace("\u019f", "ti").replace("\u01a9", "tt")).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def copied_answers():
    """Share of answers to unanswerable questions that equal a training answer word for word (yes and no left out)."""
    cards = {plain(r["answer"]) for r in read(ROOT / "02_dataset/processed/train_preaudit.jsonl")} - {"yes", "no"}
    out = {}
    for m in MODELS:
        out[m] = {}
        for c in ["C0", "C1", "C2", "C3"]:
            xs = [plain(r["answer"]) in cards for t in (SEEDS if c in ("C2", "C3") else ["main"])
                  for r in run_rows(t, m, c) if TEST[r["id"]]["kind"] == "no_answer"]
            out[m][c] = round(100 * st.mean(xs), 1)
    return out


def invented_quotes():
    """Evidence cards: how often the quoted website line is in none of the website's documents.

    missing: not found word for word (spaces, case and punctuation ignored). far: in addition, no document holds at
    least half of the quote's three-word sequences, so the line is not a light rewording of a real one.
    in_passages: share of the quotes that stand in one of the five passages the model was given (RAG runs only).
    """
    docs = [r["text"] for r in read(ROOT / "02_dataset/cleaned/docs.jsonl")]
    # the index chunks hold the running text and the 174 tables written out as lines
    docs += [r.get("text", "") for r in read(ROOT / "03_experiments/c1_rag_only/index/pieas_meta.jsonl")]
    docs = [plain(d) for d in docs]
    solid = "|".join(d.replace(" ", "") for d in docs)
    tri = lambda t: {" ".join(t[i:i + 3]) for i in range(len(t) - 2)}  # noqa: E731
    doc_tri = [tri(d.split()) for d in docs]
    quote = re.compile(r'website says: "(.*?)"?\s*$', re.S)
    shown = {r["id"]: [plain(h["text"]).replace(" ", "") for h in r["hits"]] for r in read(RUNS / "retrieval.jsonl")}

    def check(answers):
        """answers: pairs of answer and test question id (None: no passages were shown)."""
        n = missing = far = total = seen = 0
        for a, i in answers:
            total += 1
            q = quote.search(a)
            if not q or not plain(q.group(1)):
                continue
            q = plain(q.group(1))
            n += 1
            seen += i is not None and any(q.replace(" ", "") in h for h in shown[i])
            if q.replace(" ", "") not in solid:
                missing += 1
                t = tri(q.split())
                far += not t or max(len(t & d) for d in doc_tri) < 0.5 * len(t)
        return {"answers": total, "quotes": n, "missing": round(100 * missing / n, 1), "far": round(100 * far / n, 1),
                "in_passages": round(100 * seen / n, 1) if answers[0][1] else None}
    out = {"training_cards": check([(r["answer"], None) for r in read(ROOT / "02_dataset/processed/train_long.jsonl")])}
    for m in MODELS:
        out[m] = {c: {k: check([(r["answer"], r["id"] if c == "C3" else None) for t in EVIDENCE_SEEDS[m] for r in run_rows(t, m, c)
                                if TEST[r["id"]]["kind"] == k and not r.get("hit_max_new")])
                      for k in ["answerable", "no_answer"]} for c in ["C2", "C3"]}
    return out


def retrieval_recall(miss):
    """Share of answerable questions for which search found the reference page, and the needed fact, in the top k.

    page: the reference page is among the passages. fact: the page is, or the passages hold the numbers of the
    reference answer (its first three, years left out) from another page, as in 04_evaluation/retrieval_miss_analysis.py.
    """
    years = {str(y) for y in range(2015, 2030)}
    rank = {r["id"]: r["rank"] or 999 for r in miss}
    out = {"n": len(miss)}
    for k, name in [(5, "retrieval.jsonl"), (10, "retrieval_top10.jsonl")]:
        text = {r["id"]: " ".join(h["text"] for h in r["hits"]) for r in read(RUNS / name)}
        page = {i: r <= k for i, r in rank.items()}

        def numbers(i):
            xs = [x.rstrip(",") for x in re.findall(r"\d[\d,]*(?:\.\d+)?", TEST[i]["gold_answer"])]
            xs = list(dict.fromkeys(x for x in xs if len(x) >= 2 and x not in years))[:3]
            return bool(xs) and all(x in text[i] for x in xs)
        out[f"page{k}"] = round(100 * st.mean(page.values()), 1)
        out[f"fact{k}"] = round(100 * st.mean(page[i] or numbers(i) for i in page), 1)
    return out


def judge_agreement():
    """Same label, Cohen's kappa and leniency over all judged answers; the diverged runs (blank answers) are left out."""
    pairs, gap = {"answerable": [], "no_answer": [], "guardrail": []}, {m: [] for m in MODELS}
    for f in sorted((J3 / "oss").glob("*/*/C*.jsonl")):
        tag, m, c = f.parts[-3], f.parts[-2], f.stem
        if f"{m}/{tag}" in DIVERGED:
            continue
        a, b = pts("oss", tag, m, c), pts("granite", tag, m, c)
        for i in a.keys() & b.keys():
            pairs[TEST[i]["kind"]].append((a[i], b[i]))
            gap[m].append(b[i] - a[i])

    def stats(xs):
        same = sum(x == y for x, y in xs) / len(xs)
        chance = sum((sum(x == v for x, _ in xs) / len(xs)) * (sum(y == v for _, y in xs) / len(xs)) for v in (0, 50, 100))
        return {"same": round(100 * same, 1), "kappa": round((same - chance) / (1 - chance), 3), "n": len(xs)}
    out = {k: stats(v) for k, v in pairs.items()}
    out["all"] = stats([p for v in pairs.values() for p in v])
    return out, {m: round(st.mean(v), 1) for m, v in gap.items()}


def main():
    N = {}
    rng = random.Random(2026)

    # ---- data ----
    idx = json.load(open(ROOT / "03_experiments/c1_rag_only/index/index_info.json"))
    train = read(ROOT / "02_dataset/processed/train_preaudit.jsonl")
    words = sorted(len(r["answer"].split()) for r in train)
    # the training pairs: text pairs of synthesis run "full" + table pairs of run "tables2"
    synth = [r for tag, kind in [("full", "text"), ("tables2", "table")]
             for r in read(ROOT / f"02_dataset/synth/{tag}/pairs.jsonl") if r["source_kind"] == kind]
    facts = {(r["source_kind"], r["fact_id"]) for r in synth}
    dedup = json.load(open(ROOT / "02_dataset/processed/dedup_log.json"))
    synth_model = json.load(open(ROOT / "02_dataset/synth/full/synth_info.json"))["synth_model"]
    tinfo = json.load(open(ROOT / "04_evaluation/test_questions/test_set_info.json"))
    N["data"] = {
        "docs": idx["docs"], "chunks": idx["chunks"], "chunks_text": idx["chunks_by_kind"]["text"],
        "chunks_table": idx["chunks_by_kind"]["table"], "chunk_tokens_max": idx["chunk_tokens_max"],
        "chunk_overlap": idx["chunk_overlap_tokens"], "embed_model": idx["embed_model"],
        "train_cards": len(train), "facts_synth": len(facts), "pairs_synth": len(synth),
        "facts_train": dedup["train"]["facts"],
        "synth_model": synth_model, "answer_words_median": st.median(words),
        "test_total": tinfo["n"], "setA": tinfo["set_A"], "setB": tinfo["set_B"],
        "setB_no_answer_sub": tinfo["set_B_no_answer_sub_kinds"], "setB_platforms": tinfo["set_B_platforms"],
        "probe_items": len(read(RUNS / "probe/items.jsonl")),
    }
    miss = json.load(open(RUNS / "retrieval_misses.json"))
    N["retrieval"] = retrieval_recall(miss)

    # ---- training runs ----
    runs = {}
    gpu_min = 0
    for f in sorted((ROOT / "03_experiments/adapters").glob("*/*/run_info.json")):
        ri = json.load(open(f))
        if "pilot" in f.parent.name:
            continue
        gpu_min += ri.get("minutes") or 0
        hc = ri.get("health_check", {})
        runs[f"{f.parent.parent.name}/{f.parent.name}"] = {
            "val_exact": hc.get("adapter_number_exact"), "val_numbers": hc.get("number_questions"),
            "base_exact": hc.get("base_number_exact"), "base_idk": hc.get("base_says_idk"),
            "adapter_idk": hc.get("adapter_says_idk"), "val_questions": hc.get("val_questions"),
            "minutes": ri.get("minutes")}
    N["runs"] = runs
    N["train_gpu_hours"] = round(gpu_min / 60, 1)
    ri = json.load(open(ROOT / "03_experiments/adapters/llama/v2_e3_s1/run_info.json"))
    N["lora"], N["optim"] = ri["lora"], ri["optim"]

    # ---- main 2x2 (mean of the two judges) ----
    summ = json.load(open(J3 / "summary.json"))
    main = {}
    for m in MODELS:
        main[m] = {}
        for c in ["C0", "C1"]:
            d = item_scores("main", m, c)
            main[m][c] = {k: score(d, k) for k in ["answerable", "no_answer", "guardrail"]}
            main[m][c].update({"ansA": score(d, "answerable", "A"), "ansB": score(d, "answerable", "B")})
        for c in ["C2", "C3"]:
            d = seed_avg(m, c)
            main[m][c] = {k: score(d, k) for k in ["answerable", "no_answer", "guardrail"]}
            main[m][c].update({"ansA": score(d, "answerable", "A"), "ansB": score(d, "answerable", "B")})
            for k in ["answerable", "no_answer"]:
                per = [summ[f"{t}/{m}/{c}"][k]["mean_of_judges"] for t in SEEDS]
                main[m][c][k + "_min"], main[m][c][k + "_max"] = min(per), max(per)
    N["main"] = main

    # per-judge main scores (appendix)
    pj = {}
    for judge in ["oss", "granite"]:
        pj[judge] = {}
        for m in MODELS:
            pj[judge][m] = {}
            for c in ["C0", "C1", "C2", "C3"]:
                d = item_scores("main", m, c, judge) if c in ("C0", "C1") else seed_avg(m, c, judge)
                pj[judge][m][c] = {k: score(d, k) for k in ["answerable", "no_answer"]}
    N["per_judge"] = pj

    # ---- paired tests ----
    tests = {}
    for judge in ["mean", "oss", "granite"]:
        tests[judge] = {}
        for m in MODELS:
            C0, C1 = item_scores("main", m, "C0", judge), item_scores("main", m, "C1", judge)
            C2, C3 = seed_avg(m, "C2", judge), seed_avg(m, "C3", judge)
            ans = [i for i in C0 if TEST[i]["kind"] == "answerable" and all(i in d for d in (C1, C2, C3))]
            na = [i for i in C0 if TEST[i]["kind"] == "no_answer" and all(i in d for d in (C1, C2, C3))]
            tests[judge][m] = {
                "C2-C0": boot_paired([C2[i] - C0[i] for i in ans], rng),
                "C2-C1": boot_paired([C2[i] - C1[i] for i in ans], rng),
                "C3-C1": boot_paired([C3[i] - C1[i] for i in ans], rng),
                "C3-C2": boot_paired([C3[i] - C2[i] for i in ans], rng),
                "interaction": boot_paired([(C3[i] - C2[i]) - (C1[i] - C0[i]) for i in ans], rng),
                "rag_gain_base": round(sum(C1[i] - C0[i] for i in ans) / len(ans), 1),
                "rag_gain_ft": round(sum(C3[i] - C2[i] for i in ans) / len(ans), 1),
                "NA_C2-C1": boot_paired([C2[i] - C1[i] for i in na], rng),
                "NA_C3-C1": boot_paired([C3[i] - C1[i] for i in na], rng),
            }
    N["tests"] = tests

    # ---- epochs, extras, top-10 ----
    def run_score(tag, m, c, kind):
        return summ[f"{tag}/{m}/{c}"][kind]["mean_of_judges"]

    ep = {}
    for m in MODELS:
        ep[m] = {}
        for e, tag in [(1, "v2_e1_s1"), (10, "v2_e10_s1")]:
            ep[m][e] = {"ans_C2": run_score(tag, m, "C2", "answerable"), "na_C2": run_score(tag, m, "C2", "no_answer"),
                        "ans_C3": run_score(tag, m, "C3", "answerable"), "val_exact": runs[f"{m}/{tag}"]["val_exact"]}
        ep[m][3] = {"ans_C2": main[m]["C2"]["answerable"], "na_C2": main[m]["C2"]["no_answer"],
                    "ans_C3": main[m]["C3"]["answerable"],
                    "val_exact": round(st.mean(runs[f"{m}/v2_e3_s{s}"]["val_exact"] for s in (1, 2, 3)))}
    N["epochs"] = ep
    N["extras"] = {
        "idk": {c: {k: run_score("idk_e3_s1", "llama", c, k) for k in ["answerable", "no_answer", "guardrail"]} for c in ["C2", "C3"]},
        "long": {c: {k: run_score("long_e3_s1", "llama", c, k) for k in ["answerable", "no_answer"]} for c in ["C2", "C3"]},
        "top10": {m: {c: {k: run_score("top10", m, c, k) for k in ["answerable", "no_answer"]} for c in ["C1", "C3"]} for m in MODELS},
        "top5_s1": {m: {c: {k: run_score("main", m, c, k) for k in ["answerable", "no_answer"]} for c in ["C1", "C3"]} for m in MODELS},
        "idk_cards": len(read(ROOT / "02_dataset/processed/train_idk.jsonl")) - len(train),
    }
    t10 = {}
    for m in MODELS:
        a, b = item_scores("main", m, "C1"), item_scores("top10", m, "C1")
        ids = [i for i in a if i in b and TEST[i]["kind"] == "answerable"]
        t10[m] = boot_paired([b[i] - a[i] for i in ids], rng)
    N["extras"]["top10_test_C1"] = t10
    long_mean = st.mean(run_score("long_e3_s1", "llama", c, "answerable") for c in ["C2", "C3"])
    std_mean = st.mean(run_score(t, "llama", c, "answerable") for t in SEEDS for c in ["C2", "C3"])
    N["extras"]["long_gate"] = {"long": round(long_mean, 1), "standard": round(std_mean, 1), "diff": round(long_mean - std_mean, 1)}

    # ---- stale: single document ----
    ps = json.load(open(RUNS / "probe/summary.json"))
    keep = lambda k: ps[k]["labels"]["P3"].get("keeps_memorised", 0)
    single = {}
    for m in MODELS:
        e3 = [keep(m), keep(f"{m}/v2_e3_s2"), keep(f"{m}/v2_e3_s3")]
        single[m] = {"base": ps[m]["labels"]["P1"].get("keeps_memorised", 0),
                     "e1": keep(f"{m}/v2_e1_s1") if f"{m}/v2_e1_s1" in ps else None,
                     "e3_mean": round(st.mean(e3), 1), "e3_min": min(e3), "e3_max": max(e3),
                     "e10": keep(f"{m}/v2_e10_s1") if f"{m}/v2_e10_s1" in ps else None,
                     "follow_base": ps[m]["labels"]["P1"].get("follows_document", 0),
                     "n": ps[m]["n_items"]}
    N["stale_single"] = single

    # ---- stale: old vs new document ----
    p2 = json.load(open(RUNS / "probe2/summary.json"))
    two = {}
    for m in MODELS:
        v = p2[f"{m}/v2_e3 (seeds pooled)"]
        two[m] = {"mem_base": round(100 * v["memorised"]["old_rate_base"], 1), "mem_ft": round(100 * v["memorised"]["old_rate_finetuned"], 1),
                  "not_base": round(100 * v["not_memorised"]["old_rate_base"], 1), "not_ft": round(100 * v["not_memorised"]["old_rate_finetuned"], 1),
                  "n_mem": v["memorised"]["n"], "n_not": v["not_memorised"]["n"],
                  "effect": round(100 * v["effect"], 1), "lo": round(100 * v["effect_95ci"][0], 1), "hi": round(100 * v["effect_95ci"][1], 1),
                  "old_first": round(100 * v["finetuned_old_rate_by_order"]["old_first"], 1),
                  "new_first": round(100 * v["finetuned_old_rate_by_order"]["new_first"], 1)}
        for e, tag in [(1, "v2_e1_s1"), (10, "v2_e10_s1")]:
            k = f"{m}/{tag}"
            if k in p2 and p2[k]["memorised"]["n"]:
                two[m][f"mem_ft_e{e}"] = round(100 * p2[k]["memorised"]["old_rate_finetuned"], 1)
    N["stale_two"] = two

    N["evidence_cards"] = evidence_cards(ps, p2)
    N["refusal_by_type"] = refusal_by_type()
    N["literal_idk"] = literal_idk()
    N["by_retrieval"] = by_retrieval()
    N["stale_by_card"] = stale_by_card()
    N["stale_by_memory"] = stale_by_memory()
    N["copied_answers"] = copied_answers()
    N["invented_quotes"] = invented_quotes()
    N["year_swap"] = json.load(open(ROOT / "04_evaluation/runs_review/year_swap/summary.json"))   # stale_probe.py

    # ---- judges ----
    agreement, leniency = judge_agreement()
    N["judges"] = {
        "pilot": {j: json.load(open(J3 / j / "pilot_summary.json"))["agreement_with_exact_match"] for j in ["oss", "granite"]},
        "pilot_n": json.load(open(J3 / "oss" / "pilot_summary.json"))["n"],
        "agreement": agreement, "leniency": leniency,
    }

    # ---- failed / skipped, from the queue log ----
    log = (RUNS / "logs/progress.txt").read_text()
    N["gates"] = [l[20:] for l in log.splitlines() if "gate:" in l]
    out = Path(__file__).with_name("paper_numbers.json")
    out.write_text(json.dumps(N, indent=1) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
