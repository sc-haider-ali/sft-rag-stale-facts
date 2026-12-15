"""What depends on the files from the folder that robots.txt disallows (docs/deviations.md, entry 37a), and the stale probes
without them. Run:  .venv/bin/python 05_analysis/review_robots_counts.py   -> 05_analysis/review_robots_counts.json
"""
import json
import statistics as st
from collections import Counter
from pathlib import Path

from paper_numbers import EVIDENCE_SEEDS, MODELS, RUNS, SEEDS, TEST, read

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "02_dataset"


def main():
    man = [r for r in read(D / "raw/manifest.jsonl") if r.get("robots_override")]
    docs = read(D / "cleaned/docs.jsonl")
    gone = {d["id"] for d in docs if d.get("robots_override")}
    urls = {r["url"] for r in man}
    dropped = read(D / "cleaned/dropped.jsonl")
    meta = read(ROOT / "03_experiments/c1_rag_only/index/pieas_meta.jsonl")
    cards, val = read(D / "processed/train_preaudit.jsonl"), read(D / "processed/val_preaudit.jsonl")
    neg = {r["neg_id"]: r for r in read(D / "synth/negatives/checked.jsonl")}
    used = [r for r in read(D / "processed/train_neg.jsonl") if r.get("doc_id") is None]
    ret = read(RUNS / "retrieval.jsonl")
    bad = lambda h: h["chunk_id"].split(":")[0] in gone  # noqa: E731
    hit = [r for r in ret if any(map(bad, r["hits"]))]
    out = {"files requested": len(man), "missing (404)": sum(r["status"] == 404 for r in man),
           "downloaded, not stored": sum(r["status"] == 200 and not r.get("local_file") for r in man),
           "quarantined (names)": sum(bool(r.get("quarantined")) for r in man),
           "dropped in cleaning": dict(Counter(r["reason"] for r in dropped if r["url"] in urls)),
           "documents": [len(gone), len(docs)],
           "of these, text also on an allowed page of the site": len({r["duplicate_of"] for r in dropped if r.get("duplicate_of") in gone and r["url"] not in urls}),
           "chunks": [sum(m["doc_id"] in gone for m in meta), len(meta)],
           "cards": [sum(c["doc_id"] in gone for c in cards), len(cards)],
           "facts": [len({c["fact_id"] for c in cards if c["doc_id"] in gone}), len({c["fact_id"] for c in cards})],
           "negative cards keys": sorted(used[0]) if used else None,
           "validation questions": [sum(c["doc_id"] in gone for c in val), len(val)],
           "test references that cite such a file": sum(any(u in (t["gold_url"] or "") for u in urls) for t in TEST.values()),
           "test questions with at least one such passage in the top five": [len(hit), len(ret)],
           "by kind": dict(Counter(TEST[r["id"]]["kind"] for r in hit)),
           "passages": [sum(bad(h) for r in ret for h in r["hits"]), sum(len(r["hits"]) for r in ret)]}
    ids = {r.get("neg_id") or r.get("pair_id") for r in used}
    out["negative cards written from such a file"] = [sum(neg[i]["doc_id"] in gone for i in ids if i in neg), len(used)]
    pair = {c["pair_id"]: c["doc_id"] for c in val}
    items = read(RUNS / "probe/items.jsonl")
    keep = {i["id"] for i in items if pair[i["pair_id"]] not in gone}
    out["probes"] = [len(items) - len(keep), len(items)]

    def stale(m, tag, ids):
        f = RUNS / f"probe/{m if tag == 'main' else f'{m}__{tag}'}.jsonl"
        xs = [r["label"] == "keeps_memorised" for r in read(f) if r["condition"] == "P3" and r["id"] in ids]
        return 100 * st.fmean(xs)
    every = {i["id"] for i in items}
    out["old value (%), one changed document: all probes -> without such files"] = {
        m: {name: " -> ".join(str(round(st.fmean(stale(m, t, x) for t in tags), 1)) for x in (every, keep))
            for name, tags in [("1 epoch", ["v2_e1_s1"]), ("3 epochs", SEEDS), ("10 epochs", ["v2_e10_s1"]), ("evidence", EVIDENCE_SEEDS[m])]
            if not (m == "gemma4" and name == "10 epochs")} for m in MODELS}
    (Path(__file__).parent / "review_robots_counts.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
