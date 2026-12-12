"""Why does search miss the gold page? Diagnostic only: retrieval stays frozen (Dec 4).
For each answerable test item: is the gold page in the index, where does it rank among all 1,079
chunks, and do the top 5 hold the gold numbers from another page.
Run:  CUDA_VISIBLE_DEVICES= .venv/bin/python 04_evaluation/retrieval_miss_analysis.py 04_evaluation/runs/retrieval_misses.json
"""
import json, re, sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/03_experiments/c1_rag_only")
from retriever import Retriever

read = lambda p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
test = {t["id"]: t for t in read(f"{ROOT}/04_evaluation/test_questions/test_set.jsonl")}
ret = {r["id"]: r["hits"] for r in read(f"{ROOT}/04_evaluation/runs/retrieval.jsonl")}
manifest = read(f"{ROOT}/02_dataset/raw/manifest.jsonl")
docs = read(f"{ROOT}/02_dataset/cleaned/docs.jsonl")

def norm(u): return unquote(re.sub(r"^https?://(www\.)?", "", (u or "").strip())).rstrip("/").lower()
def same(g, u): return bool(g) and (u == g or u.startswith(g) or (g.startswith(u) and len(u) > 25))
def found(t, urls):
    g = norm(t["gold_url"])
    return any(same(g, norm(u)) for u in urls) or ("faqs" in g and any("closingmerit" in norm(u) for u in urls))

YEARS = {str(y) for y in range(2015, 2030)}
R = Retriever()
meta = R.meta
ans = [i for i, t in test.items() if t["kind"] == "answerable"]
rows = []
for i in ans:
    t = test[i]; g = norm(t["gold_url"])
    top5 = ret[i]
    hit = found(t, [h["url"] for h in top5])
    in_index = any(same(g, norm(m["url"])) for m in meta)
    in_clean = any(same(g, norm(d["url"])) for d in docs)
    man = [m for m in manifest if same(g, norm(m.get("final_url") or m["url"])) or same(g, norm(m["url"]))]
    rank = None
    if in_index:
        allhits = R.retrieve_with_metadata(t["question"], k=len(meta))
        for h in allhits:
            if found(t, [h["url"]]):
                rank = h["rank"]; break
    nums = [n.rstrip(",") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t["gold_answer"])]
    nums = list(dict.fromkeys(n for n in nums if len(n) >= 2 and n not in YEARS))     # in order of appearance
    top_text = " ".join(h["text"] for h in top5)
    fact_elsewhere = bool(nums) and all(n in top_text for n in nums[:3])
    q = t["question"]
    roman_urdu = bool(re.search(r"\b(hai|hy|hoti|kya|ka|ki|ke|mein|nhi|nahi|yaar|kar|hoga|hojaye|bhi|ko|se)\b", q.lower()))
    rows.append({"id": i, "set": t["set"], "hit": hit, "in_index": in_index, "in_clean": in_clean,
                 "manifest_status": [m.get("status") for m in man], "quarantined": any(m.get("quarantined") for m in man),
                 "rank": rank, "fact_elsewhere": fact_elsewhere, "q_words": len(q.split()), "roman_urdu": roman_urdu,
                 "gold_url": t["gold_url"], "question": q, "top_urls": [h["url"] for h in top5],
                 "gold_kind": "pdf" if g.endswith(".pdf") else "html"})
json.dump(rows, open(sys.argv[1], "w"), indent=1)
print("saved", len(rows))
