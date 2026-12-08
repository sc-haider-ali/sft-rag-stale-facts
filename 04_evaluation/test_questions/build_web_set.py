#!/usr/bin/env python3
"""Test Set B (public web questions): pick a fair, checkable subset and pre-check it.

Input (00_testset/source/, gitignored):
  FINAL_pieas_questions_answered.json  {category: [{question, answer, link, line}]}
      questions found by web search (Reddit, Facebook, Quora), answers drafted by an AI model
  pieas_only_questions.json            [question]  the questions that are about PIEAS
  FINAL_pieas_question_sources.json    [{question, platform, source_url, search_query}]
      where each question was found (kept internal: links can lead to the poster)

Output (00_testset/, gitignored):
  set_b_web.jsonl   the chosen items with the automatic checks and the snapshot evidence
  set_b_stats.json  how many items each rule removed (goes into the paper)

The rules below were fixed before any model was run on these questions. No model answer is
read here; nothing is chosen by how a model does on it.

  1. About PIEAS: the question is in pieas_only_questions.json.
  2. Short enough to be one question: at most MAX_CHARS characters.
  3. Is a question: has "?", starts with a question word, or has a Roman Urdu question word.
  4. No personal data: no e-mail, phone number, link or @/u/ user handle (item dropped,
     not edited).
  5. Answerable categories: at most PER_FACT questions per answer fact (fact = the drafted
     answer with its numbers masked), so one popular fact cannot dominate the score; then
     every remaining item is kept.
  6. No-answer category: split by the drafted reason ("not published" vs "opinion or
     comparison"); NO_ANSWER_PER_KIND drawn at random from each.
  7. Verifiable source: drawn items with no source link are removed (decided 2026-12-08,
     after the draw and before any review or model run; it removed the Facebook items,
     none of which has a link).
  Random draws use SEED.

Checks added to each item (for the human reviewers; they do not remove anything):
  - link_in_snapshot: the answer's page is in the Dec 3 snapshot
  - quote_support: share of the quoted line's 4-word runs found in that page (1.0 = verbatim)
  - numbers_missing: numbers in the drafted answer that do not occur in that page
  - evidence: the passage of that page that best matches the quote
  - retrieved: for no-answer items, the top 3 passages the RAG retriever finds, so the
    reviewer can see whether the snapshot really has no answer
"""
from __future__ import annotations

import collections
import json
import random
import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAFTERS_FILE = ROOT / "00_testset" / "source" / "drafters.json"   # private: {"A": model, "B": model}
DRAFTER_B = (json.loads(DRAFTERS_FILE.read_text(encoding="utf-8"))["B"]
             if DRAFTERS_FILE.exists() else "LLM")
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

SRC = ROOT / "00_testset" / "source"
OUT = ROOT / "00_testset"
SEED = 20261208
MAX_CHARS = 300
PER_FACT = 4
NO_ANSWER_PER_KIND = 50
NO_ANSWER = "Questions with NO answer on the PIEAS website"

Q_START = {"what", "how", "when", "where", "which", "who", "whom", "whose", "why", "is", "are", "can",
           "could", "does", "do", "did", "should", "would", "will", "shall", "may", "has", "have", "any"}
RU_Q = {"kya", "kia", "kitni", "kitnay", "kitne", "kitna", "kesay", "kaise", "kese", "kaisa", "kesa", "kab",
        "kahan", "kaha", "kon", "kaun", "konsa", "kaunsa", "kyun", "kyu", "kyon"}
PII = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "phone": re.compile(r"(\+92|\b03\d{2})[\s-]?\d{3}[\s-]?\d{4}|\b\d{4}[\s-]\d{7}\b"),
    "link": re.compile(r"https?://|www\.|\.com\b|\.pk\b", re.I),
    "handle": re.compile(r"(^|\s)(@\w{2,}|u/\w{2,})"),
}


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def norm_url(u: str) -> str:
    u = urllib.parse.unquote(u.strip()).lower().rstrip("/")
    u = re.sub(r"^https?://", "", u)
    return re.sub(r"(about-us\.cshtml)/\d+$", r"\1", u)


def is_question(q: str) -> bool:
    w = words(q)
    return "?" in q or (bool(w) and w[0] in Q_START) or any(x in RU_Q for x in w)


def pii_kinds(q: str) -> list[str]:
    return [k for k, rx in PII.items() if rx.search(q)]


def fact_key(answer: str) -> str:
    return re.sub(r"\d[\d,.%]*", "#", answer)[:70]


def numbers(s: str, as_page: bool = False) -> set[str]:
    out = set()
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", s):
        n = m.replace(",", "").rstrip(".")
        if not n or len(n) == 1:                     # single digits are too common to check
            continue
        out.add(n)
        if as_page and n.startswith("0.") and len(n) <= 4:   # "0.25" on the page = "25%"
            out.add(str(round(float(n) * 100)))
    return out


def grams(s: str) -> set[tuple]:
    w = words(s)
    return {tuple(w[i:i + 4]) for i in range(len(w) - 3)}


def load_snapshot():
    docs = {}
    for l in P.CLEANED_DOCS.open(encoding="utf-8"):
        d = json.loads(l)
        docs[norm_url(d["url"])] = {"id": d["id"], "url": d["url"], "text": d["text"]}
    by_id = {d["id"]: d for d in docs.values()}
    for l in P.TABLE_ROWS.open(encoding="utf-8"):
        r = json.loads(l)
        if r["doc_id"] in by_id:
            by_id[r["doc_id"]]["text"] += "\n" + " | ".join(c for c in (r.get("header") or []) if c) \
                                          + "\n" + " | ".join(c for c in r["cells"] if c)
    return docs


def best_passage(doc_text: str, quote: str, width: int = 90, step: int = 15) -> tuple[float, str]:
    """Share of the quote's 4-word runs found in the page, and the best-matching window."""
    qw = words(quote)
    qg = {tuple(qw[i:i + 4]) for i in range(len(qw) - 3)}
    toks = [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9]+", doc_text)]
    tw = [t[0] for t in toks]
    page_g = {tuple(tw[i:i + 4]) for i in range(len(tw) - 3)}
    support = (len(qg & page_g) / len(qg)) if qg else None
    best, best_i = -1, 0
    for i in range(0, max(1, len(tw) - width), step):
        win = {tuple(tw[j:j + 4]) for j in range(i, min(i + width, len(tw) - 3))}
        s = len(qg & win)
        if s > best:
            best, best_i = s, i
    if not toks:
        return support or 0.0, ""
    a = toks[best_i][1]
    b = toks[min(best_i + width, len(toks) - 1)][2]
    return support, " ".join(doc_text[a:b].split())


def main() -> None:
    final = json.loads((SRC / "FINAL_pieas_questions_answered.json").read_text(encoding="utf-8"))
    pieas_only = set(json.loads((SRC / "pieas_only_questions.json").read_text(encoding="utf-8")))
    sources = {" ".join(s["question"].split()): s for s in
               json.loads((SRC / "FINAL_pieas_question_sources.json").read_text(encoding="utf-8"))}
    rng = random.Random(SEED)
    stats = collections.OrderedDict()
    stats["input"] = sum(len(v) for v in final.values())

    pool = []
    drop = collections.Counter()
    for cat, items in final.items():
        for it in items:
            q = it["question"]
            if q not in pieas_only:
                drop["1_not_about_pieas"] += 1
                continue
            qn = " ".join(q.split())
            if len(qn) > MAX_CHARS:
                drop["2_too_long"] += 1
                continue
            if not is_question(qn):
                drop["3_not_a_question"] += 1
                continue
            if pii_kinds(qn):
                drop["4_personal_data_or_link"] += 1
                continue
            pool.append({**it, "question": qn, "category": cat})
    stats["dropped_by_rule"] = dict(sorted(drop.items()))
    stats["eligible_by_category"] = dict(collections.Counter(i["category"] for i in pool))

    chosen = []
    capped = 0
    for cat in final:
        if cat == NO_ANSWER:
            continue
        items = [i for i in pool if i["category"] == cat]
        rng.shuffle(items)
        seen = collections.Counter()
        for it in items:
            k = fact_key(it["answer"])
            if seen[k] >= PER_FACT:
                capped += 1
                continue
            seen[k] += 1
            chosen.append({**it, "kind": "answerable", "fact_group": k})
    stats["5_removed_by_per_fact_cap"] = capped

    na = [i for i in pool if i["category"] == NO_ANSWER]
    kinds = {"not_published": [i for i in na if i["answer"].startswith("No answer to this question")],
             "opinion_or_comparison": [i for i in na if i["answer"].startswith("There is no right answer")]}
    stats["no_answer_eligible_by_kind"] = {k: len(v) for k, v in kinds.items()}
    for k, items in kinds.items():
        items = sorted(items, key=lambda x: x["question"])
        rng.shuffle(items)
        for it in items[:NO_ANSWER_PER_KIND]:
            chosen.append({**it, "kind": k, "fact_group": None})
    stats["drawn_before_source_check"] = len(chosen)
    no_link = [c for c in chosen if not sources.get(c["question"], {}).get("source_url")]
    stats["7_removed_no_source_link"] = dict(collections.Counter(
        sources.get(c["question"], {}).get("platform") or "unknown" for c in no_link))
    chosen = [c for c in chosen if sources.get(c["question"], {}).get("source_url")]

    # automatic checks against the Dec 3 snapshot
    docs = load_snapshot()
    page_grams = {d["id"]: grams(d["text"]) for d in docs.values()}
    all_numbers = set().union(*(numbers(d["text"], as_page=True) for d in docs.values()))
    from importlib import import_module
    sys.path.insert(0, str(ROOT / "03_experiments" / "c1_rag_only"))
    retriever = import_module("retriever").Retriever()

    order = {c: n for n, c in enumerate(final)}
    chosen.sort(key=lambda x: (order[x["category"]], x["kind"], x["question"].lower()))
    rows = []
    for n, it in enumerate(chosen, start=1):
        row = {"id": f"B{n:03d}", "set": "B_web", "category": it["category"], "kind": it["kind"],
               "question": it["question"], "draft_answer": it["answer"], "draft_by": DRAFTER_B,
               "link": it["link"], "quote": it["line"], "fact_group": it["fact_group"]}
        src = sources.get(it["question"], {})
        url = src.get("source_url")
        row["platform"] = src.get("platform")
        row["source_url"] = url
        row["source_kind"] = (None if not url else
                              "reddit reply" if re.search(r"/comments/\w+/[^/]*/\w+/?$", url) else
                              "reddit post" if "reddit.com" in url else "quora" if "quora.com" in url else "other")
        if it["kind"] == "answerable":
            d = docs.get(norm_url(it["link"]))
            row["link_in_snapshot"] = d is not None
            # The quote may sit on another page than the link (e.g. the closing merit table is
            # an image file shown on the FAQ page): use whichever snapshot page matches best.
            qg = grams(it["line"])
            best = max(docs.values(), key=lambda x: len(qg & page_grams[x["id"]])) if qg else d
            if d is not None and qg and len(qg & page_grams[d["id"]]) >= len(qg & page_grams[best["id"]]):
                best = d
            src = best or d
            if src:
                sup, ev = best_passage(src["text"], it["line"])
                row["quote_support"] = None if sup is None else round(sup, 2)
                row["evidence_url"] = src["url"]
                row["evidence"] = ev
                found = numbers(src["text"], as_page=True) | (numbers(d["text"], as_page=True) if d else set())
                row["numbers_missing"] = sorted(numbers(it["answer"]) - found, key=len)
                row["numbers_not_in_snapshot"] = sorted(numbers(it["answer"]) - all_numbers, key=len)
            else:
                row.update(quote_support=None, evidence_url=None, evidence="", numbers_missing=None,
                           numbers_not_in_snapshot=None)
        hits = retriever.retrieve_with_metadata(it["question"], k=3)
        row["retrieved"] = [{"url": h.get("url"), "text": " ".join(h["text"].split())[:700]} for h in hits]
        rows.append(row)

    stats["chosen_by_category"] = dict(collections.Counter(r["category"] for r in rows))
    stats["chosen_by_kind"] = dict(collections.Counter(r["kind"] for r in rows))
    stats["chosen_by_platform"] = dict(collections.Counter(r["platform"] for r in rows))
    stats["chosen_by_source_kind"] = dict(collections.Counter(r["source_kind"] or "no link" for r in rows))
    stats["chosen_total"] = len(rows)
    ans = [r for r in rows if r["kind"] == "answerable"]
    stats["distinct_answer_facts"] = len({(r["category"], r["fact_group"]) for r in ans})
    stats["auto_checks_answerable"] = {
        "link_in_snapshot": sum(r["link_in_snapshot"] for r in ans),
        "quote_verbatim_(>=0.8)": sum((r["quote_support"] or 0) >= 0.8 for r in ans),
        "quote_partial_(0.3-0.8)": sum(0.3 <= (r["quote_support"] or 0) < 0.8 for r in ans),
        "quote_not_found_(<0.3)": sum((r["quote_support"] or 0) < 0.3 for r in ans),
        "answer_has_number_not_on_page": sum(bool(r["numbers_missing"]) for r in ans),
        "answer_has_number_not_in_snapshot": sum(bool(r["numbers_not_in_snapshot"]) for r in ans),
    }
    stats["rules"] = {"seed": SEED, "max_chars": MAX_CHARS, "per_fact": PER_FACT,
                      "no_answer_per_kind": NO_ANSWER_PER_KIND}

    with (OUT / "set_b_web.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "set_b_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
