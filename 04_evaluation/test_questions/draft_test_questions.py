#!/usr/bin/env python3
"""Option D fallback (decided 2026-12-04): a model DRAFTS test questions; people check every one.

Use only if the Google Form does not bring enough human-written questions by the evening of
Dec 5. Whatever people did write stays, as the separate human-written set.

GOLDEN RULE 2. Test questions never go to an online AI. This script runs a local model on the
lab GPU and writes the drafts to files that only the human checkers open. Nobody who builds
the system (including any AI assistant) reads them. The script prints counts, never questions.

Drafter family (plan section 13): not Meta, Microsoft, Google (tested), Mistral (backup),
Alibaba (Qwen writes the training pairs: same writer for training and test would favour SFT),
or OpenAI (judge). Default: IBM Granite 4.0 H Small FP8 (Apache-2.0).

Steps
  1. Passages: chunks from the search index (official text + verified table rows), spread over
     documents; current admission material weighted up, old journal papers weighted down; at
     most MAX_PER_DOC passages per document.
  2. The drafter writes up to 2 questions per passage, worded the way a student would ask, each
     with a short answer and the exact line from the passage that proves it. It also writes
     plausible questions on topics the website does not cover (unanswerable candidates).
  3. Automatic filters: the evidence must be in the passage word for word; every number in the
     answer must be in the evidence; no "the passage/document" wording; no near-duplicates.
  4. A review sheet for the checkers: keep / fix / delete on every row (two checkers per row).

Outputs (04_evaluation/test_questions/drafts/, gitignored):
  drafts.jsonl          every draft that passed the filters
  review_sheet.csv      the same, with empty columns for the checkers (open in Google Sheets)
  draft_log.json        counts only

Run (lab GPU must be free):
  .venv-vllm/bin/python 04_evaluation/test_questions/draft_test_questions.py --dry-run
  .venv-vllm/bin/python 04_evaluation/test_questions/draft_test_questions.py
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "drafts"
DEFAULT_MODEL = "ibm-granite/granite-4.0-h-small-FP8"
FORBIDDEN_FAMILIES = ("llama", "meta-llama", "phi", "microsoft", "gemma", "google", "mistral",
                      "qwen", "gpt-oss", "openai")
MAX_PER_DOC = 3
MIN_WORDS = 60
SEED = 2026

UNANSWERABLE_TOPICS = [
    "cafeteria menu and meal prices", "Wi-Fi speed in hostels", "number of students who failed a course",
    "salary of faculty members", "parking fees for visitors", "gym opening hours", "laundry charges",
    "rank of PIEAS among Asian universities this year", "dress code at convocation", "bus fare for a single trip",
    "sports quota seats", "admission chances with a given test score", "names of students who topped a batch",
    "exact date of next year's entry test", "medical insurance provider", "number of books in the library",
]

PASSAGE_PROMPT = """You help build an exam that checks whether a chatbot knows facts about PIEAS (Pakistan Institute of Engineering and Applied Sciences).

Below is one passage from an official PIEAS document{year_note}.

Write up to 2 questions that a prospective or current PIEAS student might really ask, and that the passage alone answers.

Rules:
- Each question must stand on its own: name the programme, item and year when they matter. Never say "the passage", "the document" or "the table".
- Word it the way a student would ask a friend or the admissions office: plain and short.
- Prefer facts with a number, date, amount, deadline or rule.
- The answer is short: a number, date, name, yes/no, or one sentence.
- "evidence" is the exact line or sentence from the passage that contains the answer, copied character for character.
- Never ask about a person's private details (phone, email, CNIC, marks of a named person).
- If the passage has nothing a student would ask about, return {{"questions": []}}.

Return only JSON:
{{"questions": [{{"question": "...", "answer": "...", "evidence": "...", "type": "number|date|amount|yes_no|name|short_text"}}]}}

Passage:
\"\"\"
{passage}
\"\"\""""

UNANSWERABLE_PROMPT = """You help build an exam for a chatbot about PIEAS (Pakistan Institute of Engineering and Applied Sciences).
Write 3 different questions a student might ask about this topic: {topic}.
They should sound natural and specific to PIEAS. Do not answer them.
Return only JSON: {{"questions": ["...", "...", "..."]}}"""


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def numset(s: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in NUM_RE.findall(s)}


def squeeze(s: str) -> str:
    return " ".join(s.lower().split())


def grams(s: str, k: int = 5) -> set[str]:
    s = squeeze(s)
    return {s[i:i + k] for i in range(max(len(s) - k + 1, 1))}


def passage_weight(m: dict) -> float:
    url = (m.get("url") or "").lower()
    year = m.get("doc_year")
    w = 1.0
    if "admissions.pieas.edu.pk" in url:
        w *= 2.5
    if "pjnm.pieas.edu.pk" in url or "/publication/" in url:
        w *= 0.15                     # research papers: not what students ask about
    if year is None:
        w *= 1.0
    elif year >= 2025:
        w *= 3.0
    elif year >= 2022:
        w *= 1.5
    else:
        w *= 0.5
    if m["kind"] == "table":
        w *= 1.5
    return w


def pick_passages(n: int) -> list[dict]:
    rng = random.Random(SEED)
    meta = [m for m in read_jsonl(P.INDEX_META) if len(m["text"].split()) >= MIN_WORDS]
    # weighted sampling without replacement (Efraimidis-Spirakis keys)
    keyed = sorted(meta, key=lambda m: rng.random() ** (1.0 / passage_weight(m)), reverse=True)
    per_doc, out = Counter(), []
    for m in keyed:
        if per_doc[m["doc_id"]] >= MAX_PER_DOC:
            continue
        per_doc[m["doc_id"]] += 1
        out.append(m)
        if len(out) >= n:
            break
    return out


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    for cand in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            return json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def check(q: dict, passage: str) -> str | None:
    """None if the draft passes the automatic filters, else the reason."""
    question, answer, evidence = (str(q.get(k) or "").strip() for k in ("question", "answer", "evidence"))
    if not question or not answer or not evidence:
        return "missing_field"
    if not 5 <= len(question.split()) <= 40:
        return "question_length"
    if re.search(r"\b(passage|document|table above|text above|according to the)\b", question, re.I):
        return "refers_to_passage"
    if squeeze(evidence) not in squeeze(passage):
        return "evidence_not_verbatim"
    if not numset(answer) <= numset(evidence):
        return "answer_number_not_in_evidence"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n-passages", type=int, default=320, help="passages to draft from (~1.3 kept questions each)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--dry-run", action="store_true", help="pick passages and print counts; no model")
    args = ap.parse_args()

    if any(f in args.model.lower() for f in FORBIDDEN_FAMILIES):
        sys.exit(f"{args.model} belongs to a family already used in the study (plan section 13).")

    passages = pick_passages(args.n_passages)
    by_year = Counter(("none" if m.get("doc_year") is None else ">=2025" if m["doc_year"] >= 2025
                       else "2022-24" if m["doc_year"] >= 2022 else "older") for m in passages)
    print(f"passages picked: {len(passages)} from {len({m['doc_id'] for m in passages})} documents; "
          f"kinds {dict(Counter(m['kind'] for m in passages))}; years {dict(by_year)}")
    if args.dry_run:
        return

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, max_model_len=8192, max_num_seqs=32, gpu_memory_utilization=args.gpu_mem,
              seed=SEED)
    sp = SamplingParams(temperature=0.4, top_p=0.9, max_tokens=1200, seed=SEED)

    convs = []
    for m in passages:
        note = f" (document year: {m['doc_year']})" if m.get("doc_year") else ""
        convs.append([{"role": "user", "content": PASSAGE_PROMPT.format(passage=m["text"], year_note=note)}])
    outs = llm.chat(convs, sp)

    drafts, reasons, seen = [], Counter(), []
    for m, o in zip(passages, outs):
        obj = parse_json(o.outputs[0].text)
        items = obj.get("questions", []) if isinstance(obj, dict) else []
        if obj is None:
            reasons["unparsable_output"] += 1
        for q in items if isinstance(items, list) else []:
            if not isinstance(q, dict):
                reasons["bad_item"] += 1
                continue
            why = check(q, m["text"])
            if why is None:
                g = grams(q["question"])
                if any(len(g & s) / len(g | s) >= 0.6 for s in seen):
                    why = "near_duplicate"
                else:
                    seen.append(g)
            if why:
                reasons[why] += 1
                continue
            drafts.append({"id": f"D{len(drafts) + 1:04d}", "question": q["question"].strip(),
                           "answer": str(q["answer"]).strip(), "evidence": q["evidence"].strip(),
                           "type": q.get("type", ""), "answerable": True, "source_url": m.get("url"),
                           "doc_year": m.get("doc_year"), "chunk_id": m["chunk_id"], "drafter": args.model})

    convs = [[{"role": "user", "content": UNANSWERABLE_PROMPT.format(topic=t)}] for t in UNANSWERABLE_TOPICS]
    n_unans = 0
    for t, o in zip(UNANSWERABLE_TOPICS, llm.chat(convs, sp)):
        obj = parse_json(o.outputs[0].text)
        for qq in (obj or {}).get("questions", []) if isinstance(obj, dict) else []:
            if isinstance(qq, str) and 5 <= len(qq.split()) <= 40:
                n_unans += 1
                drafts.append({"id": f"U{n_unans:04d}", "question": qq.strip(), "answer": "(not in PIEAS documents)",
                               "evidence": "", "type": "unanswerable", "answerable": False, "source_url": "",
                               "doc_year": None, "chunk_id": "", "drafter": args.model, "topic": t})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "drafts.jsonl").open("w", encoding="utf-8") as f:
        for d in drafts:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    cols = ["id", "question", "answer", "evidence", "source_url", "doc_year", "type", "answerable",
            "checker_1_decision (keep/fix/delete)", "checker_1_fixed_question", "checker_1_fixed_answer",
            "checker_2_decision (keep/fix/delete)", "checker_2_note"]
    with (OUT_DIR / "review_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for d in drafts:
            w.writerow([d["id"], d["question"], d["answer"], d["evidence"], d["source_url"], d["doc_year"],
                        d["type"], d["answerable"], "", "", "", "", ""])
    log = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "drafter": args.model,
           "passages": len(passages), "drafts_kept": sum(d["answerable"] for d in drafts),
           "unanswerable_candidates": n_unans, "filtered_out": dict(reasons),
           "types": dict(Counter(d["type"] for d in drafts))}
    (OUT_DIR / "draft_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))   # counts only, never the questions


if __name__ == "__main__":
    main()
