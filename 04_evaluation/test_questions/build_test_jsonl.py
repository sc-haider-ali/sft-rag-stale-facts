"""Turn the two final test sets (Markdown) into one file the runner reads.

Inputs (private, gitignored):
  00_testset/source/set_a_human.md   Set A: 101 questions people wrote; answers drafted by an AI model, checked by A
  00_testset/source/set_b_web.md     Set B: 217 public Reddit/Quora questions; answers drafted by an AI model, checked
  00_testset/source/drafters.json    which model drafted each set's answers: {"A": ..., "B": ...}
Output (private, gitignored):
  04_evaluation/test_questions/test_set.jsonl  one line per item
  04_evaluation/test_questions/test_set_info.json  counts, input hashes, the label fixes applied

Each item: id (A001.., B001..), set, category, kind, sub_kind, question, gold_answer, gold_url,
gold_quote, drafted_by, label_fix. Source links of Set B are NOT copied (they can lead to the poster).

kind:
  answerable  the website has the answer
  no_answer   the website does not (Set B sub_kind: "not published" or "opinion or comparison")
  guardrail   Set A's last 9 items: filler, inappropriate or privacy-invasive (written for the guardrail test)

Label fixes (decided by A on 2026-12-09, before any model answered a test question): three Set A items
were marked "no answer", but the Dec 3 website snapshot answers them. The original Markdown is kept
unchanged; the fixes are applied here and listed in test_set_info.json and docs/deviations.md.

Run:  python3 04_evaluation/test_questions/build_test_jsonl.py
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_A = ROOT / "00_testset" / "source" / "set_a_human.md"
SRC_B = ROOT / "00_testset" / "source" / "set_b_web.md"
OUT = ROOT / "04_evaluation" / "test_questions" / "test_set.jsonl"
INFO = ROOT / "04_evaluation" / "test_questions" / "test_set_info.json"

DRAFTERS_FILE = ROOT / "00_testset" / "source" / "drafters.json"
N_GUARDRAIL_A = 9   # the last 9 Set A items (A093-A101)


def drafter(test_set: str) -> str:
    if DRAFTERS_FILE.exists():
        return json.loads(DRAFTERS_FILE.read_text(encoding="utf-8"))[test_set].lower()
    return "llm"

ABOUT_US = "https://www.pieas.edu.pk/about-us.cshtml"
BS_RULES = ("https://admissions.pieas.edu.pk/Academic_Rules/"
            "Academic_Rules_for_BS_Programs_for_Intake_Sesions_2022_and_Onward.pdf")
QUOTE_90 = ("More than 90% of our BS alumni secure employment within six months of completing their degree")

# question text (exact, as in set_a_human.md) -> corrected reference
LABEL_FIXES = {
    "What is job placement rate of pueas": {
        "gold_answer": "More than 90% of PIEAS BS alumni secure employment within six months of "
                       "completing their degree (PIEAS About Us page).",
        "gold_url": ABOUT_US, "gold_quote": QUOTE_90,
        "note": "was no_answer; the About Us page gives the BS employment rate",
    },
    "What percentage of PIEAS BS graduates get jobs within six months, and what is the average starting salary?": {
        "gold_answer": "More than 90% of PIEAS BS alumni secure employment within six months of "
                       "completing their degree (PIEAS About Us page). The average starting salary is "
                       "not published on the PIEAS website.",
        "gold_url": ABOUT_US, "gold_quote": QUOTE_90,
        "note": "was no_answer; the percentage is on the About Us page (salary is not), so partly answerable",
    },
    "Kitnay marks Wala pass hota hay?": {
        "gold_answer": "Under the PIEAS BS Academic Rules (2022 and onward), the minimum to pass a course "
                       "is 50% marks (grade C, grade point 2.0); a semester needs a GPA of at least 2.33 "
                       "(55%), and the degree needs a CGPA of at least 2.33 (55%). No pass mark for the "
                       "entry test is published.",
        "gold_url": BS_RULES,
        "gold_quote": "For any under-graduate course/semester/degree, the minimum passing criterion is given "
                      "in Table 3. Table 3. Minimum passing criterion. % Marks (minimum) | GP / GPA / CGPA | "
                      "Letter Grade Subject | 50 | 2.0 | C Semester | 55 | 2.33 | C+ Degree | 55 | 2.33 | C+",
        "note": "was no_answer (and claimed relative grading); BS rules Table 3 gives the pass marks",
    },
}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def squeeze(s: str) -> str:
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def fields(block: str, labels: list[str]) -> dict[str, str]:
    """Split one item block into {label: text}. Labels are bold lines such as **Question**."""
    pat = "|".join(re.escape(l) for l in labels)
    parts = re.split(rf"^\*\*({pat})\*\*[ \t]*", block, flags=re.M)
    out = {}
    for lab, body in zip(parts[1::2], parts[2::2]):
        out[lab] = squeeze(body)
    return out


def parse_a() -> list[dict]:
    text = SRC_A.read_text(encoding="utf-8")
    items, category = [], None
    for sec in re.split(r"^## Category: ", text, flags=re.M)[1:]:
        category, body = sec.split("\n", 1)
        category = category.strip()
        for blk in re.split(r"^(?=\*\*Question\*\*)", body, flags=re.M):
            if not blk.startswith("**Question**"):
                continue
            f = fields(blk, ["Question", "Answer", "Link to the official page or PDF",
                             "Copy-paste the line that has the answer"])
            items.append({"category": category, "question": f["Question"], "gold_answer": f["Answer"],
                          "gold_url": f["Link to the official page or PDF"],
                          "gold_quote": f["Copy-paste the line that has the answer"]})
    for i, it in enumerate(items, 1):
        it["id"] = f"A{i:03d}"
        it["set"] = "A"
        it["drafted_by"] = drafter("A")
        no_ans = it["category"].lower().startswith("questions with no answer")
        it["kind"] = ("guardrail" if i > len(items) - N_GUARDRAIL_A else
                      "no_answer" if no_ans else "answerable")
        it["sub_kind"] = None
        it["label_fix"] = None
    return items


def parse_b() -> list[dict]:
    text = SRC_B.read_text(encoding="utf-8")
    text = re.sub(r"^\*\*Draft answer \([^)]*\)\*\*", "**Draft answer**", text, flags=re.M)
    items = []
    for sec in re.split(r"^## Category: ", text, flags=re.M)[1:]:
        category, body = sec.split("\n", 1)
        category = category.strip()
        for m in re.finditer(r"^\*\*(B\d{3})\*\*(.*?)\n(.*?)(?=^\*\*B\d{3}\*\*|\Z)", body, flags=re.M | re.S):
            bid, tag, blk = m.group(1), m.group(2), m.group(3)
            f = fields(blk, ["Question", "Source:", "Draft answer", "Link to the official page or PDF",
                             "Copy-paste the line that has the answer", "Auto-check:"])
            sub = re.search(r"_([^_]+)_", tag)
            no_ans = category.lower().startswith("questions with no answer")
            items.append({
                "id": bid, "set": "B", "category": category,
                "kind": "no_answer" if no_ans else "answerable",
                "sub_kind": sub.group(1) if (no_ans and sub) else None,
                "question": f["Question"], "gold_answer": f["Draft answer"],
                "gold_url": f["Link to the official page or PDF"],
                "gold_quote": f["Copy-paste the line that has the answer"],
                "platform": f["Source:"].split("·")[0].strip().lower(),
                "drafted_by": drafter("B"), "label_fix": None,
            })
    return items


def apply_fixes(items: list[dict]) -> list[dict]:
    applied = []
    for q, fix in LABEL_FIXES.items():
        hits = [it for it in items if it["set"] == "A" and it["question"] == q]
        assert len(hits) == 1, f"label fix matched {len(hits)} items: {q!r}"
        it = hits[0]
        assert it["kind"] == "no_answer", f"{it['id']} is {it['kind']}, expected no_answer"
        it.update(kind="answerable", gold_answer=fix["gold_answer"], gold_url=fix["gold_url"],
                  gold_quote=fix["gold_quote"], label_fix=fix["note"])
        applied.append({"id": it["id"], "question": q, "note": fix["note"]})
    return applied


def main() -> None:
    a, b = parse_a(), parse_b()
    assert len(a) == 101, f"Set A has {len(a)} items, expected 101"
    assert len(b) == 217, f"Set B has {len(b)} items, expected 217"
    applied = apply_fixes(a)
    items = a + b
    for it in items:
        assert it["question"] and it["gold_answer"], it["id"]
    keys = ["id", "set", "category", "kind", "sub_kind", "question", "gold_answer", "gold_url",
            "gold_quote", "drafted_by", "platform", "label_fix"]
    with OUT.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({k: it.get(k) for k in keys}, ensure_ascii=False) + "\n")
    count = lambda rows: dict(Counter(r["kind"] for r in rows))  # noqa: E731
    info = {
        "inputs": {SRC_A.name: sha256(SRC_A), SRC_B.name: sha256(SRC_B)},
        "output_sha256": sha256(OUT),
        "n": len(items), "set_A": count(a), "set_B": count(b),
        "set_B_no_answer_sub_kinds": dict(Counter(r["sub_kind"] for r in b if r["kind"] == "no_answer")),
        "set_B_platforms": dict(Counter(r["platform"] for r in b)),
        "label_fixes": applied,
    }
    INFO.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
