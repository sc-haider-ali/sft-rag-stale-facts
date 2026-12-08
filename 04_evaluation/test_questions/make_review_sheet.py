#!/usr/bin/env python3
"""Make the human review sheet for test Set B from 00_testset/set_b_web.jsonl.

Output: 00_testset/set_b_review.xlsx (gitignored). Three sheets:
  How to review  - what to fill in, with one worked example row
  Review         - one row per item; grey columns are context, yellow columns are for reviewers
  Summary        - counts that update as reviewers fill in the sheet (formulas)
Work is split round-robin between three reviewers (R1, R2, R3). 24 random items also get a
second reviewer (for an agreement number), and 30 random items are marked "find online"
(to show the questions are real posts and record their platform).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
DRAFTERS_FILE = ROOT / "00_testset" / "source" / "drafters.json"   # private: {"A": model, "B": model}
DRAFTER_B = (json.loads(DRAFTERS_FILE.read_text(encoding="utf-8"))["B"]
             if DRAFTERS_FILE.exists() else "LLM")
SRC = ROOT / "00_testset" / "set_b_web.jsonl"
OUT = ROOT / "00_testset" / "set_b_review.xlsx"
SEED = 20261208
REVIEWERS = ["R1", "R2", "R3"]
N_SECOND = 24
N_ONLINE = 30

F = "Arial"
GREY = PatternFill("solid", fgColor="F2F2F2")
YELLOW = PatternFill("solid", fgColor="FFF2CC")
HEAD = PatternFill("solid", fgColor="1F3864")
HEAD_Y = PatternFill("solid", fgColor="BF8F00")
THIN = Border(*(Side(style="thin", color="BFBFBF"),) * 4)

DECISIONS = '"Keep as is,Keep (fixed),Drop"'
YESNO = '"Yes,No"'
PII = '"No,Yes - removed it,Yes - drop"'
DROP_REASONS = '"Not a real question,Not about PIEAS,Personal data,Answer cannot be checked,Duplicate,Other (see notes)"'

# (header, width, reviewer column?, comment)
COLUMNS = [
    ("ID", 7, False, None),
    ("Category", 14, False, None),
    ("Kind", 14, False, "answerable = the website has an answer; not_published / opinion_or_comparison "
                         "= the draft says the website has no answer"),
    ("Assigned to", 9, False, None),
    ("2nd check by", 9, False, "If filled, that second reviewer also gives a decision in column '2nd reviewer decision'."),
    ("Check source", 8, False, "If 'yes': open the source link and confirm the question text is in that post "
                               "(for a reply, in one of its comments). No link: Google the question text."),
    ("Question (real wording)", 45, False, None),
    ("Platform", 9, False, None),
    ("Source link", 30, False, "Internal only: never publish these links (they can lead to the poster)."),
    (f"Draft answer ({DRAFTER_B})", 55, False, None),
    ("Link given", 28, False, None),
    ("Quote given", 40, False, None),
    ("Auto-check", 26, False, "Computer check against the Dec 3 snapshot. 'ok' does not mean the answer fits the "
                              "question: that is your job."),
    ("Snapshot evidence (Dec 3)", 60, False, "The passage of the saved website that best matches the quote."),
    ("Top 3 snapshot passages for the question", 60, False,
     "What our search finds in the saved website for this question. For no-answer items: if one of these "
     "answers the question, the item is NOT a no-answer item - fix it."),
    ("Real question about PIEAS?", 11, True, None),
    ("Personal data?", 13, True, "Names of private people, phone, e-mail, roll number, CNIC, or a story that "
                                 "identifies someone. 'Yes - removed it': edit the question in place."),
    ("Decision", 13, True, "Keep as is: the answer is right AND answers the question. Keep (fixed): you "
                           "corrected it. Drop: give a reason."),
    ("Corrected answer (if fixed)", 45, True, "Only from the saved website. Never from memory."),
    ("Short answer (one line)", 30, True, "The key fact the judge will check, e.g. 'Rs 3,500' or 'No: Fall only'. "
                                          "For no-answer items write: No answer on the website."),
    ("Drop reason", 18, True, None),
    ("Reviewer", 9, True, None),
    ("Source confirmed? (Yes/No)", 10, True, None),
    ("Link found (if no source link)", 30, True, None),
    ("2nd reviewer decision", 13, True, None),
    ("Notes", 30, True, None),
]
COL = {h: get_column_letter(i + 1) for i, (h, *_rest) in enumerate(COLUMNS)}


def auto_check(r: dict) -> str:
    if r["kind"] != "answerable":
        return "no-answer item: check the 3 passages"
    out = []
    if not r.get("link_in_snapshot"):
        out.append("link NOT in snapshot")
    qs = r.get("quote_support")
    if qs is not None and qs < 0.8:
        out.append(f"quote not word-for-word ({qs:.2f})")
    if r.get("numbers_not_in_snapshot"):
        out.append("numbers NOT in snapshot: " + ", ".join(r["numbers_not_in_snapshot"]))
    elif r.get("numbers_missing"):
        out.append("numbers are on another page: " + ", ".join(r["numbers_missing"]))
    return "; ".join(out) or "ok"


def main() -> None:
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    rng = random.Random(SEED)
    # round-robin inside each category, so every reviewer gets a mix
    count = {}
    for r in rows:
        k = count.get(r["category"], 0)
        r["_rev"] = REVIEWERS[(k + rows.index(r)) % 3]
        count[r["category"]] = k + 1
    idx = list(range(len(rows)))
    for i in rng.sample(idx, N_SECOND):
        rows[i]["_second"] = REVIEWERS[(REVIEWERS.index(rows[i]["_rev"]) + 1) % 3]
    # source check: every item without a link, plus N_ONLINE random items with one
    linked = [i for i in idx if rows[i].get("source_url")]
    for i in [i for i in idx if not rows[i].get("source_url")] + rng.sample(linked, N_ONLINE):
        rows[i]["_online"] = "yes"

    wb = Workbook()
    howto = wb.active
    howto.title = "How to review"
    ws = wb.create_sheet("Review")
    summ = wb.create_sheet("Summary")

    # ---------------- Review sheet
    for c, (h, w, rev, com) in enumerate(COLUMNS, start=1):
        cell = ws.cell(row=1, column=c, value=h)
        cell.font = Font(name=F, bold=True, color="FFFFFF", size=10)
        cell.fill = HEAD_Y if rev else HEAD
        cell.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        cell.border = THIN
        if com:
            cell.comment = Comment(com, "builder")
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.row_dimensions[1].height = 42

    for n, r in enumerate(rows, start=2):
        ev = ""
        if r["kind"] == "answerable" and r.get("evidence"):
            ev = f"[{r.get('evidence_url', '')}]\n{r['evidence']}"
        ret = "\n\n".join(f"{k}. [{h['url']}]\n{h['text'][:420]}" for k, h in enumerate(r["retrieved"], start=1))
        vals = [r["id"], r["category"].replace("Questions with NO answer on the PIEAS website", "No answer"),
                r["kind"], r["_rev"], r.get("_second", ""), r.get("_online", ""), r["question"],
                r.get("platform") or "", r.get("source_url") or "(no link)",
                r["draft_answer"], r["link"], r["quote"], auto_check(r), ev, ret]
        for c, v in enumerate(vals, start=1):
            cell = ws.cell(row=n, column=c, value=v)
            cell.font = Font(name=F, size=9)
            cell.fill = GREY
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = THIN
        for c in range(len(vals) + 1, len(COLUMNS) + 1):
            cell = ws.cell(row=n, column=c)
            cell.font = Font(name=F, size=9)
            cell.fill = YELLOW
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.border = THIN
        ws.row_dimensions[n].height = 150
    last = len(rows) + 1

    def dv(formula: str, header: str) -> None:
        v = DataValidation(type="list", formula1=formula, allow_blank=True)
        v.error, v.errorTitle = "Pick a value from the list.", "Not in the list"
        ws.add_data_validation(v)
        v.add(f"{COL[header]}2:{COL[header]}{last}")

    dv(YESNO, "Real question about PIEAS?")
    dv(PII, "Personal data?")
    dv(DECISIONS, "Decision")
    dv(DROP_REASONS, "Drop reason")
    dv('"R1,R2,R3"', "Reviewer")
    dv(YESNO, "Source confirmed? (Yes/No)")
    dv(DECISIONS, "2nd reviewer decision")
    ws.freeze_panes = f"{COL[f'Draft answer ({DRAFTER_B})']}2"
    ws.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{last}"

    # ---------------- How to review
    howto.column_dimensions["A"].width = 26
    howto.column_dimensions["B"].width = 110
    lines = [
        ("Test Set B: public web questions", None),
        ("What this is", f"{len(rows)} questions people asked on Reddit, Facebook and Quora about PIEAS, chosen "
                         "by fixed rules and a random draw (see 00_testset/set_b_stats.json). " + DRAFTER_B + " drafted "
                         "each answer. Your job: check each item against the saved website (Dec 3 snapshot) "
                         "and keep, fix or drop it."),
        ("Which cells to edit", "Only the YELLOW columns on the 'Review' sheet. Grey columns are context; do not "
                                "change them (except: if a question has personal data, edit the question text "
                                "to remove it and pick 'Yes - removed it')."),
        ("Your rows", "Filter column 'Assigned to' to your code (R1, R2 or R3). Also filter '2nd check by' to "
                      "your code: for those rows fill only '2nd reviewer decision', without looking at the "
                      "first reviewer's decision."),
        ("Step 1", "Is it a real question about PIEAS? (Yes/No). A rant, an announcement or a question about "
                   "another university = No, then Drop."),
        ("Step 2", "Personal data? Remove it or drop the item."),
        ("Step 3 (answerable)", "Read the snapshot evidence. Is the draft answer correct AND does it answer what "
                                "was asked? Example: 'what is the bus route?' answered with 'there is a bus, Rs "
                                "25,000' does NOT answer it: fix it from the passages, or drop it."),
        ("Step 3 (no-answer)", "Read the 3 snapshot passages. If one answers the question, it is not a "
                               "no-answer item: write the answer and pick 'Keep (fixed)'."),
        ("Step 4", "Write the one-line short answer (the fact the judge checks). For merit-chance questions "
                   "give the verdict and the number, e.g. 'Likely: CIS closed at position 425 in 2025'."),
        ("Step 5", "If 'Check source' says yes: open the source link and confirm the question is really in that "
                   "post (for a Reddit reply, in its comments). Pick Yes/No. If there is no link, Google the "
                   "question text in quotes and paste the link you find. Never publish source links."),
        ("Rules", "Use only the saved website (the evidence and passages shown), never your own memory or the "
                  "live website. Never drop or change an item because of how a model answered it: models have "
                  "not been run on these questions and their answers must not be read before review ends."),
        ("Example row (format only)", None),
    ]
    rr = 1
    for a, b in lines:
        ca = howto.cell(row=rr, column=1, value=a)
        ca.font = Font(name=F, bold=True, size=12 if rr == 1 else 10)
        if b:
            cb = howto.cell(row=rr, column=2, value=b)
            cb.font = Font(name=F, size=10)
            cb.alignment = Alignment(wrap_text=True, vertical="top")
            ca.alignment = Alignment(vertical="top")
        rr += 1
    example = [
        ("Question", "Is 85.9 aggregate enough for mechanical engineering?"),
        ("Real question about PIEAS?", "Yes"),
        ("Personal data?", "No"),
        ("Decision", "Keep (fixed)"),
        ("Corrected answer (if fixed)", "Likely yes. Mechanical Engineering closed at an aggregate of 84.79% "
                                        "(merit position 836) in 2025 and 80.92% (1076) in 2024."),
        ("Short answer (one line)", "Likely: ME closed at 84.79% in 2025"),
        ("Drop reason", "(empty, because it is kept)"),
        ("Reviewer", "R2"),
    ]
    for a, b in example:
        howto.cell(row=rr, column=1, value=a).font = Font(name=F, size=10, italic=True)
        cb = howto.cell(row=rr, column=2, value=b)
        cb.font = Font(name=F, size=10, italic=True)
        cb.fill = YELLOW
        rr += 1
    howto.cell(row=rr + 1, column=1, value="Legend").font = Font(name=F, bold=True, size=10)
    howto.cell(row=rr + 2, column=1, value="Yellow").fill = YELLOW
    howto.cell(row=rr + 2, column=2, value="cells you fill in").font = Font(name=F, size=10)
    howto.cell(row=rr + 3, column=1, value="Grey").fill = GREY
    howto.cell(row=rr + 3, column=2, value="context (do not edit)").font = Font(name=F, size=10)
    for row in howto.iter_rows(min_row=rr + 2, max_row=rr + 3, max_col=1):
        for c in row:
            c.font = Font(name=F, size=10)

    # ---------------- Summary (formulas only)
    R = "Review!"
    rng_ = lambda h: f"{R}${COL[h]}$2:${COL[h]}${last}"  # noqa: E731
    summ.column_dimensions["A"].width = 38
    for col in "BCDEF":
        summ.column_dimensions[col].width = 14
    s = [("Progress", None, None)]
    s += [("Items", f"=COUNTA({rng_('ID')})", "0"),
          ("Reviewed (decision given)", f"=COUNTA({rng_('Decision')})", "0"),
          ("Reviewed, share", "=IF(B2=0,0,B3/B2)", "0%"),
          ("Keep as is", f'=COUNTIF({rng_("Decision")},"Keep as is")', "0"),
          ("Keep (fixed)", f'=COUNTIF({rng_("Decision")},"Keep (fixed)")', "0"),
          ("Drop", f'=COUNTIF({rng_("Decision")},"Drop")', "0"),
          ("Not a real PIEAS question", f'=COUNTIF({rng_("Real question about PIEAS?")},"No")', "0"),
          ("Personal data removed", f'=COUNTIF({rng_("Personal data?")},"Yes - removed it")', "0"),
          ("Personal data, dropped", f'=COUNTIF({rng_("Personal data?")},"Yes - drop")', "0"),
          ("Kept answerable items missing a short answer",
           f'=COUNTIFS({rng_("Kind")},"answerable",{rng_("Decision")},"Keep*",{rng_("Short answer (one line)")},"")',
           "0"),
          ("", None, None),
          ("Where the questions come from", None, None),
          ("Platform: Reddit", f'=COUNTIF({rng_("Platform")},"reddit")', "0"),
          ("Platform: Facebook", f'=COUNTIF({rng_("Platform")},"facebook")', "0"),
          ("Platform: Quora", f'=COUNTIF({rng_("Platform")},"quora")', "0"),
          ("Items with a source link", f'=COUNTIF({rng_("Source link")},"http*")', "0"),
          ("Marked 'check source'", f'=COUNTIF({rng_("Check source")},"yes")', "0"),
          ("Source confirmed", f'=COUNTIF({rng_("Source confirmed? (Yes/No)")},"Yes")', "0"),
          ("Source NOT confirmed", f'=COUNTIF({rng_("Source confirmed? (Yes/No)")},"No")', "0"),
          ("", None, None),
          ("Agreement between two reviewers", None, None),
          ("Items with a 2nd decision", f"=COUNTA({rng_('2nd reviewer decision')})", "0"),
          ("Same decision", f"=SUMPRODUCT(({rng_('2nd reviewer decision')}<>\"\")*"
                            f"({rng_('2nd reviewer decision')}={rng_('Decision')}))", "0"),
          ("Agreement", "AGREEMENT", "0%")]
    n_items = next(i for i, x in enumerate(s, 1) if x[0] == "Items with a 2nd decision")
    s[-1] = ("Agreement", f"=IF(B{n_items}=0,0,B{n_items + 1}/B{n_items})", "0%")
    for i, (a, f, fmt) in enumerate(s, start=1):
        ca = summ.cell(row=i, column=1, value=a)
        ca.font = Font(name=F, size=10, bold=f is None and bool(a))
        if f:
            cb = summ.cell(row=i, column=2, value=f)
            cb.font = Font(name=F, size=10)
            cb.number_format = fmt
    # by category
    top = len(s) + 2
    summ.cell(row=top, column=1, value="By category").font = Font(name=F, bold=True, size=10)
    for j, h in enumerate(["Items", "Reviewed", "Kept", "Dropped"], start=2):
        summ.cell(row=top, column=j, value=h).font = Font(name=F, bold=True, size=10)
    cats = []
    for r in rows:
        c = r["category"].replace("Questions with NO answer on the PIEAS website", "No answer")
        if c not in cats:
            cats.append(c)
    for k, c in enumerate(cats, start=top + 1):
        summ.cell(row=k, column=1, value=c).font = Font(name=F, size=10)
        cat_r, dec_r = rng_("Category"), rng_("Decision")
        forms = [f'=COUNTIF({cat_r},A{k})',
                 f'=COUNTIFS({cat_r},A{k},{dec_r},"<>")',
                 f'=COUNTIFS({cat_r},A{k},{dec_r},"Keep*")',
                 f'=COUNTIFS({cat_r},A{k},{dec_r},"Drop")']
        for j, f in enumerate(forms, start=2):
            cell = summ.cell(row=k, column=j, value=f)
            cell.font = Font(name=F, size=10)
            cell.number_format = "0"
    tot = top + len(cats) + 1
    summ.cell(row=tot, column=1, value="Total").font = Font(name=F, bold=True, size=10)
    for j in range(2, 6):
        L = get_column_letter(j)
        cell = summ.cell(row=tot, column=j, value=f"=SUM({L}{top + 1}:{L}{tot - 1})")
        cell.font = Font(name=F, bold=True, size=10)
        cell.number_format = "0"

    wb.save(OUT)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
