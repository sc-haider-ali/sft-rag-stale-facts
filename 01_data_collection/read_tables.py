"""M4 step 2: read every table into clean rows. Nobody types a number.

A number is kept only when two independent readers give the same value for the same row:

  source            reader 1                         reader 2
  web page          the HTML <table> itself (exact; one reader is enough)
  digital PDF       PyMuPDF find_tables              Docling TableFormer
  scan or image     Qwen (vision), reads the image   Docling + EasyOCR

"Same row" means: every number in the reader-1 row is found in one reader-2 row (or that
row plus the next, since Docling sometimes splits a row in two), and at least half of the
row's words are found there too. Disagreements are dropped, not fixed by hand.

Sanity rules then drop rows whose numbers cannot be right: merit, score and percentage
values above 100; fees that are zero or above 10 million.

Only documents kept by clean.py are read. Output (02_dataset/tables/):
  rows.jsonl          one line per kept row: cells, header, section, numbers, readers,
                      page, source URL, doc year, and a ready-to-index text line
  dropped_rows.jsonl  every dropped row with the reason
  page_images/        the scanned pages Qwen was shown
  02_dataset/stats/table_log.md   kept / disagreement / no second reader / sanity counts

Run, in this order:
  .venv/bin/python      01_data_collection/read_tables.py prepare
  .venv-vllm/bin/python 01_data_collection/read_tables.py qwen
  .venv/bin/python      01_data_collection/read_tables.py merge
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import paths as P  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean import scrub  # noqa: E402  (same personal-data rules as the cleaned text)

FEE_MAX = 10_000_000
IMAGE_LONG_SIDE = 2400        # px; Qwen reads small print well at this size
PDF_RENDER_DPI = 170

QWEN_PROMPT = """This image is a page from an official document of PIEAS, a university in Pakistan.
Transcribe every table on it.

Rules:
- Copy every number exactly as printed (keep commas, decimal points and currency signs). Never compute, round or guess.
- If a cell cannot be read, write "?".
- Keep the row order. One list per row, one string per cell, "" for an empty cell.
- "header" is the column-heading row. If headings span two levels, join them with " - ".
- "title" is the heading printed above the table, or "".

Return only JSON, nothing else:
{"tables": [{"title": "...", "header": ["..."], "rows": [["...", "..."]]}]}
If the page has no table, return {"tables": []}."""


# =============================================================================
# Small helpers
# =============================================================================
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


NUM_RE = re.compile(r"(?<![\d.])\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|(?<![\d.])\d+(?:\.\d+)?")
TIME_RE = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")   # 06:45 and 06.45 are the same reading
WORD_RE = re.compile(r"[a-z]{2,}")
STOP = {"the", "of", "and", "for", "in", "to", "at", "on", "per", "or", "by", "with", "be", "is", "an", "as"}


def norm_num(s: str) -> str:
    s = s.replace(",", "")
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else repr(f)


def nums(text: str) -> Counter:
    return Counter(norm_num(m) for m in NUM_RE.findall(text))


def words(text: str) -> set[str]:
    return {w for w in WORD_RE.findall(text.lower()) if w not in STOP}


def clean_cell(c) -> str:
    return re.sub(r"\s+", " ", "" if c is None else str(c)).strip()


def drop_empty_columns(header: list[str], rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    width = max([len(header)] + [len(r) for r in rows]) if (header or rows) else 0
    pad = lambda r: r + [""] * (width - len(r))  # noqa: E731
    header, rows = pad(header), [pad(r) for r in rows]
    keep = [i for i in range(width) if any(r[i] for r in rows)]
    return [header[i] for i in keep], [[r[i] for i in keep] for r in rows]


YEARISH_RE = re.compile(r"(19|20)\d{2}(\s*-\s*(19|20)?\d{2})?")
NUMBER_ONLY_RE = re.compile(r"[\d,.\s/()%-]*(?:rs\.?|pkr|us\$)?[\d,.\s/()%-]*", re.I)


def split_titles(header: list[str], rows: list[list[str]]) -> tuple[str, list[str], list[tuple[str, list[str]]]]:
    """Find the table title, the real column-heading row, and one-cell section rows.

    Returns (title, header, [(section, cells), ...]); title and section rows are not data."""
    filled = lambda r: [c for c in r if c]  # noqa: E731
    is_heading = lambda r: (len(filled(r)) >= 2  # noqa: E731
                            and not any(NUMBER_ONLY_RE.fullmatch(c) and not YEARISH_RE.fullmatch(c)
                                        for c in filled(r))
                            and any(re.search(r"[A-Za-z]{3}", c) for c in filled(r)))
    is_label = lambda r: (len(filled(r)) == 1 and len(r) > 1  # noqa: E731
                          and not NUMBER_ONLY_RE.fullmatch(filled(r)[0]))
    title = ""
    if header and len(filled(header)) == 1:
        title, header = filled(header)[0], []
    if not header or all(not h or h.isdigit() for h in header) or not is_heading(header):
        header = []
        for i, r in enumerate(rows[:3]):
            if is_heading(r):
                for before in rows[:i]:
                    if is_label(before) and not title:
                        title = filled(before)[0]
                header, rows = r, rows[i + 1:]
                break
    title = title.splitlines()[0] if title else ""
    hdr = " ".join(filled(header))
    if hdr and title.endswith(hdr):
        title = title[: -len(hdr)].strip()
    title = title[:150]
    out, section = [], ""
    for r in rows:
        f = filled(r)
        if is_label(r):
            section = f[0][:150]
            continue
        if f:
            out.append((section, r))
    return title, header, out


def render(doc_title: str, table_title: str, section: str, header: list[str], cells: list[str]) -> str:
    if header and len(header) == len(cells) and any(header):
        body = "; ".join((f"{h}: {c}" if h else c) for h, c in zip(header, cells) if c)
    else:
        body = " | ".join(c for c in cells if c)
    parts = []
    for x in (doc_title, table_title, section):
        if x and not any(x.lower() in y.lower() or y.lower() in x.lower() for y in parts):
            parts.append(x)
    where = " > ".join(parts)
    return f"{where} — {body}" if where else body


# =============================================================================
# Agreement and sanity
# =============================================================================
def agree(cells: list[str], other_rows: list[list[str]]) -> str:
    """'agree', 'disagree', or 'no_numbers' for one reader-1 row against reader-2 rows."""
    t = lambda x: TIME_RE.sub(r"\1.\2", x)  # noqa: E731
    text = t(" ".join(cells))
    want, label = nums(text), words(text)
    windows = [t(" ".join(other_rows[i])) for i in range(len(other_rows))]
    windows += [t(" ".join(other_rows[i] + other_rows[i + 1])) for i in range(len(other_rows) - 1)]
    for w in windows:
        have, wl = nums(w), words(w)
        lab = len(label & wl) / len(label) if label else 1.0
        if lab < 0.5:
            continue
        if not want:
            return "no_numbers_words_agree"
        if all(have[k] >= v for k, v in want.items()):
            return "agree"
    return "no_numbers" if not want else "disagree"


PCT_CTX = re.compile(r"%|percent|merit|aggregate|score|marks|cgpa|gpa")
NOT_PCT_CTX = re.compile(r"position|rank|seat|roll|serial|s\.?\s?no|count|total marks|number of")
FEE_CTX = re.compile(r"\bfee|charges|\brs\b|pkr|amount|us\$|\$|stipend|salary|scholarship")


def sanity(header: list[str], cells: list[str], table_title: str) -> str | None:
    for i, c in enumerate(cells):
        vals = [float(v) for v in nums(c).elements() if re.fullmatch(r"\d+(\.\d+)?", v)]
        if not vals:
            continue
        h = (header[i] if i < len(header) else "")
        ctx = f"{h} {table_title}".lower()
        cl = c.lower()
        pct_like = (h and PCT_CTX.search(h.lower())) or "%" in cl
        if pct_like and not NOT_PCT_CTX.search(h.lower() + " " + cl):
            if "cgpa" in ctx or "gpa" in ctx:
                if any(v > 4.0 for v in vals if v < 100):
                    return f"gpa_above_4:{c}"
            elif any(v > 100 for v in vals):
                return f"percent_above_100:{c}"
        if FEE_CTX.search(ctx + " " + cl) and any(v == 0 or v > FEE_MAX for v in vals):
            return f"fee_out_of_range:{c}"
    return None


# =============================================================================
# Readers
# =============================================================================
def html_tables(path: Path) -> list[dict]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    out = []
    for t in soup.find_all("table"):
        if t.find("table"):
            continue  # a layout table wrapping other tables
        rows, head = [], []
        for tr in t.find_all("tr"):
            cells = [clean_cell(td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
            if not any(cells):
                continue
            if not rows and not head and tr.find("th") and not tr.find("td"):
                head = cells
                continue
            rows.append(cells)
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            cap = t.find("caption")
            out.append({"title": clean_cell(cap.get_text(" ", strip=True)) if cap else "",
                        "header": head, "rows": rows, "page": None})
    return out


def doc_tables(doc_id: str) -> list[dict]:
    p = P.EXTRACT_DOCS / f"{doc_id}.tables.json"
    if not p.exists():
        return []
    tabs = json.loads(p.read_text(encoding="utf-8"))
    for t in tabs:
        t["header"] = [clean_cell(h) for h in t.get("header", [])]
        t["rows"] = [[clean_cell(c) for c in r] for r in t.get("rows", [])]
    return tabs


# =============================================================================
# prepare: page images and Qwen jobs for scanned tables
# =============================================================================
def kept_docs() -> dict[str, dict]:
    return {d["id"]: d for d in read_jsonl(P.CLEANED_DOCS)}


def cmd_prepare(_args) -> None:
    import pymupdf
    from PIL import Image
    docs = kept_docs()
    log = {r["id"]: r for r in read_jsonl(P.EXTRACT_LOG)}
    P.TABLE_PAGE_IMAGES.mkdir(parents=True, exist_ok=True)
    jobs = []
    for doc_id, d in docs.items():
        if d.get("method") not in ("pdf_ocr", "image_ocr"):
            continue
        pages = sorted({t["page"] or 1 for t in doc_tables(doc_id) if t["reader"] == "docling"})
        src = P.ROOT / log[doc_id]["local_file"]
        for pg in pages:
            out = P.TABLE_PAGE_IMAGES / f"{doc_id}_p{pg}.png"
            if d["method"] == "pdf_ocr":
                with pymupdf.open(src) as pdf:
                    pdf[pg - 1].get_pixmap(dpi=PDF_RENDER_DPI).save(out)
            else:
                im = Image.open(src).convert("RGB")
                if max(im.size) > IMAGE_LONG_SIDE:
                    im.thumbnail((IMAGE_LONG_SIDE, IMAGE_LONG_SIDE))
                im.save(out)
            jobs.append({"job_id": f"{doc_id}_p{pg}", "doc_id": doc_id, "page": pg,
                         "image": str(out.relative_to(P.ROOT))})
    write_jsonl(P.TABLE_QWEN_JOBS, jobs)
    print(f"{len(jobs)} scanned table pages ready for Qwen -> {P.TABLE_QWEN_JOBS.relative_to(P.ROOT)}")


# =============================================================================
# qwen: run in .venv-vllm
# =============================================================================
def parse_json(text: str) -> dict | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for cand in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("tables"), list):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def cmd_qwen(args) -> None:
    from vllm import LLM, SamplingParams
    jobs = read_jsonl(P.TABLE_QWEN_JOBS)
    done = {} if args.force else {r["job_id"]: r for r in read_jsonl(P.TABLE_QWEN_OUT) if r.get("ok")}
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"{len(todo)} of {len(jobs)} pages to read")
    if not todo:
        return
    # Qwen3.6 is a hybrid model: each running sequence needs its own state cache block, and
    # vLLM's default of 256 sequences does not fit in 48 GB. 32 at a time is plenty.
    llm = LLM(model=P.SYNTH_MODEL, max_model_len=16384, gpu_memory_utilization=args.gpu_mem,
              max_num_seqs=32, limit_mm_per_prompt={"image": 1}, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=6000)

    def conv(job):
        b64 = base64.b64encode((P.ROOT / job["image"]).read_bytes()).decode()
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": QWEN_PROMPT}]}]

    outs = llm.chat([conv(j) for j in todo], sp, chat_template_kwargs={"enable_thinking": False})
    results = list(done.values())
    for job, o in zip(todo, outs):
        text = o.outputs[0].text
        obj = parse_json(text)
        results.append({**job, "ok": obj is not None, "tables": (obj or {}).get("tables", []),
                        "raw": None if obj else text[:4000], "model": P.SYNTH_MODEL,
                        "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    write_jsonl(P.TABLE_QWEN_OUT, results)
    print(f"parsed {sum(r['ok'] for r in results)} of {len(results)} pages -> "
          f"{P.TABLE_QWEN_OUT.relative_to(P.ROOT)}")


# =============================================================================
# merge
# =============================================================================
def cmd_merge(_args) -> None:
    docs = kept_docs()
    log = {r["id"]: r for r in read_jsonl(P.EXTRACT_LOG)}
    qwen = {}
    for r in read_jsonl(P.TABLE_QWEN_OUT):
        if r.get("ok"):
            qwen[(r["doc_id"], r["page"])] = r["tables"]
    kept, dropped = [], []
    tally = Counter()

    def scrubbed(s: str) -> str:
        out, n = scrub(s or "")
        for k, v in n.items():
            tally[("all", f"personal data scrubbed: {k}")] += v
        return out

    def emit(d, kind, readers, agreement, table_title, header, section, cells, page, t_idx, r_idx):
        # Table cells skip clean.py, so they get the same scrub here (CNIC, phone, personal
        # email, roll number) before anything is checked, written or rendered.
        cells, header = [scrubbed(c) for c in cells], [scrubbed(h) for h in header]
        table_title, section = scrubbed(table_title), scrubbed(section)
        bad = sanity(header, cells, table_title)
        base = {"doc_id": d["id"], "page": page, "source_kind": kind, "readers": readers,
                "cells": cells, "header": header, "section": section, "table_title": table_title}
        if bad:
            dropped.append({**base, "reason": "sanity", "detail": bad})
            tally[(kind, "dropped: sanity")] += 1
            return
        kept.append({"row_id": f"{d['id']}:p{page or 0}:t{t_idx}:r{r_idx}", **base,
                     "agreement": agreement, "numbers": sorted(nums(" ".join(cells)).elements()),
                     "url": d.get("url"), "doc_title": d.get("title"), "doc_year": d.get("doc_year"),
                     "text": render(d.get("title", ""), table_title, section, header, cells)})
        tally[(kind, "kept")] += 1

    for doc_id, d in sorted(docs.items()):
        method = d.get("method")
        if method == "html":
            src = P.ROOT / log[doc_id]["local_file"]
            for ti, t in enumerate(html_tables(src)):
                header, rows = drop_empty_columns(t["header"], t["rows"])
                title, header, rows = split_titles(header, rows)
                for ri, (section, cells) in enumerate(rows):
                    emit(d, "html", ["html"], "exact_html", t["title"] or title, header, section, cells,
                         None, ti, ri)

        elif method == "pdf_text":
            tabs = doc_tables(doc_id)
            dl = [t for t in tabs if t["reader"] == "docling"]
            for ti, t in enumerate(x for x in tabs if x["reader"] == "pymupdf"):
                other = [r for o in dl if o["page"] in (t["page"], None) for r in ([o["header"]] + o["rows"])]
                header, rows = drop_empty_columns(t["header"], t["rows"])
                title, header, rows = split_titles(header, rows)
                for ri, (section, cells) in enumerate(rows):
                    a = agree(cells, other) if other else "no_second_reader"
                    if a == "agree":
                        emit(d, "pdf", ["pymupdf", "docling"], a, title, header, section, cells,
                             t["page"], ti, ri)
                    elif a in ("no_numbers", "no_numbers_words_agree"):
                        tally[("pdf", "skipped: words only (already in the page text)")] += 1
                    else:
                        dropped.append({"doc_id": doc_id, "page": t["page"], "source_kind": "pdf",
                                        "reader": "pymupdf", "cells": cells, "reason": a})
                        tally[("pdf", f"dropped: {a}")] += 1

        elif method in ("pdf_ocr", "image_ocr"):
            dl = [t for t in doc_tables(doc_id) if t["reader"] == "docling"]
            for pg in sorted({t["page"] or 1 for t in dl}):
                other = [r for o in dl if (o["page"] or 1) == pg for r in ([o["header"]] + o["rows"])]
                q = qwen.get((doc_id, pg))
                if q is None:
                    for o in dl:
                        if (o["page"] or 1) == pg:
                            for cells in o["rows"]:
                                dropped.append({"doc_id": doc_id, "page": pg, "source_kind": "scan",
                                                "reader": "docling", "cells": cells,
                                                "reason": "no_second_reader"})
                                tally[("scan", "dropped: no_second_reader")] += 1
                    continue
                for ti, t in enumerate(q):
                    header = [clean_cell(h) for h in t.get("header") or []]
                    rows = [[clean_cell(c) for c in r] for r in t.get("rows") or [] if isinstance(r, list)]
                    header, rows = drop_empty_columns(header, rows)
                    title, header, rows = split_titles(header, rows)
                    for ri, (section, cells) in enumerate(rows):
                        a = agree(cells, other)
                        if a in ("agree", "no_numbers_words_agree"):
                            emit(d, "scan", ["qwen", "docling_ocr"], a, clean_cell(t.get("title")) or title,
                                 header, section, cells, pg, ti, ri)
                        else:
                            dropped.append({"doc_id": doc_id, "page": pg, "source_kind": "scan",
                                            "reader": "qwen", "cells": cells, "reason": a})
                            tally[("scan", f"dropped: {a}")] += 1

    write_jsonl(P.TABLE_ROWS, kept)
    write_jsonl(P.TABLE_DROPPED, dropped)
    L = ["# Table log", "", f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} "
         "by `read_tables.py merge`.", "",
         "A number is kept only when two readers agree (web pages: the HTML table is exact).", "",
         "| Source | Outcome | Rows |", "|---|---|---:|"]
    L += [f"| {k} | {o} | {n} |" for (k, o), n in sorted(tally.items())]
    L += ["", f"Kept rows: **{len(kept)}** from {len({r['doc_id'] for r in kept})} documents. "
          f"Dropped: {len(dropped)}."]
    P.TABLE_LOG.parent.mkdir(parents=True, exist_ok=True)
    P.TABLE_LOG.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[6:]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    q = sub.add_parser("qwen")
    q.add_argument("--force", action="store_true")
    q.add_argument("--gpu-mem", type=float, default=0.85)
    sub.add_parser("merge")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "qwen": cmd_qwen, "merge": cmd_merge}[args.cmd](args)


if __name__ == "__main__":
    main()
