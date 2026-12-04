"""M3 step 5: turn every file in the crawl library into text and tables.

Input : 02_dataset/raw/manifest.jsonl and the files it points to (written by crawl.py)
Output: 02_dataset/extracted/
          docs/<id>.md            main text, Docling markdown, line breaks kept
          docs/<id>.layout.txt    digital PDFs only: PyMuPDF layout text, one table row per line
          docs/<id>.tables.json   tables from Docling (reader 1) and, for digital PDFs,
                                  PyMuPDF find_tables (reader 2); read_tables.py compares them
          extract_log.jsonl       one line per library file: method, pages, chars, tables,
                                  OCR number fixes, status; carries the crawl metadata along
          ocr_number_fixes.jsonl  every O->0, l->1 and USS->US$ change, for the spot-check
          quarantined_after_ocr.jsonl  images and scans whose OCR text looks like a name list
        02_dataset/stats/extract_stats.md

How each kind is read:
  html            Docling HTML reader (menus mostly dropped; clean.py removes the rest)
  pdf, digital    Docling (layout + TableFormer; OCR only on embedded bitmaps)
                  + PyMuPDF layout text + PyMuPDF find_tables
  pdf, scanned    Docling with full-page EasyOCR (GPU), then the number fixes
  image           same as a scanned PDF
  wikipedia_text  copied as is
  doc/docx/xls/x  Docling default reader

A file is "scanned" when its text layer has under 50 characters per page.

Images and scans were not name-checked at crawl time (no text yet). Their OCR text is
checked here with crawl.name_check; a hit moves the raw file to 02_dataset/quarantine/
and nothing is extracted from it.

Resumable: files already logged as ok / low_text / quarantined are skipped unless --force.

Run:
  .venv/bin/python 01_data_collection/extract.py                # everything
  .venv/bin/python 01_data_collection/extract.py --limit 20 --only pdf
  .venv/bin/python 01_data_collection/extract.py --ids 5373dcdf9408b0c4c3f0e697 --force
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

ROOT = C.DATA_DIR.parent
EXTRACT_OUT = C.EXTRACT_DIR
DOCS_DIR = EXTRACT_OUT / "docs"
EXTRACT_LOG = EXTRACT_OUT / "extract_log.jsonl"
FIXES_LOG = EXTRACT_OUT / "ocr_number_fixes.jsonl"
OCR_QUARANTINE_LOG = EXTRACT_OUT / "quarantined_after_ocr.jsonl"
STATS_PATH = C.DATA_DIR / "stats" / "extract_stats.md"
LOG_DIR = C.BASE_DIR / "logs"

SCAN_CHARS_PER_PAGE = 50     # below this the PDF is treated as a scan
MIN_OCR_ALPHA_CHARS = 30     # an image with less real text than this is a photo or decoration
DOC_TIMEOUT_S = 600
PAGE_MARK = "<!-- page {n} -->"
DONE_STATUSES = {"ok", "low_text", "quarantined"}

# Crawl metadata carried into the extract log, so clean.py needs only that log.
CARRY = ("url", "final_url", "source", "fetched_at", "content_type", "licence", "revision_id",
         "revision_timestamp", "mentions_closing_merit", "robots_override", "parent", "sha256")

log = logging.getLogger("extract")


# =============================================================================
# OCR number fixes (applied to OCR text only, every change logged)
# =============================================================================
# A run of digits and look-alike letters that is not part of a word.
# Directly after a currency mark counts too ("Rs1OO", "PKR2,5OO"; "US$1OO" once USS is fixed).
NUM_TOKEN_RE = re.compile(r"(?:(?<![A-Za-z0-9])|(?<=Rs)|(?<=PKR))[0-9OoIl][0-9OoIl,.]*(?![A-Za-z0-9])")
USS_RE = re.compile(r"\bUS\s?S(?=\s?\d)")           # "USS 100" / "US S100" -> "US$ 100"


def _fix_token(tok: str) -> str:
    if not re.search(r"\d", tok) or not re.search(r"[OoIl]", tok):
        return tok
    chars = list(tok)
    for i, ch in enumerate(chars):
        if ch in "Oo":
            chars[i] = "0"
        elif ch in "Il":
            # 1 only when it sits between digits ("1l5"), never at an edge ("10l" may be a unit)
            left = chars[i - 1] if i > 0 else ""
            right = chars[i + 1] if i + 1 < len(chars) else ""
            if left.isdigit() and right and (right.isdigit() or right in ",."):
                chars[i] = "1"
    return "".join(chars)


def fix_ocr_numbers(text: str, doc_id: str) -> tuple[str, list[dict]]:
    fixes: list[dict] = []

    def ctx(m: re.Match) -> str:
        return text[max(0, m.start() - 30): m.end() + 30].replace("\n", " ")

    def tok_sub(m: re.Match) -> str:
        new = _fix_token(m.group(0))
        if new != m.group(0):
            fixes.append({"id": doc_id, "rule": "lookalike_digit", "before": m.group(0),
                          "after": new, "context": ctx(m)})
        return new

    def uss_sub(m: re.Match) -> str:
        fixes.append({"id": doc_id, "rule": "USS->US$", "before": m.group(0), "after": "US$",
                      "context": ctx(m)})
        return "US$"

    text = USS_RE.sub(uss_sub, text)      # first, so "USS1OO" -> "US$1OO" and the token rule sees "1OO"
    text = NUM_TOKEN_RE.sub(tok_sub, text)
    return text, fixes


# =============================================================================
# Readers
# =============================================================================
class Readers:
    """Docling converters are slow to build; make each one once, on first use."""

    def __init__(self) -> None:
        self._plain = None
        self._ocr = None

    @staticmethod
    def _accel():
        from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
        import torch
        dev = AcceleratorDevice.CUDA if torch.cuda.is_available() else AcceleratorDevice.CPU
        return AcceleratorOptions(device=dev, num_threads=8)

    def plain(self):
        """Digital PDFs, HTML, office files. OCR only on embedded bitmaps."""
        if self._plain is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
            from docling.document_converter import DocumentConverter, PdfFormatOption
            opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True,
                                      ocr_options=EasyOcrOptions(lang=["en"], use_gpu=True),
                                      document_timeout=DOC_TIMEOUT_S,
                                      accelerator_options=self._accel())
            self._plain = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
        return self._plain

    def ocr(self):
        """Scanned PDFs and images: OCR every page in full (tested on the closing-merit table)."""
        if self._ocr is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
            from docling.document_converter import (DocumentConverter, ImageFormatOption,
                                                    PdfFormatOption)
            opts = PdfPipelineOptions(do_ocr=True, do_table_structure=True,
                                      ocr_options=EasyOcrOptions(lang=["en"], use_gpu=True,
                                                                 force_full_page_ocr=True),
                                      document_timeout=DOC_TIMEOUT_S,
                                      accelerator_options=self._accel())
            opts.images_scale = 2.0
            self._ocr = DocumentConverter(format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
                InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts)})
        return self._ocr


def docling_read(conv, path: Path) -> tuple[str, list[dict], int]:
    res = conv.convert(str(path))
    doc = res.document
    try:
        md = doc.export_to_markdown(page_break_placeholder="\n<!-- page break -->\n")
    except TypeError:
        md = doc.export_to_markdown()
    tables = []
    for i, t in enumerate(doc.tables):
        try:
            df = t.export_to_dataframe(doc=doc)
        except TypeError:
            df = t.export_to_dataframe()
        page = t.prov[0].page_no if getattr(t, "prov", None) else None
        tables.append({"reader": "docling", "index": i, "page": page,
                       "header": [str(c) for c in df.columns],
                       "rows": [[("" if v is None else str(v)) for v in row]
                                for row in df.itertuples(index=False)]})
    return md, tables, len(doc.pages)


def pdf_text_layer(path: Path) -> tuple[int, int]:
    """Return (pages, characters in the text layer)."""
    import pymupdf
    with pymupdf.open(path) as d:
        return d.page_count, sum(len(p.get_text("text").strip()) for p in d)


def pymupdf_read(path: Path) -> tuple[str, list[dict]]:
    """Layout text (rows stay on one line) and PyMuPDF's own table reader."""
    import pymupdf
    pages, tables = [], []
    with pymupdf.open(path) as d:
        for pno, page in enumerate(d, start=1):
            lines = []
            for ln in page.get_text("text", sort=True).splitlines():
                ln = re.sub(r"\s{3,}", " | ", ln.strip())
                lines.append(ln)
            pages.append(PAGE_MARK.format(n=pno) + "\n" + re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip())
            try:
                found = page.find_tables()
            except Exception as e:  # noqa: BLE001  (a bad page must not stop the file)
                log.warning("find_tables failed on %s p%d: %s", path.name, pno, e)
                continue
            for i, t in enumerate(found.tables):
                rows = [[("" if c is None else str(c)) for c in r] for r in t.extract()]
                tables.append({"reader": "pymupdf", "index": i, "page": pno,
                               "header": [("" if h is None else str(h)) for h in t.header.names],
                               "rows": rows})
    return "\n\n".join(pages) + "\n", tables


def alpha_chars(text: str) -> int:
    return sum(len(w) for w in re.findall(r"[A-Za-z]{3,}", text))


# =============================================================================
# Main loop
# =============================================================================
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def library_rows() -> list[dict]:
    rows = read_jsonl(C.CRAWL_MANIFEST)
    return [r for r in rows if r.get("local_file") and not r.get("quarantined")
            and not r.get("duplicate_of") and r.get("status") == 200]


def extract_one(r: dict, readers: Readers, name_check) -> dict:
    path = ROOT / r["local_file"]
    doc_id = path.stem
    kind = r["kind"]
    out = {"id": doc_id, "kind": kind, "local_file": r["local_file"],
           **{k: r[k] for k in CARRY if k in r}}
    t0 = time.time()
    md, layout, tables, pages, fixes = "", None, [], 1, []
    ocr_used = False

    if kind == "wikipedia_text":
        method = "text"
        md = path.read_text(encoding="utf-8")
    elif kind == "html":
        method = "html"
        md, tables, _ = docling_read(readers.plain(), path)
    elif kind == "pdf":
        pages, chars = pdf_text_layer(path)
        if chars < SCAN_CHARS_PER_PAGE * max(pages, 1):
            method, ocr_used = "pdf_ocr", True
            md, tables, pages = docling_read(readers.ocr(), path)
        else:
            method = "pdf_text"
            md, tables, pages = docling_read(readers.plain(), path)
            layout, mu_tables = pymupdf_read(path)
            tables += mu_tables
    elif kind == "image":
        method, ocr_used = "image_ocr", True
        md, tables, pages = docling_read(readers.ocr(), path)
    elif kind in ("doc", "docx", "xls", "xlsx"):
        method = "office"
        md, tables, pages = docling_read(readers.plain(), path)
    else:
        out.update(status="skipped", reason=f"kind {kind} not handled")
        return out

    if ocr_used:
        md, fixes = fix_ocr_numbers(md, doc_id)
        for t in tables:
            fixed_rows = []
            for row in t["rows"]:
                new_row = []
                for cell in row:
                    cell, f = fix_ocr_numbers(cell, doc_id)
                    fixes += [dict(x, where=f"table{t['index']}") for x in f]
                    new_row.append(cell)
                fixed_rows.append(new_row)
            t["rows"] = fixed_rows
        for f in fixes:
            append_jsonl(FIXES_LOG, f)

    out.update(method=method, pages=pages, chars=len(md), alpha_chars=alpha_chars(md),
               tables_docling=sum(1 for t in tables if t["reader"] == "docling"),
               tables_pymupdf=sum(1 for t in tables if t["reader"] == "pymupdf"),
               ocr=ocr_used, ocr_number_fixes=len(fixes))

    # Images and scans: the name-list check could not run at crawl time.
    if ocr_used:
        hit, reason, counts = name_check(md + "\n" + "\n".join(
            " ".join(row) for t in tables for row in t["rows"]))
        out["name_check_counts"] = counts
        if hit:
            C.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
            dest = C.QUARANTINE_DIR / path.name
            shutil.move(str(path), dest)
            append_jsonl(OCR_QUARANTINE_LOG, {"id": doc_id, "url": r.get("url"), "reason": reason,
                                              "counts": counts, "moved_to": str(dest.relative_to(ROOT)),
                                              "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            out.update(status="quarantined", reason=reason, seconds=round(time.time() - t0, 1))
            return out
        if out["alpha_chars"] < MIN_OCR_ALPHA_CHARS:
            out.update(status="low_text", seconds=round(time.time() - t0, 1))
            return out

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / f"{doc_id}.md").write_text(md, encoding="utf-8")
    if layout is not None:
        (DOCS_DIR / f"{doc_id}.layout.txt").write_text(layout, encoding="utf-8")
    if tables:
        (DOCS_DIR / f"{doc_id}.tables.json").write_text(
            json.dumps(tables, ensure_ascii=False, indent=1), encoding="utf-8")
    out.update(status="ok", seconds=round(time.time() - t0, 1))
    return out


def latest_by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows}


def write_stats() -> None:
    recs = list(latest_by_id(read_jsonl(EXTRACT_LOG)).values())
    by = Counter((r.get("method", "-"), r["status"]) for r in recs)
    fixes = read_jsonl(FIXES_LOG)
    quarantined = read_jsonl(OCR_QUARANTINE_LOG)
    lines = ["# Extraction stats", "",
             f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `extract.py`.", "",
             "| Method | Status | Files | Pages | Tables (Docling) | Tables (PyMuPDF) |",
             "|---|---|---:|---:|---:|---:|"]
    for (m, s), n in sorted(by.items()):
        sel = [r for r in recs if r.get("method", "-") == m and r["status"] == s]
        lines.append(f"| {m} | {s} | {n} | {sum(r.get('pages', 0) for r in sel)} | "
                     f"{sum(r.get('tables_docling', 0) for r in sel)} | "
                     f"{sum(r.get('tables_pymupdf', 0) for r in sel)} |")
    lines += ["", f"- Files logged: {len(recs)}",
              f"- OCR number fixes applied: {len(fixes)} (see `extracted/ocr_number_fixes.jsonl`)",
              f"- Moved to quarantine after OCR (name-list check): {len(quarantined)}"]
    for q in quarantined:
        lines.append(f"  - {q['id']} ({q['reason']}) {q.get('url', '')}")
    errs = [r for r in recs if r["status"] == "error"]
    if errs:
        lines += ["", "## Errors", ""] + [f"- {r['id']} {r.get('url', '')}: {r.get('reason', '')[:200]}"
                                          for r in errs]
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="stop after N files (testing)")
    ap.add_argument("--only", choices=["html", "pdf", "image", "wikipedia_text"], help="one kind only")
    ap.add_argument("--ids", nargs="*", help="only these file ids (local file stems)")
    ap.add_argument("--force", action="store_true", help="redo files already extracted")
    ap.add_argument("--stats-only", action="store_true", help="rewrite extract_stats.md and stop")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(LOG_DIR / f"extract_{datetime.now():%Y%m%d_%H%M%S}.log")])
    for noisy in ("docling", "easyocr", "httpx", "PIL", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.stats_only:
        write_stats()
        return

    from crawl import name_check  # same rules the crawler used

    done = {i for i, r in latest_by_id(read_jsonl(EXTRACT_LOG)).items() if r["status"] in DONE_STATUSES}
    todo = library_rows()
    if args.only:
        todo = [r for r in todo if r["kind"] == args.only]
    if args.ids:
        want = set(args.ids)
        todo = [r for r in todo if Path(r["local_file"]).stem in want]
    if not args.force:
        todo = [r for r in todo if Path(r["local_file"]).stem not in done]
    # cheap kinds first, so a long OCR tail never blocks the text we need most
    order = {"wikipedia_text": 0, "html": 1, "pdf": 2, "image": 3}
    todo.sort(key=lambda r: order.get(r["kind"], 9))
    if args.limit:
        todo = todo[:args.limit]
    log.info("files to extract: %d (%s)", len(todo), dict(Counter(r["kind"] for r in todo)))

    # A rerun replaces a file's earlier OCR fixes instead of logging them twice.
    redo = {Path(r["local_file"]).stem for r in todo}
    old_fixes = read_jsonl(FIXES_LOG)
    if any(f["id"] in redo for f in old_fixes):
        with FIXES_LOG.open("w", encoding="utf-8") as fh:
            for f in old_fixes:
                if f["id"] not in redo:
                    fh.write(json.dumps(f, ensure_ascii=False) + "\n")

    readers = Readers()
    t_start = time.time()
    for n, r in enumerate(todo, 1):
        path = ROOT / r["local_file"]
        if not path.exists():
            rec = {"id": path.stem, "kind": r["kind"], "url": r.get("url"), "status": "error",
                   "reason": "raw file missing (moved to quarantine?)"}
        else:
            try:
                rec = extract_one(r, readers, name_check)
            except Exception as e:  # noqa: BLE001  (log and move on; one bad file must not stop the run)
                rec = {"id": path.stem, "kind": r["kind"], "url": r.get("url"), "status": "error",
                       "reason": f"{type(e).__name__}: {e}"}
        rec["extracted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        append_jsonl(EXTRACT_LOG, rec)
        log.info("[%d/%d] %-11s %-9s %5.1fs %6s chars %s", n, len(todo), rec.get("method", rec["kind"]),
                 rec["status"], rec.get("seconds", 0), rec.get("chars", "-"), (r.get("url") or "")[-70:])
    write_stats()
    log.info("done: %d files in %.0f s; stats in %s", len(todo), time.time() - t_start,
             STATS_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
