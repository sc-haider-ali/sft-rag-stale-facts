"""M4 step 1: clean the extracted text.

Input : 02_dataset/extracted/extract_log.jsonl (latest line per file, status "ok")
        02_dataset/extracted/docs/<id>.md and <id>.layout.txt
Output: 02_dataset/cleaned/docs.jsonl     one line per kept document: text + metadata
        02_dataset/cleaned/dropped.jsonl  every document left out, with the reason
        02_dataset/cleaned/boilerplate_lines.txt  the repeated lines that were removed
        02_dataset/stats/clean_stats.md

Steps, in order:
  1. Pick the text. Digital PDFs use PyMuPDF's layout text: it keeps a label and its value
     on one line ("APF within due date | Rs 3500/-"), where Docling moved the amounts away
     from their labels and misaligned table columns. Lines broken mid-sentence are rejoined.
     HTML, scans and images use Docling.
  2. Normalise: HTML entities, markdown links -> link text, image placeholders out, bold
     markers out, table padding squeezed, separator rows out. Line breaks are kept.
  3. Boilerplate (web pages only): a short line on BOILER_MIN_DOCS or more web pages is a
     menu or footer and is removed from every web page. PDFs are left alone: a line that
     repeats across PDFs (a calendar entry, a form line) is content. Removed lines that are
     contact facts (phone, fax, email, address) are kept once, unscrubbed, in one
     "site-wide contact lines" document: a contact printed on every page is an office one.
  4. Drop non-English documents (mostly Urdu script) and documents with too little text.
  5. Scrub personal data: CNIC, mobile numbers, personal emails, roll and registration
     numbers. Office landlines and office (role) emails stay. Only counts are logged,
     never the values.
  6. Remove exact duplicates, then near-duplicates (word 5-gram Jaccard >= NEAR_DUP).
     The longer copy is kept. Two near-identical documents with a different doc_year (the
     same notice in two years) are NOT duplicates: both stay, linked by "version_of",
     because the old-vs-new pair is what the stale-facts probe needs.
  7. Year tags: years in the URL, the title and the text; doc_year is the best guess of
     which year the document describes. "Newest value wins" later uses it.

Nothing is rewritten by a model here. RAG indexes this text as is.

Run: .venv/bin/python 01_data_collection/clean.py
"""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

ROOT = C.DATA_DIR.parent
EXTRACT_LOG = C.EXTRACT_DIR / "extract_log.jsonl"
DOCS_DIR = C.EXTRACT_DIR / "docs"
CLEAN_DIR = C.DATA_DIR / "cleaned"
OUT_DOCS = CLEAN_DIR / "docs.jsonl"
OUT_DROPPED = CLEAN_DIR / "dropped.jsonl"
OUT_BOILER = CLEAN_DIR / "boilerplate_lines.txt"
STATS_PATH = C.DATA_DIR / "stats" / "clean_stats.md"

BOILER_MIN_DOCS = 6          # a line on this many documents is site furniture
BOILER_MAX_LEN = 300         # longer lines are content even when repeated
MIN_ALPHA_CHARS = 60         # less real text than this after cleaning: dropped (notices are short)
MAX_URDU_SHARE = 0.30        # share of letters in Arabic script above which a doc is non-English
NEAR_DUP = 0.90              # word 5-gram Jaccard at or above this is a near-duplicate
CRAWL_YEAR = 2026

# ----------------------------------------------------------------------------- normalise
LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
IMG_RE = re.compile(r"<!--\s*image\s*-->", re.I)
PAGEBREAK_RE = re.compile(r"<!--\s*page break\s*-->", re.I)
BOLD_RE = re.compile(r"(\*\*|__)(.+?)\1")
TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")


def normalise(text: str) -> str:
    text = text.replace("&#124;", " / ")  # Docling's escaped "|" inside a table cell
    text = unicodedata.normalize("NFKC", html.unescape(text))
    text = text.replace(" ", " ").replace("​", "")
    text = PAGEBREAK_RE.sub("", text)
    text = IMG_RE.sub("", text)
    text = LINK_RE.sub(lambda m: m.group(1), text)
    text = BOLD_RE.sub(lambda m: m.group(2), text)
    out = []
    for ln in text.splitlines():
        ln = ln.rstrip()
        if ln.lstrip().startswith("|"):
            if TABLE_SEP_RE.match(ln.strip()):
                continue
            ln = re.sub(r"\s*\|\s*", " | ", ln.strip()).strip()
        ln = re.sub(r"[ \t]{2,}", " ", ln)
        out.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def unwrap(text: str) -> str:
    """Join a line to the next when a sentence was broken by the page width."""
    out: list[str] = []
    for ln in text.splitlines():
        prev = out[-1] if out else ""
        if (prev and ln[:1].islower() and " | " not in prev and " | " not in ln
                and not re.search(r"[.:;!?]\s*$", prev)):
            out[-1] = prev.rstrip() + " " + ln.strip()
        else:
            out.append(ln)
    return "\n".join(out)


def line_key(ln: str) -> str:
    return re.sub(r"\W+", " ", ln.lower()).strip()


# ----------------------------------------------------------------------------- PII
CNIC_RE = re.compile(r"\b\d{5}-?\d{7}-?\d\b")
MOBILE_RE = re.compile(r"(?<!\d)(?:\+92[\s-]?|0092[\s-]?|0)3\d{2}[\s-]?(?:\d{7}|\d{3}[\s-]?\d{4})(?!\d)")
# OCR often drops the leading 0 ("Cell No.331-5435298"): a labelled number, or a bare 3xx-xxxxxxx
MOBILE_LABEL_RE = re.compile(r"(?i)\b((?:cell|mobile|mob|whats\s?app)\s*(?:no|number|#)?\.?\s*[:#-]?\s*)"
                             r"(\+?[\d][\d\s-]{8,14}\d)")
MOBILE_BARE_RE = re.compile(r"(?<![\d-])3\d{2}-\d{7}(?![\d-])")
CONTACT_LINE_RE = re.compile(r"(?i)(\+92|\b0\d{2,4}[\s-]\d{5,8}|@|\b(phone|tel|fax|e-?mail|"
                             r"address|uan|helpline|p\.?\s?o\.?\s?box)\b)")
PAGE_MARK_RE = re.compile(r"^\[page \d+\]$")
EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
ROLL_RE = re.compile(r"(?i)\b((?:roll|reg(?:istration)?|enrol(?:l?ment)?)\s*(?:no|number|#)?\.?\s*[:#-]?\s*)"
                     r"([A-Z0-9][A-Z0-9/-]{3,})")
ROLE_EMAIL_WORDS = {
    "admission", "admissions", "registrar", "info", "information", "director", "dean", "head",
    "chair", "chairman", "hostel", "hostels", "fee", "fees", "accounts", "account", "finance",
    "controller", "exam", "exams", "examination", "examinations", "career", "careers", "hr",
    "library", "librarian", "it", "itc", "webmaster", "web", "contact", "office", "oric", "qec",
    "scholarship", "scholarships", "students", "student", "studentaffairs", "affairs",
    "transport", "security", "medical", "sports", "alumni", "media", "pro", "pr", "help",
    "helpdesk", "support", "query", "queries", "jobs", "recruitment", "procurement",
    "purchase", "editor", "journal", "pjnm", "convocation", "academics", "academic", "rector",
    "prorector", "dpc", "secretary", "coordinator", "incharge", "deputy", "principal",
}


def is_role_email(local: str, domain: str) -> bool:
    if not domain.lower().endswith(("pieas.edu.pk", "paec.gov.pk", "hec.gov.pk")):
        return False
    parts = [p for p in re.split(r"[._+-]", local.lower()) if p]
    return any(p.rstrip("0123456789") in ROLE_EMAIL_WORDS for p in parts)


def scrub(text: str) -> tuple[str, Counter]:
    n = Counter()

    def sub(rx, repl, name, s):
        s2, k = rx.subn(repl, s)
        n[name] += k
        return s2

    text = sub(CNIC_RE, "[CNIC]", "cnic", text)
    text = sub(MOBILE_RE, "[MOBILE]", "mobile", text)
    text, k = MOBILE_LABEL_RE.subn(lambda m: m.group(1) + "[MOBILE]", text)
    n["mobile"] += k
    text = sub(MOBILE_BARE_RE, "[MOBILE]", "mobile", text)

    def email(m):
        if is_role_email(m.group(1), m.group(2)):
            return m.group(0)
        n["personal_email"] += 1
        return "[EMAIL]"
    text = EMAIL_RE.sub(email, text)

    def roll(m):
        if not re.search(r"\d", m.group(2)):
            return m.group(0)
        n["roll_no"] += 1
        return m.group(1) + "[ID]"
    text = ROLL_RE.sub(roll, text)
    return text, n


# ----------------------------------------------------------------------------- language
def urdu_share(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if "؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ") / len(letters)


def alpha_chars(text: str) -> int:
    return sum(len(w) for w in re.findall(r"[A-Za-z]{3,}", text))


# ----------------------------------------------------------------------------- years
YEAR_RE = re.compile(r"(?<!\d)(20[0-3]\d)(?!\d)")


def years_in(s: str) -> list[int]:
    return [int(y) for y in YEAR_RE.findall(s) if 2000 <= int(y) <= CRAWL_YEAR + 1]


DATE8_RE = re.compile(r"(?<!\d)(?:(?:0[1-9]|[12]\d|3[01])(?:0[1-9]|1[0-2])(20[0-3]\d)"
                      r"|(20[0-3]\d)(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))(?!\d)")


def year_tags(url: str, title: str, text: str) -> dict:
    path = unquote(urlparse(url or "").path)
    # "..._02012026.pdf" (DDMMYYYY) or "..._20260102.pdf" (YYYYMMDD) carry a year too
    url_years = years_in(path) + [int(a or b) for a, b in DATE8_RE.findall(path)]
    url_years = [y for y in url_years if 2000 <= y <= CRAWL_YEAR + 1]
    title_years = years_in(title)
    head_years = years_in("\n".join(text.splitlines()[:15]))
    counts = Counter(years_in(text))
    if url_years:
        doc_year, basis = max(url_years), "url"
    elif title_years:
        doc_year, basis = max(title_years), "title"
    elif head_years:
        doc_year, basis = max(head_years), "first lines"
    else:
        repeated = [y for y, c in counts.items() if c >= 2]
        doc_year, basis = (max(repeated), "text, repeated") if repeated else (None, "none")
    return {"doc_year": doc_year, "doc_year_basis": basis, "url_years": sorted(set(url_years)),
            "years_mentioned": dict(sorted(counts.items()))}


# ----------------------------------------------------------------------------- dedup
def shingles(text: str, k: int = 5) -> set[int]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < k:
        return {hash(" ".join(words))}
    return {hash(" ".join(words[i:i + k])) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


# ----------------------------------------------------------------------------- io
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def title_of(text: str, url: str) -> str:
    for ln in text.splitlines():
        m = re.match(r"^#{1,4}\s+(.+)", ln)
        if m and alpha_chars(m.group(1)) >= 4:
            return m.group(1).strip()[:150]
    name = unquote(Path(urlparse(url or "").path).name) or urlparse(url or "").netloc
    return re.sub(r"[_-]+", " ", Path(name).stem).strip()[:150]


def pick_text(r: dict) -> tuple[str, str]:
    md_path = DOCS_DIR / f"{r['id']}.md"
    layout_path = DOCS_DIR / f"{r['id']}.layout.txt"
    if r.get("method") == "pdf_text" and layout_path.exists():
        return unwrap(layout_path.read_text(encoding="utf-8")), "pymupdf_layout"
    return md_path.read_text(encoding="utf-8"), "docling"


def main() -> None:
    latest = {}
    for r in read_jsonl(EXTRACT_LOG):
        latest[r["id"]] = r
    recs = [r for r in latest.values() if r["status"] == "ok"]
    dropped: list[dict] = []

    # 1-2. pick and normalise
    docs = []
    for r in recs:
        raw, text_source = pick_text(r)
        text = normalise(raw)
        if text_source == "pymupdf_layout":
            text = re.sub(r"<!--\s*page (\d+)\s*-->", r"[page \1]", text)
        docs.append({"meta": r, "text": text, "text_source": text_source})

    # 3. boilerplate, web pages only: count each short line once per page
    html_docs = [d for d in docs if d["meta"].get("method") == "html"]
    df = Counter()
    for d in html_docs:
        df.update({line_key(ln) for ln in d["text"].splitlines()
                   if ln.strip() and len(ln) <= BOILER_MAX_LEN and line_key(ln)})
    boiler = {k for k, c in df.items() if c >= BOILER_MIN_DOCS}
    contact_lines: dict[str, str] = {}
    removed_lines = 0
    for d in html_docs:
        kept = []
        for ln in d["text"].splitlines():
            k = line_key(ln)
            if k in boiler and len(ln) <= BOILER_MAX_LEN and not PAGE_MARK_RE.match(ln.strip()):
                removed_lines += 1
                if CONTACT_LINE_RE.search(ln) and k not in contact_lines:
                    contact_lines[k] = ln.strip()
                continue
            kept.append(ln)
        d["text"] = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    if contact_lines:
        docs.append({"meta": {"id": "sitewide_contact_lines", "url": "", "source": "crawl",
                              "kind": "derived", "method": "boilerplate_contact_lines",
                              "note": f"lines with a digit or @ that repeat on {BOILER_MIN_DOCS}+ pages "
                                      "(headers and footers), kept once"},
                     "text": "\n".join(sorted(contact_lines.values())), "text_source": "boilerplate"})

    # 4-5. scope, language, length, personal data
    kept_docs, pii_total = [], Counter()
    for d in docs:
        m = d["meta"]
        scope = next((why for pat, why in C.SCOPE_EXCLUDE_URL_PATTERNS
                      if re.search(pat, m.get("url") or "")), None)
        if scope:
            dropped.append({"id": m["id"], "url": m.get("url"), "reason": "out_of_scope", "detail": scope})
            continue
        share = urdu_share(d["text"])
        if share > MAX_URDU_SHARE:
            dropped.append({"id": m["id"], "url": m.get("url"), "reason": "non_english",
                            "urdu_share": round(share, 2)})
            continue
        if alpha_chars(d["text"]) < MIN_ALPHA_CHARS:
            dropped.append({"id": m["id"], "url": m.get("url"), "reason": "too_little_text",
                            "alpha_chars": alpha_chars(d["text"]), "text_preview": d["text"][:400]})
            continue
        if m.get("method") == "boilerplate_contact_lines":
            kept_docs.append(d)  # office contacts by construction; not scrubbed
            continue
        d["text"], n = scrub(d["text"])
        d["pii_scrubbed"] = {k: v for k, v in n.items() if v}
        pii_total.update(n)
        kept_docs.append(d)

    # 6. exact then near duplicates; the longer copy wins
    kept_docs.sort(key=lambda d: (-len(d["text"]), d["meta"].get("url") or ""))
    seen_hash: dict[str, str] = {}
    unique = []
    for d in kept_docs:
        h = hashlib.sha256(line_key(d["text"]).encode()).hexdigest()
        if h in seen_hash:
            dropped.append({"id": d["meta"]["id"], "url": d["meta"].get("url"), "reason": "exact_duplicate",
                            "duplicate_of": seen_hash[h]})
            continue
        seen_hash[h] = d["meta"]["id"]
        d["_sh"] = shingles(d["text"])
        d["title"] = title_of(d["text"], d["meta"].get("url", ""))
        d["yt"] = year_tags(d["meta"].get("url", ""), d["title"], d["text"])
        unique.append(d)
    final = []
    for d in unique:
        hit = None
        for k in final:
            if len(d["_sh"]) < 0.8 * NEAR_DUP * len(k["_sh"]):
                continue  # far smaller: Jaccard cannot reach the threshold
            j = jaccard(d["_sh"], k["_sh"])
            if j >= NEAR_DUP:
                if d["yt"]["doc_year"] != k["yt"]["doc_year"]:
                    d.setdefault("version_of", []).append(
                        {"id": k["meta"]["id"], "jaccard": round(j, 3)})
                    continue  # same text, another year: a version, keep both
                hit = (k["meta"]["id"], j)
                break
        if hit:
            dropped.append({"id": d["meta"]["id"], "url": d["meta"].get("url"), "reason": "near_duplicate",
                            "duplicate_of": hit[0], "jaccard": round(hit[1], 3),
                            "text_preview": d["text"][:400]})
            continue
        final.append(d)

    # 7. titles, years, write
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    host_count, year_count, src_count = Counter(), Counter(), Counter()
    with OUT_DOCS.open("w", encoding="utf-8") as f:
        for d in sorted(final, key=lambda d: d["meta"]["id"]):
            m = d["meta"]
            title, yt = d["title"], d["yt"]
            host = urlparse(m.get("url") or "").netloc or m.get("source", "")
            rec = {"id": m["id"], "url": m.get("url"), "host": host, "source": m.get("source"),
                   "kind": m.get("kind"), "method": m.get("method"), "text_source": d["text_source"],
                   "title": title, **yt, "fetched_at": m.get("fetched_at"),
                   "licence": m.get("licence"), "revision_id": m.get("revision_id"),
                   "revision_timestamp": m.get("revision_timestamp"),
                   "mentions_closing_merit": m.get("mentions_closing_merit", False),
                   "robots_override": m.get("robots_override"), "ocr": m.get("ocr", False),
                   "pii_scrubbed": d.get("pii_scrubbed", {}), "chars": len(d["text"]),
                   "words": len(d["text"].split()), "text": d["text"]}
            if m.get("note"):
                rec["note"] = m["note"]
            if d.get("version_of"):
                rec["version_of"] = d["version_of"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            host_count[host] += 1
            year_count[yt["doc_year"]] += 1
            src_count[(m.get("method"), d["text_source"])] += 1
    with OUT_DROPPED.open("w", encoding="utf-8") as f:
        for x in dropped:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    OUT_BOILER.write_text("\n".join(sorted(boiler)) + "\n", encoding="utf-8")

    # stats
    words = sum(len(d["text"].split()) for d in final)
    reasons = Counter(x["reason"] for x in dropped)
    L = ["# Cleaning stats", "",
         f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `clean.py`.", "",
         f"- Extracted documents in: {len(recs)}",
         f"- Kept: **{len(final)}** documents, {words:,} words "
         + (" (includes the one site-wide contact-lines document)" if contact_lines else ""),
         f"- Boilerplate: {len(boiler)} distinct repeated lines, {removed_lines:,} line copies removed; "
         f"{len(contact_lines)} contact lines kept once",
         "- Dropped: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items())),
         f"- Kept as versions (near-identical text, another year): "
         f"{sum(1 for d in final if d.get('version_of'))}",
         "- Personal data scrubbed: " + (", ".join(f"{k} {v}" for k, v in sorted(pii_total.items()) if v) or "none"),
         "", "## Kept documents by host", "", "| Host | Docs |", "|---|---:|"]
    L += [f"| {h} | {c} |" for h, c in host_count.most_common()]
    L += ["", "## Kept documents by method and text used", "", "| Method | Text | Docs |", "|---|---|---:|"]
    L += [f"| {m} | {s} | {c} |" for (m, s), c in sorted(src_count.items(), key=lambda x: -x[1])]
    L += ["", "## Kept documents by doc_year", "", "| Year | Docs |", "|---|---:|"]
    L += [f"| {y} | {c} |" for y, c in sorted(year_count.items(), key=lambda x: (x[0] is None, -(x[0] or 0)))]
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:9]))


if __name__ == "__main__":
    main()
