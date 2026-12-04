#!/usr/bin/env python3
"""
crawl.py — module M3 of MASTER_PLAN.md: download official PIEAS pages and files.

What it does
  - Crawls *.pieas.edu.pk from the seeds in config.py, breadth first,
    respecting robots.txt with a 1.5 s pause between requests.
  - Saves every page and file (HTML, PDF, Word, Excel, linked JPG/PNG notices)
    under 02_dataset/raw/files/, named by its SHA-256, and logs URL, date,
    hash, depth and parent page in 02_dataset/raw/manifest.jsonl.
  - Name lists never enter the library (MASTER_PLAN section 10):
      1. before download, narrow URL patterns (config.NAME_LIST_URL_PATTERNS);
         the closing-merit page is always kept;
      2. after download, a content check (CNICs, "S/O"/"D/O", roll-number
         rows, long columns of person names) moves the file to
         02_dataset/quarantine/ instead.
    Scanned PDFs, images and old .doc/.xls files cannot be checked without
    OCR; they are marked "unchecked" for the human audit.
  - Files that an official page links to on Google Drive / Docs are fetched
    once (one hop, no crawling there). Other off-site links are only logged.
  - Wikipedia articles (config.EXTERNAL_TARGETS) come through the MediaWiki
    API, tagged source=wikipedia.
  - Every URL not fetched is logged with its reason in excluded.jsonl.
  - At the end (or on Ctrl-C) it writes 02_dataset/stats/crawl_audit.md.
    Every number in it is counted from the logs.

Resumable: run the same command again and it continues where it stopped.

    python 01_data_collection/crawl.py                    # full crawl
    python 01_data_collection/crawl.py --max-pages 40 --raw-dir /tmp/x   # test
    python 01_data_collection/crawl.py --audit-only       # rewrite the audit
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import io
import json
import logging
import os
import re
import signal
import socket
import subprocess
import sys
import time
import zipfile
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, unquote, urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import fitz  # PyMuPDF
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from requests.utils import requote_uri
from urllib3.util.retry import Retry

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DOMAIN = C.ALLOWED_DOMAIN_SUFFIX
log = logging.getLogger("crawl")


# =============================================================================
# DNS: resolve PIEAS hosts through public DNS (the lab network points some of
# them at internal servers whose TLS certificate does not match).
# =============================================================================
_orig_getaddrinfo = socket.getaddrinfo


def in_domain(host: str | None) -> bool:
    host = (host or "").lower()
    return host == DOMAIN or host.endswith("." + DOMAIN)


@functools.lru_cache(maxsize=None)
def public_ip(host: str) -> str | None:
    try:
        out = subprocess.run(["dig", "+short", "A", host, "@" + C.PUBLIC_DNS_SERVER],
                             capture_output=True, text=True, timeout=15).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    ips = [x for x in out if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", x)]
    return ips[-1] if ips else None


def _getaddrinfo(host, port, *args, **kwargs):
    if isinstance(host, str) and in_domain(host):
        ip = public_ip(host.lower())
        if ip:
            return _orig_getaddrinfo(ip, port, *args, **kwargs)
    return _orig_getaddrinfo(host, port, *args, **kwargs)


socket.getaddrinfo = _getaddrinfo


# =============================================================================
# URL rules
# =============================================================================
STATIC_RE = re.compile(r"\.(css|js|ico|svg|woff2?|ttf|eot|gif|webp|bmp|mp4|mp3|wav|avi|mov|"
                       r"zip|rar|7z|exe|apk|xml|rss)(\?|$)", re.I)
NON_CONTENT_RE = [re.compile(p, re.I) for p in C.NON_CONTENT_URL_PATTERNS]
NAME_RE = [re.compile(p, re.I) for p in C.NAME_LIST_URL_PATTERNS]
KEEP_RE = [re.compile(p, re.I) for p in C.NAME_LIST_URL_KEEP]
OVERRIDE_RE = [(re.compile(p), note) for p, note in C.ROBOTS_OVERRIDES]


def robots_override(url: str) -> str | None:
    """The recorded permission note if this URL may be fetched although robots.txt disallows it."""
    return next((note for r, note in OVERRIDE_RE if r.search(url)), None)


def normalize(url: str) -> str | None:
    url, _ = urldefrag((url or "").strip())
    try:
        p = urlparse(url)
    except ValueError:
        return None
    if p.scheme.lower() not in ("http", "https") or not p.hostname:
        return None
    host = p.hostname.lower()
    netloc = host if p.port in (None, 80, 443) else f"{host}:{p.port}"
    return requote_uri(p._replace(scheme=p.scheme.lower(), netloc=netloc, path=p.path or "/").geturl())


def exclusion_reason(url: str) -> str | None:
    u = unquote(url).lower()
    if (urlparse(u).hostname or "") in C.EXCLUDED_HOSTS:
        return "excluded_host"
    if any(r.search(u) for r in NON_CONTENT_RE):
        return "non_content"
    if not any(r.search(u) for r in KEEP_RE) and any(r.search(u) for r in NAME_RE):
        return "name_list_url"
    return None


GD_FILE_RE = re.compile(r"/file/d/([\w-]{10,})")
GD_DOC_RE = re.compile(r"/(document|spreadsheets|presentation)/d/([\w-]{10,})")


def gdrive_download_url(url: str) -> str | None:
    """Public download link for a Google Drive / Docs file, '' for a folder or
    anything else on Google Drive, None if the URL is not Google Drive at all."""
    p = urlparse(url)
    host = (p.hostname or "").lower()
    if host not in ("drive.google.com", "docs.google.com"):
        return None
    m = GD_DOC_RE.search(p.path)
    if m and host == "docs.google.com":
        kind, fid = m.groups()
        tail = {"document": "export?format=pdf", "spreadsheets": "export?format=xlsx",
                "presentation": "export/pdf"}[kind]
        return f"https://docs.google.com/{kind}/d/{fid}/{tail}"
    m = GD_FILE_RE.search(p.path)
    fid = m.group(1) if m else (parse_qs(p.query).get("id") or [None])[0]
    return f"https://drive.google.com/uc?export=download&id={fid}" if fid else ""


# =============================================================================
# File types
# =============================================================================
CT_KIND = [("text/html", "html"), ("application/xhtml", "html"), ("application/pdf", "pdf"),
           ("wordprocessingml", "docx"), ("application/msword", "doc"),
           ("spreadsheetml", "xlsx"), ("application/vnd.ms-excel", "xls"),
           ("image/jpeg", "image"), ("image/png", "image")]
KIND_EXT = {"html": ".html", "pdf": ".pdf", "doc": ".doc", "docx": ".docx",
            "xls": ".xls", "xlsx": ".xlsx", "wikipedia_text": ".txt"}


def detect_kind(content_type: str, *names: str) -> str | None:
    ct = (content_type or "").lower()
    for key, kind in CT_KIND:
        if key in ct:
            return kind
    for name in names:
        ext = Path(urlparse(name).path if "://" in name else name).suffix.lower()
        if ext in C.DOWNLOAD_EXTENSIONS:
            return C.DOWNLOAD_EXTENSIONS[ext]
    return None


def file_ext(kind: str, content_type: str) -> str:
    if kind == "image":
        return ".png" if "png" in (content_type or "").lower() else ".jpg"
    return KIND_EXT.get(kind, ".bin")


# =============================================================================
# Name-list content check (M3 step 3)
# =============================================================================
CNIC_RE = re.compile(r"\b\d{5}-\d{7}-\d\b")
PARENT_RE = re.compile(r"\b(s/o|d/o|w/o|son of|daughter of|father'?s?\s+name)\b", re.I)
ROLL_HEADER_RE = re.compile(r"roll\s*(no|number|#)|registration\s*(no|number|#)|reg\.?\s*no|"
                            r"application\s*(id|no|number)|candidate\s*(id|no)", re.I)
ID_ROW_RE = re.compile(r"\b(\d{2,4}[-/]\d{3,6}|\d{6,})\b")
NAME_TOKEN_RE = re.compile(
    r"\b(muhammad|muhammed|mohammad|mohammed|ahmad|ahmed|ali|khan|hussain|husnain|hassan|hasan|"
    r"fatima|ayesha|aisha|abdul|syed|bibi|begum|iqbal|shah|malik|usman|umar|zainab|rehman|rahman|"
    r"ullah|akhtar|javed|raza|nawaz|aslam|bilal|hamza|saad|kashif|imran|irfan|tariq|arshad|asif|"
    r"nadeem|zahid|sajid|naveed|farooq|anwar|qureshi|siddiqui|chaudhry|butt|abbasi|khalid|"
    r"haider|haroon|saeed|shahid|waqas|maryam|hira|amna|iqra)\b", re.I)


def text_for_check(kind: str, body: bytes) -> str | None:
    """Plain text good enough for the name-list check, or None when this file
    type cannot be read without OCR (images, scanned PDFs, old .doc/.xls)."""
    try:
        if kind == "html":
            return BeautifulSoup(body, "lxml").get_text("\n")
        if kind == "pdf":
            with fitz.open(stream=body, filetype="pdf") as doc:
                return "\n".join(doc[i].get_text("text") for i in range(min(len(doc), 80)))
        if kind in ("docx", "xlsx"):
            parts = []
            with zipfile.ZipFile(io.BytesIO(body)) as z:
                for n in z.namelist():
                    if n.endswith(".xml") and n.startswith(("word/", "xl/")):
                        xml = z.read(n).decode("utf-8", "ignore")
                        parts.append(re.sub(r"<(/w:p|w:br|/row|/si)\b[^>]*>", "\n", xml))
            return re.sub(r"<[^>]+>", " ", "\n".join(parts))
        if kind == "wikipedia_text":
            return body.decode("utf-8", "ignore")
    except Exception as e:  # corrupt or encrypted file: leave it for the human audit
        log.warning(f"could not read {kind} for the name check: {e}")
    return None


def name_check(text: str) -> tuple[bool, str, dict]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    counts = {
        "cnic": len(CNIC_RE.findall(text)),
        "parent_marks": len(PARENT_RE.findall(text)),
        "roll_header": bool(ROLL_HEADER_RE.search(text)),
        "id_rows": sum(1 for ln in lines if ID_ROW_RE.search(ln)),
        "name_lines": sum(1 for ln in lines if len(ln.split()) <= 10 and NAME_TOKEN_RE.search(ln)),
    }
    if counts["cnic"] > C.NAME_CHECK_MAX_CNIC:
        return True, "cnic", counts
    if counts["parent_marks"] > C.NAME_CHECK_MAX_PARENT_MARKS:
        return True, "parent_marks", counts
    if counts["roll_header"] and counts["id_rows"] >= C.NAME_CHECK_MAX_ROLL_ROWS:
        return True, "roll_numbers", counts
    if counts["name_lines"] >= 30:
        return True, "many_person_names", counts
    return False, "", counts


# =============================================================================
# Links
# =============================================================================
def html_links(base: str, body: bytes) -> list[str]:
    soup = BeautifulSoup(body, "lxml")
    b = soup.find("base", href=True)
    if b:
        base = urljoin(base, b["href"])
    out = []
    for tag, attr in (("a", "href"), ("area", "href"), ("iframe", "src"), ("frame", "src"),
                      ("embed", "src"), ("object", "data")):
        for el in soup.find_all(tag):
            v = el.get(attr)
            if v and not v.strip().lower().startswith(("javascript:", "mailto:", "tel:", "#")):
                out.append(urljoin(base, v.strip()))
    # Images shown inside a page can carry facts (the closing-merit table in the
    # admissions FAQ is a JPEG). JPG/PNG only; decoration and people photos are
    # dropped later by config.NON_CONTENT_URL_PATTERNS.
    for el in soup.find_all("img"):
        for attr in ("src", "data-src", "data-original", "data-lazy-src"):
            v = (el.get(attr) or "").strip()
            if v and not v.startswith("data:") and re.search(r"\.(jpe?g|png)(\?|$)", v, re.I):
                out.append(urljoin(base, v))
    return out


def pdf_links(body: bytes) -> list[str]:
    out = []
    try:
        with fitz.open(stream=body, filetype="pdf") as doc:
            for page in doc:
                out += [l["uri"] for l in page.get_links() if l.get("uri")]
    except Exception as e:
        log.warning(f"could not read links from a PDF: {e}")
    return out


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: Path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path.resolve())


# =============================================================================
# Crawler
# =============================================================================
class Crawler:
    def __init__(self, raw_dir: Path, quarantine_dir: Path, audit_path: Path,
                 max_pages: int, delay: float):
        self.raw_dir, self.q_dir, self.audit_path = raw_dir, quarantine_dir, audit_path
        self.files_dir = raw_dir / "files"
        self.manifest = raw_dir / "manifest.jsonl"
        self.excluded = raw_dir / "excluded.jsonl"
        self.offsite_log = raw_dir / "offsite_links.jsonl"
        self.max_pages, self.delay = max_pages, delay
        self.max_bytes = C.MAX_DOWNLOAD_MB * 1024 * 1024
        for d in (self.files_dir, self.q_dir, self.audit_path.parent):
            d.mkdir(parents=True, exist_ok=True)

        self.visited: set[str] = set()
        self.queued: set[str] = set()
        self.queue: deque = deque()
        self.gdrive_queue: deque = deque()
        self.seen_sha: dict[str, str] = {}
        self.logged_offsite: set[str] = set()
        self.robots: dict[str, RobotFileParser] = {}
        self.n_fetched = 0

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": C.USER_AGENT})
        retry = Retry(total=2, connect=2, read=1, backoff_factor=2,
                      status_forcelist=[502, 503, 504], allowed_methods=["GET"])
        self.session.mount("http://", HTTPAdapter(max_retries=retry))
        self.session.mount("https://", HTTPAdapter(max_retries=retry))

    # ---------------------------------------------------------------- logging
    def _append(self, path: Path, rec: dict) -> None:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def record(self, rec: dict) -> None:
        self._append(self.manifest, rec)
        self.n_fetched += 1

    def exclude(self, url: str, reason: str, parent: str | None, **extra) -> None:
        self.visited.add(url)
        self._append(self.excluded, {"url": url, "reason": reason, "parent": parent, "at": now(), **extra})
        log.info(f"[EXCLUDED {reason}] {url}")

    def offsite(self, url: str, parent: str | None, note: str = "") -> None:
        if url in self.logged_offsite:
            return
        self.logged_offsite.add(url)
        is_file = Path(urlparse(url).path).suffix.lower() in C.DOWNLOAD_EXTENSIONS
        self._append(self.offsite_log, {"url": url, "parent": parent, "is_file": is_file, "note": note})

    # ------------------------------------------------------------------ state
    def load_state(self) -> None:
        recs = list(read_jsonl(self.manifest))
        for r in recs:
            self.visited.add(r["url"])
            if r.get("final_url"):
                self.visited.add(r["final_url"])
            if r.get("sha256") and r.get("local_file") and not r.get("duplicate_of"):
                self.seen_sha[r["sha256"]] = r["local_file"]
        self.n_fetched = len(recs)
        for r in read_jsonl(self.excluded):
            # A robots exclusion that now has recorded permission is retried: the
            # frontier rebuild below finds it again on its parent page.
            if not (r["reason"] == "robots" and robots_override(r["url"])):
                self.visited.add(r["url"])
        for r in read_jsonl(self.offsite_log):
            self.logged_offsite.add(r["url"])
        # Rebuild the frontier from pages already on disk.
        for r in recs:
            if (r.get("source") == "crawl" and r.get("kind") in ("html", "pdf") and r.get("local_file")
                    and not r.get("duplicate_of") and not r.get("quarantined")):
                body = (REPO_ROOT / r["local_file"]).read_bytes()
                links = html_links(r["final_url"], body) if r["kind"] == "html" else pdf_links(body)
                self.enqueue(links, r["depth"] + 1, r["final_url"])
        if recs:
            log.info(f"Resuming: {len(recs)} URLs already fetched, {len(self.queue)} in the queue")

    # ------------------------------------------------------------------ network
    def robots_ok(self, url: str) -> bool:
        p = urlparse(url)
        root = f"{p.scheme}://{p.netloc}"
        rp = self.robots.get(root)
        if rp is None:
            rp = RobotFileParser()
            try:
                r = self.session.get(root + "/robots.txt", timeout=C.REQUEST_TIMEOUT)
                ok = r.status_code == 200 and "text/plain" in r.headers.get("Content-Type", "")
                rp.parse(r.text.splitlines() if ok else [])
            except requests.RequestException:
                rp.parse([])
            self.robots[root] = rp
        return rp.can_fetch(C.USER_AGENT, url)

    def fetch(self, url: str) -> tuple[dict, bytes | None]:
        time.sleep(self.delay)
        with self.session.get(url, timeout=C.REQUEST_TIMEOUT, stream=True, allow_redirects=True) as r:
            ct = r.headers.get("Content-Type", "")
            disp = re.findall(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)', r.headers.get("Content-Disposition", ""))
            info = {"status": r.status_code, "final_url": normalize(r.url) or r.url, "content_type": ct,
                    "kind": detect_kind(ct, r.url, *disp)}
            if disp:
                info["filename"] = unquote(disp[0])
            if r.status_code != 200 or info["kind"] is None:
                return info, None
            cl = r.headers.get("Content-Length", "")
            if cl.isdigit() and int(cl) > self.max_bytes:
                info["too_big"] = int(cl)
                return info, None
            buf = bytearray()
            for chunk in r.iter_content(65536):
                buf += chunk
                if len(buf) > self.max_bytes:
                    info["too_big"] = len(buf)
                    return info, None
            return info, bytes(buf)

    # ------------------------------------------------------------------ queue
    def enqueue(self, links: list[str], depth: int, parent: str) -> None:
        for raw in links:
            u = normalize(raw)
            if not u or u in self.visited or u in self.queued or STATIC_RE.search(u):
                continue
            if in_domain(urlparse(u).hostname):
                self.queue.append((u, depth, parent))
                self.queued.add(u)
                continue
            gd = gdrive_download_url(u)
            if gd:
                self.gdrive_queue.append((u, gd, parent))
                self.queued.add(u)
            else:
                self.offsite(u, parent, note="gdrive_folder_or_page" if gd == "" else "")

    # ------------------------------------------------------------------ store
    def store(self, rec: dict, kind: str, body: bytes, depth: int, follow_links: bool) -> None:
        sha = hashlib.sha256(body).hexdigest()
        rec.update(kind=kind, bytes=len(body), sha256=sha)
        if sha in self.seen_sha:
            rec["duplicate_of"] = self.seen_sha[sha]
            self.record(rec)
            log.info(f"[DUPLICATE] {rec['url']}")
            return
        text = text_for_check(kind, body)
        quarantined, why, counts = (False, "", {}) if text is None else name_check(text)
        if text is None:
            status = "unchecked"
        elif kind == "pdf" and len(text.strip()) < C.MIN_PDF_CHARS:
            status = "unchecked_no_text"
        else:
            status = "quarantined" if quarantined else "ok"
        rec.update(name_check=status, name_check_counts=counts, quarantined=quarantined,
                   quarantine_reason=why,
                   mentions_closing_merit=bool(text and re.search(r"closing\s+merit", text, re.I)))
        path = (self.q_dir if quarantined else self.files_dir) / f"{sha[:24]}{file_ext(kind, rec.get('content_type', ''))}"
        path.write_bytes(body)
        rec["local_file"] = rel(path)
        self.seen_sha[sha] = rec["local_file"]
        self.record(rec)
        log.info(f"[{'QUARANTINED ' + why if quarantined else kind.upper()}] {rec['url']}")
        if quarantined or not follow_links:
            return
        if kind == "html":
            self.enqueue(html_links(rec["final_url"], body), depth + 1, rec["final_url"])
        elif kind == "pdf":
            self.enqueue(pdf_links(body), depth + 1, rec["final_url"])

    # ------------------------------------------------------------------ handlers
    def handle(self, url: str, depth: int, parent: str | None) -> None:
        if url in self.visited:
            return
        reason = exclusion_reason(url)
        if reason:
            return self.exclude(url, reason, parent)
        if depth > C.MAX_DEPTH:
            return self.exclude(url, "max_depth", parent)
        override = None
        if not self.robots_ok(url):
            override = robots_override(url)
            if not override:
                return self.exclude(url, "robots", parent)
        self.visited.add(url)
        rec = {"url": url, "source": "crawl", "depth": depth, "parent": parent, "fetched_at": now()}
        if override:
            rec["robots_override"] = override
        try:
            info, body = self.fetch(url)
        except requests.RequestException as e:
            rec.update(kind="error", error=f"{type(e).__name__}: {str(e)[:300]}")
            self.record(rec)
            log.warning(f"[ERROR] {url}: {rec['error']}")
            return
        rec.update({k: info[k] for k in ("status", "final_url", "content_type") if k in info})
        final = info["final_url"]
        if final != url:
            if not in_domain(urlparse(final).hostname):
                self.offsite(final, url, note="redirect")
                rec["kind"] = "redirect_offsite"
                return self.record(rec)
            if final in self.visited:
                rec["kind"] = "redirect_seen"
                return self.record(rec)
            r2 = exclusion_reason(final)
            if r2:
                self.exclude(final, r2, url)
                rec["kind"] = "redirect_excluded"
                return self.record(rec)
            self.visited.add(final)
        if info.get("too_big"):
            return self.exclude(url, "too_big", parent, bytes=info["too_big"])
        if body is None:
            rec["kind"] = "unsupported_type" if info["status"] == 200 else "http_error"
            return self.record(rec)
        self.store(rec, info["kind"], body, depth, follow_links=True)

    def handle_gdrive(self, url: str, download_url: str, parent: str) -> None:
        if url in self.visited:
            return
        if not self.robots_ok(download_url):
            return self.exclude(url, "robots_gdrive", parent, download_url=download_url)
        self.visited.add(url)
        rec = {"url": url, "final_url": download_url, "source": "gdrive", "depth": None,
               "parent": parent, "fetched_at": now()}
        try:
            info, body = self.fetch(download_url)
        except requests.RequestException as e:
            rec.update(kind="error", error=f"{type(e).__name__}: {str(e)[:300]}")
            return self.record(rec)
        rec.update(status=info["status"], content_type=info["content_type"], filename=info.get("filename"))
        if info.get("too_big"):
            return self.exclude(url, "too_big", parent, bytes=info["too_big"])
        if body is None or info["kind"] == "html":
            # private file, or Google's "too large to scan" page: a person downloads it by hand
            rec["kind"] = "gdrive_not_downloadable"
            log.warning(f"[GDRIVE not downloadable] {url}")
            return self.record(rec)
        self.store(rec, info["kind"], body, depth=0, follow_links=False)

    def fetch_wikipedia(self) -> None:
        for page_url in C.EXTERNAL_TARGETS:
            if page_url in self.visited:
                continue
            title = unquote(urlparse(page_url).path.rsplit("/", 1)[-1])
            rec = {"url": page_url, "source": "wikipedia", "depth": None, "parent": None, "fetched_at": now()}
            try:
                r = self.session.get("https://en.wikipedia.org/w/api.php", timeout=C.REQUEST_TIMEOUT, params={
                    "action": "query", "prop": "extracts|revisions", "explaintext": 1, "redirects": 1,
                    "rvprop": "ids|timestamp", "titles": title, "format": "json", "formatversion": 2})
                r.raise_for_status()
                page = r.json()["query"]["pages"][0]
                text = page["extract"]
            except (requests.RequestException, KeyError, IndexError, ValueError) as e:
                rec.update(kind="error", error=f"{type(e).__name__}: {str(e)[:300]}")
                self.record(rec)
                log.warning(f"[ERROR] Wikipedia {title}: {rec['error']}")
                continue
            self.visited.add(page_url)
            rev = (page.get("revisions") or [{}])[0]
            rec.update(final_url=page_url, status=200, content_type="text/plain",
                       revision_id=rev.get("revid"), revision_timestamp=rev.get("timestamp"),
                       licence="CC BY-SA 4.0")
            self.store(rec, "wikipedia_text", text.encode("utf-8"), depth=0, follow_links=False)

    # ------------------------------------------------------------------ main
    def run(self) -> None:
        self.load_state()
        self.fetch_wikipedia()
        for s in C.SEED_URLS:
            u = normalize(s)
            if u and u not in self.visited and u not in self.queued:
                self.queue.appendleft((u, 0, None))
                self.queued.add(u)
        last_report = time.time()
        try:
            while (self.queue or self.gdrive_queue) and self.n_fetched < self.max_pages:
                if self.gdrive_queue:
                    self.handle_gdrive(*self.gdrive_queue.popleft())
                else:
                    url, depth, parent = self.queue.popleft()
                    self.queued.discard(url)
                    self.handle(url, depth, parent)
                if time.time() - last_report > 60:
                    log.info(f"--- progress: {self.n_fetched} fetched, {len(self.queue)} queued, "
                             f"{len(self.gdrive_queue)} Google Drive files waiting")
                    last_report = time.time()
            if self.n_fetched >= self.max_pages:
                log.warning(f"Stopped at --max-pages {self.max_pages}; {len(self.queue)} URLs left in the queue")
            else:
                log.info("Crawl finished: queue empty")
        except KeyboardInterrupt:
            log.info("Interrupted; progress is saved. Run the same command to continue.")
        finally:
            write_audit(self.raw_dir, self.audit_path, len(self.queue))


# =============================================================================
# Audit (M3 step 6) — counted from the logs, never typed
# =============================================================================
def write_audit(raw_dir: Path, audit_path: Path, queue_left: int | None = None) -> None:
    recs = list(read_jsonl(raw_dir / "manifest.jsonl"))
    fetched_urls = {r["url"] for r in recs}
    # An exclusion later lifted (e.g. robots.txt with recorded permission) no longer counts.
    excl = [e for e in read_jsonl(raw_dir / "excluded.jsonl") if e["url"] not in fetched_urls]
    off = list(read_jsonl(raw_dir / "offsite_links.jsonl"))
    stored = [r for r in recs if r.get("local_file") and not r.get("duplicate_of")]
    lib = [r for r in stored if not r.get("quarantined")]
    quar = [r for r in stored if r.get("quarantined")]

    def host(r):
        return "wikipedia (API)" if r.get("source") == "wikipedia" else \
            "google drive (one hop)" if r.get("source") == "gdrive" else urlparse(r["url"]).hostname

    L = [f"# Crawl audit", "",
         f"Generated by `01_data_collection/crawl.py` on {now()} from the crawl logs. Do not edit by hand.", "",
         f"- URLs fetched: {len(recs)}; files stored: {len(stored)} "
         f"({len(lib)} in the library, {len(quar)} quarantined); duplicates: "
         f"{sum(1 for r in recs if r.get('duplicate_of'))}; URLs excluded: {len(excl)}"]
    if queue_left is not None:
        L.append(f"- URLs still in the queue when this was written: {queue_left}")
    L += ["", "## Per site", "", "| Site | Fetched | In library | Quarantined | Errors / HTTP errors |", "|---|---|---|---|---|"]
    hosts = sorted({host(r) for r in recs}, key=lambda h: -sum(1 for r in recs if host(r) == h))
    for h in hosts:
        rs = [r for r in recs if host(r) == h]
        L.append(f"| {h} | {len(rs)} | {sum(1 for r in lib if host(r) == h)} | "
                 f"{sum(1 for r in quar if host(r) == h)} | "
                 f"{sum(1 for r in rs if r.get('kind') in ('error', 'http_error'))} |")
    L += ["", "## Per file type (stored files)", "",
          "| Type | In library | Quarantined | Name check not possible (needs OCR / old format) |", "|---|---|---|---|"]
    for k in sorted({r["kind"] for r in stored}):
        L.append(f"| {k} | {sum(1 for r in lib if r['kind'] == k)} | {sum(1 for r in quar if r['kind'] == k)} | "
                 f"{sum(1 for r in stored if r['kind'] == k and r.get('name_check', '').startswith('unchecked'))} |")
    over = [r for r in recs if r.get("robots_override")]
    if over:
        L += ["", "## Fetched although robots.txt disallows it (recorded permission)", ""]
        for note, n in Counter(r["robots_override"] for r in over).most_common():
            L.append(f"- {n} URLs: {note} (rule in `config.ROBOTS_OVERRIDES`; "
                     f"{sum(1 for r in over if r['robots_override'] == note and r.get('local_file'))} stored)")
    L += ["", "## Excluded URLs by reason", "", "| Reason | Count |", "|---|---|"]
    for reason, n in Counter(e["reason"] for e in excl).most_common():
        L.append(f"| {reason} | {n} |")
    for title, rows in [("Excluded as name lists by URL (B: check none of these is needed)",
                         [e for e in excl if e["reason"] == "name_list_url"]),
                        ("Skipped as too big (over the size limit)", [e for e in excl if e["reason"] == "too_big"])]:
        L += ["", f"## {title}", ""] + ([f"- {e['url']}" + (f" ({e['bytes'] / 1e6:.0f} MB)" if e.get("bytes") else "")
                                         for e in rows] or ["- none"])
    L += ["", "## Quarantined by content (B: none of these should be in the library)", ""]
    L += [f"- `{r['local_file']}` ← {r['url']} — {r['quarantine_reason']} {r['name_check_counts']}" for r in quar] or ["- none"]
    L += ["", "## Name check not possible (B: open these and look for name lists)", ""]
    L += [f"- `{r['local_file']}` ← {r['url']} ({r['kind']}, {r['name_check']})"
          for r in lib if r.get("name_check", "").startswith("unchecked")] or ["- none"]
    L += ["", "## Closing-merit check (must not be empty)", ""]
    L += [f"- {r['url']}" for r in lib if r.get("mentions_closing_merit") or re.search(r"closing", r["url"], re.I)] or \
         ["- **NONE FOUND** — the closing-merit page is missing"]
    L += ["", "## Prospectus and fee files (must not be empty)", ""]
    L += [f"- {r['url']} ({r['kind']})" for r in lib if re.search(r"prospectus|fee", r["url"], re.I)] or ["- **NONE FOUND**"]
    gd = [r for r in recs if r.get("source") == "gdrive"]
    L += ["", "## Google Drive (one hop)", "",
          f"- downloaded: {sum(1 for r in gd if r.get('local_file'))}; not downloadable (download by hand): "
          f"{sum(1 for r in gd if r.get('kind') == 'gdrive_not_downloadable')}; blocked by robots.txt: "
          f"{sum(1 for e in excl if e['reason'] == 'robots_gdrive')}"]
    L += [f"- by hand: {r['url']}" for r in gd if r.get("kind") == "gdrive_not_downloadable"]
    L += [f"- by hand (robots): {e['url']}" for e in excl if e["reason"] == "robots_gdrive"]
    L += ["", "## Off-site file links (logged, not downloaded)", ""]
    L += [f"- {o['url']} (on {o['parent']})" for o in off if o.get("is_file")] or ["- none"]
    L += ["", f"Other off-site links logged: {sum(1 for o in off if not o.get('is_file'))} "
              f"(see `{rel(raw_dir / 'offsite_links.jsonl')}`)", ""]
    audit_path.write_text("\n".join(L), encoding="utf-8")
    log.info(f"Audit written to {rel(audit_path)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-pages", type=int, default=C.MAX_PAGES)
    ap.add_argument("--delay", type=float, default=C.DEFAULT_DELAY_SECS)
    ap.add_argument("--raw-dir", type=Path, default=C.RAW_DIR, help="for test runs; default 02_dataset/raw")
    ap.add_argument("--audit-only", action="store_true", help="rewrite the audit from the logs and stop")
    args = ap.parse_args()

    raw_dir = args.raw_dir.resolve()
    default = raw_dir == C.RAW_DIR.resolve()
    q_dir = C.QUARANTINE_DIR if default else raw_dir / "quarantine"
    audit = C.CRAWL_AUDIT if default else raw_dir / "crawl_audit.md"

    log_dir = REPO_ROOT / "01_data_collection" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.StreamHandler(),
        logging.FileHandler(log_dir / f"crawl_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")])

    if args.audit_only:
        return write_audit(raw_dir, audit)
    # A background `kill` (SIGTERM) stops cleanly and still writes the audit.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    Crawler(raw_dir, q_dir, audit, args.max_pages, args.delay).run()


if __name__ == "__main__":
    main()
