#!/usr/bin/env python3
"""
pieas_dataset_builder_llama.py
Multi-mode pipeline: crawl -> extract (with OCR fallback) -> community (manual,
non-scraped notes) -> generate (Gemini synthesis) -> dedup (shingle Jaccard +
train/val split).

Changes from the v2.0 pipeline (see the chat writeup that shipped with this
rewrite for full reasoning):
  - Migrated off the deprecated `google.generativeai` SDK to `google-genai`.
  - Removed automated Reddit scraping (Reddit killed unauthenticated .json
    access in May 2026 and now treats scraping as a Rule 8 violation it
    litigates over). `--mode reddit` is kept as a CLI alias for backward
    compatibility with run_reddit.sh, but it now ingests a hand-typed
    community_notes.jsonl file instead of hitting reddit.com. See
    run_community() below.
  - Added robots.txt compliance, a download size cap, and content-hash
    dedup during crawl.
  - Added an OCR fallback for scanned PDFs.
  - Added a lexical grounding filter on synthesized Q/A pairs (reduces
    hallucinated training data — directly relevant to your C2 catastrophic-
    forgetting / hallucination-rate analysis).
  - Fixed the dedup stage to use real word n-gram shingles (as the blueprint
    literally specifies) instead of a unigram bag-of-words set, and added a
    provably-sound size-ratio pre-filter so it doesn't fall over at scale.

Install (in addition to whatever's already in requirements.txt):
    pip install requests beautifulsoup4 pymupdf google-genai python-dotenv \
                pytesseract pillow pydantic tqdm
System prerequisite for OCR (not a pip package):
    sudo apt-get install tesseract-ocr
"""

from __future__ import annotations

import os
import re
import json
import time
import hashlib
import random
import logging
import argparse
from collections import deque
from pathlib import Path
from typing import Iterable, List, Dict, Tuple, Optional, Set
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
import fitz  # PyMuPDF

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # .env just won't be auto-loaded; export the vars yourself instead

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import pytesseract
    from PIL import Image
    OCR_LIBS_AVAILABLE = True
except ImportError:
    OCR_LIBS_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

from pydantic import BaseModel

# Import locked variables from central config
from config import *  # noqa: F401,F403

# =============================================================================
# DEFENDED ACADEMIC RESEARCH PROMPTS (Strict Prompt Alignment Safeguard)
# =============================================================================
SYSTEM_PROMPT = (
    "You are a strict academic assistant for PIEAS university. Answer the user "
    "prompt factually using only precise verified institutional data. Do not "
    "hallucinate or extrapolate details."
)

GENERATION_SYSTEM = f"""You are a data synthesis engine building an alignment training pool for a PIEAS university language model.

Based ONLY on the institutional text context given in the next message, generate exactly {PAIRS_PER_CHUNK} diverse Question and Answer pairs.

Rules:
1. Data Augmentation (3x Multiplier): For every answer you generate, provide an array of exactly 3 distinct `questions` that would logically lead to that answer:
   - [Formal] A polite, well-structured question.
   - [Anxious/Informal] A question phrased like an anxious student using conversational tone.
   - [Noisy/Typo] A question simulating mobile typing with abbreviations or slight typos (e.g., "whats the fee for cs", "plz tell me...").
2. Mix Pair Types: 
   - Standard: Regular inquiries based on the text.
   - Multi-Constraint: Complex questions combining two or more facts.
   - Negative/Adversarial: For about 20% of the pairs, generate questions that are intentionally NOT answered by the context.
3. Answer Grounding: 
   - For positive pairs, answers MUST be grounded strictly in the text.
   - For negative pairs, the answer MUST be a polite institutional refusal (e.g., "I'm sorry, but the provided information does not specify...").
4. Tagging: Assign `pair_type` as 'positive' or 'negative'.

Return exactly {PAIRS_PER_CHUNK} pairs."""


class QAPair(BaseModel):
    questions: List[str]
    answer: str
    pair_type: str = "positive"


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pieas-pipeline")

# =============================================================================
# SHARED HELPERS
# =============================================================================
def ensure_dirs() -> None:
    for d in [RAW_DIR, EXTRACT_DIR, PROCESSED_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def normalize_url(url: str) -> str:
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    path = parsed.path.rstrip("/") or "/"
    return parsed._replace(netloc=parsed.netloc.lower(), path=path).geturl()


def in_scope(url: str) -> bool:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc == ALLOWED_DOMAIN_SUFFIX or netloc.endswith("." + ALLOWED_DOMAIN_SUFFIX)
    except Exception:
        return False


def append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    yield json.loads(line)
                except Exception:
                    continue


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if len(text) > MIN_TEXT_CHARS else []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunk = text[start:end].strip()
        if len(chunk) > MIN_TEXT_CHARS:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def char_shingles(text: str, k: int = SHINGLE_SIZE) -> Set[str]:
    """Character k-gram shingles over whitespace-normalized, punctuation-stripped
    lowercase text. This is a real shingle (contiguous n-gram), not the unigram
    bag-of-words set the original pipeline used — but note it's CHARACTER-level,
    not word-level. Tested both on realistic QA-pair-length text: word-trigrams
    are so brittle at ~15-30 words that a single inserted word ("PIEAS" ->
    "PIEAS university") drops whole-string Jaccard from ~0.9 to ~0.67, letting
    genuine near-duplicates slip straight under the blueprint's 0.85 threshold.
    Character 5-grams are far more stable at this text length and are the
    standard choice for near-duplicate detection on short strings."""
    t = re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()
    if len(t) < k:
        return {t} if t else set()
    return {t[i:i + k] for i in range(len(t) - k + 1)}


def _numeric_literals(text: str) -> Set[str]:
    """Standalone numbers with separators stripped, e.g. '55,000' -> '55000'.
    Deliberately NOT the same tokenizer as char_shingles/is_grounded's word
    check below — that one splits on commas and would turn '55,000' into two
    harmless-looking tokens '55' and '000', which is exactly how a swapped
    figure slips past a plain word-overlap check."""
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\d|\d", text)}


def is_grounded(answer: str, source_chunk: str, min_overlap: float = GROUNDING_MIN_OVERLAP, pair_type: str = "positive") -> bool:
    """Cheap sanity check: does the answer's vocabulary actually show up in the
    source chunk it was supposedly generated from? Not a substitute for the
    Tier-2 LLM-judge faithfulness score in 04_evaluation/, but a free,
    zero-cost filter that keeps obvious hallucinations out of the training pool.

    Two checks, both must pass:
      1. General lexical overlap of content words (catches off-topic/invented answers).
      2. Every number quoted in the answer must appear verbatim in the source
         (catches a wrong fee/cutoff/deadline figure, which (1) alone misses —
         tested this myself: an answer with a fabricated 'Rs. 200,000' against
         a source that actually says 'Rs. 55,000' still scored 0.5 word-overlap
         because 'hostel', 'fee', and 'per' matched. Numbers are the highest-
         stakes hallucination class for a paper whose Tier-1 metric is exact
         match on 25 numerical anchors, so they get their own hard check.)
    """
    if pair_type == "negative":
        return True

    ans_tokens = {w for w in re.findall(r"[a-z0-9]+", answer.lower()) if w not in STOPWORDS and len(w) > 2}
    if not ans_tokens:
        return False
    source_tokens = set(re.findall(r"[a-z0-9]+", source_chunk.lower()))
    overlap = len(ans_tokens & source_tokens) / len(ans_tokens)
    if overlap < min_overlap:
        return False

    ans_numbers = _numeric_literals(answer)
    if ans_numbers and not ans_numbers.issubset(_numeric_literals(source_chunk)):
        return False
    return True


# =============================================================================
# ROBOTS.TXT COMPLIANCE
# =============================================================================
_robots_cache: Dict[str, RobotFileParser] = {}


def allowed_by_robots(url: str, session: requests.Session) -> bool:
    if not RESPECT_ROBOTS_TXT:
        return True
    parsed = urlparse(url)
    root = f"{parsed.scheme}://{parsed.netloc}"
    rp = _robots_cache.get(root)
    if rp is None:
        rp = RobotFileParser()
        rp.set_url(root + "/robots.txt")
        try:
            resp = session.get(root + "/robots.txt", timeout=REQUEST_TIMEOUT)
            rp.parse(resp.text.splitlines() if resp.status_code == 200 else [])
        except Exception:
            rp.parse([])  # if robots.txt is unreachable, don't block the whole crawl on it
        _robots_cache[root] = rp
    return rp.can_fetch(USER_AGENT, url)


def fetch_capped(session: requests.Session, url: str, max_bytes: int):
    """GET url; abort and return (status, None, headers) if the body exceeds max_bytes."""
    with session.get(url, timeout=REQUEST_TIMEOUT, stream=True) as resp:
        status, headers = resp.status_code, resp.headers
        if status != 200:
            return status, None, headers
        cl = headers.get("Content-Length")
        if cl and int(cl) > max_bytes:
            return status, None, headers
        chunks, total = [], 0
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > max_bytes:
                return status, None, headers
            chunks.append(chunk)
        return status, b"".join(chunks), headers


# =============================================================================
# EXECUTION MODE 1: DOMAIN-BOUNDED CRAWLING
# =============================================================================
def run_crawl():
    log.info("Initializing domain-bounded web crawl...")
    visited: Set[str] = set()
    seen_text_hashes: Set[str] = set()
    for r in load_jsonl(MANIFEST_PATH):
        if r.get("url"):
            visited.add(r["url"])
        if r.get("text_hash"):
            seen_text_hashes.add(r["text_hash"])

    start_urls = SEED_URLS + EXTERNAL_TARGETS
    queue = deque((normalize_url(u), 0) for u in start_urls if normalize_url(u) not in visited)
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    max_bytes = MAX_DOWNLOAD_MB * 1024 * 1024

    try:
        while queue and len(visited) < MAX_PAGES:
            url, depth = queue.popleft()
            is_external = url in EXTERNAL_TARGETS or any(url.startswith(t) for t in EXTERNAL_TARGETS)
            
            if url in visited or depth > MAX_DEPTH:
                continue
            if not in_scope(url) and not is_external:
                continue

            if not allowed_by_robots(url, session):
                log.info(f"[ROBOTS DISALLOWED] {url}")
                visited.add(url)
                continue

            time.sleep(DEFAULT_DELAY_SECS)
            try:
                status, body, headers = fetch_capped(session, url, max_bytes)
                visited.add(url)
                if status != 200:
                    continue
                if body is None:
                    log.warning(f"[SKIPPED: exceeds {MAX_DOWNLOAD_MB}MB] {url}")
                    continue

                ct = headers.get("Content-Type", "").lower()

                if "application/pdf" in ct or url.lower().endswith(".pdf"):
                    h = hashlib.md5(url.encode()).hexdigest()
                    pdf_path = RAW_DIR / f"{h}.pdf"
                    pdf_path.write_bytes(body)
                    append_jsonl(MANIFEST_PATH, {"url": url, "type": "pdf", "local_file": str(pdf_path)})
                    log.info(f"[PDF] {url}")
                    continue

                if "text/html" not in ct and "application/xhtml" not in ct:
                    continue

                soup = BeautifulSoup(body, "html.parser")
                for tag in ["script", "style", "nav", "footer", "header", "noscript"]:
                    for el in soup.find_all(tag):
                        el.decompose()

                text = re.sub(r"\s+", " ", soup.get_text()).strip()
                if len(text) > MIN_TEXT_CHARS:
                    text_hash = hashlib.md5(text.encode()).hexdigest()
                    if text_hash in seen_text_hashes:
                        log.info(f"[DUPLICATE CONTENT — not stored] {url}")
                    else:
                        seen_text_hashes.add(text_hash)
                        append_jsonl(MANIFEST_PATH, {"url": url, "type": "html", "text": text, "text_hash": text_hash})
                        log.info(f"[HTML] {url}")

                if not is_external:
                    for a in soup.find_all("a", href=True):
                        nxt = normalize_url(urljoin(url, a["href"]))
                        if in_scope(nxt) and nxt not in visited:
                            queue.append((nxt, depth + 1))

            except Exception as e:
                log.warning(f"Error fetching {url}: {e}")
    except KeyboardInterrupt:
        log.info("Crawl interrupted — progress is saved in the manifest, safe to resume with the same command.")


# =============================================================================
# EXECUTION MODE 2: EXTRACT DOCUMENT CONTEXTS (with OCR fallback)
# =============================================================================
_OCR_BINARY_OK: Optional[bool] = None


def _ocr_ready() -> bool:
    global _OCR_BINARY_OK
    if _OCR_BINARY_OK is not None:
        return _OCR_BINARY_OK
    if not OCR_LIBS_AVAILABLE:
        _OCR_BINARY_OK = False
        return False
    try:
        pytesseract.get_tesseract_version()
        _OCR_BINARY_OK = True
    except Exception:
        log.warning("pytesseract is installed but the tesseract-ocr binary was not found "
                     "(sudo apt-get install tesseract-ocr). OCR fallback disabled for this run.")
        _OCR_BINARY_OK = False
    return _OCR_BINARY_OK


def extract_pdf_text(path: Path) -> Tuple[str, bool]:
    """Return (text, used_ocr). Falls back to OCR when the native text layer
    is too short — common for scanned prospectus/fee-schedule PDFs."""
    doc = fitz.open(path)
    native_text = "\n\n".join(page.get_text("text") for page in doc).strip()

    if len(native_text) >= MIN_PDF_CHARS or not ENABLE_OCR_FALLBACK or not _ocr_ready():
        doc.close()
        return native_text, False

    log.info(f"[OCR] Native text layer too short for {path.name}; rendering pages for OCR...")
    ocr_pages = []
    for page in doc:
        try:
            pix = page.get_pixmap(dpi=OCR_DPI)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            ocr_pages.append(pytesseract.image_to_string(img, lang=OCR_LANGUAGES))
        except Exception as e:
            log.warning(f"OCR failed on a page of {path.name}: {e}")
    doc.close()
    ocr_text = "\n\n".join(ocr_pages).strip()
    return (ocr_text, True) if len(ocr_text) > len(native_text) else (native_text, False)


def run_extract():
    log.info("Extracting textual content from the raw crawl manifest...")
    if not MANIFEST_PATH.exists():
        log.error("Manifest missing. Run --mode crawl first.")
        return

    n_html = n_pdf = n_pdf_ocr = n_pdf_skipped = 0
    with TEXT_PATH.open("w", encoding="utf-8") as fout:
        for rec in load_jsonl(MANIFEST_PATH):
            if rec.get("type") == "html":
                fout.write(json.dumps({"url": rec["url"], "type": "html", "text": rec["text"]}, ensure_ascii=False) + "\n")
                n_html += 1
            elif rec.get("type") == "pdf" and "local_file" in rec:
                try:
                    text, used_ocr = extract_pdf_text(Path(rec["local_file"]))
                    if len(text) > MIN_PDF_CHARS:
                        fout.write(json.dumps(
                            {"url": rec["url"], "type": "pdf", "text": text, "ocr_used": used_ocr},
                            ensure_ascii=False) + "\n")
                        n_pdf += 1
                        n_pdf_ocr += int(used_ocr)
                    else:
                        n_pdf_skipped += 1
                        log.warning(f"[SKIPPED: unreadable even after OCR] {rec['url']}")
                except Exception as e:
                    log.warning(f"Failed parsing PDF {rec['local_file']}: {e}")

    log.info(f"Extraction complete: {n_html} HTML pages, {n_pdf} PDFs kept "
              f"({n_pdf_ocr} needed OCR, {n_pdf_skipped} unreadable). "
              f"Worth reporting the OCR count in your methodology section.")


# =============================================================================
# EXECUTION MODE 3: COMMUNITY NOTES (manual, non-scraped — replaces live Reddit
# scraping; kept as --mode reddit for run_reddit.sh compatibility)
# =============================================================================
def run_community():
    """
    Ingests HAND-TYPED notes from COMMUNITY_NOTES_PATH, if the file exists.
    This is intentionally NOT a scraper — see the long comment near
    COMMUNITY_NOTES_PATH in config.py for why automated Reddit/Quora/Facebook
    collection was removed from this pipeline.

    Expected format for community_notes.jsonl — one JSON object per line,
    written by you after manually reading a public thread/page and
    paraphrasing what you found in your own words:

      {"text": "Q: is the hostel fee refundable if I leave mid-semester? "
                "A: <what you verified from an official source, not just "
                "someone's Reddit comment>",
       "source_note": "r/PakistanEducation thread, July 2026 (verified against admissions.pieas.edu.pk)"}

    Keep this file small and hand-verified. A few dozen entries that capture
    real student phrasing are worth more than thousands of unverified,
    bot-scraped posts — and they don't create a ToS/legal exposure problem
    for your paper's data statement.
    """
    log.info("Community-notes ingestion (manual, non-scraped) starting...")
    if not COMMUNITY_NOTES_PATH.exists():
        log.info(
            f"No {COMMUNITY_NOTES_PATH.name} found at {COMMUNITY_NOTES_PATH} — skipping. "
            "This is expected: this pipeline does not auto-scrape Reddit/Quora/Facebook. "
            "See run_community()'s docstring if you want to hand-curate community phrasing."
        )
        COMMUNITY_TEXT_PATH.write_text("", encoding="utf-8")
        return

    n = 0
    with COMMUNITY_TEXT_PATH.open("w", encoding="utf-8") as fout:
        for rec in load_jsonl(COMMUNITY_NOTES_PATH):
            text = (rec.get("text") or "").strip()
            if len(text) < MIN_TEXT_CHARS:
                continue
            fout.write(json.dumps({
                "url": f"manual-note:{rec.get('source_note', 'unspecified')}",
                "type": "community_manual",
                "text": text,
            }, ensure_ascii=False) + "\n")
            n += 1
    log.info(f"Ingested {n} hand-typed community notes.")


# =============================================================================
# EXECUTION MODE 4: GEMINI SYNTHESIS (new google-genai SDK, schema-constrained
# JSON output, exponential backoff + jitter, lexical grounding filter)
# =============================================================================
def run_generate():
    log.info("Initializing local LLM synthesis pass...")
    if not OPENAI_AVAILABLE:
        log.error("openai is not installed. Run: pip install openai")
        return

    if GENERATION_BACKEND != "local":
        log.error("Only local backend is supported in this script version.")
        return

    client = openai.OpenAI(base_url=LOCAL_BASE_URL, api_key="sk-no-key-required")

    done_chunks: Set[str] = set()
    if DONE_CHUNKS_PATH.exists():
        done_chunks = set(DONE_CHUNKS_PATH.read_text().splitlines())

    sources = list(load_jsonl(TEXT_PATH)) + list(load_jsonl(COMMUNITY_TEXT_PATH))
    if not sources:
        log.error("No extracted text found. Run --mode extract first (and optionally --mode reddit).")
        return

    work_items: List[Tuple[str, str, str]] = []
    for rec in sources:
        url = rec.get("url", "unknown-source")
        for chunk in chunk_text(rec["text"]):
            cid = hashlib.md5((url + "|" + chunk[:80]).encode()).hexdigest()
            if cid not in done_chunks:
                work_items.append((cid, url, chunk))

    log.info(f"{len(work_items)} chunks queued for generation ({len(done_chunks)} already completed).")
    iterator = tqdm(work_items, desc="Gemini synthesis") if TQDM_AVAILABLE else work_items

    with RAW_PAIRS_PATH.open("a", encoding="utf-8") as fout, \
         DONE_CHUNKS_PATH.open("a", encoding="utf-8") as fcp, \
         REJECTED_PAIRS_PATH.open("a", encoding="utf-8") as frej:

        for cid, url, chunk in iterator:
            # Removed GEMINI_MIN_INTERVAL sleep for local backend (no rate limits)
            pairs: List[QAPair] = []
            success = False
            for attempt in range(GEMINI_MAX_RETRIES):
                try:
                    response = client.chat.completions.create(
                        model=DEFAULT_MODEL_NAME,
                        messages=[
                            {"role": "system", "content": GENERATION_SYSTEM},
                            {"role": "user", "content": f"Context Text Segment:\n{chunk}"}
                        ],
                        temperature=0.5,
                        response_format={
                            "type": "json_schema",
                            "json_schema": {
                                "name": "qa_pairs",
                                "strict": True,
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "pairs": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "questions": {
                                                        "type": "array",
                                                        "items": {"type": "string"}
                                                    },
                                                    "answer": {"type": "string"},
                                                    "pair_type": {"type": "string"}
                                                },
                                                "required": ["questions", "answer", "pair_type"],
                                                "additionalProperties": False
                                            }
                                        }
                                    },
                                    "required": ["pairs"],
                                    "additionalProperties": False
                                }
                            }
                        }
                    )
                    content = response.choices[0].message.content
                    if not content:
                        raise ValueError("Model returned empty content")
                    
                    parsed_json = json.loads(content)
                    if "pairs" not in parsed_json:
                        raise ValueError("Model did not return 'pairs' key in JSON")
                    pairs = [QAPair(**p) for p in parsed_json["pairs"]]
                    success = True
                    break
                except Exception as e:
                    wait_t = min(120, (2 ** attempt) * 5) + random.uniform(0, 3)
                    log.warning(f"[{attempt + 1}/{GEMINI_MAX_RETRIES}] Local LLM call failed ({e}); "
                                f"backing off {wait_t:.0f}s")
                    time.sleep(wait_t)

            if not success:
                log.warning(f"Giving up on a chunk from {url} after {GEMINI_MAX_RETRIES} attempts.")
                continue

            kept = rejected = 0
            for p in pairs:
                a = p.answer.strip()
                pt = p.pair_type.strip().lower()
                if not a or not p.questions:
                    continue
                
                # Check grounding once per answer
                if ENABLE_GROUNDING_FILTER and not is_grounded(a, chunk, pair_type=pt):
                    frej.write(json.dumps(
                        {"questions": p.questions, "answer": a, "source": url, "reason": "low_lexical_overlap"},
                        ensure_ascii=False) + "\n")
                    rejected += len(p.questions)
                    continue
                
                # Unroll the questions
                for q_text in p.questions:
                    q = q_text.strip()
                    if not q: continue
                    turn = {
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": a},
                        ],
                        "source": url,
                }
                fout.write(json.dumps(turn, ensure_ascii=False) + "\n")
                kept += 1

            fcp.write(cid + "\n")
            fout.flush()
            fcp.flush()
            frej.flush()
            if not TQDM_AVAILABLE:
                log.info(f"[{url}] kept {kept}, rejected {rejected} (ungrounded)")


# =============================================================================
# EXECUTION MODE 5: SHINGLE-JACCARD DEDUP & TRAIN/VAL SPLIT
# =============================================================================
def run_dedup():
    log.info("Running shingle-Jaccard deduplication and validation split...")
    if not RAW_PAIRS_PATH.exists():
        log.error("Raw synthesized pairs missing. Run --mode generate first.")
        return

    random.seed(SEED)
    unique_conversations: List[dict] = []
    unique_shingles: List[Tuple[Set[str], int]] = []  # (shingle set, size) — parallel list

    n_seen = 0
    for entry in load_jsonl(RAW_PAIRS_PATH):
        n_seen += 1
        user_content = entry["messages"][1]["content"]
        assistant_content = entry["messages"][2]["content"]
        sh = char_shingles(user_content + " " + assistant_content)
        if not sh:
            continue

        n = len(sh)
        is_dup = False
        for other_sh, other_n in unique_shingles:
            # Sound pre-filter: Jaccard(A,B) <= min(|A|,|B|)/max(|A|,|B|) always holds
            # (intersection <= smaller set, union >= larger set), so if that ratio
            # already misses the threshold, the expensive set-intersection below can't help.
            smaller, larger = (n, other_n) if n < other_n else (other_n, n)
            if larger == 0 or smaller / larger < SIMILARITY_THRESHOLD:
                continue
            inter = len(sh & other_sh)
            union = n + other_n - inter
            if union and inter / union >= SIMILARITY_THRESHOLD:
                is_dup = True
                break

        if not is_dup:
            unique_conversations.append(entry)
            unique_shingles.append((sh, n))

    log.info(f"Deduplication finished: {n_seen} raw pairs -> {len(unique_conversations)} unique "
              f"({n_seen - len(unique_conversations)} dropped as near-duplicates).")

    random.shuffle(unique_conversations)
    split_idx = int(len(unique_conversations) * (1 - VAL_FRACTION))
    train_pool = unique_conversations[:split_idx]
    val_pool = unique_conversations[split_idx:]

    with TRAIN_OUT.open("w", encoding="utf-8") as f:
        json.dump(train_pool, f, indent=2, ensure_ascii=False)
    with VAL_OUT.open("w", encoding="utf-8") as f:
        json.dump(val_pool, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("  PIEAS DATASET PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Train: {TRAIN_OUT}  ({len(train_pool)} entries)")
    print(f"  Val:   {VAL_OUT}  ({len(val_pool)} entries)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PIEAS Dataset Pipeline")
    parser.add_argument(
        "--mode",
        choices=["crawl", "extract", "reddit", "generate", "dedup"],
        required=True,
        help="'reddit' is a legacy alias kept for run_reddit.sh — it now runs "
             "run_community() (manual notes ingestion), not live scraping.",
    )
    args = parser.parse_args()
    ensure_dirs()

    if args.mode == "crawl":
        run_crawl()
    elif args.mode == "extract":
        run_extract()
    elif args.mode == "reddit":
        run_community()
    elif args.mode == "generate":
        run_generate()
    elif args.mode == "dedup":
        run_dedup()
