#!/usr/bin/env python3
"""
config.py
Centralized configuration for the PIEAS chatbot dataset-collection pipeline.

This file locks down environment paths, crawl scope, and every threshold the
paper needs to be reproducible from (cite these numbers directly in Section
III / your methodology). Directory names are UNCHANGED from the original
project layout so they still line up with 02_dataset/ in the project
structure doc and with run_crawl.sh / run_reddit.sh / run_generate.sh /
run_dedup.sh as-is.
"""

from pathlib import Path

# =============================================================================
# Directory structure
# =============================================================================
BASE_DIR      = Path(__file__).resolve().parent
DATA_DIR      = BASE_DIR.parent / "02_dataset"
RAW_DIR       = DATA_DIR / "raw"
EXTRACT_DIR   = DATA_DIR / "extracted"
PROCESSED_DIR = DATA_DIR / "processed"

# =============================================================================
# Crawl target boundaries
# =============================================================================
SEED_URLS = [
    "https://www.pieas.edu.pk/",
    "https://admissions.pieas.edu.pk/",
    "https://bic.pieas.edu.pk/",
]
EXTERNAL_TARGETS = [
    "https://en.wikipedia.org/wiki/Pakistan_Institute_of_Engineering_and_Applied_Sciences"
]
ALLOWED_DOMAIN_SUFFIX = "pieas.edu.pk"
RESPECT_ROBOTS_TXT    = True   # check each host's robots.txt before fetching from it

# =============================================================================
# Community / social-media augmentation — READ THIS BEFORE ENABLING ANYTHING
#
# This pipeline does NOT auto-scrape Reddit, Quora, or Facebook. Short version
# of why (full reasoning is in the chat writeup that shipped with this
# rewrite, and in the docstring of run_community() in the main script):
#
#   - Reddit shut down unauthenticated .json access in May 2026 and its
#     current Rule 8 explicitly names "unauthorized scraping" as a bannable
#     offense. Reddit has also litigated against companies for exactly this
#     (Reddit v. Anthropic, Reddit v. SerpApi, both filed 2025). Rotating
#     user agents to route around a block, which the original script did, is
#     evasion, not a gray area.
#   - Quora's Terms of Service explicitly forbid automated scraping, and
#     there is no researcher-friendly official alternative.
#   - Facebook/Instagram DOES have a legitimate academic route (Meta Content
#     Library, applied for through ICPSR), but it requires institutional
#     review that takes 2-6 weeks and gates bulk CSV export behind a 15k+
#     follower/like threshold most single-university pages won't clear. Not
#     viable on a tight deadline.
#
# If you and your teammate want real student phrasing in the mix, do it by
# hand: read public threads yourselves and type notes into the file below.
# That's manual research reading (same as citing a forum post in your related
# work), not bulk automated collection, and it keeps your data-provenance
# story completely clean for a peer reviewer. See run_community() for the
# exact expected JSONL format.
# =============================================================================
COMMUNITY_NOTES_PATH = EXTRACT_DIR / "community_notes.jsonl"   # YOU CREATE, optional, hand-typed only

# =============================================================================
# Pipeline file registry
# =============================================================================
MANIFEST_PATH        = EXTRACT_DIR / "manifest.jsonl"
TEXT_PATH            = EXTRACT_DIR / "pages.jsonl"
COMMUNITY_TEXT_PATH  = EXTRACT_DIR / "reddit.jsonl"     # name kept for compatibility with run_reddit.sh / existing docs
RAW_PAIRS_PATH       = EXTRACT_DIR / "llama_raw.jsonl"
DONE_CHUNKS_PATH     = EXTRACT_DIR / "done_chunks.txt"
REJECTED_PAIRS_PATH  = EXTRACT_DIR / "rejected_pairs.jsonl"   # pairs the grounding filter dropped — keep for your paper's data-quality appendix

TRAIN_OUT = PROCESSED_DIR / "pieas_llama_train.json"
VAL_OUT   = PROCESSED_DIR / "pieas_llama_val.json"

# =============================================================================
# Runtime / networking constraints
# =============================================================================
USER_AGENT      = "PIEAS-Chatbot-ResearchBot/3.0 (+academic final-year project; FIT 2026 submission)"
REQUEST_TIMEOUT = 25
DEFAULT_DELAY_SECS = 1.5
MAX_PAGES       = 15000
MAX_DEPTH       = 10
MAX_DOWNLOAD_MB = 25    # skip any single page/PDF larger than this — protects disk and OCR time from a runaway file

# =============================================================================
# Cleaning & token chunking
# =============================================================================
CHUNK_CHARS    = 1800   # synthesis chunk size. Keep small: the grounding filter compares each answer against
                        # its source chunk, and a very large chunk contains most common words and dozens of
                        # numbers, so almost any answer would pass.
CHUNK_OVERLAP  = 200
ALTERNATIVE_CHUNK_SIZES = [512, 1024, 1800]  # For RAG chunking alignment and ablation
MIN_TEXT_CHARS = 80
MIN_PDF_CHARS  = 180

# =============================================================================
# Multi-Model Registry & Configuration
# =============================================================================
MODEL_REGISTRY = {
    "llama3.1-8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
}
DEFAULT_MODEL_KEY = "llama3.1-8b"
DEFAULT_MODEL_NAME = MODEL_REGISTRY[DEFAULT_MODEL_KEY]

# =============================================================================
# OCR fallback
# PIEAS's prospectus / fee-schedule / merit-list PDFs are frequently scanned
# images rather than text PDFs (very common for Pakistani institutional
# sites). PyMuPDF's text layer returns nothing for those. If native
# extraction comes back under MIN_PDF_CHARS, we fall back to rendering each
# page and running Tesseract OCR on it.
#
# System prerequisite (not a pip package): Tesseract must be installed, e.g.
#   sudo apt-get install tesseract-ocr
# =============================================================================
ENABLE_OCR_FALLBACK = True
OCR_DPI       = 200
OCR_LANGUAGES = "eng"   # switch to "eng+urd" (and install the Urdu tesseract pack) if you expect Urdu-script PDFs

# =============================================================================
# LLM synthesis controls (Local vLLM / Gemini)
# =============================================================================
GENERATION_BACKEND  = "local"
LOCAL_BASE_URL      = "http://localhost:8000/v1"
GEMINI_MODEL        = "gemini-2.5-flash"
PAIRS_PER_CHUNK      = 5     # sized for 1,800-character chunks; asking for more forces the model to pad with weak or invented pairs
GEMINI_MIN_INTERVAL  = 6.5   # seconds between calls. Free-tier Flash is roughly 10-15 RPM as of mid-2026, but
                              # Google has changed this multiple times in the last year — check
                              # https://ai.google.dev/gemini-api/docs/rate-limits for your project's ACTUAL
                              # tier before kicking off an overnight run, and adjust this number accordingly.
GEMINI_MAX_RETRIES   = 5

ENABLE_GROUNDING_FILTER = True   # reject a synthesized pair if its answer isn't lexically supported by the source chunk
GROUNDING_MIN_OVERLAP   = 0.30   # fraction of the answer's content-words that must appear in the source chunk

# =============================================================================
# Validation split & Jaccard-shingle deduplication
# =============================================================================
VAL_FRACTION          = 0.10
SIMILARITY_THRESHOLD  = 0.85
SHINGLE_SIZE          = 5       # CHARACTER n-gram size (not word n-gram — tested both; word-level
                                  # shingles are the textbook definition but are far too brittle at
                                  # QA-pair length: a single inserted word can swing whole-text Jaccard
                                  # by 15-20 points on a ~15-word string, so real near-duplicates slip
                                  # under a 0.85 threshold. Character shingles are the standard choice
                                  # for near-dedup of short strings and are calibrated correctly here —
                                  # see the worked examples in the chat writeup that shipped with this file.
SEED                  = 42

STOPWORDS = set(
    "a an the of to in for is are was were and or on with at by from as it its "
    "this that be can how what when where which who why do does did done i you "
    "we they he she it your our their me my".split()
)

