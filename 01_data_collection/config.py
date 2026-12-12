"""Settings for the crawl and the text extraction: scope, limits, robots.txt handling, name-list rules."""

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
# Runtime / networking constraints
# =============================================================================
USER_AGENT      = "PIEAS-QA-ResearchCrawler/1.0 (academic research crawler; respects robots.txt)"
REQUEST_TIMEOUT = 40
DEFAULT_DELAY_SECS = 1.5
MAX_PAGES       = 15000
MAX_DEPTH       = 10
MAX_DOWNLOAD_MB = 150   # a scanned prospectus is often 30-80 MB; every file still skipped is logged

# =============================================================================
# Crawl v2 (crawl.py)
# =============================================================================
QUARANTINE_DIR    = DATA_DIR / "quarantine"      # files that look like name lists; never used
RAW_FILES_DIR     = RAW_DIR / "files"            # every downloaded page/file, named by content hash
CRAWL_MANIFEST    = RAW_DIR / "manifest.jsonl"   # one line per fetched URL
CRAWL_EXCLUDED    = RAW_DIR / "excluded.jsonl"   # every URL not fetched, with the reason
CRAWL_OFFSITE     = RAW_DIR / "offsite_links.jsonl"
CRAWL_AUDIT       = DATA_DIR / "stats" / "crawl_audit.md"

# The lab network resolves some pieas.edu.pk hosts to internal servers with the
# wrong TLS certificate. Resolve PIEAS hosts through public DNS instead.
PUBLIC_DNS_SERVER = "8.8.8.8"

# robots.txt is respected everywhere except where permission is recorded here.
# 2026-12-03: the project supervisor approved research use of the news/notice
# PDFs that www.pieas.edu.pk stores under /images/ (disallowed in its robots.txt).
# Only these exact files; the rest of /images/ stays blocked. The paper's ethics
# statement must say so.
ROBOTS_OVERRIDES = [
    (r"^https://www\.pieas\.edu\.pk/images/_proclaim-images/\d+/_proclaim-\d+-pdf\.pdf$",
     "permission from the project supervisor, 2026-12-03"),
]

# Hosts under pieas.edu.pk that are not content (portals, logins) or are stale
# (the old site would put superseded fees into training and the index).
EXCLUDED_HOSTS = {
    "old.pieas.edu.pk", "teams.canvas.pieas.edu.pk", "canvas.pieas.edu.pk",
    "lms.pieas.edu.pk", "red.pieas.edu.pk", "mail.pieas.edu.pk",
    "webmail.pieas.edu.pk", "portal.pieas.edu.pk",
}

# Name lists only. Written narrowly: "merit" alone would also block
# the closing-merit page, which we must keep. Matched against the lower-cased URL.
NAME_LIST_URL_PATTERNS = [
    r"merit[\s_%20-]*list", r"selected[\s_%20-]*candidates?", r"selection[\s_%20-]*list",
    r"provisional[\s_%20-]*(list|selection)", r"waiting[\s_%20-]*list", r"short[\s_%20-]*listed",
    r"shortlist", r"eligible[\s_%20-]*candidates?", r"interview[\s_%20-]*(list|schedule)",
    r"admitted[\s_%20-]*students", r"roll[\s_%20-]*n(o|umber)s?", r"/results?\.cshtml",
    r"results?[\s_%20-]*(of|for|list|bs|ms|phd|mphil|entry|test|exam)",r"(test|exam)[\s_%20-]*results?",
    r"/students/achievements", r"/faculty(/|\.|profile|_profile)", r"/staff(/|\.)", r"/people(/|\.)",
    r"profile\.cshtml", r"/alumni",
]
NAME_LIST_URL_KEEP = [r"closing[\s_%20-]*merit"]   # never excluded by the patterns above

# Not content: logins, robots-disallowed areas, feeds.
NON_CONTENT_URL_PATTERNS = [
    r"lgn\.aspx", r"login", r"logout", r"/webmail", r"/papercut", r"/forms/", r"/webmaster/",
    r"/wp-admin", r"/feed/?$",
    r"(gallery|portfolio|slider|banner|carousel|logo|icon|thumb)[^?]*\.(jpe?g|png)(\?|$)",  # decoration, not notices
    r"(team|user-images|success-photos|people|staff|faculty|profile|avatar)[^?]*\.(jpe?g|png)(\?|$)",  # photos of people
r"\.(css|js|ico|svg|woff2?|ttf|eot|mp4|mp3|avi|zip|rar|7z|exe)(\?|$)",
]

DOWNLOAD_EXTENSIONS = {".pdf": "pdf", ".doc": "doc", ".docx": "docx", ".xls": "xls",
                       ".xlsx": "xlsx", ".jpg": "image", ".jpeg": "image", ".png": "image"}

# Content check after download: a file over these counts is
# treated as a name list and goes to quarantine.
NAME_CHECK_MAX_CNIC          = 2    # 12345-1234567-1
NAME_CHECK_MAX_PARENT_MARKS  = 4    # "S/O", "D/O", "Father Name"
NAME_CHECK_MAX_ROLL_ROWS     = 15   # lines that start with a serial and contain a roll/registration number

# Corpus scope (decided 2026-12-04): information about PIEAS as an institution.
# Research-article PDFs hosted by PIEAS's journal (PJNM) are science, not institutional
# facts, and were 34% of the text. They are left out of BOTH the search index and the
# training data, so SFT and RAG always learn from the same documents. The journal's own
# web pages (what it is, who publishes it) stay.
SCOPE_EXCLUDE_URL_PATTERNS = [
    (r"^https?://pjnm\.pieas\.edu\.pk/pdf/", "journal research article"),
    # Decided 2026-12-04: a public notice naming individual bond defaulters, with CNICs. It
    # escaped the name-list check (2 CNICs; the limit is "more than 2"). Rule:
    # no name lists, no personal data about individuals.
    (r"^https?://www\.pieas\.edu\.pk/publicnotices/defaulters", "notice naming individuals"),
]

MIN_PDF_CHARS = 180   # a PDF with less native text than this is treated as scanned and goes to OCR
