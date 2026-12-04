"""One place for every data path, so the scripts that write a file and the ones that
read it can never disagree (plan M4: "Save to a path from shared/paths.py")."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "02_dataset"

RAW_MANIFEST = DATA / "raw" / "manifest.jsonl"
RAW_FILES = DATA / "raw" / "files"
EXTRACT_DIR = DATA / "extracted"
EXTRACT_LOG = EXTRACT_DIR / "extract_log.jsonl"
EXTRACT_DOCS = EXTRACT_DIR / "docs"
CLEANED_DOCS = DATA / "cleaned" / "docs.jsonl"
STATS_DIR = DATA / "stats"

TABLES_DIR = DATA / "tables"
TABLE_PAGE_IMAGES = TABLES_DIR / "page_images"
TABLE_QWEN_JOBS = TABLES_DIR / "qwen_jobs.jsonl"
TABLE_QWEN_OUT = TABLES_DIR / "qwen_tables.jsonl"
TABLE_ROWS = TABLES_DIR / "rows.jsonl"
TABLE_DROPPED = TABLES_DIR / "dropped_rows.jsonl"
TABLE_LOG = STATS_DIR / "table_log.md"

INDEX_DIR = ROOT / "03_experiments" / "c1_rag_only" / "index"
INDEX_FAISS = INDEX_DIR / "pieas.faiss"
INDEX_META = INDEX_DIR / "pieas_meta.jsonl"
INDEX_INFO = INDEX_DIR / "index_info.json"

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SYNTH_MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
