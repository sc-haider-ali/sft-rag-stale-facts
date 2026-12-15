"""Data without the files from the folder that robots.txt disallows (docs/deviations.md, entry 37).

Steps (no GPU needed):
  index   same code as build_index.py on the remaining documents -> 04_evaluation/runs_review/index_norobots/
          and the top five passages per test question -> runs_review/inputs/retrieval_norobots.jsonl
  cards   training files without the cards from these documents -> runs_review/inputs/train_{short,long}_norobots.jsonl
Run:  CUDA_VISIBLE_DEVICES= .venv/bin/python 03_experiments/review_norobots.py index | cards
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "03_experiments"), str(ROOT / "03_experiments/c1_rag_only")]
from shared import paths as P  # noqa: E402

REVIEW = ROOT / "04_evaluation/runs_review"
INPUTS = REVIEW / "inputs"


def read(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def excluded_docs():
    return {d["id"] for d in read(P.CLEANED_DOCS) if d.get("robots_override")}


def index():
    import build_index
    import run_test
    old_meta = read(P.INDEX_META)
    gone = excluded_docs()
    write(INPUTS / "docs_norobots.jsonl", [d for d in read(P.CLEANED_DOCS) if d["id"] not in gone])
    write(INPUTS / "rows_norobots.jsonl", [r for r in read(P.TABLE_ROWS) if r["doc_id"] not in gone])
    P.CLEANED_DOCS, P.TABLE_ROWS = INPUTS / "docs_norobots.jsonl", INPUTS / "rows_norobots.jsonl"
    P.INDEX_DIR = REVIEW / "index_norobots"
    P.INDEX_FAISS, P.INDEX_META, P.INDEX_INFO = (P.INDEX_DIR / n for n in ["pieas.faiss", "pieas_meta.jsonl", "index_info.json"])
    build_index.main()
    keep = [m["chunk_id"] for m in old_meta if m["doc_id"] not in gone]
    assert [m["chunk_id"] for m in read(P.INDEX_META)] == keep, "chunks of the other documents changed"
    run_test.RETRIEVAL = INPUTS / "retrieval_norobots.jsonl"
    run_test.RETRIEVAL.unlink(missing_ok=True)
    run_test.retrieve_all(read(run_test.TEST_SET))
    a = {r["id"]: [h["chunk_id"] for h in r["hits"]] for r in read(REVIEW.parent / "runs/retrieval.jsonl")}
    b = {r["id"]: [h["chunk_id"] for h in r["hits"]] for r in read(run_test.RETRIEVAL)}
    print(len(old_meta), "->", len(keep), "chunks; questions whose top five changed:", sum(a[i] != b[i] for i in a), "of", len(a))


def cards():
    gone = excluded_docs()
    for name, src in [("short", "train_preaudit.jsonl"), ("long", "train_long.jsonl")]:
        rows = read(P.PROCESSED_DIR / src)
        kept = [r for r in rows if r["doc_id"] not in gone]
        write(INPUTS / f"train_{name}_norobots.jsonl", kept)
        print(name, len(rows), "->", len(kept))


if __name__ == "__main__":
    {"index": index, "cards": cards}[sys.argv[1]]()
