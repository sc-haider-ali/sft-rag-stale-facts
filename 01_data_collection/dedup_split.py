"""Remove near-duplicate training questions and split train/val by document.

Input : 02_dataset/synth/<tag>/verified.jsonl   (verify.py)
Output: 02_dataset/processed/train_preaudit.jsonl, val_preaudit.jsonl, dedup_log.json
        (the final training files; leak_audit.py later measures their overlap with the test questions)

Rules:
  - A question that names a source FILE is dropped (that version only), e.g. "proclaim 165":
    PDF file names became document titles and Qwen copied them into questions; no student
    asks that way (added 2026-12-05 after the Llama pilot; 28 versions).
  - Near-duplicate = character 5-gram Jaccard >= 0.85 between two QUESTIONS with different
    fact_ids. (The three versions of one fact look alike on purpose and are never compared.)
    Candidates come from MinHash LSH; every candidate pair is then checked exactly.
  - Same answer: the later one is a plain duplicate and is removed.
  - Different answer, and the questions name different years: two true facts, both stay.
  - Different answer otherwise: a conflict (e.g. last year's fee and this year's). Newest value wins:
    the version from the document with the newer doc_year stays; on a tie both stay, since
    their questions differ enough in wording to name different sessions. Conflicts are logged.
  - Validation = one held-out WORDING per fact (changed 2026-12-05, before the test set was final; was:
    split by source document). Every fact from every document stays in training. For about
    VAL_SHARE of the facts that kept all three versions, one version (styles rotated evenly)
    moves to validation and the other two stay in training. Validation then asks about a
    trained fact in unseen words, as the test does. The document split had held out 224 facts
    (About Us, MS admissions, contact, hostel pages ...) that C2 could never learn.
The files hold question/answer/metadata only; the training script adds the frozen system
prompt, so the prompt can be fixed in one place (shared/prompts.py).

Run: .venv/bin/python 01_data_collection/dedup_split.py
(text pairs come from synthesis run "full", table pairs from run "tables2"; see synthesize.py)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

JACCARD = 0.85
FILE_REF_RE = re.compile(r"\bproclaim\s*\d+|\.pdf\b|\bpdf\b|_pdf", re.I)
AMBIGUOUS = 0.95        # same-year questions this alike with different answers are both dropped
NUM_PERM, BANDS = 64, 16          # 16 bands of 4 rows: pairs from about Jaccard 0.5 up become candidates
VAL_SHARE = 0.10
STYLES = ("formal", "casual", "short")
SEED = 2026
PRIME = (1 << 61) - 1


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def grams(s: str, k: int = 5) -> set[str]:
    s = " ".join(s.lower().split())
    return {s[i:i + k] for i in range(max(len(s) - k + 1, 1))}


def years_in(s: str) -> set[str]:
    return set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", s))


def norm_answer(a: str) -> str:
    return " ".join(a.lower().replace(",", "").split()).rstrip(".")


def minhash(gs: set[str], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    h = np.array([zlib.crc32(g.encode()) for g in gs], dtype=np.uint64)
    return ((np.outer(h, a) + b) % PRIME).min(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="full:text;tables2:table",
                    help="tag:kinds;tag:kinds ... e.g. 'full:text;tables2:table' (verified pairs per run)")
    args = ap.parse_args()
    pairs = []
    for src in args.sources.split(";"):
        tag, kinds = src.split(":")
        keep = set(kinds.split(","))
        pairs += [p for p in read_jsonl(P.SYNTH_DIR / tag / "verified.jsonl") if p["source_kind"] in keep]
    # Only documents still in the library: a scope or privacy decision taken after synthesis
    # (e.g. config.SCOPE_EXCLUDE_URL_PATTERNS) must reach the training data too.
    library = {d["id"] for d in read_jsonl(P.CLEANED_DOCS)}
    n_before = len(pairs)
    pairs = [p for p in pairs if p["doc_id"] in library]
    out_of_library = n_before - len(pairs)
    n_before = len(pairs)
    pairs = [p for p in pairs if not FILE_REF_RE.search(p["question"])]
    names_file = n_before - len(pairs)
    # newest documents first, so "keep the first" means "keep the newest"
    pairs.sort(key=lambda p: (-(p.get("doc_year") or 0), p["pair_id"]))

    rng = np.random.default_rng(SEED)
    a = rng.integers(1, PRIME, NUM_PERM, dtype=np.uint64)
    b = rng.integers(0, PRIME, NUM_PERM, dtype=np.uint64)
    shingles = [grams(p["question"]) for p in pairs]
    sigs = np.stack([minhash(g, a, b) for g in shingles])
    rows = NUM_PERM // BANDS
    buckets = defaultdict(list)
    for i, s in enumerate(sigs):
        for band in range(BANDS):
            buckets[(band, s[band * rows:(band + 1) * rows].tobytes())].append(i)
    cand = set()
    for ids in buckets.values():
        if len(ids) > 1:
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    cand.add((ids[x], ids[y]))

    removed, reason, conflicts = set(), {}, []
    for i, j in sorted(cand):                      # i < j: i is the newer (or equal) one
        if i in removed or j in removed or pairs[i]["fact_id"] == pairs[j]["fact_id"]:
            continue
        gi, gj = shingles[i], shingles[j]
        jac = len(gi & gj) / len(gi | gj)
        if jac < JACCARD:
            continue
        if norm_answer(pairs[i]["answer"]) == norm_answer(pairs[j]["answer"]):
            removed.add(j)
            reason[j] = "near_duplicate"
        elif (years_in(pairs[i]["question"]) and years_in(pairs[j]["question"])
              and years_in(pairs[i]["question"]) != years_in(pairs[j]["question"])):
            continue   # "closing merit 2024" vs "closing merit 2025": two true facts, not a conflict
        else:
            yi, yj = pairs[i].get("doc_year") or 0, pairs[j].get("doc_year") or 0
            if yi > yj:
                resolved = "newer kept"
                removed.add(j)
                reason[j] = "conflict_older_value"
            elif jac >= AMBIGUOUS:
                # Same year, (almost) the same question, two answers: training on both would
                # teach the model that one question has two answers. Drop these two versions;
                # each fact keeps its other versions.
                resolved = "ambiguous: both versions dropped"
                removed.update((i, j))
                reason[i] = reason[j] = "ambiguous_question"
            else:
                resolved = "tie: both kept"
            conflicts.append({"kept": pairs[i]["pair_id"], "other": pairs[j]["pair_id"], "jaccard": round(jac, 3),
                              "years": [yi, yj], "resolved": resolved})

    kept = [p for i, p in enumerate(pairs) if i not in removed]

    # split: one held-out wording per chosen fact (see the docstring)
    by_fact = defaultdict(list)
    for p in kept:
        by_fact[p["fact_id"]].append(p)
    total_facts = len(by_fact)
    eligible = sorted(f for f, vs in by_fact.items() if {v["style"] for v in vs} == set(STYLES))
    random.Random(SEED).shuffle(eligible)
    chosen = eligible[:round(VAL_SHARE * total_facts)]
    val_ids = set()
    for k, fid in enumerate(chosen):
        style = STYLES[k % len(STYLES)]
        val_ids.add(next(p["pair_id"] for p in by_fact[fid] if p["style"] == style))
    train = [p for p in kept if p["pair_id"] not in val_ids]
    val = [p for p in kept if p["pair_id"] in val_ids]

    P.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(P.PROCESSED_DIR / "train_preaudit.jsonl", train)
    write_jsonl(P.PROCESSED_DIR / "val_preaudit.jsonl", val)
    log = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "sources": args.sources,
           "pairs_removed_doc_not_in_library": out_of_library,
           "pairs_removed_question_names_file": names_file,
           "pairs_in": len(pairs), "lsh_candidates": len(cand),
           "removed": dict(Counter(reason.values())), "conflicts_seen": len(conflicts),
           "conflicts_by_resolution": dict(Counter(c["resolved"] for c in conflicts)),
           "kept_pairs": len(kept), "kept_facts": total_facts,
           "split_rule": "one held-out wording per fact; every fact stays in training",
           "train": {"pairs": len(train), "facts": len({p['fact_id'] for p in train}),
                     "docs": len({p['doc_id'] for p in train})},
           "val": {"pairs": len(val), "facts": len({p['fact_id'] for p in val}),
                   "docs": len({p['doc_id'] for p in val})},
           "facts_in_val_not_in_train": len({p['fact_id'] for p in val} - {p['fact_id'] for p in train}),
           "styles_train": dict(Counter(p["style"] for p in train)),
           "styles_val": dict(Counter(p["style"] for p in val))}
    (P.PROCESSED_DIR / "dedup_log.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    write_jsonl(P.PROCESSED_DIR / "dedup_conflicts.jsonl", conflicts)
    print(json.dumps(log, indent=2))   # counts only


if __name__ == "__main__":
    main()
