"""Qwen turns the cleaned documents and the verified table rows into training pairs.

Prompt: PROMPT below (its SHA-256 is recorded in synth_info.json).
  - Text: 1,800-character excerpts with 200 characters of overlap, cut at line breaks;
    at most 5 facts per excerpt.
  - Tables: rows from read_tables.py, at most ROWS_PER_TABLE_CHUNK rows per excerpt,
    one fact per row, no cap.
  - Every fact comes back in three versions (formal, casual, short) with the same answer and
    evidence. Each version becomes one line in pairs.jsonl with a shared fact_id and a style.
Source documents are exactly the ones in the search index (same cleaned docs, same table rows,
OCR tables replaced by verified rows), so SFT and RAG learn from the same material.

This script prints counts only.

Run in .venv-vllm (needs the GPU to itself):
  .venv-vllm/bin/python 01_data_collection/synthesize.py --tag pilot --pilot 20
  .venv-vllm/bin/python 01_data_collection/synthesize.py --tag full
  .venv-vllm/bin/python 01_data_collection/synthesize.py --tag tables2 --kinds table
The study uses the text pairs of "full" and the table pairs of "tables2" (5 rows per excerpt; the
table part of "full" used 12 rows and skipped some, so it was replaced).
Resumable: excerpts already answered in raw_outputs.jsonl are skipped unless --force.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

CHUNK_CHARS = 1800
CHUNK_OVERLAP = 200
ROWS_PER_TABLE_CHUNK = 5     # v2 (2026-12-04): was 12; at 12 rows Qwen skipped whole rows
SEED = 2026

SYSTEM_PROMPT = """You convert one excerpt of an official university document into training
data. You are a transcriber, not an author.

Rules
1. Use only the text inside <source>. Never add, infer, compute, round,
   convert or update any fact, name, number, date or unit.
2. Every answer needs one verbatim quote from the source ("evidence"),
   copied character for character, at most 300 characters.
3. Copy numbers exactly as written, including separators and currency.
4. Questions must be self-contained: name the programme, session and
   office explicitly. Never write "this", "the above" or "the text".
5. If a token looks like garbled OCR, do not guess. List it in
   "ocr_suspect" and write no pair that depends on it.
6. Skip navigation, footers, lists of people, and anything about a named
   student. Office contact details are allowed.
7. For every fact, write three questions with the same answer and evidence:
   "formal" (a full, polite sentence), "casual" (how a student types to a
   friend, in English) and "short" (keyword style, like a search box). All
   three must still name the programme and the session. English only.
8. If there are no usable facts, return empty lists.
9. Output JSON only.

Schema
{"doc_quality": "clean|ocr_noisy|boilerplate",
 "valid_for": "<session stated in the excerpt, or null>",
 "outdated_signal": "<verbatim phrase suggesting superseded info, or null>",
 "ocr_suspect": [],
 "facts": [{"answer": "", "evidence": "",
            "questions": {"formal": "", "casual": "", "short": ""},
            "category": "admissions|fees|hostel|curriculum|placements|other",
            "has_number": true}]}
At most 5 facts. Fewer is better than weak ones."""

TABLE_LINE_OLD = "At most 5 facts. Fewer is better than weak ones."
# Table variant v2 (2026-12-04). v1 said "one fact for every row"; the corpus-side coverage check
# found only 60% of table numbers in a training pair, because a row with several
# values (2024 score, 2024 position, 2025 score, ...) got one fact. Decision: fix synthesis
# for all tables and re-run. v2 asks for one fact per value.
TABLE_LINE_NEW = ("Write one fact for every value in every row of the table: each number, amount, "
                  "date or score gets its own fact, each with all three questions. Name the "
                  "programme, the item and the session in every question.")
SYSTEM_PROMPT_TABLE = SYSTEM_PROMPT.replace(TABLE_LINE_OLD, TABLE_LINE_NEW)
assert SYSTEM_PROMPT_TABLE != SYSTEM_PROMPT

USER_TEMPLATE = """<meta>url: {url} | title: {title} | retrieved: {date}</meta>
<source>
{chunk}
</source>"""

STYLES = ("formal", "casual", "short")


def json_schema(max_facts: int | None) -> dict:
    s = {"type": "string"}
    fact = {"type": "object", "additionalProperties": False,
            "required": ["answer", "evidence", "questions", "category", "has_number"],
            "properties": {"answer": s, "evidence": s,
                           "questions": {"type": "object", "additionalProperties": False,
                                         "required": list(STYLES), "properties": {k: s for k in STYLES}},
                           "category": {"enum": ["admissions", "fees", "hostel", "curriculum", "placements", "other"]},
                           "has_number": {"type": "boolean"}}}
    facts = {"type": "array", "items": fact}
    if max_facts:
        facts["maxItems"] = max_facts
    return {"type": "object", "additionalProperties": False,
            "required": ["doc_quality", "valid_for", "outdated_signal", "ocr_suspect", "facts"],
            "properties": {"doc_quality": {"enum": ["clean", "ocr_noisy", "boilerplate"]},
                           "valid_for": {"type": ["string", "null"]},
                           "outdated_signal": {"type": ["string", "null"]},
                           "ocr_suspect": {"type": "array", "items": s}, "facts": facts}}


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------- excerpts
def split_text(text: str) -> list[str]:
    """~CHUNK_CHARS excerpts cut at line breaks, carrying ~CHUNK_OVERLAP characters forward."""
    lines = []
    for ln in text.splitlines():
        while len(ln) > CHUNK_CHARS:                        # a very long line: cut at a sentence end
            cut = max(ln.rfind(". ", 0, CHUNK_CHARS - 100), CHUNK_CHARS // 2)
            lines.append(ln[:cut + 1])
            ln = ln[cut + 1:].lstrip()
        lines.append(ln)
    out, cur, size = [], [], 0
    for ln in lines:
        if cur and size + len(ln) + 1 > CHUNK_CHARS:
            out.append("\n".join(cur).strip())
            keep, k = [], 0
            for prev in reversed(cur):
                if k + len(prev) + 1 > CHUNK_OVERLAP:
                    break
                keep.insert(0, prev)
                k += len(prev) + 1
            cur, size = keep, k
        cur.append(ln)
        size += len(ln) + 1
    if "\n".join(cur).strip():
        out.append("\n".join(cur).strip())
    # an excerpt that is only the carried-over overlap adds nothing
    return [c for i, c in enumerate(out) if i == 0 or len(c) > CHUNK_OVERLAP + 20]


def build_excerpts() -> list[dict]:
    docs = read_jsonl(P.CLEANED_DOCS)
    rows = read_jsonl(P.TABLE_ROWS)
    excerpts = []
    for d in docs:
        text = d["text"]
        if d.get("method") in ("pdf_ocr", "image_ocr"):   # same rule as the index: rows replace OCR tables
            text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("|"))
        for i, c in enumerate(split_text(text)):
            if len(re.findall(r"[A-Za-z]{3,}", c)) < 8:
                continue
            excerpts.append({"chunk_id": f"{d['id']}:x{i}", "kind": "text", "doc_id": d["id"],
                             "url": d.get("url"), "title": d.get("title"), "doc_year": d.get("doc_year"),
                             "date": (d.get("fetched_at") or "")[:10], "text": c})
    docs_by_id = {d["id"]: d for d in docs}
    by_table = defaultdict(list)
    for r in rows:
        by_table[r["row_id"].rsplit(":r", 1)[0]].append(r)
    for tkey, trs in by_table.items():
        d = docs_by_id.get(trs[0]["doc_id"], {})
        for g in range(0, len(trs), ROWS_PER_TABLE_CHUNK):
            part = trs[g:g + ROWS_PER_TABLE_CHUNK]
            excerpts.append({"chunk_id": f"{tkey}:g{g // ROWS_PER_TABLE_CHUNK}", "kind": "table",
                             "doc_id": trs[0]["doc_id"], "url": trs[0].get("url"), "title": d.get("title"),
                             "doc_year": d.get("doc_year"), "date": (d.get("fetched_at") or "")[:10],
                             "text": "\n".join(r["text"] for r in part), "n_rows": len(part)})
    return excerpts


# ----------------------------------------------------------------------------- run
def parse(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    for cand in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("facts"), list):
                return obj
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def to_pairs(ex: dict, obj: dict, model: str) -> list[dict]:
    out = []
    for fi, f in enumerate(obj.get("facts") or []):
        if not isinstance(f, dict):
            continue
        qs = f.get("questions") if isinstance(f.get("questions"), dict) else {}
        fact_id = f"{ex['chunk_id']}:f{fi}"
        for style in STYLES:
            out.append({"pair_id": f"{fact_id}:{style}", "fact_id": fact_id, "style": style,
                        "question": str(qs.get(style) or "").strip(), "answer": str(f.get("answer") or "").strip(),
                        "evidence": str(f.get("evidence") or "").strip(), "category": f.get("category"),
                        "has_number": f.get("has_number"), "chunk_id": ex["chunk_id"], "doc_id": ex["doc_id"],
                        "source_kind": ex["kind"], "url": ex.get("url"), "title": ex.get("title"),
                        "doc_year": ex.get("doc_year"), "valid_for": obj.get("valid_for"),
                        "outdated_signal": obj.get("outdated_signal"), "ocr_suspect": obj.get("ocr_suspect") or [],
                        "doc_quality": obj.get("doc_quality"), "synth_model": model})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="full", help="run folder under 02_dataset/synth/")
    ap.add_argument("--pilot", type=int, default=0, help="only N excerpts (about 70%% text, 30%% tables)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--no-guided", action="store_true", help="do not force the JSON schema while decoding")
    ap.add_argument("--kinds", default="text,table", help="which excerpts to run: text, table or both")
    args = ap.parse_args()

    out = P.SYNTH_DIR / args.tag
    out.mkdir(parents=True, exist_ok=True)
    f_chunks, f_raw, f_pairs, f_info = (out / n for n in
                                        ("chunks.jsonl", "raw_outputs.jsonl", "pairs.jsonl", "synth_info.json"))
    kinds = set(args.kinds.split(","))
    excerpts = [e for e in build_excerpts() if e["kind"] in kinds]
    if args.pilot:
        rng = random.Random(SEED)
        text = [e for e in excerpts if e["kind"] == "text"]
        tabs = [e for e in excerpts if e["kind"] == "table"]
        n_tab = max(1, round(args.pilot * 0.3))
        excerpts = rng.sample(text, args.pilot - n_tab) + rng.sample(tabs, n_tab)
    if args.force:
        for p in (f_chunks, f_raw, f_pairs):
            p.unlink(missing_ok=True)
    done = {r["chunk_id"] for r in read_jsonl(f_raw) if r.get("parsed")}
    todo = [e for e in excerpts if e["chunk_id"] not in done]
    print(f"excerpts: {len(excerpts)} ({dict(Counter(e['kind'] for e in excerpts))}); to run: {len(todo)}")
    if not todo:
        return

    from vllm import LLM, SamplingParams
    guided = {}
    if not args.no_guided:
        try:
            from vllm.sampling_params import StructuredOutputsParams
            guided = {"text": StructuredOutputsParams(json=json_schema(5)),
                      "table": StructuredOutputsParams(json=json_schema(None))}
        except ImportError:
            print("structured outputs not available in this vLLM; relying on the prompt")
    llm = LLM(model=P.SYNTH_MODEL, max_model_len=12288, max_num_seqs=32, gpu_memory_utilization=args.gpu_mem,
              seed=SEED)

    def sp(kind):
        kw = {"structured_outputs": guided[kind]} if guided else {}
        return SamplingParams(temperature=0.2, top_p=0.9, max_tokens=8000 if kind == "table" else 6000,
                              seed=SEED, **kw)

    convs, params = [], []
    for e in todo:
        system = SYSTEM_PROMPT_TABLE if e["kind"] == "table" else SYSTEM_PROMPT
        user = USER_TEMPLATE.format(url=e.get("url") or "", title=e.get("title") or "", date=e.get("date") or "",
                                    chunk=e["text"])
        convs.append([{"role": "system", "content": system}, {"role": "user", "content": user}])
        params.append(sp(e["kind"]))

    append_jsonl(f_chunks, todo)
    batch = 128   # write results as we go, so a crash loses little
    n_pairs, n_bad, finish = 0, 0, Counter()
    for s in range(0, len(todo), batch):
        outs = llm.chat(convs[s:s + batch], params[s:s + batch], chat_template_kwargs={"enable_thinking": False},
                        use_tqdm=False)
        raws, pairs = [], []
        for e, o in zip(todo[s:s + batch], outs):
            text = o.outputs[0].text
            obj = parse(text)
            finish[o.outputs[0].finish_reason] += 1
            raws.append({"chunk_id": e["chunk_id"], "parsed": obj is not None, "raw": text,
                         "finish_reason": o.outputs[0].finish_reason, "out_tokens": len(o.outputs[0].token_ids)})
            if obj is None:
                n_bad += 1
            else:
                pairs += to_pairs(e, obj, P.SYNTH_MODEL)
        append_jsonl(f_raw, raws)
        append_jsonl(f_pairs, pairs)
        n_pairs += len(pairs)
        print(f"  {min(s + batch, len(todo))}/{len(todo)} excerpts; pairs so far {n_pairs}; unparsable {n_bad}",
              flush=True)

    all_pairs = read_jsonl(f_pairs)
    info = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": args.tag,
            "synth_model": P.SYNTH_MODEL, "thinking": False, "temperature": 0.2, "guided_json": bool(guided),
            "prompt_sha256_text": sha(SYSTEM_PROMPT), "prompt_sha256_table": sha(SYSTEM_PROMPT_TABLE),
            "excerpts": len(excerpts), "excerpts_by_kind": dict(Counter(e["kind"] for e in excerpts)),
            "unparsable": sum(1 for r in read_jsonl(f_raw) if not r["parsed"]),
            "finish_reasons_this_run": dict(finish),
            "facts": len({p["fact_id"] for p in all_pairs}), "pairs": len(all_pairs)}
    f_info.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))   # counts only


if __name__ == "__main__":
    main()
