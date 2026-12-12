"""Check every synthesised pair; log how many each stage removes.

Stages, in order (a failing check removes only that version of a fact; the fact
stays while at least one version passes):
  rules (no GPU, .venv)
    1. valid JSON                     (counted per excerpt, from raw_outputs.jsonl)
    2. no empty question/answer/evidence
    3. evidence is in the excerpt word for word (whitespace squeezed: PDF line breaks)
    4. every number in the answer appears in the evidence
    5. no "this", "these", "the above", "the text", "the passage", "the document", "the table"
    6. nothing that depends on a token Qwen flagged as garbled OCR
  llm (gpt-oss-20b, OpenAI family: a second family)
    7. the answer is supported by the evidence (else the whole fact goes). For table excerpts
       the verifier sees the whole row(s) the evidence quote sits in: a quoted cell
       ("Aggregate Score: 75.38") does not name its programme, the row does (2026-12-04).
    8. each version is self-contained and is answered by the answer (the three versions
       ask the same thing)

Prints counts only, never pairs. The study ran both stages for the tags "full" and "tables2".

Run:
  .venv/bin/python 01_data_collection/verify.py rules --tag pilot
  # serve the verifier (separate shell, GPU free):
  #   .venv-vllm/bin/vllm serve openai/gpt-oss-20b --port 8001 --max-model-len 8192 \
  #       --gpu-memory-utilization 0.85 --max-num-seqs 64
  .venv/bin/python 01_data_collection/verify.py llm --tag pilot
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402

VERIFIER_MODEL = "openai/gpt-oss-20b"
VERIFIER_URL = "http://localhost:8001/v1"
CONCURRENCY = 48
STYLES = ("formal", "casual", "short")

NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
DEICTIC_RE = re.compile(r"\b(this|these|the above|the text|the passage|the document|the table|the excerpt)\b", re.I)

VERIFIER_PROMPT = """You check training data for a question-answering dataset about PIEAS, a university in Pakistan.

Evidence (copied from an official PIEAS document):
\"\"\"{evidence}\"\"\"

Answer: {answer}

Questions:
{questions}

Decide:
- "supported": is the answer fully supported by the evidence? Every name, number, date and unit must match the evidence exactly; nothing may be added, computed or guessed.
- For each question:
  - "self_contained": can a student ask it with no document in front of them? It must name what it is about (programme, item, session or office when they matter) and must not point at a text ("this", "the above").
  - "answered": does the answer correctly and fully answer this question?

Return only JSON:
{{"supported": true, "questions": {{{keys}}}}}"""


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def squeeze(s: str) -> str:
    return " ".join(s.split())


def numset(s: str) -> set[str]:
    out = set()
    for n in NUM_RE.findall(s):
        n = n.replace(",", "").rstrip(".")
        try:
            f = float(n)
            out.add(str(int(f)) if f == int(f) else repr(f))
        except ValueError:
            out.add(n)
    return out


def rule_check(p: dict, chunk_text: str) -> str | None:
    q, a, e = p["question"], p["answer"], p["evidence"]
    if not q or not a or not e:
        return "2_empty_field"
    if squeeze(e) not in squeeze(chunk_text):
        return "3_evidence_not_in_source"
    if not numset(a) <= numset(e):
        return "4_answer_number_not_in_evidence"
    if DEICTIC_RE.search(q):
        return "5_question_points_at_text"
    # A fact depends on a flagged token when its ANSWER uses it (or is part of it). The evidence
    # line may contain a flagged phrase while the answer comes from another part of the line.
    for tok in p.get("ocr_suspect") or []:
        t = squeeze(str(tok))
        if len(t) >= 2 and (t in squeeze(a) or squeeze(a) in t):
            return "6_depends_on_ocr_suspect"
    return None


def cmd_rules(args) -> None:
    d = P.SYNTH_DIR / args.tag
    chunks = {c["chunk_id"]: c["text"] for c in read_jsonl(d / "chunks.jsonl")}
    raws = read_jsonl(d / "raw_outputs.jsonl")
    pairs = read_jsonl(d / "pairs.jsonl")
    passed, rejected = [], []
    for p in pairs:
        why = rule_check(p, chunks.get(p["chunk_id"], ""))
        if why:
            rejected.append({**p, "rejected_at": why})
        else:
            passed.append(p)
    write_jsonl(d / "after_rules.jsonl", passed)
    write_jsonl(d / "rejected_rules.jsonl", rejected)
    stage = Counter(r["rejected_at"] for r in rejected)
    log = {"excerpts": len(raws), "1_unparsable_excerpts": sum(1 for r in raws if not r["parsed"]),
           "pairs_in": len(pairs), "facts_in": len({p["fact_id"] for p in pairs}),
           "removed_by_stage": dict(sorted(stage.items())), "pairs_after_rules": len(passed),
           "facts_after_rules": len({p["fact_id"] for p in passed})}
    (d / "verify_rules.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(log, indent=2))


def parse_json(text: str):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    for cand in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            return json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def evidence_for_verifier(p: dict, chunk_text: str) -> str:
    """Text excerpts: the quote itself. Table excerpts (one row per line): the row(s) the quote is in."""
    if p.get("source_kind") != "table" or not chunk_text:
        return p["evidence"]
    e = squeeze(p["evidence"])
    lines = [ln for ln in chunk_text.splitlines() if e and e in squeeze(ln)]
    if not lines:   # the quote spans rows: use every row that holds a piece of it
        parts = [squeeze(x) for x in re.split(r"[;\n]", p["evidence"]) if len(squeeze(x)) >= 8]
        lines = [ln for ln in chunk_text.splitlines() if any(x in squeeze(ln) for x in parts)]
    return "\n".join(lines) or p["evidence"]


async def judge_facts(facts: dict[str, list[dict]], chunks: dict[str, str]) -> dict[str, dict]:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(base_url=VERIFIER_URL, api_key="local")
    sem = asyncio.Semaphore(CONCURRENCY)

    async def one(fid, versions):
        styles = [v["style"] for v in versions]
        qtext = "\n".join(f"{v['style']}: {v['question']}" for v in versions)
        keys = ", ".join(f'"{s}": {{"self_contained": true, "answered": true}}' for s in styles)
        ev = evidence_for_verifier(versions[0], chunks.get(versions[0]["chunk_id"], ""))
        prompt = VERIFIER_PROMPT.format(evidence=ev, answer=versions[0]["answer"],
                                        questions=qtext, keys=keys)
        async with sem:
            for attempt in range(3):
                try:
                    r = await client.chat.completions.create(
                        model=VERIFIER_MODEL, messages=[{"role": "user", "content": prompt}],
                        temperature=0.0, max_tokens=2000, reasoning_effort="low")
                    obj = parse_json(r.choices[0].message.content)
                    if isinstance(obj, dict) and "supported" in obj:
                        return fid, obj
                except Exception as e:  # noqa: BLE001  (retry, then record the failure)
                    err = str(e)
                await asyncio.sleep(1 + attempt)
            return fid, {"error": "no valid verdict after 3 tries"}

    results = await asyncio.gather(*(one(f, v) for f, v in facts.items()))
    return dict(results)


def cmd_llm(args) -> None:
    d = P.SYNTH_DIR / args.tag
    rules_log = json.loads((d / "verify_rules.json").read_text())
    passed = read_jsonl(d / "after_rules.jsonl")
    rejected = read_jsonl(d / "rejected_rules.jsonl")
    facts = defaultdict(list)
    for p in passed:
        facts[p["fact_id"]].append(p)
    chunks = {c["chunk_id"]: c["text"] for c in read_jsonl(d / "chunks.jsonl")}
    verdicts = asyncio.run(judge_facts(facts, chunks))

    final, stage = [], Counter()
    for fid, versions in facts.items():
        v = verdicts.get(fid, {})
        if "error" in v:
            for p in versions:
                rejected.append({**p, "rejected_at": "7_verifier_no_verdict"})
                stage["7_verifier_no_verdict"] += 1
            continue
        if v.get("supported") is not True:
            for p in versions:
                rejected.append({**p, "rejected_at": "7_not_supported"})
                stage["7_not_supported"] += 1
            continue
        qv = v.get("questions") or {}
        for p in versions:
            s = qv.get(p["style"]) or {}
            if s.get("self_contained") is not True:
                rejected.append({**p, "rejected_at": "8_not_self_contained"})
                stage["8_not_self_contained"] += 1
            elif s.get("answered") is not True:
                rejected.append({**p, "rejected_at": "8_not_answered_same_thing"})
                stage["8_not_answered_same_thing"] += 1
            else:
                final.append({**p, "verifier": VERIFIER_MODEL})

    write_jsonl(d / "verified.jsonl", final)
    write_jsonl(d / "rejected.jsonl", rejected)
    per_fact = Counter(Counter(p["fact_id"] for p in final).values())
    removed = {**rules_log["removed_by_stage"], **dict(sorted(stage.items()))}
    L = [f"# Verify log ({args.tag})", "",
         f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} by `verify.py`. "
         f"Verifier: `{VERIFIER_MODEL}`.", "",
         f"- Excerpts: {rules_log['excerpts']} (unparsable: {rules_log['1_unparsable_excerpts']})",
         f"- Pairs in: {rules_log['pairs_in']} ({rules_log['facts_in']} facts)", "",
         "| Stage | Pairs removed |", "|---|---:|"]
    L += [f"| {k} | {n} |" for k, n in removed.items()]
    L += ["", f"- Pairs kept: **{len(final)}** ({len({p['fact_id'] for p in final})} facts)",
          f"- Facts keeping 3 / 2 / 1 versions: {per_fact.get(3, 0)} / {per_fact.get(2, 0)} / {per_fact.get(1, 0)}",
          f"- Kept pairs with a number: {sum(1 for p in final if p.get('has_number'))}"]
    (d / "verify_log.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rules", "llm"):
        sp = sub.add_parser(name)
        sp.add_argument("--tag", default="full")
    args = ap.parse_args()
    {"rules": cmd_rules, "llm": cmd_llm}[args.cmd](args)


if __name__ == "__main__":
    main()
