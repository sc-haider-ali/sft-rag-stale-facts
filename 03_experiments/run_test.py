"""Answer every test question with one tested model in the four conditions (M9).

  C0  base model, no context          (what the model knows on its own)
  C1  base model + top-5 passages     (RAG only)
  C2  base + LoRA adapter, no context (SFT only)
  C3  base + LoRA adapter + passages  (SFT + RAG)

Same system prompts as training (shared/prompts.py: rule 2 differs with and without context),
greedy decoding, the same top-5 passages for C1 and C3 and for every model (retrieved once and
saved). Base conditions run before the adapter is attached, so C0/C1 never touch LoRA weights.

Input:  04_evaluation/test_questions/test_set.jsonl  (build_test_jsonl.py)
Output: 04_evaluation/runs/retrieval.jsonl           top-5 passages per question (shared)
        04_evaluation/runs/<model>/<C>.jsonl           one answer per question
        04_evaluation/runs/<model>/run_info.json       settings, hashes, timings
The runs folder is gitignored: it repeats the test questions.

Run:
  .venv/bin/python 03_experiments/run_test.py --model llama                  # all 318 x C0-C3
  .venv/bin/python 03_experiments/run_test.py --model llama --limit 3 --out-tag smoke
Extra RAG check (Dec 9; the main runs stay top 5):
  --top-k 10 --out-tag top10                 search returns 10 passages (runs/retrieval_top10.jsonl)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_experiments"))
sys.path.insert(0, str(ROOT / "03_experiments" / "c1_rag_only"))
from shared import models as M  # noqa: E402
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402
from train_lora import git_state, load_base, read_jsonl, sha256_file, write_jsonl  # noqa: E402

TEST_SET = ROOT / "04_evaluation" / "test_questions" / "test_set.jsonl"
RUNS = ROOT / "04_evaluation" / "runs"
RETRIEVAL = RUNS / "retrieval.jsonl"
DEFAULT_ADAPTER = "v2_e3_s1"
MAX_NEW = 256                      # answers are asked to be brief; 256 leaves room for lists
BATCH = {"no_context": 32, "context": 8}
CONDITIONS = {"C0": (False, False), "C1": (False, True), "C2": (True, False), "C3": (True, True)}


def retrieval_file(k: int) -> Path:
    return RETRIEVAL if k == 5 else RUNS / f"retrieval_top{k}.jsonl"


def retrieve_all(items: list[dict], k: int = 5) -> dict[str, list[dict]]:
    """Top-k passages per question, computed once and reused by every model and condition."""
    test_hash = sha256_file(TEST_SET)
    path = retrieval_file(k)
    if path.exists():
        rows = read_jsonl(path)
        if rows and all(r.get("test_sha256") == test_hash for r in rows):
            by_id = {r["id"]: r["hits"] for r in rows}
            if all(it["id"] in by_id for it in items):
                return by_id
    from retriever import Retriever
    r = Retriever()
    all_items = read_jsonl(TEST_SET)          # always retrieve for the full set, so the file is complete
    rows = []
    for it in all_items:
        hits = r.retrieve_with_metadata(it["question"], k=k)
        rows.append({"id": it["id"], "test_sha256": test_hash,
                     "hits": [{"rank": h["rank"], "score": round(h["score"], 4), "chunk_id": h["chunk_id"],
                               "url": h.get("url"), "kind": h.get("kind"), "text": h["text"]} for h in hits]})
    RUNS.mkdir(parents=True, exist_ok=True)
    write_jsonl(path, rows)
    del r
    gc.collect()
    torch.cuda.empty_cache()
    return {row["id"]: row["hits"] for row in rows}


@torch.no_grad()
def generate(model, tok, prompts: list[str], batch: int) -> list[dict]:
    """Greedy answers, longest prompts first (less padding), returned in input order."""
    tok.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: list[dict | None] = [None] * len(prompts)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None,
                             top_k=None, use_cache=True, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        for j, i in enumerate(idx):
            n_new = int((new[j] != tok.pad_token_id).sum())
            out[i] = {"answer": texts[j].strip(), "prompt_tokens": int(enc["attention_mask"][j].sum()),
                      "new_tokens": n_new, "hit_max_new": n_new >= MAX_NEW}
    return out


def build_prompts(tok, items: list[dict], hits: dict[str, list[dict]], with_context: bool) -> list[str]:
    prompts = []
    for it in items:
        chunks = [h["text"] for h in hits[it["id"]]] if with_context else None
        prompts.append(tok.apply_chat_template(PR.messages(it["question"], chunks),
                                               add_generation_prompt=True, tokenize=False))
    return prompts


def run_condition(model, tok, name: str, items: list[dict], hits: dict, out_dir: Path) -> dict:
    _, with_context = CONDITIONS[name]
    prompts = build_prompts(tok, items, hits, with_context)
    n_passages = max((len(v) for v in hits.values()), default=0)
    batch = BATCH["no_context"] if not with_context else BATCH["context"] if n_passages <= 5 else 4
    t0 = time.time()
    res = generate(model, tok, prompts, batch)
    secs = time.time() - t0
    rows = []
    for it, r in zip(items, res):
        row = {"id": it["id"], "condition": name, "question": it["question"], **r,
               "said_idk": r["answer"].startswith(PR.IDK.rstrip("."))}
        if with_context:
            row["chunk_ids"] = [h["chunk_id"] for h in hits[it["id"]]]
            row["chunk_urls"] = [h["url"] for h in hits[it["id"]]]
        rows.append(row)
    write_jsonl(out_dir / f"{name}.jsonl", rows)
    summary = summarize(rows, secs)
    print(f"  {name}: {summary}", flush=True)
    return summary


def summarize(rows: list[dict], secs: float | None) -> dict:
    return {"n": len(rows), "seconds": round(secs, 1) if secs is not None else None,
            "said_idk": sum(r["said_idk"] for r in rows),
            "hit_max_new": sum(r["hit_max_new"] for r in rows),
            "max_prompt_tokens": max(r["prompt_tokens"] for r in rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(M.MODELS))
    ap.add_argument("--adapter", default=DEFAULT_ADAPTER, help="adapter folder under adapters/<model>/")
    ap.add_argument("--conditions", default="C0,C1,C2,C3")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items of each set+kind")
    ap.add_argument("--out-tag", default="", help="write to runs/<out-tag>/<model>/ (e.g. smoke)")
    ap.add_argument("--top-k", type=int, default=5, help="passages per question (main runs: 5)")
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoTokenizer
    import peft
    import transformers

    cfg = M.get(args.model)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in conds:
        if c not in CONDITIONS:
            raise SystemExit(f"unknown condition {c}")
    adapter_dir = P.ADAPTERS_DIR / args.model / args.adapter
    if any(CONDITIONS[c][0] for c in conds) and not (adapter_dir / "adapter_config.json").exists():
        raise SystemExit(f"no adapter at {adapter_dir}")

    items = read_jsonl(TEST_SET)
    if args.limit:
        seen: dict[tuple, int] = {}
        keep = []
        for it in items:
            k = (it["set"], it["kind"])
            if seen.get(k, 0) < args.limit:
                keep.append(it)
                seen[k] = seen.get(k, 0) + 1
        items = keep
    if args.top_k != 5 and not args.out_tag:
        raise SystemExit("--top-k runs need their own --out-tag")
    out_dir = (RUNS / args.out_tag if args.out_tag else RUNS) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    free, total = torch.cuda.mem_get_info()
    if total - free > 4e9:
        print(f"WARNING: {(total - free) / 1e9:.1f} GB of GPU memory is already in use (another user?)")

    hits = retrieve_all(items, args.top_k) if any(CONDITIONS[c][1] for c in conds) else {}
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = ("<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab()
                         else tok.eos_token)
    model = load_base(cfg["hf_id"]).eval()

    print(f"{args.model}: {len(items)} questions, conditions {conds}", flush=True)
    summaries = {}
    for c in [c for c in conds if not CONDITIONS[c][0]]:          # base model first
        summaries[c] = run_condition(model, tok, c, items, hits, out_dir)
    if any(CONDITIONS[c][0] for c in conds):
        model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
        for c in [c for c in conds if CONDITIONS[c][0]]:
            summaries[c] = run_condition(model, tok, c, items, hits, out_dir)
    # A resumed run (--conditions with only the missing ones) keeps the earlier conditions'
    # summaries, if their files cover exactly the same questions.
    for c in CONDITIONS:
        f = out_dir / f"{c}.jsonl"
        if c not in summaries and f.exists():
            rows = read_jsonl(f)
            if [r["id"] for r in rows] == [it["id"] for it in items]:
                summaries[c] = {**summarize(rows, None), "from_earlier_run": True}
    summaries = {c: summaries[c] for c in CONDITIONS if c in summaries}

    info = {
        "model": args.model, "hf_id": cfg["hf_id"],
        "adapter": str(adapter_dir.relative_to(ROOT)),
        "adapter_sha256": (sha256_file(adapter_dir / "adapter_model.safetensors")
                           if (adapter_dir / "adapter_model.safetensors").exists() else None),
        "test_set_sha256": sha256_file(TEST_SET), "n_items": len(items), "limit": args.limit,
        "retrieval_file": str(retrieval_file(args.top_k).relative_to(ROOT)),
        "retrieval_sha256": sha256_file(retrieval_file(args.top_k)) if retrieval_file(args.top_k).exists() else None,
        "top_k": args.top_k, "prompt_hash": PR.prompt_hash(), "decoding": "greedy", "max_new_tokens": MAX_NEW,
        "batch": BATCH, "conditions": summaries, "git": git_state(),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "peft": peft.__version__},
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"done -> {out_dir}")


if __name__ == "__main__":
    main()
