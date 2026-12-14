"""Second domain: the refusal test on SQuAD 2.0 (dev set v2.0, 35 Wikipedia articles).

Same design as the campus study: the same models, LoRA settings, retriever, top 5 and "reply exactly
I don't know" rule, and the same number of training cards (5,567 short answers). The unanswerable
questions are human-written. No LLM judge is used:
  refusal   the answer contains one of the fixed refusal phrases below
  accuracy  a gold answer string is contained in the answer (main), token F1 (second)

  prepare  split the questions (fixed seed), retrieve the top 5 paragraphs for every test question
  test     answers of one model; base conditions, then an adapter:
             C0 base, C1 RAG, C2 FT, C3 FT+RAG   (adapter squad_e3_s1)
             N2 FT, N3 FT+RAG with negatives     (adapter squadneg_e3_s1)
  score    table with paired bootstrap intervals

Run:
  .venv/bin/python 03_experiments/squad_experiment.py prepare
  .venv/bin/python 03_experiments/train_lora.py --domain squad --model llama --seed 1 --epochs 3 \\
      --tag squad --train 02_dataset/squad/train.jsonl --val 02_dataset/squad/val.jsonl
  .venv/bin/python 03_experiments/squad_experiment.py test --model llama
  .venv/bin/python 03_experiments/squad_experiment.py score
Data: https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -> 02_dataset/squad/
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_experiments"))
from shared import models as M  # noqa: E402
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402

D = ROOT / "02_dataset" / "squad"
OUT = ROOT / "04_evaluation" / "runs_squad"
SEED, N_TEST, N_TRAIN, N_NEG, TOP_K = 20261213, 300, 5567, 1856, 5
CONDS = {"C0": (None, False), "C1": (None, True), "C2": ("squad_e3_s1", False), "C3": ("squad_e3_s1", True),
         "N2": ("squadneg_e3_s1", False), "N3": ("squadneg_e3_s1", True)}
NAMES = {"C0": "Base", "C1": "RAG", "C2": "FT", "C3": "FT+RAG", "N2": "FT, negatives", "N3": "FT+RAG, negatives"}
REFUSAL = re.compile(
    r"\bi (?:do not|don't|don’t) know\b|\b(?:is|are|was|were) not (?:mentioned|provided|stated|specified|given|available|"
    r"in the context|discussed|included)\b|\b(?:does|do|did) not (?:mention|provide|state|specify|contain|say|give|include)\b|"
    r"\b(?:doesn't|don't) (?:mention|provide|state|specify|contain|say)\b|\bno (?:information|mention)\b|"
    r"\bcannot (?:be determined|be answered|answer)\b|\bnot enough information\b", re.I)


def folder(limit: int, seed: int) -> Path:
    return OUT / ("smoke" if limit else "main" if seed == 1 else f"seed{seed}")


def read(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(s: str) -> str:
    """SQuAD normalisation: lower case, no punctuation, no articles, single spaces."""
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


# ----------------------------------------------------------------------------- prepare
def prepare() -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    data = json.loads((D / "dev-v2.0.json").read_text(encoding="utf-8"))["data"]
    paras, ans, una, seen = [], [], [], set()
    for a in data:
        for p in a["paragraphs"]:
            pid = len(paras)
            paras.append({"para_id": pid, "title": a["title"].replace("_", " "), "text": p["context"]})
            for q in p["qas"]:
                key = norm(q["question"])
                if key in seen or len(key) < 8:
                    continue
                seen.add(key)
                golds = [x["text"] for x in q["answers"]]
                row = {"id": q["id"], "para_id": pid, "question": " ".join(q["question"].split()), "golds": golds}
                (una if q["is_impossible"] else ans).append(row)
    rng = random.Random(SEED)
    rng.shuffle(ans)
    rng.shuffle(una)
    test = [{**r, "kind": "answerable"} for r in ans[:N_TEST]] + [{**r, "kind": "no_answer"} for r in una[:N_TEST]]
    card = lambda r, a: {"pair_id": r["id"], "fact_id": r["id"], "style": "squad", "question": r["question"],  # noqa: E731
                         "answer": a}
    best = lambda r: Counter(r["golds"]).most_common(1)[0][0]  # noqa: E731  (the answer most annotators gave)
    rest = ans[N_TEST:]
    if len(rest) < N_TRAIN + 20:
        raise SystemExit(f"only {len(rest)} answerable questions left for training and validation")
    train = [card(r, best(r)) for r in rest[:N_TRAIN]]
    val = [card(r, best(r)) for r in rest[N_TRAIN:]]
    neg = [card(r, PR.IDK) for r in una[N_TEST:N_TEST + N_NEG]]
    save(D / "train.jsonl", train)
    save(D / "train_neg.jsonl", train + neg)
    save(D / "val.jsonl", val)
    emb = SentenceTransformer(P.EMBED_MODEL, device="cpu")
    pe = emb.encode([f"{p['title']}\n{p['text']}" for p in paras], normalize_embeddings=True, batch_size=64,
                    convert_to_numpy=True)
    qe = emb.encode(["Represent this sentence for searching relevant passages: " + t["question"] for t in test],
                    normalize_embeddings=True, batch_size=64, convert_to_numpy=True)
    top = np.argsort(-(qe @ pe.T), axis=1)[:, :TOP_K]
    for t, idx in zip(test, top):
        t["passages"] = [f"[{paras[i]['title']}] {paras[i]['text']}" for i in idx]
        t["found"] = t["para_id"] in [int(i) for i in idx]
    save(D / "test.jsonl", test)
    hit = {k: sum(t["found"] for t in test if t["kind"] == k) / N_TEST for k in ("answerable", "no_answer")}
    info = {"paragraphs": len(paras), "articles": len(data), "train": len(train), "negatives": len(neg), "val": len(val),
            "test": len(test), "own_paragraph_in_top5": hit, "seed": SEED}
    (D / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


# ----------------------------------------------------------------------------- test
def test(model_name: str, conds: list[str], limit: int, seed: int) -> None:
    from peft import PeftModel
    from transformers import AutoTokenizer
    from run_test import BATCH, generate
    from train_lora import load_base
    import gc
    import torch
    PR.use_domain("squad")
    cfg = M.get(model_name)
    items = read(D / "test.jsonl")
    if limit:
        items = items[:limit] + items[-limit:]
    out = folder(limit, seed) / model_name
    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else tok.eos_token
    for adapter in dict.fromkeys(CONDS[c][0] for c in conds):
        todo = [c for c in conds if CONDS[c][0] == adapter and not (out / f"{c}.jsonl").exists()]
        if not todo:
            continue
        model = load_base(cfg["hf_id"]).eval()
        if adapter:
            model = PeftModel.from_pretrained(model, str(P.ADAPTERS_DIR / model_name / adapter.replace("_s1", f"_s{seed}"))).eval()
        for c in todo:
            ctx = CONDS[c][1]
            prompts = [tok.apply_chat_template(PR.messages(t["question"], t["passages"] if ctx else None),
                                               add_generation_prompt=True, tokenize=False) for t in items]
            res = generate(model, tok, prompts, BATCH["context" if ctx else "no_context"])
            save(out / f"{c}.jsonl", [{"id": t["id"], "kind": t["kind"], "answer": r["answer"]}
                                      for t, r in zip(items, res)])
            print(f"{model_name} {c}: {len(res)} answers", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    (out / "run_info.json").write_text(json.dumps({"model": model_name, "prompt_hash": PR.prompt_hash(),
                                                   "n": len(items)}, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- score
def f1(pred: str, gold: str) -> float:
    a, b = norm(pred).split(), norm(gold).split()
    same = sum((Counter(a) & Counter(b)).values())
    return 2 * same / (len(a) + len(b)) if same else 0.0


def score(limit: int, seed: int) -> None:
    import numpy as np
    items = {t["id"]: t for t in read(D / "test.jsonl")}
    rng, res = np.random.default_rng(SEED), {}
    for m in M.MODELS:
        V = {}
        for c in CONDS:
            f = folder(limit, seed) / m / f"{c}.jsonl"
            if not f.exists():
                continue
            v = {"refuse": [], "over_refuse": [], "literal": [], "contains": [], "f1": []}
            for r in read(f):
                t, a = items[r["id"]], r["answer"]
                no = bool(REFUSAL.search(a))
                if t["kind"] == "no_answer":
                    v["refuse"].append(100.0 * no)
                    v["literal"].append(100.0 * a.startswith("I don't know"))
                else:
                    v["over_refuse"].append(100.0 * no)
                    v["contains"].append(0.0 if no else 100.0 * any(
                        f" {norm(g)} " in f" {norm(a)} " for g in t["golds"] if norm(g)))
                    v["f1"].append(0.0 if no else 100 * max(f1(a, g) for g in t["golds"]))
            V[c] = {k: np.array(x) for k, x in v.items()}
        if not V:
            continue
        res[m] = {"scores": {c: {k: round(float(x.mean()), 1) for k, x in v.items()} for c, v in V.items()}, "tests": {}}
        for a, b in (("C2", "C1"), ("C3", "C1"), ("N3", "C3"), ("N3", "C1"), ("N2", "C2")):
            for k in ("refuse", "contains", "f1"):
                if a in V and b in V:
                    d = V[a][k] - V[b][k]
                    bs = d[rng.integers(0, len(d), (4000, len(d)))].mean(axis=1)
                    lo, hi = np.percentile(bs, [2.5, 97.5])
                    res[m]["tests"][f"{a}-{b} {k}"] = {"diff": round(float(d.mean()), 1), "lo": round(float(lo), 1),
                                                       "hi": round(float(hi), 1), "sig": bool(lo > 0 or hi < 0)}
        print(f"\n{m:20} refusal  over-refusal  contains  F1")
        for c, s in res[m]["scores"].items():
            print(f"  {NAMES[c]:18} {s['refuse']:6.1f} {s['over_refuse']:12.1f} {s['contains']:10.1f} {s['f1']:5.1f}")
        for k, t in res[m]["tests"].items():
            print(f"    {k:18} {t['diff']:+6.1f} [{t['lo']}, {t['hi']}]{' *' if t['sig'] else ''}")
    if not limit:
        (ROOT / "05_analysis" / f"squad_results{'' if seed == 1 else f'_seed{seed}'}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("prepare", "test", "score"))
    ap.add_argument("--model", choices=sorted(M.MODELS))
    ap.add_argument("--conditions", default=",".join(CONDS))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: N questions of each kind")
    ap.add_argument("--seed", type=int, default=1, help="seed of the adapters (training seed)")
    a = ap.parse_args()
    if a.step == "prepare":
        prepare()
    elif a.step == "test":
        if not a.model:
            raise SystemExit("test needs --model")
        test(a.model, a.conditions.split(","), a.limit, a.seed)
    else:
        score(a.limit, a.seed)
