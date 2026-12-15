"""One RAFT style run: the short cards trained with retrieved passages (docs/deviations.md, entry 41).

  data             passages for every card -> 04_evaluation/runs_review/raft_data/{raft,raftgold,val}.jsonl (CPU)
  train [options]  train_lora.py with the "with passages" prompt and a longer maximum length
Run:  CUDA_VISIBLE_DEVICES= .venv/bin/python 03_experiments/review_raft.py data
      .venv/bin/python 03_experiments/review_raft.py train --model llama --seed 1 --epochs 3 --tag raft \\
          --train 04_evaluation/runs_review/raft_data/raft.jsonl --val 04_evaluation/runs_review/raft_data/val.jsonl
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "03_experiments"), str(ROOT / "03_experiments/c1_rag_only")]
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402

OUT = ROOT / "04_evaluation/runs_review/raft_data"
SHARE, K, POOL, SEED, MAX_LEN = 0.25, 5, 80, 41, 4096


def read(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def plain(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def data():
    from retriever import Retriever
    from stale_probe import nums
    R, rng = Retriever(), random.Random(SEED)
    meta = R.meta
    for m in meta:
        m["_plain"], m["_nums"] = plain(m["text"]), nums(m["text"])
        m["_words"] = set(m["_plain"].split())
    by_doc = defaultdict(list)
    for i, m in enumerate(meta):
        by_doc[m["doc_id"]].append(i)
    pos = {m["chunk_id"]: i for i, m in enumerate(meta)}

    def top(questions):
        q = R.model.encode([R.query_prefix + x for x in questions], normalize_embeddings=True, convert_to_numpy=True,
                           batch_size=64).astype("float32")
        return R.index.search(q, POOL)[1]

    def holds(i, card):
        """Does chunk i hold the card's evidence (word for word, or at least 80% of its words, from the source document)?"""
        ev = plain(card["evidence"])
        if ev and f" {ev} " in f" {meta[i]['_plain']} ":
            return True
        w = set(ev.split())
        return meta[i]["doc_id"] == card["doc_id"] and len(w & meta[i]["_words"]) >= 0.8 * len(w) and bool(w)

    def present(card, idx):
        five = list(idx[:K])
        if not any(holds(i, card) for i in five):
            w = set(plain(card["evidence"]).split())
            best = max(by_doc[card["doc_id"]], key=lambda i: (holds(i, card), len(w & meta[i]["_words"])))
            five[-1] = best
            stats["source chunk put in"] += 1
        rng.shuffle(five)
        return five

    def absent(card, idx):
        a, n = plain(card["answer"]), nums(card["answer"])
        bad = lambda i: (meta[i]["doc_id"] == card["doc_id"] or f" {a} " in f" {meta[i]['_plain']} "  # noqa: E731
                         or (n and n <= meta[i]["_nums"]) or holds(i, card))
        five = [i for i in idx if not bad(i)][:K]
        rng.shuffle(five)
        return five

    cards, val = read(P.PROCESSED_DIR / "train_preaudit.jsonl"), read(P.PROCESSED_DIR / "val_preaudit.jsonl")
    stats = Counter()
    T = top([c["question"] for c in cards])
    ok = [j for j, c in enumerate(cards) if plain(c["answer"]) and plain(c["answer"]).split()[0] not in ("yes", "no")
          and len(c["answer"].split()) <= 8]
    neg = {}
    for j in rng.sample(ok, len(ok)):
        if len(neg) == round(SHARE * len(cards)):
            break
        five = absent(cards[j], T[j])
        if len(five) == K:
            neg[j] = five
    out, gold = [], []
    for j, c in enumerate(cards):
        idx = neg[j] if j in neg else present(c, T[j])
        row = {**c, "answer_true": c["answer"], "answer_in_passages": j not in neg, "passage_ids": [meta[i]["chunk_id"] for i in idx],
               "passages": [meta[i]["text"] for i in idx]}
        out.append({**row, "answer": PR.IDK if j in neg else c["answer"]})
        gold.append(row)
    write(OUT / "raft.jsonl", out)
    write(OUT / "raftgold.jsonl", gold)
    V = top([c["question"] for c in val])
    write(OUT / "val.jsonl", [{**c, "passages": [meta[i]["text"] for i in present(c, V[j])]} for j, c in enumerate(val)])
    info = {"cards": len(cards), "eligible": len(ok), "answer absent": len(neg), "share": round(len(neg) / len(cards), 4),
            **stats, "evidence among the natural top five": round(1 - stats["source chunk put in"] / (len(cards) - len(neg) + len(val)), 3)}
    (OUT / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))
    from transformers import AutoTokenizer
    from shared import models as M
    tok = AutoTokenizer.from_pretrained(M.get("llama")["hf_id"])
    n = sorted(len(tok.apply_chat_template(PR.messages(r["question"], r["passages"], r["answer_true"]), tokenize=True, return_dict=True)["input_ids"]) for r in gold)
    print("tokens: median", n[len(n) // 2], "mean", sum(n) // len(n), "max", n[-1], "over", MAX_LEN, ":", sum(x > MAX_LEN for x in n))
    for r in rng.sample([r for r in out if not r["answer_in_passages"]], 3):
        print("\nABSENT:", r["question"], "| true:", r["answer_true"], "|", [t[:90] for t in r["passages"]])


def train():
    import train_lora as T
    from shared import models as M

    def encode(tok, card):
        prompt = T.chat_ids(tok, PR.messages(card["question"], card["passages"]), True)
        full = T.chat_ids(tok, PR.messages(card["question"], card["passages"], card["answer"]), False)
        assert full[:len(prompt)] == prompt and len(full) <= MAX_LEN, "cut or unusual template"
        return {"input_ids": full, "labels": [-100] * len(prompt) + full[len(prompt):]}

    T.encode, T.encode_mode, T.MAX_LEN = encode, lambda tok, card: "template, five passages", MAX_LEN
    M.MODELS["llama"].update(batch_size=4, grad_accum=4)
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    T.main()


if __name__ == "__main__":
    {"data": data, "train": train}[sys.argv[1]]()
