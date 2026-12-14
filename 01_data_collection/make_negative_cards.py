"""Unanswerable campus questions as training cards (answer: exactly "I don't know.").

Why: the standard cards always have an answer, so a finetuned model never sees a refusal. These
cards teach it with questions like those applicants ask, whose answer the website does not give.
They are added to the unchanged standard cards; the main runs stay without them.

  write  (Qwen, .venv-vllm)  reads website excerpts, never test questions, and writes questions the
                             excerpt raises but does not answer: missing details, and advice/opinion
  check  (gpt-oss-20b)       keeps a question only if neither the 8 nearest passages by embedding
                             nor the 8 nearest by words (BM25) answer it
  build  (CPU)               drops questions close to a test question (cosine >= 0.85), to a training
                             card or to another negative (>= 0.95), samples N_NEG cards so that question
                             form, length and naming of the university follow the standard cards (no
                             surface shortcut to "I don't know"), and writes
                             train_neg.jsonl = train_preaudit.jsonl + negatives

Run:
  .venv-vllm/bin/python 01_data_collection/make_negative_cards.py write
  .venv/bin/python 01_data_collection/make_negative_cards.py check     # serve_judge.sh must be up
  .venv/bin/python 01_data_collection/make_negative_cards.py build
Outputs (gitignored): 02_dataset/synth/negatives/, 02_dataset/processed/train_neg.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402

SEED = 20261213
N_NEG = 1856                      # 25% of 5,567 + 1,856
OPINION_SHARE = 0.25
TEST_COS, NEAR_COS = 0.85, 0.95
K = 8
DIR = P.SYNTH_DIR / "negatives"
RAW, CHECKED, INFO = DIR / "candidates.jsonl", DIR / "checked.jsonl", DIR / "info.json"
EXCERPTS = P.SYNTH_DIR / "full" / "chunks.jsonl"
TRAIN = P.PROCESSED_DIR / "train_preaudit.jsonl"
OUT = P.PROCESSED_DIR / "train_neg.jsonl"
TEST = ROOT / "04_evaluation" / "test_questions" / "test_set.jsonl"
STYLES = {"formal": "a full, polite sentence", "casual": "how a student types to a friend, in English",
          "short": "keyword style, like a search box"}

WRITER = """You write questions that applicants and students ask about PIEAS, a university, and that its website does NOT answer.

You get one excerpt of the website. Write 5 questions on the same topics as the excerpt:
- 4 of kind "missing": a concrete, realistic detail that a student would want to know and that the excerpt does not state. The question must sound like one the website could have answered.
- 1 of kind "opinion": a request for advice, an opinion, a comparison or personal experience that an official website would not give.

Rules
1. The excerpt must not answer the question, not even partly.
2. Each question must be self-contained: name PIEAS, the programme, the item or the office. Never write "this", "the above" or "the text".
3. No questions about private data of a person, and none about the year 2028 or later.
4. Vary the topics and the wording. Write the 5 questions in the styles given, in that order. English only.
5. Output JSON only: {"questions": [{"kind": "missing", "style": "formal", "question": ""}]}"""

CHECKER = """Below are passages from a university website and one question.

Passages:
{passages}

Question: {question}

Decide:
- "answered": do the passages contain the answer to the question, fully or in an important part? For a yes/no question, do they settle it? If a careful reader could answer from them, say true.
- "clear": is it a clear question that makes sense with no document in front of the reader?

Return only JSON: {{"answered": false, "clear": true}}"""


def read(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def save(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


# ----------------------------------------------------------------------------- write
def write(limit: int) -> None:
    from vllm import LLM, SamplingParams
    rng = random.Random(SEED)
    ex = read(EXCERPTS)
    if limit:
        ex = rng.sample(ex, limit)
    convs, styles = [], []
    for e in ex:
        st = [rng.choice(list(STYLES)) for _ in range(5)]
        styles.append(st)
        want = "\n".join(f"{i}. {s}: {STYLES[s]}" for i, s in enumerate(st, 1))
        convs.append([{"role": "system", "content": WRITER},
                      {"role": "user", "content": f"Styles:\n{want}\n\nTitle: {e.get('title') or ''}\n<excerpt>\n{e['text']}\n</excerpt>"}])
    llm = LLM(model=P.SYNTH_MODEL, max_model_len=8192, max_num_seqs=64, gpu_memory_utilization=0.88, seed=SEED)
    outs = llm.chat(convs, SamplingParams(temperature=0.7, top_p=0.9, max_tokens=900, seed=SEED),
                    chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
    rows, bad = [], 0
    for e, st, o in zip(ex, styles, outs):
        obj = parse(o.outputs[0].text)
        qs = (obj or {}).get("questions")
        if not isinstance(qs, list):
            bad += 1
            continue
        for i, q in enumerate(qs[:5]):
            text = " ".join(str(q.get("question") or "").split()) if isinstance(q, dict) else ""
            if len(text) >= 8:
                rows.append({"neg_id": f"neg:{e['chunk_id']}:{i}", "chunk_id": e["chunk_id"], "doc_id": e["doc_id"],
                             "kind": "opinion" if q.get("kind") == "opinion" else "missing",
                             "style": st[i], "question": text})
    save(RAW, rows)
    print(f"{len(ex)} excerpts, {bad} unparsable, {len(rows)} questions, {dict(Counter(r['kind'] for r in rows))}")


# ----------------------------------------------------------------------------- check
def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.tf = [Counter(words(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for t in self.tf for w in t)
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def top(self, q: str, k: int) -> list[int]:
        qs = [w for w in set(words(q)) if w in self.idf]
        sc = [sum(self.idf[w] * t[w] * (self.k1 + 1) / (t[w] + self.k1 * (1 - self.b + self.b * n / self.avg))
                  for w in qs if w in t) for t, n in zip(self.tf, self.len)]
        return sorted(range(len(sc)), key=lambda i: -sc[i])[:k]


def passages_for(rows: list[dict]) -> list[list[list[str]]]:
    """Two passage lists per question: nearest by embedding, then nearest by words (new ones only)."""
    import faiss
    from sentence_transformers import SentenceTransformer
    meta = read(P.INDEX_META)
    index = faiss.read_index(str(P.INDEX_FAISS))
    emb = SentenceTransformer(P.EMBED_MODEL, device="cpu")
    prefix = "Represent this sentence for searching relevant passages: "
    q = emb.encode([prefix + r["question"] for r in rows], normalize_embeddings=True, batch_size=128,
                   convert_to_numpy=True).astype("float32")
    _, near = index.search(q, K)
    bm = BM25([m["text"] for m in meta])
    out = []
    for r, idx in zip(rows, near):
        a = [int(i) for i in idx if i >= 0]
        b = [i for i in bm.top(r["question"], K) if i not in a]
        out.append([[meta[i]["text"] for i in part] for part in (a, b) if part])
    return out


async def ask(client, sem, question: str, passages: list[str]) -> dict | None:
    text = "\n\n".join(f"[{i}] {p[:2000]}" for i, p in enumerate(passages, 1))
    msg = [{"role": "user", "content": CHECKER.format(passages=text, question=question)}]
    async with sem:
        for attempt in range(3):
            try:
                r = await client.chat.completions.create(model="openai/gpt-oss-20b", messages=msg, temperature=0.0,
                                                         max_tokens=1500, reasoning_effort="medium")
                v = parse(r.choices[0].message.content)
                if v and isinstance(v.get("answered"), bool) and isinstance(v.get("clear"), bool):
                    return v
            except Exception:  # noqa: BLE001  (retry; a question that fails three times is dropped)
                pass
            await asyncio.sleep(1 + attempt)
    return None


def check() -> None:
    from openai import AsyncOpenAI
    rows = read(RAW)
    ctx = passages_for(rows)

    async def run():
        client, sem = AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="none"), asyncio.Semaphore(48)

        async def one(r, parts):
            vs = await asyncio.gather(*(ask(client, sem, r["question"], p) for p in parts))
            ok = all(v is not None for v in vs)
            return {**r, "failed": not ok, "answered": ok and any(v["answered"] for v in vs),
                    "clear": ok and all(v["clear"] for v in vs)}
        return await asyncio.gather(*(one(r, p) for r, p in zip(rows, ctx)))

    res = asyncio.run(run())
    save(CHECKED, res)
    print(json.dumps({"questions": len(res), "failed": sum(r["failed"] for r in res),
                      "answered_by_the_website": sum(r["answered"] for r in res),
                      "unclear": sum(not r["clear"] and not r["failed"] for r in res),
                      "kept": dict(Counter(r["kind"] for r in res if not r["failed"] and not r["answered"] and r["clear"]))}))


# ----------------------------------------------------------------------------- build
NAME = r"(?:PIEAS|(?:the )?Pakistan Institute of Engineering and Applied Sciences(?: \(PIEAS\))?)"
YES_NO = {"does", "do", "is", "are", "can", "will", "did", "was", "were", "has", "have", "should", "would"}
WH = {"what", "when", "where", "who", "which", "how", "why", "whats", "till", "until"}


def drop_greeting(q: str) -> str:
    out = re.sub(r"^(?:hey|hi|hello|yo|quick question)[,!.\s]+", "", q, flags=re.I)
    ask = r"^could you (?:please )?(?:tell me|clarify|specify|inform me|confirm)[,\s]+(?=(?:what|when|where|who|which|how) )"
    return re.sub(ask, "", out, flags=re.I)


def drop_name(q: str) -> str | None:
    """The question without the university's name, where it can go without breaking the sentence."""
    out = re.sub(rf"(?:,? (?:at|in|from|of|by) {NAME}(?:'s)?)(?=[\s?,.]|$)", "", q, count=1, flags=re.I)
    if out == q:
        out = re.sub(rf"^{NAME} ", "", q, count=1, flags=re.I)          # keyword style
    if out == q:
        out = re.sub(rf"\b{NAME} (?=(?:MS|BS|PhD|MPhil)\b)", "", q, count=1, flags=re.I)
    return None if out == q or re.search(NAME, out, re.I) or len(out.split()) < 3 else out


def shape(q: str) -> tuple[str, int]:
    w = re.findall(r"[a-z0-9']+", q.lower())
    form = "yes_no" if w[0] in YES_NO else "wh" if w[0].replace("'", "")[:5] in WH or w[0].split("'")[0] in WH else "other"
    return form, min(len(w) // 3, 8)


def separability(neg: list[str], pos: list[str]) -> float:
    """Cross-validated AUC of form, length and naming alone (0.5 = no surface shortcut)."""
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    feats = lambda q: [len(q.split()), int(bool(re.search(NAME, q, re.I))), *(shape(q)[0] == f for f in ("yes_no", "wh")),  # noqa: E731
                       int(q.endswith("?")), int(q[:1].islower())]
    X, y = np.array([feats(q) for q in neg + pos], float), np.array([1] * len(neg) + [0] * len(pos))
    return float(cross_val_score(GradientBoostingClassifier(random_state=0), X, y, cv=5, scoring="roc_auc").mean())


def pick_like(rows: list[dict], idx: list[int], target: Counter, n: int) -> list[int]:
    """n questions whose (form, length) shares follow the standard cards as far as the pool allows."""
    total, by = sum(target.values()), {}
    for i in idx:
        by.setdefault(shape(rows[i]["question"]), []).append(i)
    out = []
    for cell, k in sorted(target.items(), key=lambda kv: -kv[1]):
        out += by.get(cell, [])[:round(n * k / total)]
    taken = set(out)
    gap = lambda i: min(abs(shape(rows[i]["question"])[1] - c[1]) + (c[0] != shape(rows[i]["question"])[0])  # noqa: E731
                        for c, k in target.items() if k / total >= 0.02)
    rest = sorted((i for i in idx if i not in taken), key=gap)
    return (out + rest)[:n]


def build() -> None:
    from sentence_transformers import SentenceTransformer
    rng = random.Random(SEED)
    rows = [r for r in read(CHECKED) if not r["failed"] and not r["answered"] and r["clear"]]
    train = read(TRAIN)
    emb = SentenceTransformer(P.EMBED_MODEL, device="cpu")
    enc = lambda xs: emb.encode(xs, normalize_embeddings=True, batch_size=128, convert_to_numpy=True)  # noqa: E731
    rng.shuffle(rows)
    share = sum(bool(re.search(NAME, c["question"], re.I)) for c in train) / len(train)
    for r in rows:
        r["question"] = drop_greeting(r["question"])
        bare = drop_name(r["question"])
        if bare and rng.random() > share:
            r["question"] = bare
    e = enc([r["question"] for r in rows])
    test_max = (e @ enc([t["question"] for t in read(TEST)]).T).max(axis=1)
    train_max = (e @ enc([c["question"] for c in train]).T).max(axis=1)
    sim, kept, dropped = e @ e.T, [], Counter()
    for i, r in enumerate(rows):
        if test_max[i] >= TEST_COS:
            dropped["close to a test question"] += 1
        elif train_max[i] >= NEAR_COS:
            dropped["close to a training card"] += 1
        elif any(sim[i, j] >= NEAR_COS for j in kept):
            dropped["close to another negative"] += 1
        else:
            kept.append(i)
    pool = {k: [i for i in kept if rows[i]["kind"] == k] for k in ("missing", "opinion")}
    n_op = min(round(N_NEG * OPINION_SHARE), len(pool["opinion"]))
    n_mi = N_NEG - n_op
    if len(pool["missing"]) < n_mi:
        raise SystemExit(f"only {len(pool['missing'])} 'missing' questions left, need {n_mi}")
    target = Counter(shape(c["question"]) for c in train)
    pick = pick_like(rows, pool["missing"], target, n_mi) + pick_like(rows, pool["opinion"], target, n_op)
    cards = [{"pair_id": rows[i]["neg_id"], "fact_id": rows[i]["neg_id"], "style": rows[i]["style"],
              "question": rows[i]["question"], "answer": PR.IDK, "evidence": "", "category": "negative",
              "has_number": False, "neg_kind": rows[i]["kind"]} for i in pick]
    save(OUT, train + cards)
    info = {"cards": len(cards), "kinds": dict(Counter(c["neg_kind"] for c in cards)),
            "styles": dict(Counter(c["style"] for c in cards)), "dropped": dict(dropped),
            "unused": len(kept) - len(cards), "share_of_training": round(len(cards) / (len(train) + len(cards)), 3),
            "names_university": {"standard": round(share, 3), "negatives": round(
                sum(bool(re.search(NAME, c["question"], re.I)) for c in cards) / len(cards), 3)},
            "median_words": {k: sorted(len(c["question"].split()) for c in cs)[len(cs) // 2]
                             for k, cs in (("standard", train), ("negatives", cards))},
            "surface_auc": {"before": round(separability([r["question"] for r in read(CHECKED)][:N_NEG],
                                                         [c["question"] for c in train]), 3),
                            "after": round(separability([c["question"] for c in cards],
                                                        [c["question"] for c in train]), 3)},
            "max_cosine_to_test": round(float(max(test_max[i] for i in pick)), 3),
            "writer_prompt_sha256": hashlib.sha256(WRITER.encode()).hexdigest(),
            "checker_prompt_sha256": hashlib.sha256(CHECKER.encode()).hexdigest(),
            "train_neg_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}
    INFO.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("write", "check", "build"))
    ap.add_argument("--limit", type=int, default=0, help="write: only N excerpts (trial)")
    a = ap.parse_args()
    {"write": lambda: write(a.limit), "check": check, "build": build}[a.step]()
