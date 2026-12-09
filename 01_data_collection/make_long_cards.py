"""Make the "full-sentence answer" training file for one Llama check run (seed 1).

Why: standard training cards have very short answers (median 2 words), while test reference
answers are full paragraphs. This check answers the question "was SFT handicapped by its short
answer format?". It does NOT replace the main runs.

Rule (no language model involved, so no new facts and no outside writing style): each card keeps
its question; the answer becomes the old answer followed by the source line the card was made from
(the card's `evidence` field):
    27 August 2026. The PIEAS website says: "Advertisement [Last Date: 27 August 2026]"
If the evidence adds nothing (it equals the answer, or the answer already holds almost all of its
words), the answer is kept as it is. Same cards, same order, same facts as train_preaudit.jsonl.

Output (gitignored): 02_dataset/processed/train_long.jsonl
Run:  python3 01_data_collection/make_long_cards.py
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "02_dataset" / "processed" / "train_preaudit.jsonl"
OUT = ROOT / "02_dataset" / "processed" / "train_long.jsonl"


def words(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def long_answer(answer: str, evidence: str) -> str:
    ev = re.sub(r"^[\s\-–•*]+", "", evidence).strip()
    a_words, ev_words = set(words(answer)), words(ev)
    if not ev_words or sum(w in a_words for w in ev_words) >= 0.9 * len(ev_words):
        return answer
    a = answer.strip()
    if not a.endswith((".", "!", "?")):
        a += "."
    return f'{a} The PIEAS website says: "{ev}"'


def main() -> None:
    cards = [json.loads(l) for l in TRAIN.open(encoding="utf-8") if l.strip()]
    out, changed = [], 0
    for c in cards:
        new = long_answer(c["answer"], c["evidence"])
        changed += new != c["answer"]
        out.append({**c, "answer": new, "answer_short": c["answer"]})
    with OUT.open("w", encoding="utf-8") as f:
        for c in out:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    print(json.dumps({"cards": len(out), "answers_lengthened": changed,
                      "median_words_before": med([len(c["answer_short"].split()) for c in out]),
                      "median_words_after": med([len(c["answer"].split()) for c in out]),
                      "train_long_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest()}, indent=2))
    for c in out[:: len(out) // 5][:5]:
        print(f"  Q: {c['question'][:70]}\n  A: {c['answer'][:160]}")


if __name__ == "__main__":
    main()
