#!/usr/bin/env python3
"""
dataset_stats.py
Reads train/val/test JSON, prints and saves: total pairs, source breakdown,
avg Q/A length, category distribution. Numbers go straight into Table 1.
"""
import json
import re
from pathlib import Path
from collections import Counter

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "processed"
TRAIN = PROCESSED_DIR / "pieas_llama_train.json"
VAL = PROCESSED_DIR / "pieas_llama_val.json"
TEST = PROCESSED_DIR / "pieas_llama_test.json"
OUT = Path(__file__).resolve().parent / "dataset_stats.json"


def word_count(s: str) -> int:
    return len(re.findall(r"\S+", s))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def sft_stats(name: str, data: list) -> dict:
    if not data:
        return {"name": name, "count": 0}
    q_lens, a_lens, sources = [], [], Counter()
    for entry in data:
        msgs = entry["messages"]
        q = next(m["content"] for m in msgs if m["role"] == "user")
        a = next(m["content"] for m in msgs if m["role"] == "assistant")
        q_lens.append(word_count(q))
        a_lens.append(word_count(a))
        sources[entry.get("source", "unknown")] += 1
    return {
        "name": name,
        "count": len(data),
        "avg_question_words": round(sum(q_lens) / len(q_lens), 1),
        "avg_answer_words": round(sum(a_lens) / len(a_lens), 1),
        "top_sources": sources.most_common(5),
    }


def test_stats(data: list) -> dict:
    if not data:
        return {"name": "test", "count": 0}
    cats = Counter(row.get("category", "unknown") for row in data)
    n_numeric = sum(1 for row in data if row.get("is_numerical"))
    return {
        "name": "test",
        "count": len(data),
        "category_distribution": dict(cats),
        "numerical_anchors": n_numeric,
    }


def main():
    stats = {
        "train": sft_stats("train", load(TRAIN)),
        "val": sft_stats("val", load(VAL)),
        "test": test_stats(load(TEST)),
    }
    OUT.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for split, s in stats.items():
        print(f"\n=== {split} ===")
        for k, v in s.items():
            print(f"  {k}: {v}")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
