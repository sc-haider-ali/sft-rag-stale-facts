#!/usr/bin/env python3
"""
run_judge.py
Loads all 4 conditions' outputs, calls the Gemini judge per answer, saves
structured scores. Rate-limited the same way 01_data_collection's
run_generate() is — reuses the retry/backoff pattern from that script.

Test on 5 examples first (see if __name__ guard at bottom) before running
the full 150 x 4 = 600 judge calls.

NOT executed/tested in this environment (needs a live Gemini API key) —
follows the same google-genai pattern already validated in
01_data_collection/pieas_dataset_builder_llama.py.
"""
import os
import json
import time
import random
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from judge_prompt import JUDGE_SYSTEM_PROMPT, JudgeScore

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = {
    "C0": ROOT / "03_experiments" / "c0_zero_shot" / "results" / "c0_outputs.json",
    "C1": ROOT / "03_experiments" / "c1_rag_only" / "results" / "c1_outputs.json",
    "C2": ROOT / "03_experiments" / "c2_sft_only" / "results" / "c2_outputs.json",
    "C3": ROOT / "03_experiments" / "c3_sft_rag" / "results" / "c3_outputs.json",
}
OUT_PATH = Path(__file__).resolve().parent / "results" / "judge_scores.json"
JUDGE_MODEL = "gemini-3.1-flash-lite"   # a judge task is closer to classification than open generation —
                                          # flash-lite is a reasonable fit here even on the free tier
MIN_INTERVAL = 4.0
MAX_RETRIES = 5


def judge_one(client, question: str, reference: str, candidate: str) -> JudgeScore | None:
    prompt = f"QUESTION: {question}\n\nREFERENCE ANSWER: {reference}\n\nCANDIDATE ANSWER: {candidate}"
    config = genai_types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=JudgeScore,
        temperature=0.0,
    )
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(model=JUDGE_MODEL, contents=prompt, config=config)
            if response.parsed is None:
                raise ValueError("judge did not return schema-conformant JSON")
            return response.parsed
        except Exception as e:
            wait_t = min(60, (2 ** attempt) * 3) + random.uniform(0, 2)
            print(f"  [retry {attempt+1}/{MAX_RETRIES}] {e}; backing off {wait_t:.0f}s")
            time.sleep(wait_t)
    return None


def main(limit: int = None):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not set.")
    client = genai.Client(api_key=api_key)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_scores = {}
    for cond, path in CONDITIONS.items():
        if not path.exists():
            print(f"[skip] {cond}: not found yet")
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))[:limit]

        per_question, fails = [], 0
        for i, r in enumerate(rows, 1):
            time.sleep(MIN_INTERVAL)
            result = judge_one(client, r["question"], r["reference_answer"], r["generated_answer"])
            if result is None:
                fails += 1
                continue
            per_question.append({"id": r["id"], "category": r.get("category", "unknown"), **result.model_dump()})
            print(f"[{cond} {i}/{len(rows)}] F={result.faithfulness} C={result.completeness} Fl={result.fluency}")

        if per_question:
            all_scores[cond] = {
                "mean_faithfulness": round(sum(p["faithfulness"] for p in per_question) / len(per_question), 3),
                "mean_completeness": round(sum(p["completeness"] for p in per_question) / len(per_question), 3),
                "mean_fluency": round(sum(p["fluency"] for p in per_question) / len(per_question), 3),
                "n_failed": fails,
                "per_question": per_question,
            }

    OUT_PATH.write_text(json.dumps(all_scores, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    import sys
    # `python3 run_judge.py test` runs on 5 examples per condition first
    main(limit=5 if len(sys.argv) > 1 and sys.argv[1] == "test" else None)
