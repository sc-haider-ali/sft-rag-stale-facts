#!/usr/bin/env python3
"""
test_base_inference.py
Loads the unmodified base Instruct model and runs it on the first 10
questions from the locked test set, printing raw answers. This is your C0
reference point / sanity check BEFORE running the full 150-question C0
sweep in ../c0_zero_shot/inference.py — if this looks obviously broken
(garbled output, wrong chat template, etc.), fix it here first.

NOT executed/tested in this environment — standard transformers .generate()
pattern, smoke-test on your own hardware before trusting it.
"""
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
TEST_SET = Path(__file__).resolve().parents[2] / "02_dataset" / "processed" / "pieas_llama_test.json"
SYSTEM_PROMPT = (
    "You are a strict academic assistant for PIEAS university. Answer the user "
    "prompt factually using only precise verified institutional data. Do not "
    "hallucinate or extrapolate details."
)


def main():
    if not TEST_SET.exists():
        raise SystemExit(f"{TEST_SET} not found — lock the human test set first (see PROGRESS.md).")

    questions = json.loads(TEST_SET.read_text(encoding="utf-8"))[:10]

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    for row in questions:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["question"]},
        ]
        input_ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(input_ids, max_new_tokens=256, do_sample=False, temperature=None, top_p=None)
        answer = tok.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True)

        print("=" * 70)
        print("Q:", row["question"])
        print("Reference:", row.get("reference_answer", "(n/a)"))
        print("Model:", answer.strip())


if __name__ == "__main__":
    main()
