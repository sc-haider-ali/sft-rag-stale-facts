#!/usr/bin/env python3
"""
download_model.py
One-time: log into HuggingFace and pull the base checkpoint used by every
condition (C0-C3). Run this once, then never again — C0-C3 all load from the
local HF cache (~/.cache/huggingface/).

NOT executed/tested in this environment (no GPU, no HF network access here) —
this follows the standard transformers download pattern; smoke-test it
yourself before relying on it.

Prereq: `huggingface-cli login` (or HF_TOKEN in .env) with an APPROVED
request for meta-llama/Meta-Llama-3.1-8B-Instruct — approval isn't instant,
request access before you need this script to work.
"""
import os
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"


def main():
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set — copy .env.example to .env and fill it in.")

    print(f"Downloading {MODEL_ID} (this is ~16GB, grab a coffee)...")
    snapshot_download(repo_id=MODEL_ID, token=token)

    print("Sanity-loading tokenizer + model config (not full weights-to-GPU yet)...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=token)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, token=token, torch_dtype="auto", device_map="auto"
    )
    print(f"OK — {MODEL_ID} loaded. Vocab size: {tok.vocab_size}, "
          f"params: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")


if __name__ == "__main__":
    main()
