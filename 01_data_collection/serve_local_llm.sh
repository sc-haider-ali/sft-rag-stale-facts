#!/bin/bash
# Launches a local, OpenAI-compatible vLLM server for Qwen3.5-27B-Instruct-AWQ
# on your RTX 6000 Ada (48GB). Use this INSTEAD of the Gemini API for --mode
# generate if you want to avoid free-tier rate limits and per-token cost.
#
# Rationale (see chat discussion): Qwen3.5-27B is a DENSE model — at bf16 it
# needs ~54GB, which does not fit in 48GB VRAM. AWQ 4-bit brings it to ~14GB,
# leaving plenty of headroom for KV cache and large batch sizes.
#
# One-time setup:
#   pip install vllm --break-system-packages
#
# Usage:
#   ./serve_local_llm.sh
# Then in config.py set:
#   GENERATION_BACKEND = "local"
#   LOCAL_BASE_URL = "http://localhost:8000/v1"
#
# NOTE: pieas_dataset_builder_llama.py currently talks to the google-genai
# SDK directly. Swapping run_generate() to hit this local OpenAI-compatible
# endpoint instead (via the `openai` python client) is a contained, ~30-line
# change — ask Claude to make that edit when you're ready to switch backends.

MODEL="QuantTrio/Qwen3.5-27B-AWQ"   # verify the exact repo + license before pulling in production

vllm serve "$MODEL" \
    --quantization awq \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.60 \
    --port 8000

echo "[LAUNCH] Local Qwen3.5-27B-AWQ server on http://localhost:8000/v1"
