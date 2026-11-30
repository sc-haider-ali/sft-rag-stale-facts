#!/bin/bash
# Convenience wrapper — runs the full data-collection pipeline in the correct
# order. Prefer running steps individually the first time (crawl/generate are
# long-running and you'll want to watch their logs), but this is handy for a
# clean re-run once you trust the pipeline.
set -e
echo "=== Step 1/4: Crawl ==="
python3 pieas_dataset_builder_llama.py --mode crawl

echo "=== Step 2/4: Extract + community notes ==="
python3 pieas_dataset_builder_llama.py --mode extract
python3 pieas_dataset_builder_llama.py --mode reddit

echo "=== Step 3/4: Gemini/local synthesis (this is the slow one) ==="
python3 pieas_dataset_builder_llama.py --mode generate

echo "=== Step 4/4: Dedup + train/val split ==="
python3 pieas_dataset_builder_llama.py --mode dedup

echo "[DONE] See ../02_dataset/processed/ for pieas_llama_train.json / pieas_llama_val.json"
