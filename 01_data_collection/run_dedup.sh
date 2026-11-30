#!/bin/bash
# Step 4: Run character-shingle Jaccard near-dedup and produce final train/val JSON files
python3 pieas_dataset_builder_llama.py --mode dedup
echo "[LAUNCH] Deduplication and train/validation split complete."
