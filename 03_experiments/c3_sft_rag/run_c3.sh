#!/bin/bash
# Requires C1's FAISS index and C2's LoRA checkpoint to already exist.
python3 inference.py
echo "[DONE] See results/c3_outputs.json"
