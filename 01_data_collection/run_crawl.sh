#!/bin/bash
# Step 1: Execute recursive data crawling over pieas.edu.pk (robots.txt-respecting, resumable)
mkdir -p logs
nohup python3 pieas_dataset_builder_llama.py --mode crawl > logs/crawl.log 2>&1 &
echo "[LAUNCH] Domain data crawling running in background. Track via: tail -f logs/crawl.log"
