#!/bin/bash
# Step 3: Run Q/A synthesis via the Gemini API (schema-constrained JSON + grounding filter)
mkdir -p logs
nohup python3 pieas_dataset_builder_llama.py --mode generate > logs/generate.log 2>&1 &
echo "[LAUNCH] LLM data synthesis running in background. Track via: tail -f logs/generate.log"
