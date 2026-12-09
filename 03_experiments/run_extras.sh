#!/bin/bash
# Overnight GPU queue for the extra adapters (decided 2026-12-09):
#   A. Llama seeds 2 and 3, and Llama + "I don't know" cards (seed 1)  -> judge
#   B. phi-4 and Gemma seeds 2 and 3                                     -> judge
#   C. Llama 1 and 10 epochs (seed 1)                                    -> judge
# Steps are in queue_lib.sh; every step is skipped if its output already exists, so after a crash
# just start it again.
# Start detached:  tmux new -d -s pieas-extras 'bash 03_experiments/run_extras.sh; exec bash'
# Watch:           tail -f 04_evaluation/runs/logs/progress.txt
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

T=02_dataset/processed/train_preaudit.jsonl
TI=02_dataset/processed/train_idk.jsonl
log "extras queue: start"
extra llama 2 3 v2 "$T"
extra llama 3 3 v2 "$T"
extra llama 1 3 idk "$TI"
judge_extras
extra phi4 2 3 v2 "$T"
extra phi4 3 3 v2 "$T"
extra gemma4 2 3 v2 "$T"
extra gemma4 3 3 v2 "$T"
judge_extras
extra llama 1 1 v2 "$T"
extra llama 1 10 v2 "$T"
judge_extras
log "EXTRAS ALL DONE"
