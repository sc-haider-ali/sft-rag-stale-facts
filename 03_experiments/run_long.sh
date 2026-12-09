#!/bin/bash
# Full-sentence-answer check (decided 2026-12-09): Llama, seed 1, 3 epochs, trained on
# train_long.jsonl (01_data_collection/make_long_cards.py). Waits until run_extras.sh has finished
# so the two queues never share the GPU, and stops if that queue failed.
# Start detached:  tmux new -d -s pieas-long 'bash 03_experiments/run_long.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

wait_for_extras() {
  while true; do
    local tail_part; tail_part=$(sed -n '/extras queue: start/,$p' "$LOGS/progress.txt")
    grep -q "EXTRAS ALL DONE" <<< "$tail_part" && return 0
    grep -q "FAILED" <<< "$tail_part" && { echo "extras queue failed; not starting"; exit 1; }
    sleep 120
  done
}

wait_for_extras
log "long-answer check: start"
extra llama 1 3 long 02_dataset/processed/train_long.jsonl
judge_extras
log "LONG ALL DONE"
