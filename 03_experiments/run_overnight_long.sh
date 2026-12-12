#!/bin/bash
# Overnight queue (decided 2026-12-12 by the author):
# answer + evidence training cards ("long" cards), 3 epochs, for
#   phi-4 and Gemma (seed 1)  - the rule set in run_long_others.sh passes under its primary metric
#   Llama seeds 2 and 3       - so the Llama answer + evidence result has three seeds like the main runs
# Each run: train adapter, test answers C2/C3, single-document stale probe O3/P3 (queue_lib.sh
# extra(), which skips finished steps). Then the old-vs-new documents probe for the new adapters
# and both judges (gpt-oss, Granite) on every new answer. The old 1-5 judge is not used.
# Cross-model runs go first, so if time runs out the most important results exist.
# Start detached:  tmux new -d -s pieas-overnight 'bash 03_experiments/run_overnight_long.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh
TL=02_dataset/processed/train_long.jsonl

log "OVERNIGHT LONG: start"
extra phi4 1 3 long "$TL"
extra gemma4 1 3 long "$TL"
extra llama 2 3 long "$TL"
extra llama 3 3 long "$TL"
bash 03_experiments/run_two_docs.sh --now || die "overnight: two-docs FAILED"
bash 03_experiments/run_judge3.sh --now || die "overnight: judge3 FAILED"
log "OVERNIGHT LONG ALL DONE"
