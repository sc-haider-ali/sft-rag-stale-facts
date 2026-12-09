#!/bin/bash
# Epoch curve for phi-4 and Gemma (decided 2026-12-09): 1 and 10 epochs, seed 1, standard cards,
# same settings as the 3-epoch main runs. Completes plan S3 (Llama 1/10 epochs is in run_extras.sh).
# Waits until every earlier queue (extras, long, top10, idk_others, two_docs, judge3) has ended,
# then runs the old-vs-new documents test and the 3-label judges for the new epoch runs.
# Start detached:  tmux new -d -s pieas-epochs 'bash 03_experiments/run_epochs_others.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

while pgrep -f "03_experiments/run_(extras|long|top10|idk_others|two_docs|judge3)\.sh" > /dev/null; do sleep 120; done
T=02_dataset/processed/train_preaudit.jsonl
log "epochs (phi-4, Gemma): start"
extra phi4 1 1 v2 "$T"
extra gemma4 1 1 v2 "$T"
extra phi4 1 10 v2 "$T"
extra gemma4 1 10 v2 "$T"
judge_extras
bash 03_experiments/run_two_docs.sh --now || die "two-docs after epochs FAILED"
bash 03_experiments/run_judge3.sh --now || die "judge3 after epochs FAILED"
log "EPOCHS OTHERS ALL DONE"
