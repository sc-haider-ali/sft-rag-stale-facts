#!/bin/bash
# Two refusal experiments (docs/deviations.md, entry 35), one GPU job at a time:
#   1. campus cards + 1,856 unanswerable campus questions ("neg"), three models, seed 1, judged
#   2. SQuAD 2.0: standard and negative training, three models, seed 1
#   3. campus negatives, seeds 2 and 3, judged
# Finished steps are skipped, so it can be started again after a crash. A failed step is logged and
# the queue goes on with the next one.
# Start detached:  tmux new -d -s negatives 'bash 03_experiments/run_negatives.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh
NEG=02_dataset/processed/train_neg.jsonl
SQ=03_experiments/squad_experiment.py
MODELS="llama phi4 gemma4"

campus() {   # a subshell, so that a failed run does not end the queue
  for m in $MODELS; do ( extra "$m" "$1" 3 neg "$NEG" ) || log "negatives: campus $m seed $1 FAILED, going on"; done
}

squad_train() {   # model tag train_file
  local dir="03_experiments/adapters/$1/$2_e3_s1" force=""
  [ -f "$dir/run_info.json" ] && return 0
  [ -f "$dir/adapter_config.json" ] && force="--force"
  log "squad $1/$2: training"
  $PY 03_experiments/train_lora.py --domain squad --model "$1" --seed 1 --epochs 3 --tag "$2" \
      --train "$3" --val 02_dataset/squad/val.jsonl $force >> "$LOGS/train_$1_$2.log" 2>&1
}

squad() {
  stop_judge
  for m in $MODELS; do
    squad_train "$m" squad 02_dataset/squad/train.jsonl || { log "squad $m: training FAILED"; continue; }
    squad_train "$m" squadneg 02_dataset/squad/train_neg.jsonl || { log "squad $m: negatives training FAILED"; continue; }
    $PY $SQ test --model "$m" >> "$LOGS/squad_test.log" 2>&1 && log "squad $m: done" || log "squad $m: test FAILED"
  done
  $PY $SQ score > "$LOGS/squad_score.log" 2>&1 && log "squad: scored"
}

judge_all() { bash 03_experiments/run_judge3.sh --now || log "negatives: judging FAILED"; }

log "negatives: start"
campus 1
judge_all
log "negatives: campus seed 1 ready"
squad
campus 2
campus 3
judge_all
log "NEGATIVES ALL DONE"
