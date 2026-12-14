#!/bin/bash
# One retry for the SQuAD run that diverged (Gemma with negatives, seed 1): seed 2, both card sets,
# same settings (docs/deviations.md, entry 35). Waits until run_negatives.sh has finished.
# Start detached:  tmux new -d -s squadretry 'bash 03_experiments/run_squad_retry.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh
until grep -q "NEGATIVES ALL DONE" "$LOGS/progress.txt"; do sleep 60; done
for tag in squad squadneg; do
  dir="03_experiments/adapters/gemma4/${tag}_e3_s2"; force=""
  [ -f "$dir/run_info.json" ] && continue
  [ -f "$dir/adapter_config.json" ] && force="--force"
  file=train; [ $tag = squadneg ] && file=train_neg
  log "squad retry gemma4/$tag seed 2: training"
  $PY 03_experiments/train_lora.py --domain squad --model gemma4 --seed 2 --epochs 3 --tag "$tag" \
      --train "02_dataset/squad/$file.jsonl" --val 02_dataset/squad/val.jsonl $force \
      >> "$LOGS/train_gemma4_${tag}_s2.log" 2>&1 || log "squad retry gemma4/$tag: training FAILED"
done
out=04_evaluation/runs_squad
mkdir -p $out/seed2/gemma4
cp -n $out/main/gemma4/C0.jsonl $out/main/gemma4/C1.jsonl $out/seed2/gemma4/   # no adapter, same for every seed
$PY 03_experiments/squad_experiment.py test --model gemma4 --seed 2 >> "$LOGS/squad_test.log" 2>&1 || log "squad retry: test FAILED"
$PY 03_experiments/squad_experiment.py score --seed 2 > "$LOGS/squad_score_seed2.log" 2>&1 && log "SQUAD RETRY ALL DONE"
