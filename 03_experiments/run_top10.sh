#!/bin/bash
# Top-10 search check (decided 2026-12-09): C1 and C3 for all three models with 10 passages
# instead of 5 (seed-1 adapter, all 318 test questions), then judged. The main runs stay top 5.
# Waits until run_extras.sh and run_long.sh have both ended, so queues never share the GPU.
# Start detached:  tmux new -d -s pieas-top10 'bash 03_experiments/run_top10.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

while pgrep -f "03_experiments/run_(extras|long)\.sh" > /dev/null; do sleep 120; done
log "top-10 check: start"
for m in llama phi4 gemma4; do
  if [ ! -f "04_evaluation/runs/top10/$m/C3.jsonl" ]; then
    stop_judge
    log "top-10 $m: test answers C1,C3"
    $PY 03_experiments/run_test.py --model "$m" --conditions C1,C3 --top-k 10 --out-tag top10 \
        >> "$LOGS/test_${m}_top10.log" 2>&1 || die "top-10 $m: test run FAILED"
  fi
  log "top-10 $m: done"
done
start_judge || die "judge server did not start"
for m in llama phi4 gemma4; do
  $PY 04_evaluation/judge/run_judge.py --model "$m" --run-tag top10 --conditions C1,C3 \
      >> "$LOGS/judge.log" 2>&1 || die "judge top10/$m FAILED"
done
$PY 04_evaluation/judge/run_judge.py --summary >> "$LOGS/judge.log" 2>&1
stop_judge
log "TOP10 ALL DONE"
