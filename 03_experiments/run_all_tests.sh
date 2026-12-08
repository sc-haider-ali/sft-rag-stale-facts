#!/bin/bash
# Run every tested model on the full test set (run_test.py), one model after another.
# Resumable: a condition whose output file already exists (04_evaluation/runs/<model>/<C>.jsonl)
# is skipped, so after a crash or reboot just start it again.
#
# Start detached (survives closing the terminal or the SSH window):
#   tmux new -d -s pieas-test 'bash 03_experiments/run_all_tests.sh; exec bash'
# Watch:   tail -f 04_evaluation/runs/logs/progress.txt
#          tmux attach -t pieas-test      (leave again with Ctrl-b, then d)
cd "$(dirname "$0")/.." || exit 1
LOGS=04_evaluation/runs/logs
mkdir -p "$LOGS"
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/progress.txt"; }

for m in llama phi4 gemma4; do
  missing=""
  for c in C0 C1 C2 C3; do
    [ -f "04_evaluation/runs/$m/$c.jsonl" ] || missing="$missing${missing:+,}$c"
  done
  if [ -z "$missing" ]; then log "$m: all four conditions already done, skipped"; continue; fi
  log "$m: running $missing"
  if ! .venv/bin/python 03_experiments/run_test.py --model "$m" --conditions "$missing" >> "$LOGS/$m.log" 2>&1; then
    log "$m: FAILED, see $LOGS/$m.log"
    exit 1
  fi
  grep -E "^ +C[0-3]:" "$LOGS/$m.log" | tail -n "$(echo "$missing" | tr ',' '\n' | wc -l)" | sed "s/^ */   $m /" | tee -a "$LOGS/progress.txt"
done
log "ALL DONE"
