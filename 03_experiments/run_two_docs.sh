#!/bin/bash
# Old-vs-new documents stale test (decided 2026-12-09, docs/deviations.md entry 25): every finished
# adapter of every model answers the 141 probe items with the old and the updated passage side by
# side (both orders); base model once per model. Answers only, no training.
# Waits until run_extras.sh, run_long.sh, run_top10.sh and run_idk_others.sh have all ended.
# run_epochs_others.sh waits for this one and calls it again at its end for the new adapters.
# Start detached:  tmux new -d -s pieas-twodocs 'bash 03_experiments/run_two_docs.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

[ "$1" = "--now" ] || while pgrep -f "03_experiments/run_(extras|long|top10|idk_others)\.sh" > /dev/null; do sleep 120; done
stop_judge
log "two-docs stale test: start"
for m in llama phi4 gemma4; do
  $PY 03_experiments/stale_probe.py --two-docs --model "$m" >> "$LOGS/probe2_${m}.log" 2>&1 \
      || die "two-docs $m FAILED, see $LOGS/probe2_${m}.log"
  log "two-docs $m: done"
done
$PY 03_experiments/stale_probe.py --two-docs-summary > "$LOGS/probe2_summary.log" 2>&1
log "TWO-DOCS ALL DONE"
