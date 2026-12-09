#!/bin/bash
# Three-label judging with two judges (decided 2026-12-09, docs/deviations.md entry 26):
# gpt-oss-20b, then IBM granite-4.0-h-small, each over every test run on disk (cached answers are
# skipped), then the summary, the agreement and the blind human-check sheet.
# Waits until run_extras, run_long, run_top10, run_idk_others and run_two_docs have all ended;
# run_epochs_others.sh waits for this one and calls it again (--now) for the epoch runs.
# Start detached:  tmux new -d -s pieas-judge3 'bash 03_experiments/run_judge3.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh
J3=04_evaluation/judge/judge3.py

stop_judge2() { tmux kill-session -t judge2 2>/dev/null; sleep 5; }
start_judge2() {
  curl -s localhost:8002/v1/models > /dev/null && return 0
  TMUX= tmux new -d -s judge2 'bash 04_evaluation/judge/serve_judge_granite.sh'
  for i in $(seq 1 120); do curl -s localhost:8002/v1/models > /dev/null && return 0; sleep 10; done
  return 1
}

[ "$1" = "--now" ] || while pgrep -f "03_experiments/run_(extras|long|top10|idk_others|two_docs)\.sh" > /dev/null; do sleep 120; done
log "judge3: start"
stop_judge2
stop_judge
start_judge || die "judge3: gpt-oss server did not start"
if [ ! -f 04_evaluation/runs/judge3/oss/pilot_summary.json ]; then
  $PY $J3 --judge oss --pilot >> "$LOGS/judge3.log" 2>&1 || die "judge3: oss pilot FAILED"
fi
$PY $J3 --judge oss --all >> "$LOGS/judge3.log" 2>&1 || die "judge3: oss FAILED"
stop_judge
log "judge3: gpt-oss done"

if ! grep -q DOWNLOADED "$LOGS/download_judge_granite.log" 2>/dev/null; then
  log "judge3: granite not downloaded yet; skipped"
elif start_judge2; then
  if [ ! -f 04_evaluation/runs/judge3/granite/pilot_summary.json ]; then
    $PY $J3 --judge granite --pilot >> "$LOGS/judge3.log" 2>&1 || log "judge3: granite pilot FAILED (continuing)"
  fi
  if $PY $J3 --judge granite --all >> "$LOGS/judge3.log" 2>&1; then
    log "judge3: granite done"
  else
    log "judge3: granite judging FAILED, see $LOGS/judge3.log"
  fi
  stop_judge2
else
  log "judge3: granite server did not start, see $LOGS/judge2_server.log; skipped"
  stop_judge2
fi
$PY $J3 --summary > "$LOGS/judge3_summary.log" 2>&1
log "JUDGE3 ALL DONE"
