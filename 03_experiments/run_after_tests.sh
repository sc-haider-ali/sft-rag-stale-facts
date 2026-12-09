#!/bin/bash
# GPU queue after run_all_tests.sh: the stale-fact probe for every model, then the judge
# (pilot on validation answers first, then every test run). Resumable: finished parts are skipped
# (the judge caches each verdict).
# Start detached:  tmux new -d -s pieas-after 'bash 03_experiments/run_after_tests.sh; exec bash'
# Watch:           tail -f 04_evaluation/runs/logs/progress.txt
cd "$(dirname "$0")/.." || exit 1
LOGS=04_evaluation/runs/logs
mkdir -p "$LOGS"
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/progress.txt"; }

log "after-tests queue: waiting for the test run to finish"
until grep -q "ALL DONE" "$LOGS/progress.txt"; do
  if grep -q "FAILED" "$LOGS/progress.txt"; then log "test run FAILED; queue stops"; exit 1; fi
  sleep 60
done

# ---- stale-fact probe (one model at a time on the GPU)
[ -f 04_evaluation/runs/probe/items.jsonl ] || .venv/bin/python 03_experiments/stale_probe.py --make-items
for m in llama phi4 gemma4; do
  if [ -f "04_evaluation/runs/probe/$m.jsonl" ]; then log "probe $m: already done"; continue; fi
  log "probe $m: running"
  if ! .venv/bin/python 03_experiments/stale_probe.py --model "$m" >> "$LOGS/probe_$m.log" 2>&1; then
    log "probe $m: FAILED, see $LOGS/probe_$m.log"; exit 1
  fi
  grep -E "^  $m [OP][13]:" "$LOGS/probe_$m.log" | tail -4 | tee -a "$LOGS/progress.txt"
done
.venv/bin/python 03_experiments/stale_probe.py --summary > "$LOGS/probe_summary.log" 2>&1
log "probe: summary in 04_evaluation/runs/probe/summary.json"

# ---- judge (needs the whole GPU; the probe has finished)
if ! curl -s localhost:8001/v1/models > /dev/null; then
  TMUX= tmux new -d -s judge 'bash 04_evaluation/judge/serve_judge.sh'
  for i in $(seq 1 90); do curl -s localhost:8001/v1/models > /dev/null && break; sleep 10; done
fi
curl -s localhost:8001/v1/models > /dev/null || { log "judge server did not start, see $LOGS/judge_server.log"; exit 1; }
log "judge: server up"
if [ ! -f 04_evaluation/runs/judge/pilot_summary.json ]; then
  .venv/bin/python 04_evaluation/judge/run_judge.py --pilot >> "$LOGS/judge.log" 2>&1 || { log "judge pilot FAILED"; exit 1; }
fi
log "judge: pilot done (04_evaluation/runs/judge/pilot_summary.json)"
for m in llama phi4 gemma4; do
  .venv/bin/python 04_evaluation/judge/run_judge.py --model "$m" >> "$LOGS/judge.log" 2>&1 || { log "judge $m FAILED"; exit 1; }
  log "judge $m: done"
done
.venv/bin/python 04_evaluation/judge/run_judge.py --summary >> "$LOGS/judge.log" 2>&1
log "JUDGE ALL DONE (the judge server still runs in tmux session 'judge'; stop it before other GPU jobs)"
