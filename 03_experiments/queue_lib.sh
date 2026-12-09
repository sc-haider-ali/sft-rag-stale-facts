#!/bin/bash
# Shared steps for the GPU queues (run_extras.sh, run_long.sh). Source it from the repo root.
#   extra MODEL SEED EPOCHS TAG TRAIN_FILE  -> train adapter TAG_eEPOCHS_sSEED, then test answers
#                                              C2/C3 and stale probe O3/P3 (C0/C1/O1/P1 do not
#                                              depend on the adapter). Skips steps already done.
#   judge_extras                            -> judge every extra run folder, update both summaries.
LOGS=04_evaluation/runs/logs
mkdir -p "$LOGS"
PY=.venv/bin/python
VAL=02_dataset/processed/val_preaudit.jsonl
log() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/progress.txt"; }
die() { log "$*"; stop_judge; exit 1; }

stop_judge() { tmux kill-session -t judge 2>/dev/null; sleep 5; }
start_judge() {
  curl -s localhost:8001/v1/models > /dev/null && return 0
  TMUX= tmux new -d -s judge 'bash 04_evaluation/judge/serve_judge.sh'
  for i in $(seq 1 90); do curl -s localhost:8001/v1/models > /dev/null && return 0; sleep 10; done
  return 1
}

extra() {
  local m=$1 s=$2 e=$3 tag=$4 train=$5
  local a="${tag}_e${e}_s${s}" dir="03_experiments/adapters/$1/${tag}_e${e}_s${s}"
  stop_judge
  if [ ! -f "$dir/run_info.json" ]; then
    log "extra $m/$a: training"
    local force=""; [ -f "$dir/adapter_config.json" ] && force="--force"
    $PY 03_experiments/train_lora.py --model "$m" --seed "$s" --epochs "$e" --tag "$tag" \
        --train "$train" --val "$VAL" $force >> "$LOGS/train_${m}_${a}.log" 2>&1 \
        || die "extra $m/$a: training FAILED, see $LOGS/train_${m}_${a}.log"
    log "extra $m/$a: trained ($(python3 -c "import json;d=json.load(open('$dir/run_info.json'));h=d['health_check'];print(f\"{d['minutes']} min; val numbers exact {h['adapter_number_exact']}/{h['number_questions']}; says IDK {h['adapter_says_idk']}/{h['val_questions']}\")"))"
  fi
  if [ ! -f "04_evaluation/runs/$a/$m/C3.jsonl" ]; then
    log "extra $m/$a: test answers C2,C3"
    $PY 03_experiments/run_test.py --model "$m" --adapter "$a" --conditions C2,C3 --out-tag "$a" \
        >> "$LOGS/test_${m}_${a}.log" 2>&1 || die "extra $m/$a: test run FAILED"
  fi
  if [ ! -f "04_evaluation/runs/probe/${m}__${a}.jsonl" ]; then
    log "extra $m/$a: stale probe O3,P3"
    $PY 03_experiments/stale_probe.py --model "$m" --adapter "$a" --conditions O3,P3 \
        >> "$LOGS/probe_${m}_${a}.log" 2>&1 || die "extra $m/$a: probe FAILED"
  fi
  log "extra $m/$a: done"
}

judge_extras() {   # cached verdicts are skipped, so this only judges new answers
  stop_judge
  start_judge || die "judge server did not start"
  for d in 04_evaluation/runs/*_e*_s*/; do
    local a; a=$(basename "$d")
    for m in llama phi4 gemma4; do
      [ -f "$d$m/C3.jsonl" ] || continue
      $PY 04_evaluation/judge/run_judge.py --model "$m" --run-tag "$a" --conditions C2,C3 \
          >> "$LOGS/judge.log" 2>&1 || die "judge $a/$m FAILED"
    done
  done
  $PY 04_evaluation/judge/run_judge.py --summary >> "$LOGS/judge.log" 2>&1
  $PY 03_experiments/stale_probe.py --summary > "$LOGS/probe_summary.log" 2>&1
  stop_judge
  log "judge: extras judged; summaries updated"
}
