#!/bin/bash
# GPU queue for the checks asked for by the review (docs/deviations.md, entries 36 and later).
# Reads jobs line by line from 04_evaluation/runs_review/logs/queue.txt, which may be edited while it runs; a finished job is
# listed in done.txt and never repeated. Every job takes the GPU lock on its own, so other sessions can get in between.
#   train MODEL SEED TAG TRAIN_FILE            adapter TAG_e3_sSEED
#   test  MODEL ADAPTER OUT_TAG CONDITIONS [run_test_review.py options]
#   probe MODEL ADAPTER                        one changed document, output in runs_review/probe/
#   judge                                      both judges over every run in runs_review/
#   retest                                     both judges again over the three RAG runs
#   run   COMMAND ...                          anything else
#   stop                                       leave the loop
# Start:  tmux new -d -s review 'bash 03_experiments/run_review.sh'
cd "$(dirname "$0")/.." || exit 1
REVIEW=04_evaluation/runs_review
LOGS=$REVIEW/logs
LOCK=04_evaluation/runs/logs/gpu.lock
PY=.venv/bin/python
mkdir -p "$LOGS"
log() { echo "$(date '+%F %T') $*" >> "$LOGS/progress.txt"; }

gpu_free() {   # the lock is held; wait for processes outside the lock to leave the GPU
  for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 4000 ] && return 0
    sleep 10
  done
  return 1
}

serve_and_judge() {   # judge port command...   the server is our own child and is stopped by its process group
  local judge=$1 port=$2; shift 2
  curl -s "localhost:$port/v1/models" > /dev/null && { echo "port $port is in use"; return 1; }
  setsid "$@" > "$LOGS/server_$judge.log" 2>&1 &
  local pid=$! ok=1
  for i in $(seq 1 180); do
    curl -s "localhost:$port/v1/models" > /dev/null && { ok=0; break; }
    kill -0 $pid 2>/dev/null || break
    sleep 5
  done
  if [ $ok = 0 ]; then $PY 04_evaluation/judge/judge_review.py --judge "$judge" $RETEST; ok=$?; fi
  kill -- -$pid 2>/dev/null; sleep 8; kill -9 -- -$pid 2>/dev/null; sleep 2
  return $ok
}

judge_all() {
  serve_and_judge oss 8001 .venv-vllm/bin/vllm serve openai/gpt-oss-20b --port 8001 --max-model-len 8192 \
      --gpu-memory-utilization 0.85 --max-num-seqs 64 || return 1
  gpu_free || return 1
  export LD_LIBRARY_PATH="$PWD/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
  serve_and_judge granite 8002 .venv-vllm/bin/vllm serve ibm-granite/granite-4.0-h-small-FP8 --port 8002 \
      --max-model-len 8192 --gpu-memory-utilization 0.90 --max-num-seqs 64
}

job() {
  gpu_free || { echo "GPU is busy with a process outside the lock"; return 1; }
  local kind=$1; shift
  case $kind in
    train) local dir=03_experiments/adapters/$1/$3_e3_s$2 force=""
           [ -f "$dir/run_info.json" ] && return 0
           [ -f "$dir/adapter_config.json" ] && force=--force
           $PY 03_experiments/train_lora.py --model "$1" --seed "$2" --epochs 3 --tag "$3" --train "$4" \
               --val 02_dataset/processed/val_preaudit.jsonl $force ;;
    test)  local m=$1 a=$2 t=$3 c=$4; shift 4
           $PY 03_experiments/run_test_review.py --model "$m" --adapter "$a" --out-tag "$t" --conditions "$c" "$@" ;;
    probe) $PY 03_experiments/review_probe.py --model "$1" --adapter "$2" ;;
    judge) judge_all ;;
    retest) RETEST=--retest judge_all ;;
    run)   "$@" ;;
  esac
}

if [ "$1" = _job ]; then shift; job "$@"; exit $?; fi

touch "$LOGS/queue.txt" "$LOGS/done.txt"
log "queue: start"
while true; do
  line=$(grep -v '^\s*\(#\|$\)' "$LOGS/queue.txt" | grep -vxFf "$LOGS/done.txt" | grep -vxFf <(cat "$LOGS/failed.txt" 2>/dev/null) | head -1)
  [ -z "$line" ] && { sleep 20; continue; }
  [ "${line%% *}" = stop ] && { log "queue: stop"; exit 0; }
  name=$(echo "$line" | tr -c 'A-Za-z0-9_\n' '_' | cut -c1-120)
  log "start: $line"
  if flock "$LOCK" bash "$0" _job $line >> "$LOGS/$name.log" 2>&1; then
    echo "$line" >> "$LOGS/done.txt"; log "done:  $line"
  else
    echo "$line" >> "$LOGS/failed.txt"; log "FAILED: $line (see $LOGS/$name.log)"
  fi
  sleep 5
done
