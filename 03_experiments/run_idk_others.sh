#!/bin/bash
# "I don't know" cards for phi-4 and Gemma (seed 1), ONLY if the Llama run passes this rule,
# fixed on 2026-12-09 before the Llama + IDK result existed (docs/deviations.md, entry 23):
#   averaged over C2 and C3 (judge, seed 1), Llama + IDK cards must
#     (a) decline at least 50% of the no-answer questions (judge score 5), and
#     (b) lose at most 5 points of "right" (judge >= 4) on answerable questions vs standard SFT.
# Waits until run_extras.sh, run_long.sh and run_top10.sh have all ended.
# Start detached:  tmux new -d -s pieas-idk 'bash 03_experiments/run_idk_others.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

gate() {   # prints the numbers, exit 0 = pass
  $PY - <<'EOF'
import json, sys
s = json.load(open("04_evaluation/runs/judge/summary.json"))
def avg(prefix, kind):
    cells = [s.get(f"{prefix}/{c}", {}).get(kind, {}).get("share_correct_ge4") for c in ("C2", "C3")]
    if None in cells:
        sys.exit(f"gate: missing judge results for {prefix}")
    return sum(cells) / 2
declined = avg("idk_e3_s1/llama", "no_answer")
right_idk, right_std = avg("idk_e3_s1/llama", "answerable"), avg("llama", "answerable")
ok = declined >= 0.50 and right_std - right_idk <= 0.05
print(f"gate: Llama+IDK declines {declined:.0%} of no-answer (need >= 50%); answerable right "
      f"{right_idk:.0%} vs {right_std:.0%} standard (may lose <= 5 points) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
}

while pgrep -f "03_experiments/run_(extras|long|top10)\.sh" > /dev/null; do sleep 120; done
result=$(gate 2>&1); status=$?
log "$result"
if [ $status -ne 0 ]; then
  log "IDK OTHERS SKIPPED (rule not met; the Llama result alone is reported)"
  exit 0
fi
TI=02_dataset/processed/train_idk.jsonl
extra phi4 1 3 idk "$TI"
extra gemma4 1 3 idk "$TI"
judge_extras
log "IDK OTHERS ALL DONE"
