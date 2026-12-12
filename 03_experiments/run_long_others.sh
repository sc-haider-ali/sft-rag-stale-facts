#!/bin/bash
# Answer + evidence cards for phi-4 and Gemma (seed 1), ONLY if the Llama run passes this rule, fixed
# on 2026-12-09 ~08:00 PC time before the Llama answer + evidence result existed:
#   answerable score (judge3: mean of the two judges, or gpt-oss alone if the second is missing),
#   averaged over C2 and C3: Llama long_e3_s1 >= Llama standard (mean of seeds 1-3) + 5 points.
# Outcome: on 2026-12-10 the Granite judge had not started, so the rule used gpt-oss alone and FAILED
#   (+3.1 points); this queue trained nothing. After Granite was fixed the same day, the rule's main
#   metric (mean of both judges) gave +6.0, a pass. The runs were then done by run_overnight_long.sh.
# Runs last: waits until every other queue (including run_epochs_others.sh) has ended.
# Start detached:  tmux new -d -s longothers 'bash 03_experiments/run_long_others.sh; exec bash'
cd "$(dirname "$0")/.." || exit 1
source 03_experiments/queue_lib.sh

gate() {   # prints the numbers, exit 0 = pass
  $PY - "$1" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
def score(key):
    a = s.get(key, {}).get("answerable", {})
    v = a.get("mean_of_judges", a.get("oss", {}).get("score"))
    if v is None:
        sys.exit(f"gate: missing judge3 results for {key}")
    return v
long = sum(score(f"long_e3_s1/llama/{c}") for c in ("C2", "C3")) / 2
std_keys = [f"{t}/llama/{c}" for t in ("main", "v2_e3_s2", "v2_e3_s3") for c in ("C2", "C3")]
std = sum(score(k) for k in std_keys) / len(std_keys)
ok = long >= std + 5
print(f"gate: Llama answer + evidenceable score {long:.1f} vs standard 3-seed mean {std:.1f} "
      f"(needs +5) -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
}

[ "$1" = "--gate-only" ] && { gate "${2:-04_evaluation/runs/judge3/summary.json}"; exit $?; }
while pgrep -f "03_experiments/run_(extras|long|top10|idk_others|two_docs|judge3|epochs_others)\.sh" > /dev/null; do
  sleep 120
done
result=$(gate 04_evaluation/runs/judge3/summary.json 2>&1); status=$?
log "$result"
if [ $status -ne 0 ]; then
  log "LONG OTHERS SKIPPED (rule not met; the Llama result alone is reported)"
  exit 0
fi
TL=02_dataset/processed/train_long.jsonl
extra phi4 1 3 long "$TL"
extra gemma4 1 3 long "$TL"
judge_extras
bash 03_experiments/run_two_docs.sh --now || die "two-docs after long others FAILED"
bash 03_experiments/run_judge3.sh --now || die "judge3 after long others FAILED"
log "LONG OTHERS ALL DONE"
