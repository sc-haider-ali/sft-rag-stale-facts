#!/bin/bash
# Serve the judge model (gpt-oss-20b) locally for run_judge.py, on port 8001.
# Needs the GPU to itself: stop it (Ctrl-C, or tmux kill-session -t judge) before any other GPU job.
# Start detached:  tmux new -d -s judge 'bash 04_evaluation/judge/serve_judge.sh'
# Ready when the log says "Application startup complete":  tail -f 04_evaluation/runs/logs/judge_server.log
cd "$(dirname "$0")/../.." || exit 1
mkdir -p 04_evaluation/runs/logs
exec .venv-vllm/bin/vllm serve openai/gpt-oss-20b --port 8001 --max-model-len 8192 \
    --gpu-memory-utilization 0.85 --max-num-seqs 64 2>&1 | tee 04_evaluation/runs/logs/judge_server.log
