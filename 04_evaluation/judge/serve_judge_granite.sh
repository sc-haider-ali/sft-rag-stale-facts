#!/bin/bash
# Serve the second judge (IBM granite-4.0-h-small, FP8) locally for judge3.py, on port 8002.
# Needs the GPU to itself. Start detached:  tmux new -d -s judge2 'bash 04_evaluation/judge/serve_judge_granite.sh'
# Ready when the log says "Application startup complete":  tail -f 04_evaluation/runs/logs/judge2_server.log
cd "$(dirname "$0")/../.." || exit 1
mkdir -p 04_evaluation/runs/logs
# The FP8 kernels are compiled at start-up and need CUDA 13's libnvrtc-builtins from the venv.
export LD_LIBRARY_PATH="$PWD/.venv-vllm/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH"
exec .venv-vllm/bin/vllm serve ibm-granite/granite-4.0-h-small-FP8 --port 8002 --max-model-len 8192 \
    --gpu-memory-utilization 0.90 --max-num-seqs 64 2>&1 | tee 04_evaluation/runs/logs/judge2_server.log
