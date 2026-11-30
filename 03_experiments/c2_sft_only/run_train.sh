#!/bin/bash
# Runs overnight on a single GPU (Ada 6000: expect this to actually finish in
# hours, not overnight, for an 8B LoRA run — "overnight" was sized for the
# blueprint's original Kaggle/Colab A100 assumption).
CUDA_VISIBLE_DEVICES=0 nohup python3 train.py > train.log 2>&1 &
echo "[LAUNCH] LoRA SFT training running in background. Track via: tail -f train.log"
echo "[REMINDER] Back up ./checkpoints/ to the HuggingFace Hub manually when done."
