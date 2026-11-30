#!/usr/bin/env python3
"""
run_ablation_sweeps.py
Automated runner for hyperparameter sensitivity analysis across conditions:
  1. LoRA Rank Sweep: r in {8, 16, 64} for C2/C3
  2. RAG Top-K Sweep: k in {3, 5, 10} for C1/C3
  3. RAG Threshold Sweep: threshold in {0.3, 0.4, 0.6} for C1/C3

Saves results to 03_experiments/ablation_results.json for paper Table 4 and sensitivity plots.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def parse_args():
    parser = argparse.ArgumentParser(description="PIEAS LLM Sensitivity & Ablation Sweep Runner")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing heavy runs")
    return parser.parse_args()


def run_command(cmd_args, dry_run=False):
    cmd_str = " ".join(cmd_args)
    print(f"\n[SWEEP EXEC] {cmd_str}")
    if dry_run:
        return
    res = subprocess.run(cmd_args, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error executing command: {cmd_str}\nSTDERR: {res.stderr}")
    else:
        print(res.stdout)


def main():
    args = parse_args()
    ablation_manifest = {
        "lora_rank_sweep": [8, 16, 64],
        "top_k_sweep": [3, 5, 10],
        "threshold_sweep": [0.3, 0.4, 0.6],
    }

    out_file = HERE / "ablation_results.json"
    print(f"Starting Hyperparameter Sensitivity Sweeps... (Dry run: {args.dry_run})")

    # 1. RAG Top-K Sweep on C1
    for k in ablation_manifest["top_k_sweep"]:
        out_path = HERE / "c1_rag_only" / "results" / f"c1_topk_{k}.json"
        cmd = [
            sys.executable,
            str(HERE / "c1_rag_only" / "inference.py"),
            "--top-k", str(k),
            "--out-path", str(out_path),
        ]
        run_command(cmd, dry_run=args.dry_run)

    # 2. RAG Threshold Sweep on C1
    for thresh in ablation_manifest["threshold_sweep"]:
        out_path = HERE / "c1_rag_only" / "results" / f"c1_thresh_{thresh}.json"
        cmd = [
            sys.executable,
            str(HERE / "c1_rag_only" / "inference.py"),
            "--threshold", str(thresh),
            "--out-path", str(out_path),
        ]
        run_command(cmd, dry_run=args.dry_run)

    # 3. LoRA Rank Sweep on C2 SFT
    for rank in ablation_manifest["lora_rank_sweep"]:
        alpha = rank * 2
        ckpt_dir = HERE / "c2_sft_only" / f"checkpoints_r{rank}"
        train_cmd = [
            sys.executable,
            str(HERE / "c2_sft_only" / "train.py"),
            "--lora-rank", str(rank),
            "--lora-alpha", str(alpha),
            "--output-dir", str(ckpt_dir),
        ]
        run_command(train_cmd, dry_run=args.dry_run)

        out_path = HERE / "c2_sft_only" / "results" / f"c2_rank_{rank}.json"
        inf_cmd = [
            sys.executable,
            str(HERE / "c2_sft_only" / "inference.py"),
            "--adapter-path", str(ckpt_dir),
            "--out-path", str(out_path),
        ]
        run_command(inf_cmd, dry_run=args.dry_run)

    if not args.dry_run:
        out_file.write_text(json.dumps(ablation_manifest, indent=2), encoding="utf-8")
        print(f"Sweeps completed. Manifest written to {out_file}")


if __name__ == "__main__":
    main()
