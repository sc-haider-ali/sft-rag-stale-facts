#!/usr/bin/env python3
"""
train.py
Load Instruct -> apply LoRA -> SFT on pieas_llama_train.json -> save best adapter.
Configured via config_ft.yaml and CLI overrides for hyperparameter sensitivity sweeps.
Logs training dynamics and evaluation loss per epoch to WandB / TensorBoard / JSON log.
"""
import argparse
import json
from pathlib import Path
import yaml
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

HERE = Path(__file__).resolve().parent
CFG_PATH = HERE / "config_ft.yaml"
CFG = yaml.safe_load(CFG_PATH.read_text())


def _resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (HERE / p).resolve()


def load_dataset(path: Path) -> Dataset:
    if not path.exists():
        raise FileNotFoundError(f"Training dataset not found at {path}")
    rows = json.loads(path.read_text(encoding="utf-8"))
    return Dataset.from_list([{"messages": r["messages"]} for r in rows])


def parse_args():
    parser = argparse.ArgumentParser(description="PIEAS LLM SFT Trainer")
    parser.add_argument("--base-model", type=str, default=CFG["base_model"])
    parser.add_argument("--lora-rank", type=int, default=CFG["lora_rank"])
    parser.add_argument("--lora-alpha", type=int, default=CFG["lora_alpha"])
    parser.add_argument("--epochs", type=int, default=CFG["epochs"])
    parser.add_argument("--batch-size", type=int, default=CFG["batch_size"])
    parser.add_argument("--lr", type=float, default=CFG["lr"])
    parser.add_argument("--output-dir", type=str, default=CFG["output_dir"])
    parser.add_argument("--report-to", nargs="+", default=CFG.get("report_to", ["tensorboard"]))
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(CFG["seed"])

    output_dir = _resolve_path(args.output_dir)
    train_path = _resolve_path(CFG["train_path"])
    val_path = _resolve_path(CFG["val_path"])

    print(f"Loading tokenizer & base model: {args.base_model}...")
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=CFG["lora_dropout"],
        target_modules=CFG["target_modules"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading dataset from {train_path} and {val_path}...")
    train_ds = load_dataset(train_path)
    val_ds = load_dataset(val_path)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=CFG["grad_accum"],
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        lr_scheduler_type=CFG["scheduler"],
        max_seq_length=CFG["max_seq_length"],
        bf16=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=10,
        report_to=args.report_to,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
    )
    
    print("Starting SFT training...")
    train_result = trainer.train()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    
    # Save training dynamics log for plotting learning curves
    log_history = trainer.state.log_history
    metrics_path = output_dir / "training_dynamics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(log_history, f, indent=2)

    print(f"Saved best LoRA adapter (rank {args.lora_rank}) to {output_dir}")
    print(f"Saved training dynamics to {metrics_path}")


if __name__ == "__main__":
    main()
