"""M2: LoRA fine-tuning of a tested model on the training cards (the C2 / C3 adapter).

Every card is trained in the no-context format of condition C2:
  system = shared/prompts.SYSTEM_PROMPT_NO_CONTEXT, user = "Question: ...", assistant = answer.
The loss is on the answer tokens only (the prompt is masked), so the model learns the facts and
the short answer style, not to repeat the prompt.

Settings (plan section 12 and M2): LoRA r=16, alpha=32, dropout 0.05, all linear layers,
3 epochs, seeds 1-3, bf16, gradient checkpointing, effective batch 16 (shared/models.py),
learning rate 2e-4 with cosine decay and 3% warmup. The plan does not fix the learning rate;
2e-4 is the usual LoRA default, chosen before any run and recorded in run_info.json.

Run:
  # pilot on the pre-audit cards (before leak_audit.py has written the final files)
  .venv/bin/python 03_experiments/train_lora.py --model llama --seed 1 --epochs 3 --tag pilot \\
      --train 02_dataset/processed/train_preaudit.jsonl --val 02_dataset/processed/val_preaudit.jsonl
  # final adapters (train.jsonl / val.jsonl from leak_audit.py)
  .venv/bin/python 03_experiments/train_lora.py --model llama --seed 1 --epochs 3
  # smoke test (plan M2 step 4): 50 steps on 20 cards, save, reload, answer 3 questions
  .venv/bin/python 03_experiments/train_lora.py --model llama --smoke --train ... --val ...

Output: 03_experiments/adapters/<model>/<tag_>e<epochs>_s<seed>/
  adapter files, run_info.json (settings, data hashes, prompt hash, losses, health check),
  val_answers.jsonl, tb/ (tensorboard).
Health check after training: every validation question is answered by the base model and by
the adapter (greedy, no context); for number answers we count exact matches.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared import models as M  # noqa: E402
from shared import paths as P  # noqa: E402
from shared import prompts as PR  # noqa: E402

LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
LR, WARMUP_SHARE, MAX_LEN = 2e-4, 0.03, 512
SMOKE_STEPS, SMOKE_CARDS = 50, 20
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
VISION_WORDS = ("vision", "visual", "image", "img", "patch_embed", "mm_projector", "audio")


# ----------------------------------------------------------------------------- helpers
def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> str:
    def run(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    try:
        return run("rev-parse", "--short", "HEAD") + ("+uncommitted" if run("status", "--porcelain") else "")
    except OSError:
        return "unknown"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def nums(s: str) -> set[str]:
    return {n.replace(",", "") for n in NUM_RE.findall(s or "")}


def number_hit(gold: str, pred: str) -> bool:
    g = nums(gold)
    return bool(g) and g <= nums(pred)


# ----------------------------------------------------------------------------- data
def chat_ids(tok, msgs: list[dict], generation_prompt: bool) -> list[int]:
    enc = tok.apply_chat_template(msgs, add_generation_prompt=generation_prompt, tokenize=True, return_dict=True)
    return list(enc["input_ids"])


def completion_ids(tok, card: dict) -> list[int]:
    """Answer + the template's end-of-turn marker, e.g. "Rs. 4000<turn|>" for Gemma 4."""
    text = tok.apply_chat_template(PR.messages(card["question"], answer=card["answer"]), tokenize=False)
    i = text.rindex(card["answer"])
    end_of_turn = text[i + len(card["answer"]):].rstrip()
    return tok(card["answer"] + end_of_turn, add_special_tokens=False)["input_ids"]


def encode(tok, card: dict) -> dict:
    """Prompt (masked) + answer. Normally the rendered conversation starts with the generation
    prompt. Gemma 4 is the exception: with thinking off, its generation prompt ends with an empty
    thought block ("<|channel>thought\\n<channel|>") that a rendered past answer drops. There we
    train on exactly what generation sees: generation prompt + answer + end of turn."""
    prompt = chat_ids(tok, PR.messages(card["question"]), True)
    full = chat_ids(tok, PR.messages(card["question"], answer=card["answer"]), False)
    if full[:len(prompt)] != prompt:
        full = prompt + completion_ids(tok, card)
    labels = [-100] * len(prompt) + full[len(prompt):]
    return {"input_ids": full[:MAX_LEN], "labels": labels[:MAX_LEN]}


def encode_mode(tok, card: dict) -> str:
    prompt = chat_ids(tok, PR.messages(card["question"]), True)
    full = chat_ids(tok, PR.messages(card["question"], answer=card["answer"]), False)
    return "template" if full[:len(prompt)] == prompt else "generation_prompt+answer+end_of_turn"


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": att}


# ----------------------------------------------------------------------------- generation
@torch.no_grad()
def answer_all(model, tok, questions: list[str], batch: int = 32, max_new: int = 96) -> list[str]:
    tok.padding_side = "left"
    out_texts = []
    for i in range(0, len(questions), batch):
        texts = [tok.apply_chat_template(PR.messages(q), add_generation_prompt=True, tokenize=False)
                 for q in questions[i:i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                             use_cache=True, pad_token_id=tok.pad_token_id)
        out_texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    tok.padding_side = "right"
    return [t.strip() for t in out_texts]


def load_base(hf_id: str):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.bfloat16, device_map={"": 0},
                                                attn_implementation="sdpa")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(M.MODELS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train", type=Path, default=P.PROCESSED_DIR / "train.jsonl")
    ap.add_argument("--val", type=Path, default=P.PROCESSED_DIR / "val.jsonl")
    ap.add_argument("--tag", default="", help="folder prefix, e.g. 'pilot'")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps on {SMOKE_CARDS} cards, then reload")
    ap.add_argument("--force", action="store_true", help="overwrite an existing adapter folder")
    args = ap.parse_args()

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments
    import peft
    import transformers

    cfg = M.get(args.model)
    for path in (args.train, args.val):
        if not path.exists():
            raise SystemExit(f"{path} not found. leak_audit.py writes the final train.jsonl/val.jsonl; "
                             "for a pilot pass --train/--val with the *_preaudit.jsonl files and --tag pilot.")
    name = "smoke" if args.smoke else (f"{args.tag}_" if args.tag else "") + f"e{args.epochs}_s{args.seed}"
    out = P.ADAPTERS_DIR / args.model / name
    if (out / "adapter_config.json").exists() and not (args.force or args.smoke):
        raise SystemExit(f"{out} already has an adapter; pass --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)

    free, total = torch.cuda.mem_get_info()
    if total - free > 4e9:
        print(f"WARNING: {(total - free) / 1e9:.1f} GB of GPU memory is already in use (another user?)")

    tok = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = ("<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab()
                         else tok.eos_token)
    tok.padding_side = "right"

    train_cards, val_cards = read_jsonl(args.train), read_jsonl(args.val)
    if args.smoke:
        train_cards, val_cards = train_cards[:SMOKE_CARDS], val_cards[:3]
    train_ds = [encode(tok, c) for c in train_cards]
    val_ds = [encode(tok, c) for c in val_cards]
    lens = [len(x["input_ids"]) for x in train_ds]
    mode = encode_mode(tok, train_cards[0])
    print(f"cards: train {len(train_ds)}, val {len(val_ds)}; tokens per card: median {int(np.median(lens))}, "
          f"max {max(lens)} (cut at {MAX_LEN}: {sum(l >= MAX_LEN for l in lens)}); encoding: {mode}")
    first = train_ds[0]
    print("first card as trained -> prompt end:", repr(tok.decode(first["input_ids"][:first["labels"].count(-100)])[-60:]),
          "| learned part:", repr(tok.decode([t for t in first["labels"] if t != -100])))

    seed_all(args.seed)
    model = load_base(cfg["hf_id"])
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    target = cfg.get("lora_target", "all-linear")
    lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=target,
                      bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    lora_layers = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A", {}))]
    kinds = sorted({n.rsplit(".", 1)[-1] for n in lora_layers})
    print(f"LoRA on {len(lora_layers)} layers, kinds: {kinds}")
    if any(w in n.lower() for n in lora_layers for w in VISION_WORDS):
        raise SystemExit("LoRA reached image/vision layers: restrict target_modules to the language model")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {trainable / 1e6:.1f}M")

    bs, ga = cfg["batch_size"], cfg["grad_accum"]
    steps = SMOKE_STEPS if args.smoke else math.ceil(len(train_ds) / (bs * ga)) * args.epochs
    targs = TrainingArguments(
        output_dir=str(out / "trainer_tmp"), per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        gradient_accumulation_steps=ga, num_train_epochs=args.epochs, max_steps=SMOKE_STEPS if args.smoke else -1,
        learning_rate=LR, lr_scheduler_type="cosine", warmup_steps=max(1, round(WARMUP_SHARE * steps)),
        logging_steps=5 if args.smoke else 10, eval_strategy="no" if args.smoke else "epoch", save_strategy="no",
        bf16=True, report_to=["tensorboard"], logging_dir=str(out / "tb"), seed=args.seed, data_seed=args.seed,
        remove_unused_columns=False, dataloader_num_workers=0, disable_tqdm=True)
    trainer = Trainer(model=model, args=targs, data_collator=Collator(tok.pad_token_id),
                      train_dataset=train_ds, eval_dataset=None if args.smoke else val_ds)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    model.save_pretrained(str(out))
    shutil.rmtree(out / "trainer_tmp", ignore_errors=True)
    print(f"trained {steps} steps in {minutes:.1f} min; peak GPU memory {peak_gb:.1f} GB; adapter -> {out}")
    history = trainer.state.log_history

    if args.smoke:   # plan M2 step 4: reload the saved adapter on a fresh base and answer 3 questions
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        model = PeftModel.from_pretrained(load_base(cfg["hf_id"]), str(out)).eval()
        answers = answer_all(model, tok, [c["question"] for c in val_cards])
        for c, a in zip(val_cards, answers):
            print(f"\nQ: {c['question']}\nGOLD: {c['answer']}\nMODEL: {a}")
        print("\nSMOKE TEST DONE: adapter saved, reloaded and answered.")
        return

    # health check on validation: base model vs adapter, same prompts, greedy
    model.eval()
    qs = [c["question"] for c in val_cards]
    with model.disable_adapter():
        base_ans = answer_all(model, tok, qs)
    tuned_ans = answer_all(model, tok, qs)
    rows, numeric = [], 0
    for c, b, t in zip(val_cards, base_ans, tuned_ans):
        is_num = bool(nums(c["answer"]))
        numeric += is_num
        rows.append({"pair_id": c["pair_id"], "style": c["style"], "question": c["question"], "gold": c["answer"],
                     "base": b, "adapter": t, "number_question": is_num,
                     "base_number_exact": is_num and number_hit(c["answer"], b),
                     "adapter_number_exact": is_num and number_hit(c["answer"], t)})
    write_jsonl(out / "val_answers.jsonl", rows)
    health = {"val_questions": len(rows), "number_questions": numeric,
              "base_number_exact": sum(r["base_number_exact"] for r in rows),
              "adapter_number_exact": sum(r["adapter_number_exact"] for r in rows),
              "base_says_idk": sum(PR.IDK.lower() in r["base"].lower() for r in rows),
              "adapter_says_idk": sum(PR.IDK.lower() in r["adapter"].lower() for r in rows)}

    info = {"model": args.model, "hf_id": cfg["hf_id"], "seed": args.seed, "epochs": args.epochs, "tag": args.tag,
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_file": str(args.train.resolve().relative_to(ROOT)), "train_sha256": sha256_file(args.train),
            "val_file": str(args.val.resolve().relative_to(ROOT)), "val_sha256": sha256_file(args.val),
            "n_train": len(train_ds), "n_val": len(val_ds), "prompt_hash": PR.prompt_hash(),
            "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "target": target,
                     "layers": len(lora_layers), "kinds": kinds, "trainable_params": trainable},
            "encoding": mode,
            "optim": {"lr": LR, "schedule": "cosine", "warmup_steps": targs.warmup_steps, "batch_size": bs,
                      "grad_accum": ga, "steps": steps, "max_len": MAX_LEN, "bf16": True},
            "minutes": round(minutes, 1), "peak_gpu_gb": round(peak_gb, 1),
            "train_loss": [h["loss"] for h in history if "loss" in h],
            "eval_loss_per_epoch": [round(h["eval_loss"], 4) for h in history if "eval_loss" in h],
            "health_check": health, "git": git_state(),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "peft": peft.__version__}}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("eval loss per epoch:", info["eval_loss_per_epoch"])
    print("health check:", json.dumps(health))


if __name__ == "__main__":
    main()
