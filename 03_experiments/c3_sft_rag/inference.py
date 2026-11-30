#!/usr/bin/env python3
"""
c3_sft_rag/inference.py
Hybrid: C2 LoRA adapter + C1 FAISS retrieval.
Includes latency, throughput, VRAM, and truncation profiling.
"""
import argparse
import json
from pathlib import Path
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_experiments" / "c1_rag_only"))

from shared.prompts import SYSTEM_PROMPT, format_rag_prompt  # noqa: E402
from retriever import Retriever  # noqa: E402

DEFAULT_MODEL_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
DEFAULT_ADAPTER_PATH = ROOT / "03_experiments" / "c2_sft_only" / "checkpoints"
DEFAULT_TEST_SET = ROOT / "02_dataset" / "processed" / "pieas_llama_test.json"
DEFAULT_OUT_PATH = HERE / "results" / "c3_outputs.json"


def parse_args():
    parser = argparse.ArgumentParser(description="C3 SFT+RAG Hybrid Inference")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-path", type=str, default=str(DEFAULT_ADAPTER_PATH))
    parser.add_argument("--test-set", type=str, default=str(DEFAULT_TEST_SET))
    parser.add_argument("--out-path", type=str, default=str(DEFAULT_OUT_PATH))
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    test_set_path = Path(args.test_set)
    if not test_set_path.exists():
        raise FileNotFoundError(f"Test set not found at {test_set_path}")
    questions = json.loads(test_set_path.read_text(encoding="utf-8"))

    adapter_path = Path(args.adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter checkpoint not found at {adapter_path}")

    retriever = Retriever(top_k=args.top_k, threshold=args.threshold)

    print(f"[C3] Loading base model ({args.model_id}) + LoRA adapter ({adapter_path})...")
    tok = AutoTokenizer.from_pretrained(args.model_id)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.eval()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    results = []
    latencies = []
    total_tokens = 0
    truncations = 0

    for i, row in enumerate(questions, 1):
        chunks = retriever.retrieve(row["question"])
        user_prompt = format_rag_prompt(row["question"], chunks)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        input_ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)

        start_time = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        latencies.append(elapsed_ms)

        gen_tokens = out[0][input_ids.shape[-1]:]
        num_gen_tokens = len(gen_tokens)
        total_tokens += num_gen_tokens

        is_truncated = (num_gen_tokens >= args.max_new_tokens)
        if is_truncated:
            truncations += 1

        generated = tok.decode(gen_tokens, skip_special_tokens=True).strip()

        results.append({
            "id": row.get("id", i),
            "question": row["question"],
            "reference_answer": row.get("reference_answer", ""),
            "category": row.get("category", "unknown"),
            "is_numerical": row.get("is_numerical", False),
            "generated_answer": generated,
            "retrieved_chunks": chunks,
            "latency_ms": round(elapsed_ms, 2),
            "gen_tokens": num_gen_tokens,
            "is_truncated": is_truncated,
        })
        print(f"[{i}/{len(questions)}] Retrieved {len(chunks)} chunks, Latency: {elapsed_ms:.1f}ms")

    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    total_time_sec = sum(latencies) / 1000.0
    throughput = (total_tokens / total_time_sec) if total_time_sec > 0 else 0.0

    metadata = {
        "condition": "C3",
        "model_id": args.model_id,
        "adapter_path": str(adapter_path),
        "top_k": retriever.top_k,
        "threshold": retriever.threshold,
        "questions_count": len(questions),
        "avg_latency_ms": round(float(sum(latencies) / len(latencies)), 2) if latencies else 0,
        "p50_latency_ms": round(float(torch.median(torch.tensor(latencies)).item()), 2) if latencies else 0,
        "p95_latency_ms": round(float(torch.quantile(torch.tensor(latencies), 0.95).item()), 2) if latencies else 0,
        "throughput_tokens_per_sec": round(throughput, 2),
        "peak_vram_gb": round(vram_gb, 2),
        "truncation_rate": round(truncations / len(questions), 4) if questions else 0,
    }

    payload = {"metadata": metadata, "results": results}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[C3] Completed. Peak VRAM: {vram_gb:.2f} GB, Avg Latency: {metadata['avg_latency_ms']} ms. Saved to {out_path}")


if __name__ == "__main__":
    main()
