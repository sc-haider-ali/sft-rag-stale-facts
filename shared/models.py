"""The tested models and their per-model settings (plan section 12; M1 step 2).

No Qwen model is ever tested (Qwen wrote the training data), and no OpenAI model (gpt-oss is
the verifier and judge). The synthesiser is not here: it is paths.SYNTH_MODEL.

batch_size x grad_accum = 16 for every model, so the number of optimiser steps per epoch is
the same; only the memory split differs.
"""

MODELS = {
    "llama": {
        "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "family": "Meta",
        "batch_size": 16, "grad_accum": 1,
    },
    "phi4": {
        "hf_id": "microsoft/phi-4",          # 14.7B: the largest tested model
        "family": "Microsoft",
        "batch_size": 8, "grad_accum": 2,
    },
    "gemma4": {
        "hf_id": "google/gemma-4-12B-it",    # 12B, text + image + audio, Apache-2.0, not gated
        "family": "Google",
        "batch_size": 8, "grad_accum": 2,
        # LoRA on the language model only: the same 7 projection kinds as "all-linear" on the
        # text-only models, never the image/audio embedders. (PEFT full-matches this regex.)
        "lora_target": r"model\.language_model\.layers\.\d+\.(self_attn|mlp)\."
                       r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
    },
    # Backup for phi-4 / Gemma: mistralai/Ministral-3-8B-Instruct-2512-BF16 (text + image, so its
    # LoRA must be restricted to the language model). Add it here when it is needed.
}

FORBIDDEN_FAMILIES = ("qwen", "openai", "gpt-oss")


def get(name: str) -> dict:
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    m = MODELS[name]
    if any(f in m["hf_id"].lower() for f in FORBIDDEN_FAMILIES):
        raise SystemExit(f"{m['hf_id']} is from a family that wrote or judges the data")
    return m
