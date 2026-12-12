# Experiments

| Script | What it does |
|---|---|
| `c1_rag_only/build_index.py` | Builds the search index (FAISS, `bge-small-en-v1.5`) |
| `c1_rag_only/retriever.py` | Returns the top passages for a question |
| `train_lora.py` | Trains one LoRA adapter (`--model`, `--seed`, `--epochs`, `--train`, `--tag`) |
| `run_test.py` | Answers the test questions in C0-C3 |
| `stale_probe.py` | Stale-fact tests: one changed document, or the old and new documents together |

The `run_*.sh` files are the GPU queues exactly as they were run, in this order. All are resumable:
a finished step is skipped.

| Queue | Runs | Run tag |
|---|---|---|
| `run_all_tests.sh` | C0-C3, three models, seed 1 | `main` |
| `run_after_tests.sh` | Stale-fact test for the seed-1 adapters | `main` |
| `run_extras.sh` | Seeds 2 and 3; Llama with 1 and 10 epochs; Llama with "I don't know" cards | `v2_*`, `idk_*` |
| `run_long.sh` | Llama with answer + evidence cards, seed 1 | `long_e3_s1` |
| `run_top10.sh` | 10 passages instead of 5 | `top10` |
| `run_idk_others.sh` | "I don't know" cards for the other models: **skipped**, the rule fixed in advance was not met | - |
| `run_two_docs.sh` | Old and new documents side by side | `probe2` |
| `run_judge3.sh` | Both judges over every run | - |
| `run_epochs_others.sh` | phi-4 and Gemma with 1 and 10 epochs | `v2_e1_*`, `v2_e10_*` |
| `run_long_others.sh` | Rule for extending answer + evidence cards; the outcome is explained in the file | - |
| `run_overnight_long.sh` | Answer + evidence cards: phi-4 and Gemma (seed 1), Llama (seeds 2 and 3) | `long_e3_*` |

`queue_lib.sh` holds the shared steps.
