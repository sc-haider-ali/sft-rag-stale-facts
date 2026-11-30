# PIEAS-QA

Do fine-tuning (SFT) and retrieval (RAG) help each other or get in the way? And
when a fee changes, does a fine-tuned model believe the updated document or its
own memory? A study on official PIEAS information across three open model
families. Target: EACL 2027 Student Research Workshop (deadline Dec 15, 2026 AoE).

**Everything is in [`MASTER_PLAN.md`](MASTER_PLAN.md):** the design, the rules,
the 16 modules (M0–M15) with their checks and tick boxes, the calendar, the paper
outline, and the handouts for writers, raters and the survey.

**Status (2026-11-14):** nothing has been run yet. The code is scaffolding with
known bugs, listed in `MASTER_PLAN.md` section 19.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add HF_TOKEN, and a judge API key if you use one
```

Request access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face early;
approval is not instant.

## Repository map

| Folder | What it holds |
|---|---|
| `shared/` | Prompts, model registry, file formats, paths (one copy of each) |
| `00_testset/` | The locked test set (created in M5) |
| `01_data_collection/` | Crawl, extract, clean, synthesise, verify, dedup, leak audit |
| `02_dataset/` | Raw and cleaned text (gitignored), train/val, stats |
| `03_experiments/` | Training, inference, retrieval, probe, run outputs |
| `04_evaluation/` | Judge, exact match, recall, abstention, statistics, human eval |
| `05_analysis/` | Error types and figures |
| `06_paper/` | LaTeX draft, submitted versions, reviews |
| `docs/archive/` | Old docs backup and out-of-scope code |

## Licence

Code: Apache-2.0 (`LICENSE`). The dataset and any released adapters have their own
licences; see `MASTER_PLAN.md` handout H9.
