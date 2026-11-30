# Fine-tuning vs. retrieval: does a model trust the new document or its old memory?

Research code for **PIEAS-QA**, a study of two ways to teach a language model
facts about a university (fees, deadlines, admissions, hostel rules), using
official information from the Pakistan Institute of Engineering and Applied
Sciences (PIEAS).

> **Status (November 2026): work in progress.** This repository holds the first
> version of the pipeline: data collection, training, retrieval, inference and
> evaluation scripts. It has not been run end to end yet, and several scripts
> are being rewritten before the main experiments. There are no results yet.
> The dataset is not included (see [Data](#data)).

## The question

There are two common ways to give a model new knowledge:

- **Fine-tuning (SFT):** train the model (with LoRA) on question–answer pairs
  until it remembers the facts. Like cramming for a closed-book exam.
- **Retrieval-augmented generation (RAG):** leave the model as it is, search the
  official documents for each question, and put the top 5 passages in the
  prompt. Like an open-book exam.

We test both, and both together, in a 2×2 design on three open model families:

| | No documents | Retrieved documents |
|---|---|---|
| **Base model** | C0: zero-shot | C1: RAG only |
| **Fine-tuned** | C2: SFT only | C3: SFT + RAG |

This gives two research questions:

1. **Do SFT and RAG help each other or get in the way?** We test the
   interaction question by question, and add an oracle condition (the correct
   passage is given) to separate search failures from model failures.
2. **The stale-fact problem.** A fee changes and the documents are updated, but
   the fine-tuned model learned the old value. Which one does it believe? We
   give the model a passage with the value changed and measure whether it
   follows the document or its memory. A control separates "it trusts what it
   memorised" from "it stopped reading documents in general".

## Planned design

| Part | Choice |
|---|---|
| Models | Llama 3.1 8B Instruct, phi-4 (14.7B), Gemma 4 12B: three different families |
| Fine-tuning | LoRA (r = 16, all linear layers), 3 epochs, 3 seeds |
| Retrieval | `bge-small-en-v1.5` embeddings, top 5 passages |
| Test set | Questions written and double-checked by people, locked before any training; includes unanswerable questions |
| Scoring | An LLM judge from a model family that is not tested, checked against three human raters; exact match on numbers; abstention on unanswerable questions |
| Statistics | Paired Wilcoxon and McNemar tests with Holm correction, repeated on all three seeds |
| Pre-registration | Hypotheses and tests written down before any result is seen |

## Repository map

| Folder | What it holds |
|---|---|
| [`shared/`](shared/) | Prompts used by every condition |
| [`00_testset/`](00_testset/) | Google Apps Script that builds the form used to write test questions |
| [`01_data_collection/`](01_data_collection/) | Crawling official pages, text extraction, training-pair generation, deduplication |
| [`02_dataset/`](02_dataset/) | Dataset statistics script (the data itself is not public yet) |
| [`03_experiments/`](03_experiments/) | One folder per condition ([`c0_zero_shot`](03_experiments/c0_zero_shot/), [`c1_rag_only`](03_experiments/c1_rag_only/), [`c2_sft_only`](03_experiments/c2_sft_only/), [`c3_sft_rag`](03_experiments/c3_sft_rag/)), base-model download, ablation sweeps |
| [`04_evaluation/`](04_evaluation/) | Exact match, ROUGE, BERTScore, LLM judge, rater agreement, significance tests, hallucination rate |
| [`05_analysis/`](05_analysis/) | Error analysis, case studies, plots |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add HF_TOKEN, and a judge API key if you use one
```

Request access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face early;
approval is not instant.

## Data

The documents come from official PIEAS sources. Test questions are written by
people and, if approved, phrased with help from an anonymous, consented student
survey. No social media is scraped. The data will be released after the
institute gives permission; until then it is not in this repository.

## Licence

Code: Apache-2.0 ([`LICENSE`](LICENSE)). The dataset will have its own licence
when it is released.
