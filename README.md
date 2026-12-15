# Fine-tuning vs. retrieval: what does a model lose when you teach it your facts?

Code for a study of two ways to give a language model the facts of one organisation, here a
university (PIEAS): **fine-tuning (LoRA)** and **retrieval-augmented generation (RAG)**,
alone and together.

> **Status (December 2026):** the experiments are finished and the paper is in preparation. It will
> be linked here once it is published. The data is not public yet (see [Data](#data)).

## Questions

1. **Accuracy.** Does fine-tuning beat RAG, or add to it?
2. **Abstention.** Does a fine-tuned model still say "I don't know" when there is no answer?
3. **Stale facts.** When a fee or date changes, does the model follow the new document or its old memory?

## Design

| | No documents | Top 5 passages |
|---|---|---|
| **Base model** | C0 | C1: RAG |
| **Fine-tuned** | C2: FT | C3: FT + RAG |

| Part | Choice |
|---|---|
| Models | Llama-3.1-8B-Instruct, phi-4 (14B), Gemma-4-12B-it |
| Fine-tuning | LoRA (r = 16, alpha = 32), 5,567 training cards, 3 epochs, 3 seeds; 1 and 10 epochs with one seed |
| Training cards | *Short*: the answer only. *Answer + evidence*: the answer plus the quoted source line. *Negative*: 1,856 unanswerable questions answered "I don't know", added to the short cards |
| Second dataset | SQuAD 2.0 (dev set): the same number of cards, 300 answerable and 300 unanswerable test questions |
| Retrieval | `bge-small-en-v1.5`, 1,079 chunks from 374 documents, top 5 (top 10 as a check) |
| Test set | 318 questions: 183 answerable, 126 with no answer on the site, 9 inappropriate or private |
| Scoring | Two local LLM judges (gpt-oss-20b, Granite 4.0 H Small), mean score 0-100; 80 verdicts checked blind by a person |
| Statistics | Paired bootstrap over questions, 95% intervals; Holm correction over 42 comparisons |
| Stale facts | 141 changed facts: the new document alone, and the old and new documents side by side |

## Main results

Mean of the two judges, 0-100. Short cards: 3 seeds. Answer + evidence cards: 3 seeds for Llama and Gemma,
**1 seed** for phi-4.

| | Llama | phi-4 | Gemma |
|---|---|---|---|
| *Answerable questions* | | | |
| RAG | 37.2 | 41.7 | 33.2 |
| FT + RAG, short cards | 38.3 | 38.5 | 37.2 |
| FT + RAG, answer + evidence cards | **45.4** | 41.5 | **46.3** |
| *Correctly saying "I don't know"* | | | |
| RAG | **69.4** | **74.0** | **85.1** |
| FT + RAG, short cards | 13.7 | 12.3 | 14.9 |
| FT + RAG, answer + evidence cards | 9.7 | 9.7 | 14.9 |

- Fine-tuning without RAG never significantly beat RAG.
- With RAG, answer + evidence cards helped Llama and Gemma, but not phi-4.
- Trained only on answered questions, every fine-tuned model stopped saying "I don't know", with both card types.
- The two judges differ in strictness; the human check agreed more often with the stricter one (gpt-oss).

### Can refusal be taught?

In these runs a quarter of the training questions are unanswerable and answered "I don't know" (*negative cards*, added to the
short cards). Campus: mean of the two judges, 3 seeds (Gemma 2, because one run diverged). SQuAD 2.0: share of
unanswerable questions refused, and share of answerable questions whose answer contains a gold answer, 1 seed.

| | Campus: refusal | Campus: answerable | SQuAD: refused | SQuAD: correct |
|---|---|---|---|---|
| Llama, RAG | 69.4 | 37.2 | 54% | 80% |
| Llama, FT + RAG, short | 13.7 | 38.3 | 0% | 77% |
| Llama, FT + RAG, negative | 73.2 | 26.8 | 49% | 75% |
| phi-4, RAG | 74.0 | 41.7 | 66% | 79% |
| phi-4, FT + RAG, short | 12.3 | 38.5 | 0% | 83% |
| phi-4, FT + RAG, negative | 79.7 | 22.8 | 71% | 79% |
| Gemma, RAG | 85.1 | 33.2 | 58% | 84% |
| Gemma, FT + RAG, short | 14.9 | 37.2 | 0% | 81% |
| Gemma, FT + RAG, negative | 90.7 | 20.8 | 65%* | 48%* |

\* Seed 2, after seed 1 diverged. Training was unstable: short cards with the same seed give 0% and 52%, so this row
says nothing about accuracy.

- Refusal comes back to the level of RAG. On the campus data it costs 11 to 16 points on answerable questions; on
  SQuAD 2.0 the cost is small for Llama and phi-4.
- Up to 4 of 24 sampled negative cards are in fact answered on the website, which may make the campus cost look larger.

### Checks added after review

| Check | Result |
|---|---|
| Quoted source line removed before judging | Much of the evidence-card gain is credit for the quote: Llama keeps +3.1 and Gemma +5.2 over RAG, not significant on the mean of the two judges |
| Without the 103 files from the disallowed folder (new index; short and evidence models trained again) | Every significant difference from RAG keeps its sign; evidence cards still beat RAG for Llama (+7.4) and Gemma (+9.7) |
| Training with five retrieved passages per card (Llama, 1 seed; for 25% of cards no passage holds the answer) | Refusal returns (94.6 vs 69.4 for RAG), but answerable score falls to 15.3: it says "I don't know" to 74% of answerable questions |

All training runs together took 57.6 GPU hours (measured). Scripts: the `review_*` files and `run_review.sh`.

## Repository map

| Folder | What it holds |
|---|---|
| [`shared/`](shared/) | Prompts, model settings and paths used everywhere |
| [`00_testset/`](00_testset/) | The form used to collect test questions |
| [`01_data_collection/`](01_data_collection/) | Crawl, text and table extraction, cleaning, training cards (short, answer + evidence, "I don't know") |
| [`03_experiments/`](03_experiments/) | Search index, LoRA training, test runs, stale-fact tests, GPU queues |
| [`04_evaluation/`](04_evaluation/) | Test-set builders, train/test leak audit, judges, retrieval-miss analysis |
| [`05_analysis/`](05_analysis/) | Scores, bootstrap tests and figures from the result files |

Each script explains its inputs, outputs and command at the top. The order is:

1. **Data:** `crawl.py`, `extract.py`, `read_tables.py`, `clean.py`
2. **Search index:** `build_index.py`
3. **Training cards:** `synthesize.py`, `verify.py`, `dedup_split.py`, then `make_long_cards.py`, `make_idk_cards.py` and `make_negative_cards.py`
4. **Test set:** `build_web_set.py`, `build_test_jsonl.py`, `leak_audit.py`
5. **Training and tests:** the queues listed in [`03_experiments/README.md`](03_experiments/README.md), then
   `run_negatives.sh` (negative cards and `squad_experiment.py`) and `run_squad_retry.sh`
6. **Scores:** `judge3.py`, `score_human_check.py`, `paper_numbers.py`, `negative_cards.py`, `multiple_comparisons.py`, `make_figures.py`
7. **Checks after review:** `run_review.sh` (queue), `judge_review.py`, then `review_judged.py`, `review_tables.py` and the other `05_analysis/review_*.py` scripts

`04_evaluation/judge/run_judge.py` is an earlier 1-5 judge. Its scores are not reported, but
`judge3.py` shares code with it.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add HF_TOKEN (Llama 3.1 needs approved access)
```

Everything ran on one 48 GB GPU.

## Data

- **Documents:** public pages and PDFs of the university website, crawled slowly. robots.txt was
  followed with one exception: 103 notice PDFs in a disallowed folder, used with the project
  supervisor's approval (see `ROBOTS_OVERRIDES` in `01_data_collection/config.py`).
- **Test set A (101):** questions written by people for this study.
- **Test set B (217):** questions people asked publicly on online forums, found through web search.
  Used only for testing, never for training. Posts, links and usernames are not released.
- Reference answers were drafted with an AI model and checked by hand.

The data will be released only with the institution's permission, so the scripts cannot be run end
to end from this repository alone.

## Licence

Code: Apache-2.0 ([`LICENSE`](LICENSE)).
