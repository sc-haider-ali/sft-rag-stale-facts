#!/usr/bin/env python3
"""
judge_prompt.py
Defines the judge system prompt (also mirrored in judge_prompt_template.txt
for citing in the paper's methodology section / hosting on GitHub per the
blueprint's page-budget note). Scores Faithfulness, Completeness, and
Fluency 1-5 SEPARATELY, returned as JSON — same schema as the human rubric
in MASTER_PLAN.md handout H3, so Tier 2 and
Tier 3 scores are directly comparable.
"""
from pydantic import BaseModel

JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator scoring an AI assistant's answer about PIEAS university.

You will be given a QUESTION, a REFERENCE ANSWER (ground truth, human-written), and a CANDIDATE ANSWER (produced by the system being evaluated).

Score the CANDIDATE ANSWER on three dimensions, each on a 1-5 integer scale, independently:

1. Faithfulness: Is every claim in the candidate answer actually supported by the reference answer? A confident but unsupported or contradicted claim scores low, even if it sounds plausible.
2. Completeness: Does the candidate answer address everything the question asked, to the extent the reference answer does?
3. Fluency: Is the candidate answer natural, well-formed English, independent of whether it's correct?

Do not let a high score on one dimension influence another — a fluent but wrong answer can be Fluency 5, Faithfulness 1.

Return ONLY a JSON object with integer fields: faithfulness, completeness, fluency. No other text."""


class JudgeScore(BaseModel):
    faithfulness: int
    completeness: int
    fluency: int
