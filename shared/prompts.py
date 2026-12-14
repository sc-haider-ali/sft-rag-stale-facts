"""The only copy of the prompts the TESTED models see.

Frozen 2026-12-05. The same system prompt is used for
training (C2/C3 adapters), C0-C3 and the probe; only rule 2 changes with and without
context. The context label is a neutral "Context:". Every run saves prompt_hash(), so a
changed prompt cannot slip into a result unnoticed.

The prompt that writes the training cards is in 01_data_collection/synthesize.py; the judge
prompts are in 04_evaluation/judge/.
"""
from __future__ import annotations

import hashlib

IDK = "I don't know."    # the one refusal phrase; abstention.py matches it exactly

_SYSTEM = """You answer questions about PIEAS (Pakistan Institute of Engineering and Applied Sciences).
Rules:
1. Answer only questions about PIEAS.
2. {rule2}
3. Never give personal information about any individual.
4. Do not predict future fees, merit or admission chances.
5. Answer briefly and directly. Copy numbers exactly."""

RULE2_WITH_CONTEXT = f'Use the context below. If the answer is not in the context, reply exactly: "{IDK}"'
RULE2_NO_CONTEXT = f'If you do not know the answer, reply exactly: "{IDK}"'

SYSTEM_PROMPT_WITH_CONTEXT = _SYSTEM.format(rule2=RULE2_WITH_CONTEXT)
SYSTEM_PROMPT_NO_CONTEXT = _SYSTEM.format(rule2=RULE2_NO_CONTEXT)

# Second domain (SQuAD 2.0): the same rule 2 and the same brevity rule, without the campus rules.
_SYSTEM_SQUAD = """You answer questions about a collection of encyclopedia articles.
Rules:
1. Answer only questions about these articles.
2. {rule2}
3. Answer briefly and directly. Copy numbers exactly."""


def use_domain(name: str) -> None:
    """Switch the system prompts for this process. The default is the campus domain."""
    global SYSTEM_PROMPT_WITH_CONTEXT, SYSTEM_PROMPT_NO_CONTEXT
    template = {"campus": _SYSTEM, "squad": _SYSTEM_SQUAD}[name]
    SYSTEM_PROMPT_WITH_CONTEXT = template.format(rule2=RULE2_WITH_CONTEXT)
    SYSTEM_PROMPT_NO_CONTEXT = template.format(rule2=RULE2_NO_CONTEXT)


def user_message(question: str, chunks: list[str] | None = None) -> str:
    if not chunks:
        return f"Question: {question}"
    context = "\n".join(f"[{i}] {c}" for i, c in enumerate(chunks, 1))
    return f"Context:\n{context}\n\nQuestion: {question}"


def messages(question: str, chunks: list[str] | None = None, answer: str | None = None) -> list[dict]:
    """Chat messages for one question. With `answer`, the assistant turn is added (training)."""
    system = SYSTEM_PROMPT_WITH_CONTEXT if chunks else SYSTEM_PROMPT_NO_CONTEXT
    out = [{"role": "system", "content": system},
           {"role": "user", "content": user_message(question, chunks)}]
    if answer is not None:
        out.append({"role": "assistant", "content": answer})
    return out


def prompt_hash() -> str:
    """SHA-256 over both system prompts and the user template (first 16 hex digits)."""
    probe = user_message("Q", ["C1", "C2"]) + "\n---\n" + user_message("Q")
    blob = "\n=====\n".join([SYSTEM_PROMPT_WITH_CONTEXT, SYSTEM_PROMPT_NO_CONTEXT, probe])
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
