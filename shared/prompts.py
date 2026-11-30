"""
Shared prompts for PIEAS LLM Domain Adaptation Experiments.
Centralizing prompt definitions prevents system prompt drift across experimental conditions.
"""

SYSTEM_PROMPT = (
    "You are a strict academic assistant for PIEAS university. "
    "Answer the user prompt factually using only precise verified institutional data. "
    "Do not hallucinate or extrapolate details."
)

def format_rag_prompt(user_question: str, context_chunks: list[str]) -> str:
    """
    Formats the context-injected user prompt for RAG conditions (C1, C3).
    """
    context_str = "\n\n".join(
        [f"[Document Chunk {i+1}]:\n{chunk}" for i, chunk in enumerate(context_chunks)]
    )
    return (
        f"Verified Institutional Context:\n"
        f"{context_str}\n\n"
        f"Question: {user_question}\n\n"
        f"Answer:"
    )

def format_direct_prompt(user_question: str) -> str:
    """
    Formats the un-augmented user prompt for non-RAG conditions (C0, C2).
    """
    return f"Question: {user_question}\n\nAnswer:"
