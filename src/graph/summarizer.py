from src.llm.llm_client import call_llm

def summarize_community(chunks, max_chunks=3):
    """
    Semantic community summarization (SemRAG-style).
    """
    selected = chunks[:max_chunks]

    context = "\n".join(f"- {c}" for c in selected)

    prompt = f"""
Summarize the main idea discussed in the following passages.
Be concise (1–2 sentences).
Do NOT add new information.

Passages:
{context}

Summary:
"""

    return call_llm(prompt)
