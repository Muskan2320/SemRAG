from src.llm.llm_client import call_llm
from src.llm.prompt_templates import build_prompt

def generate_answer(
    query,
    graph_context,
    local_chunks,
    global_summaries
):
    prompt = build_prompt(
        query=query,
        graph_context=graph_context,
        local_chunks=local_chunks,
        global_summaries=global_summaries
    )
    return call_llm(prompt)
