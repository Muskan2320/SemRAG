def build_prompt(graph_context, global_summaries, query):
    summaries_text = "\n".join(global_summaries)

    return f"""
You will be provided some information from Ambedkar's book. you have to answer only based on that.
If you don't have enough information, say "I don't have enough information."

Use:
1. The knowledge graph to understand relationships
2. The community summaries to understand themes

Knowledge Graph (relationships):
{graph_context}

Community Summaries (themes):
{summaries_text}

Question:
{query}

Answer:
"""
def build_prompt(query, graph_context, local_chunks, global_summaries):
    local_text = "\n\n".join(local_chunks[:5])
    global_text = "\n".join(global_summaries)

    return f"""
You will be provided some information from Ambedkar's book. you have to answer only based on that.
If you don't have enough information, say "I don't have enough information."

Use:
- Local evidence for precise facts
- Global summaries for high-level themes
- Knowledge graph relations for structure

Knowledge Graph Relations:
{graph_context}

Local Retrieved Evidence:
{local_text}

Global Community Summaries:
{global_text}

Question:
{query}

Answer:
"""
