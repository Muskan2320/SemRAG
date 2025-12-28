def global_graph_rag_search(kg, communities, chunks):
    """
    Global Graph RAG (Equation 5 - simplified)
    """
    community_chunks = {}

    for entity, community_id in communities.items():
        community_chunks.setdefault(community_id, [])

        for chunk in chunks:
            if entity in chunk:
                community_chunks[community_id].append(chunk)

    return community_chunks
