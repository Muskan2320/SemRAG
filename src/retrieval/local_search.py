from src.retrieval.ranker import rerank_chunks
from src.retrieval.embeddings import SentenceEmbedder

def local_graph_rag_search(query, vector_store, graph=None, top_k=20):
    """
    Equation 4 – Local Graph RAG (MVP version)
    """
    embedder = SentenceEmbedder()

    # 1. Embed query
    query_emb = embedder.embed([query])[0]

    # 2. Vector similarity search
    retrieved = vector_store.search(query_emb, top_k=top_k)

    chunks = [c for c, _ in retrieved]
    chunk_embeddings = embedder.embed(chunks)

    # Re-ranking (precision)
    reranked = rerank_chunks(
        query_embedding=query_emb,
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        top_k=5
    )

    return reranked

