import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def rerank_chunks(query_embedding, chunks, chunk_embeddings, top_k=5):
    """
    Re-rank retrieved chunks using cosine similarity.
    """
    scores = cosine_similarity(
        [query_embedding],
        chunk_embeddings
    )[0]

    ranked = sorted(
        zip(chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked[:top_k]
