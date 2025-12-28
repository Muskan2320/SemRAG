from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize
from src.retrieval.embeddings import SentenceEmbedder


def semantic_chunking(
    paragraphs,
    similarity_threshold=0.75
):
    """
    Apply semantic chunking over paragraph-level inputs.
    Each paragraph is first split into sentences, then grouped
    using cosine similarity of embeddings.
    """
    embedder = SentenceEmbedder()

    all_chunks = []

    for para in paragraphs:
        sentences = sent_tokenize(para)

        # Skip very short paragraphs
        if len(sentences) < 2:
            all_chunks.append(para)
            continue

        embeddings = embedder.embed(sentences)

        current_chunk = [sentences[0]]

        for i in range(1, len(sentences)):
            similarity = cosine_similarity(
                [embeddings[i - 1]],
                [embeddings[i]]
            )[0][0]

            if similarity >= similarity_threshold:
                current_chunk.append(sentences[i])
            else:
                all_chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]

        all_chunks.append(" ".join(current_chunk))

    return all_chunks
