from sentence_transformers import SentenceTransformer

class SentenceEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts):
        """
        Converts sentences or chunks into fixed-size embeddings.
        """
        return self.model.encode(texts)
