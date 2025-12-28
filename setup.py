from pathlib import Path
import json
import pickle
import faiss

from src.data.pdf_loader import load_pdf_text
from src.chunking.semantic_chunker import semantic_chunking
from src.retrieval.embeddings import SentenceEmbedder
from src.retrieval.vector_store import VectorIndex
from src.graph.entity_extractor import extract_entities
from src.graph.relation_extractor import extract_relations
from src.graph.graph_builder import build_knowledge_graph

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = DATA_DIR / "processed"
OUT_DIR.mkdir(exist_ok=True)

PDF_PATH = DATA_DIR / "Ambedkar_works.pdf"


def main():
    print("Running one-time SemRAG setup...") 

    # 1. Load PDF
    print("Loading PDF...") 
    paragraphs = load_pdf_text(PDF_PATH)

    # 2. Semantic chunking
    print("Semantic chunking...") 
    chunks = semantic_chunking(paragraphs)

    # Save chunks
    with open(OUT_DIR / "chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    # 3. Build FAISS index
    print("Building FAISS index...") 
    embedder = SentenceEmbedder()
    embeddings = embedder.embed(chunks)

    vector_index = VectorIndex(embeddings.shape[1])
    vector_index.add(embeddings, chunks)

    faiss.write_index(vector_index.index, str(OUT_DIR / "faiss.index"))

    # 4. Build Knowledge Graph
    print("Building Knowledge Graph...") 
    entities = extract_entities(chunks)
    relations = extract_relations(chunks, entities)
    kg = build_knowledge_graph(entities, relations)

    with open(OUT_DIR / "knowledge_graph.pkl", "wb") as f:
        pickle.dump(kg, f)

    print("Setup complete. Artifacts created in data/processed/") 


if __name__ == "__main__":
    main()
