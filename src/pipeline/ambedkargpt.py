from pathlib import Path
import faiss

# -------- Graph --------
from src.graph.entity_extractor import extract_entities
from src.graph.relation_extractor import extract_relations
from src.graph.graph_builder import build_knowledge_graph
from src.graph.community_detector import detect_communities
from src.graph.graph_context import kg_to_context
from src.graph.summarizer import summarize_community

# -------- Retrieval --------
from src.retrieval.vector_store import VectorIndex
from src.retrieval.local_search import local_graph_rag_search
from src.retrieval.global_search import global_graph_rag_search

# -------- LLM --------
from src.llm.answer_generator import generate_answer

# -------- Data --------
from src.data.pdf_loader import load_pdf_text
from src.chunking.semantic_chunker import semantic_chunking


# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data" / "processed"
INDEX_PATH = DATA_DIR / "faiss.index"


def main():
    # ---------- Load & chunk PDF ----------
    print("Loading PDF and performing semantic chunking...")
    paragraphs = load_pdf_text(BASE_DIR / "data" / "Ambedkar_works.pdf")
    chunks = semantic_chunking(paragraphs)

    # ---------- Load FAISS index ----------
    faiss_index = faiss.read_index(str(INDEX_PATH))
    vector_index = VectorIndex(faiss_index.d)
    vector_index.index = faiss_index
    vector_index.texts = chunks

    print("FAISS index and chunks ready.")

    # ---------- Query ----------
    query = "What does Ambedkar talk about in his book?"
    print(f"\nQuery:\n{query}")

    # ---------- Local Graph RAG Search (Equation 4) ----------
    retrieved = local_graph_rag_search(
        query=query,
        vector_store=vector_index,
        graph=None,
        top_k=20
    )

    print("\nTop-K Retrieved Chunks:\n")
    for i, (chunk, score) in enumerate(retrieved, 1):
        print(f"--- Result {i} | score={score:.4f} ---")
        print(chunk[:400])
        print()

    # ---------- Build Knowledge Graph ----------
    retrieved_chunks = [chunk for chunk, _ in retrieved]

    entities = extract_entities(retrieved_chunks)
    relations = extract_relations(retrieved_chunks, entities)
    kg = build_knowledge_graph(entities, relations)

    print("\nKnowledge Graph Summary:")
    print("Entities:", entities)
    print("Relations:", len(relations))

    # ---------- Community Detection ----------
    communities = detect_communities(kg)
    print("\nCommunity assignments:")
    for entity, cid in communities.items():
        print(f"{entity} → Community {cid}")

    # ---------- Graph-aware Context ----------
    graph_context = kg_to_context(kg)
    print("\nGraph-aware context passed to LLM:\n")
    print(graph_context)

    # ---------- Global Graph RAG (Equation 5) ----------
    community_chunks = global_graph_rag_search(
        kg=kg,
        communities=communities,
        chunks=retrieved_chunks
    )

    global_evidence = []
    for cid, chs in community_chunks.items():
        summary = summarize_community(chs)
        print(f"\nCommunity {cid} Summary:\n{summary}\n")
        evidence = " ".join(chs[:2])
        global_evidence.append(f"{summary}\nEvidence: {evidence}")

    # ---------- LLM Answer ----------
    answer = generate_answer(
        query=query,
        graph_context=graph_context,
        local_chunks=[c for c, _ in retrieved],
        global_summaries=global_evidence
    )

    print("\nFinal Answer:\n")
    print(answer)


if __name__ == "__main__":
    main()
