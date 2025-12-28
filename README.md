# SemRAG: Domain-Specific Retrieval Augmented Generation  
### AmbedkarGPT – Semantic RAG with Knowledge Graphs

This project implements a **SemRAG-style pipeline** inspired by the research paper *“SemRAG: Semantic Retrieval-Augmented Generation with Knowledge Graphs”*.  
It demonstrates how semantic chunking, knowledge graphs, local & global retrieval, and LLM-based summarization can be combined to answer questions from **Dr. B. R. Ambedkar’s writings**.

The system is designed to **run locally**

---

## 📌 Key Features

- Semantic Chunking (Algorithm 1 – SemRAG)
- FAISS Vector Store for local retrieval
- Knowledge Graph Construction (entities + relations)
- Community Detection (global thematic clusters)
- Local Search (Equation 4)
- Global Search (Equation 5)
- LLM-based Community Summarization
- Local LLM integration via Ollama (Mistral / LLaMA)
- Fully offline & reproducible

---

## 📂 Project Structure

```
SemRAG/
├── setup.py
├── README.md
├── src/
│   ├── data/pdf_loader.py
│   ├── chunking/semantic_chunker.py
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── local_search.py
│   │   ├── global_search.py
│   │   └── ranker.py
│   ├── graph/
│   │   ├── entity_extractor.py
│   │   ├── relation_extractor.py
│   │   ├── graph_builder.py
│   │   ├── community_detector.py
│   │   ├── summarizer.py
│   │   └── graph_context.py
│   ├── llm/
│   │   ├── llm_client.py
│   │   └── answer_generator.py
│   └── pipeline/ambedkargpt.py
├── data/
│   ├── Ambedkar_works.pdf
│   └── processed/
│       ├── chunks.json
│       ├── faiss.index
│       └── knowledge_graph.pkl
```

---

## ⚙️ Requirements

- Python 3.9+
- Ollama (local LLM runner)
- 8GB RAM recommended

### Install Ollama
https://ollama.com/

Pull a model:
```
ollama pull mistral
# or
ollama pull llama3
```

---

## 📦 Python Dependencies

```
pip install faiss-cpu sentence-transformers scikit-learn networkx pdfplumber spacy tiktoken
python -m spacy download en_core_web_sm
```

---

## 🚀 One-Time Setup (Run Once)

From the project root:

```
python setup.py
```

This generates:
- chunks.json
- faiss.index
- knowledge_graph.pkl

---

## ▶️ Run the System

```
python -m src.pipeline.ambedkargpt
```

Edit the query inside `ambedkargpt.py`.

---

## 🔍 Retrieval Strategy

**Local Search (Eq. 4)**  
Precise chunk retrieval using embeddings + re-ranking.

**Global Search (Eq. 5)**  
Community-level reasoning using knowledge graph + LLM summaries.

---

## 📚 Reference

SemRAG: Semantic Retrieval-Augmented Generation with Knowledge Graphs

---
