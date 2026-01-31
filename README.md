# Agentic Multi-Source RAG Orchestrator

A production-grade Retrieval-Augmented Generation (RAG) system that intelligently routes queries across multiple data sources (PDFs, web pages, SQL databases) using hybrid search, query routing, and re-ranking.

## 🏗️ Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    Query Input                                │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │   Query Router       │  ← LLM-based source selection
            │  (Intelligent Agent) │
            └──────────┬───────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
    ┌───────┐      ┌───────┐      ┌───────┐
    │ PDFs  │      │  Web  │      │  SQL  │
    └───┬───┘      └───┬───┘      └───┬───┘
        │              │              │
        └──────────────┼──────────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │  Hybrid Retriever    │  ← Vector + BM25
            └──────────┬───────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │   Cross-Encoder       │  ← Re-ranking
            │     Re-ranker         │
            └──────────┬───────────┘
                       │
                       ▼
            ┌──────────────────────┐
            │  Streaming Generator  │  ← LLM with citations
            └──────────────────────┘
                       │
                       ▼
                  Response
```

## 🚀 Why This System is Advanced

### 1. **Intelligent Query Routing**
- LLM-powered agent decides which data sources to query based on query semantics
- Reduces unnecessary computation and improves latency
- Handles ambiguous queries with confidence scoring

### 2. **Hybrid Search Architecture**
- Combines dense vector embeddings (semantic) with sparse BM25 (keyword)
- Weighted fusion of both retrieval methods
- Proven to outperform single-method retrieval

### 3. **Multi-Stage Re-ranking**
- Cross-encoder model for precise relevance scoring
- Re-ranks initial retrieval results for improved precision
- Configurable top-k selection

### 4. **Multi-Source Ingestion**
- Unified ingestion pipeline for PDFs, web pages, and SQL databases
- Intelligent chunking with metadata preservation
- Source-aware retrieval and citation

### 5. **Production Features**
- Streaming responses for real-time UX
- Source citations for transparency
- Evaluation pipeline using RAGAS metrics
- Modular, extensible architecture

## 🛠️ Tech Stack

- **Framework**: FastAPI (async, production-ready)
- **LLM**: OpenAI GPT-4 (configurable)
- **Embeddings**: OpenAI text-embedding-ada-002
- **Vector Store**: FAISS (efficient similarity search)
- **Keyword Search**: BM25 (rank-bm25)
- **Re-ranking**: Sentence Transformers Cross-Encoder
- **Evaluation**: RAGAS (faithfulness, relevancy, precision, recall)
- **Document Processing**: PyPDF, BeautifulSoup
- **Database**: SQLAlchemy (PostgreSQL support)

## ⚡ Quick Setup (Under 2 Minutes)

### 1. Clone and Install

```bash
git clone <repo-url>
cd agentic-rag-orchestrator
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run the API

```bash
python -m api.main
# Or with uvicorn:
uvicorn api.main:app --reload
```

### 4. Test the System

```bash
# Ingest a PDF
curl -X POST "http://localhost:8000/ingest/pdf" \
  -H "Content-Type: application/json" \
  -d '{"pdf_path": "data/sample.pdf"}'

# Query the system
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main topics?", "k": 5}'
```

## 📊 Example Queries

### Query Routing Examples

```python
# PDF-focused query
query = "What are the key findings in the research paper?"
# Routes to: ["pdf"]

# Web-focused query  
query = "Latest news about AI developments"
# Routes to: ["web"]

# SQL-focused query
query = "Show me customer orders from last month"
# Routes to: ["sql"]

# Multi-source query
query = "What does the documentation say about API authentication?"
# Routes to: ["pdf", "web"]
```

### API Usage

```python
import requests

# Ingest documents
requests.post("http://localhost:8000/ingest/pdf", json={
    "pdf_path": "data/document.pdf"
})

requests.post("http://localhost:8000/ingest/web", json={
    "url": "https://example.com/article"
})

# Query with streaming
response = requests.post(
    "http://localhost:8000/query",
    json={"query": "Explain the main concepts", "k": 5},
    stream=True
)

for line in response.iter_lines():
    if line:
        print(line.decode())
```

## 🔬 Evaluation Pipeline

The system includes a RAGAS-based evaluation pipeline:

```python
from src.evaluation.rag_evaluator import RAGEvaluator

evaluator = RAGEvaluator()
scores = evaluator.evaluate(
    questions=["What is X?", "How does Y work?"],
    ground_truths=["Answer 1", "Answer 2"],
    answers=["Generated answer 1", "Generated answer 2"],
    contexts=[["Context 1", "Context 2"], ["Context 3", "Context 4"]]
)

# Returns: faithfulness, answer_relevancy, context_precision, context_recall
```

## 📁 Project Structure

```
agentic-rag-orchestrator/
├── src/
│   ├── ingestion/          # PDF, Web, SQL ingesters
│   ├── retrieval/          # Vector store, BM25, hybrid retriever
│   ├── routing/            # Query router agent
│   ├── reranking/          # Cross-encoder re-ranker
│   ├── generation/         # Streaming response generator
│   ├── evaluation/         # RAGAS evaluation
│   ├── orchestrator.py     # Main pipeline orchestrator
│   └── config.py           # Configuration management
├── api/
│   └── main.py             # FastAPI application
├── requirements.txt
├── .env.example
└── README.md
```

## 🎯 Key Design Decisions

1. **Modular Architecture**: Each component (ingestion, retrieval, routing, generation) is independently testable and replaceable
2. **Type Safety**: Full type hints throughout for maintainability
3. **Async/Await**: Non-blocking I/O for better performance
4. **Error Handling**: Comprehensive logging and graceful error handling
5. **Extensibility**: Easy to add new data sources or retrieval methods

## 🔮 Future Improvements

- [ ] Separate vector indexes per source type for better routing
- [ ] Implement query expansion and reformulation
- [ ] Add Redis caching layer for frequent queries
- [ ] Support for more embedding models (local and cloud)
- [ ] Graph-based retrieval for complex queries
- [ ] Multi-query retrieval (generate multiple queries from one)
- [ ] Fine-tuned re-ranker on domain-specific data
- [ ] Real-time index updates without full rebuild
- [ ] Distributed vector store (Weaviate, Pinecone integration)
- [ ] Advanced evaluation metrics and A/B testing framework

## 📝 License

MIT License - feel free to use this for your portfolio or production systems.

## 🤝 Contributing

This is a portfolio project demonstrating advanced RAG engineering. Contributions welcome!

---

**Built with ❤️ to demonstrate production-grade RAG architecture**

