> **Design proposal.** The Python service and commands below describe a future extension. Run the [working local exercise](../README.md) with `node samples/run.mjs 1` from the repository root.

# Document QA

A document question-answering system that ingests documents and answers questions with citations.

## Features

- **Multi-format Support** - PDF, DOCX, TXT, MD, HTML, JSON
- **Semantic Search** - Vector-based retrieval with hybrid search
- **Citation Tracking** - Exact source references for every answer
- **Multi-document Reasoning** - Synthesize across documents
- **Confidence Scoring** - Reliability metrics for answers
- **Streaming Responses** - Real-time answer generation
- **Batch Processing** - Ingest large document collections
- **API Access** - REST and WebSocket endpoints

## Architecture

```
Document Ingestion          Query Processing
┌─────────────────┐        ┌─────────────────┐
│  File Upload    │        │  User Question  │
│  (API/CLI)      │        └────────┬────────┘
└────────┬────────┘                 │
         ▼                          ▼
┌─────────────────┐        ┌─────────────────┐
│  Text Extract   │        │  Query Embedding│
│  (Unstructured) │        └────────┬────────┘
└────────┬────────┘                 │
         ▼                          ▼
┌─────────────────┐        ┌─────────────────┐
│  Chunking       │        │  Vector Search  │
│  (Recursive)    │        │  (Hybrid/Re-rank)│
└────────┬────────┘        └────────┬────────┘
         ▼                          │
┌─────────────────┐                 ▼
│  Embeddings     │        ┌─────────────────┐
│  (Multi-provider)       │  Context        │
└────────┬────────┘        │  Assembly       │
         ▼                 └────────┬────────┘
┌─────────────────┐                 │
│  Vector Store   │                 ▼
│  (Chroma/Pinecone)        ┌─────────────────┐
└─────────────────┘        │  LLM Generation │
                           │  (with citations)│
                           └────────┬────────┘
                                    ▼
                           ┌─────────────────┐
                           │  Response       │
                           │  Formatting     │
                           └─────────────────┘
```

## Installation

```bash
cd samples/document_qa
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

## Usage

### CLI
```bash
# Ingest documents
python main.py ingest --path ./documents --recursive

# Ask a question
python main.py ask "What is the refund policy?"

# Interactive mode
python main.py chat
```

### Python API
```python
from document_qa import DocumentQA

qa = DocumentQA()

# Ingest
await qa.ingest_directory("./documents")

# Query
result = await qa.ask("What are the key findings in the Q3 report?")
print(result.answer)
print(result.citations)
print(result.confidence)
```

### REST API
```bash
uvicorn api.main:app --reload
```

Endpoints:
- `POST /documents` - Upload and ingest documents
- `POST /documents/batch` - Batch ingest from directory
- `GET /documents` - List ingested documents
- `DELETE /documents/{id}` - Delete document
- `POST /query` - Ask a question
- `POST /query/stream` - Stream answer
- `GET /health` - Health check

Example query:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the company vacation policy?",
    "k": 5,
    "strategy": "hybrid",
    "include_citations": true
  }'
```

Response:
```json
{
  "question": "What is the company vacation policy?",
  "answer": "According to the employee handbook, full-time employees receive 15 days of paid vacation per year...",
  "citations": [
    {
      "document_id": "doc_123",
      "document_title": "Employee Handbook 2024",
      "chunk_index": 3,
      "content": "Full-time employees receive 15 days...",
      "score": 0.92
    }
  ],
  "confidence": 0.89,
  "retrieval": {
    "strategy": "hybrid",
    "num_chunks": 5,
    "latency_ms": 245
  },
  "generation": {
    "model": "gemini-2.0-flash-exp",
    "tokens_used": {"input": 1234, "output": 156},
    "latency_ms": 890
  },
  "timestamp": "2024-01-15T10:30:00Z"
}
```

## Configuration

See `config.py`:
- `CHUNK_SIZE` / `CHUNK_OVERLAP` - Text splitting
- `TOP_K_RETRIEVAL` - Number of chunks to retrieve
- `ENABLE_HYDE` / `ENABLE_RERANKING` - Advanced retrieval
- `SIMILARITY_THRESHOLD` - Minimum relevance score
- `DEFAULT_STRATEGY` - dense/hybrid/hyde/multi_query

## Project Structure

```
document_qa/
├── main.py              # CLI entry point
├── config.py            # Configuration
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── document_qa/
│   ├── __init__.py
│   ├── ingestion.py     # Document processing
│   ├── retrieval.py     # Search strategies
│   ├── generation.py    # Answer generation
│   ├── models.py        # Data models
│   └── service.py       # Main service
├── api/
│   └── main.py          # FastAPI endpoints
└── tests/
    └── test_qa.py
```

## Supported File Types

| Format | Library | Notes |
|--------|---------|-------|
| PDF | pypdf | Text extraction |
| DOCX | python-docx | Full document |
| TXT/MD | Native | Direct reading |
| HTML | BeautifulSoup | Web pages |
| JSON | Native | Structured data |
| CSV | pandas | Tabular data |

## Advanced Features

### Hybrid Search
Combines BM25 (keyword) + Dense (semantic) retrieval:
```python
result = await qa.ask(
    "quarterly revenue",
    strategy="hybrid",  # Uses both BM25 and vector search
    k=10
)
```

### HyDE (Hypothetical Document Embeddings)
Better retrieval for short queries:
```python
result = await qa.ask(
    "RAG benefits",
    strategy="hyde",  # Generates hypothetical answer first
    k=8
)
```

### Re-ranking
Cross-encoder re-ranking for precision:
```python
result = await qa.ask(
    "specific technical detail",
    strategy="dense",
    enable_reranking=True,  # Re-ranks top 20 with cross-encoder
    k=5
)
```

### Multi-document Synthesis
Automatically combines information from multiple sources:
```python
result = await qa.ask(
    "Compare Q1 vs Q2 performance across all reports",
    k=20,  # Retrieve more for synthesis
)
```

## Evaluation

Built-in evaluation with RAGAS:
```python
from document_qa.evaluation import evaluate_qa_system

metrics = await evaluate_qa_system(
    qa_system=qa,
    test_cases=[
        {"question": "...", "ground_truth": "...", "contexts": [...]}
    ]
)
print(metrics)  # faithfulness, relevancy, precision, recall
```

## Production Deployment

```bash
# Build
docker build -t document-qa .

# Run with docker-compose
docker-compose -f docker/docker-compose.prod.yml up -d

# Scale
docker-compose up -d --scale api=3
```

## Monitoring

- `/metrics` - Prometheus metrics
- `/health` - Health checks
- Structured JSON logging
- Request tracing with correlation IDs

## Extending

Add custom retrievers in `retrieval.py`:
```python
class CustomRetriever(BaseRetriever):
    async def retrieve(self, query: str, k: int) -> List[RetrievalResult]:
        # Your custom retrieval logic
        pass
```

Add custom generators in `generation.py`:
```python
class CustomGenerator(BaseGenerator):
    async def generate(self, query: str, contexts: List[str]) -> GenerationResult:
        # Your custom generation logic
        pass
```
