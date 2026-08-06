# RAG Best Practices

Comprehensive best practices for building production-ready Retrieval-Augmented Generation systems.

---

## Document Ingestion

### Chunking Strategy

**DO:**
- Use recursive character splitting with semantic boundaries
- Chunk size: 512-1024 tokens for dense retrieval, 256-512 for hybrid
- Overlap: 10-20% of chunk size
- Preserve document structure (headers, sections)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len,
)
```

**DON'T:**
- Use fixed character counts without semantic awareness
- Create chunks too small (<100 tokens) or too large (>2000 tokens)
- Ignore document hierarchy

### Metadata Enrichment

Always include:
- Document ID, title, source
- Chunk index, total chunks
- Section headers, page numbers
- Publication date, author
- Custom domain-specific fields

```python
metadata = {
    "document_id": "doc_123",
    "title": "Annual Report 2024",
    "source": "pdf",
    "chunk_index": 5,
    "total_chunks": 42,
    "section": "Financial Highlights",
    "page": 12,
    "date": "2024-01-15",
}
```

### Embedding Generation

- Batch embeddings for efficiency (100-500 at a time)
- Use appropriate task types (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY)
- Cache embeddings to avoid recomputation
- Version your embedding model

---

## Retrieval Strategies

### Choose the Right Strategy

| Query Type | Recommended Strategy |
|------------|---------------------|
| Short, keyword-heavy | Hybrid (BM25 + Dense) |
| Long, descriptive | Dense only |
| Ambiguous, multi-faceted | Multi-query + HyDE |
| Technical, precise | HyDE + Cross-encoder re-rank |
| Need full context | Parent-Child (Small-to-Big) |

### Hybrid Search Configuration

```python
from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(docs)
bm25.k = 20

dense = vectorstore.as_retriever(search_kwargs={"k": 20})

ensemble = EnsembleRetriever(
    retrievers=[bm25, dense],
    weights=[0.3, 0.7]  # Adjust based on domain
)
```

### Re-ranking

Always re-rank for production:
```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-base")

def retrieve_and_rerank(query, k=5, initial_k=20):
    docs = retriever.get_relevant_documents(query, k=initial_k)
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in ranked[:k]]
```

### Query Preprocessing

```python
def preprocess_query(query: str) -> List[str]:
    """Generate multiple query variations."""
    variations = [query]
    
    # Add HyDE hypothetical document
    hyde_prompt = f"Write a detailed answer to: {query}"
    hypothetical = llm.invoke(hyde_prompt)
    variations.append(hypothetical.content)
    
    # Add multi-query expansions
    multi_query_prompt = f"Generate 3 search queries for: {query}"
    expansions = llm.invoke(multi_query_prompt).content.split("\n")
    variations.extend([q.strip() for q in expansions if q.strip()])
    
    return variations
```

---

## Generation

### Prompt Engineering

**System Prompt Template:**
```python
SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
1. Cite sources using [Doc N] format after each claim
2. If context is insufficient, say "I don't have enough information"
3. Don't use external knowledge unless explicitly allowed
4. Be concise but complete
5. If multiple sources conflict, mention the discrepancy

Context:
{context}

Question: {question}

Answer:"""
```

### Context Management

- Limit context to top-k most relevant chunks (k=3-5 after re-ranking)
- Truncate if exceeding model context window
- Include document metadata in context
- Use structured context format

```python
def format_context(docs: List[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs):
        meta = f" (Source: {doc.metadata.get('title', 'Unknown')})"
        parts.append(f"[Doc {i+1}]{meta}\n{doc.page_content}")
    return "\n\n".join(parts)
```

### Temperature Settings

| Use Case | Temperature |
|----------|-------------|
| Factual QA | 0.0-0.2 |
| Analytical | 0.3-0.5 |
| Creative | 0.7-1.0 |

---

## Evaluation

### Automated Metrics (RAGAS)

Run on every change:
- **Faithfulness**: Answer consistent with context
- **Answer Relevancy**: Answer addresses question
- **Context Precision**: Relevant chunks ranked high
- **Context Recall**: All relevant chunks retrieved
- **Context Relevancy**: Retrieved chunks relevant to query

### Test Dataset

Maintain golden test set:
- 50-100 diverse questions
- Cover edge cases (no answer, multi-hop, ambiguous)
- Include ground truth answers
- Version control with code

### Human Evaluation

Monthly review of:
- 20 random production queries
- Edge case handling
- Citation accuracy
- User feedback analysis

---

## Production Considerations

### Latency Optimization

- Cache frequent queries (Redis)
- Pre-compute embeddings for static corpora
- Use async for parallel retrieval
- Consider smaller embedding models for speed

### Cost Management

- Track tokens per query
- Use cheaper models for simple queries
- Implement query routing
- Cache generation results

### Monitoring

Key metrics:
- P50/P95/P99 latency
- Error rate by type
- Faithfulness trend
- Cost per query
- Retrieval quality (precision/recall)

---

## Common Pitfalls

| Pitfall | Solution |
|---------|----------|
| Chunks too small | Increase chunk_size, use parent-child |
| Chunks too large | Decrease chunk_size, increase overlap |
| Irrelevant retrieval | Add re-ranking, improve chunking |
| Hallucination | Lower temperature, better prompts, citations |
| Slow retrieval | Use FAISS/annoy, cache embeddings |
| High cost | Route simple queries, cache results |
| Stale data | Implement incremental updates, TTL |

---

## Checklist for Production RAG

- [ ] Document ingestion pipeline tested
- [ ] Chunking strategy validated
- [ ] Embedding model versioned
- [ ] Retrieval strategy selected per query type
- [ ] Re-ranking implemented
- [ ] Prompt template tested with edge cases
- [ ] Citation format consistent
- [ ] Evaluation dataset created
- [ ] Automated evaluation in CI/CD
- [ ] Monitoring dashboards configured
- [ ] Alerting on quality degradation
- [ ] Cost tracking implemented
- [ ] Rollback plan documented
- [ ] Load testing completed
- [ ] Security review passed