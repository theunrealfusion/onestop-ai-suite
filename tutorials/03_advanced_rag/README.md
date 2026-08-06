# Tutorial 3: Advanced RAG Techniques

Welcome to the advanced RAG techniques tutorial! This module covers state-of-the-art retrieval and generation techniques that significantly improve RAG system performance.

## Overview

In this tutorial, you'll learn:
- **HyDE (Hypothetical Document Embeddings)** - Generate hypothetical answers to improve retrieval
- **Query Expansion & Rewriting** - Transform queries for better retrieval coverage
- **Re-ranking with Cross-Encoders** - Improve relevance scoring with bi-encoders + cross-encoders
- **Hybrid Search (BM25 + Dense)** - Combine sparse and dense retrieval
- **Query Routing & Classification** - Route queries to appropriate retrieval strategies
- **Contextual Compression** - Extract only relevant portions of retrieved documents
- **Advanced Chunking Strategies** - Semantic chunking, parent-child retrieval

## Prerequisites

- Python 3.10+
- Completed Tutorial 1 (Basic LLM Calls) and Tutorial 2 (RAG Basics)
- Install required packages:

```sh
pip install chromadb faiss-cpu sentence-transformers rank-bm25 cross-encoder langchain langchain-community langchain-openai langchain-anthropic langchain-google-genai python-dotenv
```

## Files

- `advanced_rag.ipynb`: Comprehensive notebook with explanations
- `advanced_rag.py`: Equivalent Python script
- `README.md`: This file

## Key Concepts (with References)

### 1. HyDE (Hypothetical Document Embeddings)
**Paper**: "Precise Zero-Shot Dense Retrieval without Relevance Labels" (Gao et al., 2022)
**Reference**: https://arxiv.org/abs/2212.10496

Instead of embedding the query directly, HyDE:
1. Generates a hypothetical answer using an LLM
2. Embeds this hypothetical answer
3. Uses the embedding for retrieval

This bridges the "semantic gap" between queries and documents.

### 2. Query Expansion & Rewriting
**References**:
- "Query Expansion for Information Retrieval" - Classic IR technique
- "Query2Doc: Large Language Models as Query Expanders" (Wang et al., 2023) - https://arxiv.org/abs/2303.07678
- LangChain's `MultiQueryRetriever` - https://python.langchain.com/docs/how_to/multi_query_retriever/

Techniques:
- **Multi-query**: Generate multiple query variations
- **Step-back prompting**: Ask a broader question first
- **HyDE**: Generate hypothetical document (see above)

### 3. Re-ranking with Cross-Encoders
**Paper**: "Cross-Encoders for Passage Re-ranking" (Nogueira & Cho, 2019)
**Reference**: https://arxiv.org/abs/1901.04085
**Models**: `cross-encoder/ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-base`

Process:
1. Retrieve top-K candidates with bi-encoder (fast)
2. Re-rank with cross-encoder (accurate but slower)
3. Return top-N final results

### 4. Hybrid Search (BM25 + Dense)
**Reference**: "Hybrid Search: The Best of Both Worlds" - Weaviate, Pinecone docs
**LangChain**: `EnsembleRetriever` - https://python.langchain.com/docs/how_to/ensemble_retriever/

BM25 excels at exact keyword matching; dense embeddings excel at semantic similarity. Combining them captures both.

### 5. Parent-Child Retrieval (Small-to-Big)
**Reference**: "Parent Document Retriever" - LangChain
**Concept**: https://python.langchain.com/docs/how_to/parent_document_retriever/

Store small chunks for retrieval, but return larger parent chunks for context. This preserves context while enabling precise retrieval.

### 6. Contextual Compression
**Reference**: "Contextual Compression" - LangChain
**Concept**: https://python.langchain.com/docs/how_to/contextual_compression/

Extract only the relevant sentences from retrieved documents using an LLM or embedding similarity.

## How to Run

1. Add your API keys to a `.env` file (see `.env.example`)
2. Run the notebook or script:
   - Notebook: Open in Jupyter and run each cell
   - Script: `python advanced_rag.py`
3. Check outputs for comparison of different techniques

## Next Steps

- Proceed to Tutorial 4: Agentic AI Fundamentals
- Experiment with different re-ranking models
- Try combining multiple techniques for your specific use case

---

## References & Further Reading

### Foundational Papers
1. **RAG Original**: "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks" (Lewis et al., 2020) - https://arxiv.org/abs/2005.11401
2. **HyDE**: "Precise Zero-Shot Dense Retrieval without Relevance Labels" (Gao et al., 2022) - https://arxiv.org/abs/2212.10496
3. **Re-ranking**: "Cross-Encoders for Passage Re-ranking" (Nogueira & Cho, 2019) - https://arxiv.org/abs/1901.04085
4. **Query Expansion with LLMs**: "Query2Doc: Large Language Models as Query Expanders" (Wang et al., 2023) - https://arxiv.org/abs/2303.07678

### Expert Resources
- **Andrej Karpathy's "Zero to Hero"**: https://github.com/karpathy/nn-zero-to-hero
- **Karpathy's LLM Training**: https://github.com/karpathy/llm.c
- **LangChain RAG Guide**: https://python.langchain.com/docs/tutorials/rag/
- **LlamaIndex RAG Guide**: https://docs.llamaindex.ai/en/stable/examples/rag/
- **Hugging Face RAG Course**: https://huggingface.co/learn/rag-course/

### Vector Database Docs
- **ChromaDB**: https://docs.trychroma.com/
- **FAISS**: https://faiss.ai/
- **Pinecone**: https://docs.pinecone.io/
- **Weaviate**: https://weaviate.io/developers/weaviate
- **Qdrant**: https://qdrant.tech/documentation/

### Evaluation
- **RAGAS**: https://github.com/explodinggradients/ragas
- **LangSmith**: https://docs.smith.langchain.com/
- **TruLens**: https://www.trulens.org/