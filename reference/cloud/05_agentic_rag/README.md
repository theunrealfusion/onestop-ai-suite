# Tutorial 5: Agentic RAG (Agents with Retrieval)

Welcome to the Agentic RAG tutorial! This module combines the power of AI agents with Retrieval-Augmented Generation to create systems that can actively search, reason, and synthesize information.

## Overview

In this tutorial, you'll learn:
- **Agentic RAG Architecture** - Agents that actively retrieve and reason
- **Adaptive Retrieval** - Agent decides when and how to retrieve
- **Multi-hop Retrieval** - Chain multiple retrieval steps for complex queries
- **Self-Correction** - Agent evaluates and improves its own retrieval
- **Tool-augmented RAG** - Combine retrieval with other tools (calculator, code, search)
- **LangGraph Implementation** - Production-ready agentic RAG workflows

## Prerequisites

- Python 3.10+
- Completed Tutorials 1-4
- Install required packages:

```sh
pip install langgraph langchain langchain-openai langchain-anthropic langchain-google-genai langchain-community chromadb sentence-transformers rank-bm25 cross-encoder python-dotenv
```

## Files

- `agentic_rag.ipynb`: Comprehensive notebook with explanations
- `agentic_rag.py`: Equivalent Python script
- `README.md`: This file

## Key Concepts (with References)

### 1. What is Agentic RAG?
**Definition**: Agentic RAG extends traditional RAG by giving the LLM agency to:
- **Decide when to retrieve** - Not every query needs retrieval
- **Choose retrieval strategy** - Dense, sparse, hybrid, HyDE, etc.
- **Iterate and refine** - Multiple retrieval rounds based on findings
- **Combine with tools** - Use calculator, code execution, web search alongside retrieval
- **Self-correct** - Evaluate retrieved context and re-retrieve if needed

**Reference**: "Agentic RAG" - https://python.langchain.com/docs/tutorials/rag/#agentic-rag

### 2. Adaptive Retrieval Strategies

The agent can choose from multiple retrieval approaches:

| Strategy | When to Use |
|----------|-------------|
| **Dense Retrieval** | Semantic similarity, general queries |
| **HyDE** | Short queries, semantic gap |
| **Hybrid (BM25 + Dense)** | Keyword-heavy queries, exact matches |
| **Multi-query** | Ambiguous queries, multiple aspects |
| **Parent-Child** | Need context around precise matches |
| **Re-ranking** | High precision required |

### 3. Multi-hop Retrieval
**Reference**: "Multi-hop Retrieval for Complex Question Answering" - various papers

For complex questions, the agent:
1. Retrieves initial context
2. Identifies gaps or sub-questions
3. Retrieves additional information
4. Synthesizes final answer

Example: "Compare the GDP of France and Germany in 2023"
- Hop 1: Retrieve France GDP 2023
- Hop 2: Retrieve Germany GDP 2023
- Hop 3: Compare and synthesize

### 4. Self-Correction & Reflection
**Reference**: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (Asai et al., 2023) - https://arxiv.org/abs/2310.11511
**Reference**: "Reflexion: Language Agents with Verbal Reinforcement Learning" (Shinn et al., 2023) - https://arxiv.org/abs/2303.11366

The agent evaluates its own output:
- **Critique retrieved context**: Is it relevant? Sufficient?
- **Critique generated answer**: Is it accurate? Complete?
- **Decide action**: Re-retrieve, re-generate, or finalize

### 5. Tool-Augmented RAG
Combine retrieval with other capabilities:
- **Calculator**: For numerical computations on retrieved data
- **Code Execution**: For data analysis, transformations
- **Web Search**: For real-time information not in knowledge base
- **API Calls**: For external system integration

### 6. LangGraph for Agentic RAG
**Reference**: LangGraph RAG Tutorial - https://langchain-ai.github.io/langgraph/tutorials/rag/

LangGraph provides:
- **Stateful workflows** - Track retrieval history, context
- **Conditional edges** - Decide next step based on state
- **Human-in-the-loop** - Approve retrieval strategies
- **Persistence** - Resume interrupted sessions
- **Observability** - Full trajectory tracking

## Architecture Patterns

### Pattern 1: Router Agent
```
Query → Router → [Retrieve | Answer Directly | Use Tools]
```
Agent classifies query and routes to appropriate handler.

### Pattern 2: Iterative Retrieval Agent
```
Query → Retrieve → Evaluate → [Re-retrieve | Generate Answer]
```
Agent iteratively retrieves until satisfied.

### Pattern 3: Multi-hop Agent
```
Query → Decompose → [Retrieve 1 → Retrieve 2 → ...] → Synthesize
```
Agent breaks query into sub-questions, retrieves for each.

### Pattern 4: Self-Correcting Agent (Self-RAG)
```
Query → Retrieve → Generate → Critique → [Re-retrieve | Finalize]
```
Agent critiques its own generation and decides to continue or stop.

## How to Run

1. Add your API keys to a `.env` file (see `.env.example`)
2. Run the notebook or script:
   - Notebook: Open in Jupyter and run each cell
   - Script: `python agentic_rag.py`
3. Experiment with different agent configurations

## Next Steps

- Proceed to Tutorial 6: Multi-Agent Systems
- Build domain-specific agentic RAG for your use case
- Implement evaluation with RAGAS (Tutorial 7)

---

## References & Further Reading

### Foundational Papers
1. **Self-RAG**: "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection" (Asai et al., 2023) - https://arxiv.org/abs/2310.11511
2. **Reflexion**: "Reflexion: Language Agents with Verbal Reinforcement Learning" (Shinn et al., 2023) - https://arxiv.org/abs/2303.11366
3. **ReAct**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., 2022) - https://arxiv.org/abs/2210.03629
4. **CRAG**: "Corrective Retrieval Augmented Generation" (Yan et al., 2024) - https://arxiv.org/abs/2401.15884

### Agentic RAG Resources
- **LangGraph Agentic RAG**: https://langchain-ai.github.io/langgraph/tutorials/rag/
- **LangChain Agentic RAG**: https://python.langchain.com/docs/tutorials/rag/#agentic-rag
- **LlamaIndex Agentic RAG**: https://docs.llamaindex.ai/en/stable/examples/agentic_rag/

### Expert Resources
- **Andrej Karpathy's "Zero to Hero"**: https://github.com/karpathy/nn-zero-to-hero
- **Karpathy's LLM Training (llm.c)**: https://github.com/karpathy/llm.c
- **LangGraph Documentation**: https://langchain-ai.github.io/langgraph/