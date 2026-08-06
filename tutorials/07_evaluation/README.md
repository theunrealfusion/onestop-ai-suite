# Tutorial 7: Evaluation & Observability

Welcome to the Evaluation & Observability tutorial! This module covers how to evaluate, monitor, and debug RAG and agentic AI systems.

## Overview

In this tutorial, you'll learn:
- **RAG Evaluation Metrics** - Faithfulness, Relevancy, Precision, Recall
- **RAGAS Framework** - Automated evaluation without human annotations
- **Agent Evaluation** - Trajectory analysis, tool usage, success rates
- **Observability** - Tracing, logging, monitoring with LangSmith
- **A/B Testing** - Compare configurations systematically
- **Production Monitoring** - Alerts, dashboards, drift detection

## Prerequisites

- Python 3.10+
- Completed Tutorials 1-6
- Install required packages:

```sh
pip install ragas langsmith langchain langchain-openai langchain-anthropic langchain-google-genai opentelemetry-api opentelemetry-sdk arize-phoenix python-dotenv
```

## Files

- `evaluation.ipynb`: Comprehensive notebook with explanations
- `evaluation.py`: Equivalent Python script
- `README.md`: This file

## Key Concepts (with References)

### 1. Why Evaluation Matters
**The Evaluation Gap**: Unlike traditional ML, LLM systems lack ground truth labels. We need:
- **Reference-free metrics** - Use LLMs as judges
- **Multi-dimensional assessment** - Not just accuracy
- **Continuous evaluation** - Regression detection
- **Production monitoring** - Real-world performance

### 2. RAG Evaluation Metrics (RAGAS)

**Reference**: RAGAS Paper - "RAGAS: Automated Evaluation of Retrieval Augmented Generation" (Es et al., 2023) - https://arxiv.org/abs/2309.15217
**GitHub**: https://github.com/explodinggradients/ragas

| Metric | Description | Range | Target |
|--------|-------------|-------|--------|
| **Faithfulness** | Factual consistency with retrieved context | 0-1 | >0.8 |
| **Answer Relevancy** | How relevant answer is to question | 0-1 | >0.8 |
| **Context Precision** | Relevant chunks ranked higher | 0-1 | >0.7 |
| **Context Recall** | All relevant context retrieved | 0-1 | >0.7 |
| **Context Relevancy** | Retrieved context relevance to query | 0-1 | >0.7 |
| **Answer Correctness** | Factual accuracy (with ground truth) | 0-1 | >0.8 |

**How RAGAS Works**:
1. Uses LLM-as-judge (GPT-4 or similar)
2. Generates evaluation prompts for each metric
3. Scores based on LLM responses
4. No human annotations needed!

### 3. Agent Evaluation Metrics

**Trajectory-Based Metrics**:
- **Task Success Rate** - % of tasks completed correctly
- **Trajectory Efficiency** - Steps to completion vs optimal
- **Tool Usage Accuracy** - Correct tool selection and parameters
- **Planning Quality** - Plan coherence and completeness
- **Self-Correction Rate** - How often agent fixes own mistakes

**Reference**: "AgentBench: Evaluating LLMs as Agents" (Liu et al., 2023) - https://arxiv.org/abs/2308.03688

### 4. Observability Stack

#### LangSmith (Recommended for LangChain/LangGraph)
- **Traces**: Full execution traces with inputs/outputs
- **Evaluation**: Built-in evaluation runs
- **Datasets**: Manage test cases
- **Playground**: Interactive debugging
- **Reference**: https://docs.smith.langchain.com/

#### Arize Phoenix (Open Source)
- **Spans**: OpenTelemetry-based tracing
- **Evals**: LLM evals with custom prompts
- **Datasets**: Versioned datasets
- **Reference**: https://github.com/Arize-ai/phoenix

#### Weights & Biases
- **Experiment Tracking**: Hyperparameters, metrics
- **Artifacts**: Model versioning
- **Reference**: https://wandb.ai/

#### Custom OpenTelemetry
- **Vendor-neutral** instrumentation
- **Export to**: Jaeger, Zipkin, Datadog, etc.
- **Reference**: https://opentelemetry.io/

### 5. A/B Testing for RAG/Agents

**Methodology**:
1. Define hypothesis (e.g., "HyDE improves faithfulness by 10%")
2. Create test dataset (50-100 diverse queries)
3. Run both configurations
4. Statistical significance testing
5. Decision with confidence intervals

**Key Metrics for A/B**:
- Primary: Faithfulness, Answer Relevancy
- Secondary: Latency, Cost, User Satisfaction

### 6. Production Monitoring

**Golden Signals** (Google SRE):
1. **Latency** - P50, P95, P99 response times
2. **Traffic** - Requests per second
3. **Errors** - Error rate, types
4. **Saturation** - Resource utilization

**LLM-Specific Signals**:
- **Token Usage** - Input/output tokens per request
- **Cost** - Cost per request, per day
- **Hallucination Rate** - Detected via self-consistency
- **Retrieval Quality** - Context precision/recall trends
- **Drift Detection** - Embedding distribution shifts

## How to Run

1. Add your API keys to a `.env` file (see `.env.example`)
2. Run the notebook or script:
   - Notebook: Open in Jupyter and run each cell
   - Script: `python evaluation.py`
3. View results in LangSmith/Phonoex dashboard

## Next Steps

- Proceed to Tutorial 8: Production Deployment
- Set up continuous evaluation in CI/CD
- Build custom evaluation dashboards

---

## References & Further Reading

### Evaluation Papers
1. **RAGAS**: "RAGAS: Automated Evaluation of Retrieval Augmented Generation" (Es et al., 2023) - https://arxiv.org/abs/2309.15217
2. **AgentBench**: "AgentBench: Evaluating LLMs as Agents" (Liu et al., 2023) - https://arxiv.org/abs/2308.03688
3. **LLM-as-Judge**: "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (Zheng et al., 2023) - https://arxiv.org/abs/2306.05685
4. **Self-Consistency**: "Self-Consistency Improves Chain of Thought Reasoning" (Wang et al., 2022) - https://arxiv.org/abs/2203.11171

### Observability Resources
- **LangSmith Docs**: https://docs.smith.langchain.com/
- **Phoenix Docs**: https://arize.com/phoenix/
- **OpenTelemetry**: https://opentelemetry.io/
- **LangGraph Observability**: https://langchain-ai.github.io/langgraph/concepts/observability/

### Expert Resources
- **Andrej Karpathy's "Zero to Hero"**: https://github.com/karpathy/nn-zero-to-hero
- **Karpathy's "State of GPT"**: https://www.youtube.com/watch?v=bZQun8Y4L2A
- **LangChain Evaluation Guide**: https://python.langchain.com/docs/guides/evaluation/