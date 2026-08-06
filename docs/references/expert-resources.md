# Expert Resources & Official Documentation

Curated list of expert resources, official documentation, and learning materials referenced throughout OneStop-AI-Suite.

---

## Andrej Karpathy's Resources

### Courses & Tutorials

1. **Neural Networks: Zero to Hero** (GitHub/YouTube)
   - **Link**: https://github.com/karpathy/nn-zero-to-hero
   - **YouTube**: https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ
   - **Content**: Build neural networks from scratch (micrograd, MLP, RNN, GPT)
   - **Relevance**: Foundational understanding of backprop, autograd, transformer components
   - **Referenced In**: All tutorials (foundational concepts)

2. **llm.c - Training GPT-2 in Pure C/CUDA**
   - **Link**: https://github.com/karpathy/llm.c
   - **Content**: Minimal, fast GPT-2 training implementation
   - **Relevance**: Understanding LLM training, optimization, CUDA kernels
   - **Referenced In**: Tutorial 8 (Production), architecture discussions

3. **"State of GPT" Talk** (Microsoft Build 2023)
   - **Link**: https://www.youtube.com/watch?v=bZQun8Y4L2A
   - **Content**: LLM training pipeline, scaling laws, RLHF, prompting strategies
   - **Relevance**: Production LLM deployment, training insights
   - **Referenced In**: Tutorial 8 (Production), best practices

4. **"Let's build GPT: from scratch, in code, spelled out"**
   - **Link**: https://www.youtube.com/watch?v=kCc8FmEb1nY
   - **Content**: Line-by-line GPT implementation with explanations
   - **Relevance**: Deep transformer architecture understanding

5. **Karpathy's Blog Posts**
   - **Link**: https://karpathy.github.io/
   - **Key Posts**:
     - "The Unreasonable Effectiveness of Recurrent Neural Networks"
     - "Software 2.0"
     - "A Recipe for Training Neural Networks"

### Key Concepts from Karpathy Applied in OneStop-AI-Suite

| Concept | Karpathy Source | OneStop Application |
|---------|-----------------|---------------------|
| Backpropagation from scratch | micrograd | Understanding gradient flow in RAG |
| Transformer architecture | GPT from scratch | Model selection, context windows |
| Training dynamics | llm.c, State of GPT | Fine-tuning, evaluation |
| Scaling laws | Chinchilla paper discussion | Model sizing, cost optimization |
| Software 2.0 paradigm | Blog post | Agentic AI as differentiable programs |

---

## Official Documentation

### LLM Providers

#### OpenAI
- **API Reference**: https://platform.openai.com/docs/api-reference
- **Function Calling**: https://platform.openai.com/docs/guides/function-calling
- **Assistants API**: https://platform.openai.com/docs/assistants/overview
- **Batch API**: https://platform.openai.com/docs/guides/batch
- **Fine-tuning**: https://platform.openai.com/docs/guides/fine-tuning
- **Best Practices**: https://platform.openai.com/docs/guides/best-practices

#### Anthropic (Claude)
- **API Reference**: https://docs.anthropic.com/claude/reference/
- **Tool Use**: https://docs.anthropic.com/en/docs/tool-use
- **Prompt Engineering**: https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering
- **Message Batches**: https://docs.anthropic.com/en/docs/build-with-claude/message-batches
- **Cookbook**: https://github.com/anthropics/anthropic-cookbook

#### Google (Gemini)
- **API Reference**: https://ai.google.dev/gemini-api/docs
- **Function Calling**: https://ai.google.dev/gemini-api/docs/function-calling
- **Embeddings**: https://ai.google.dev/gemini-api/docs/embeddings
- **Safety Guidelines**: https://ai.google.dev/gemini-api/docs/safety-settings
- **Cookbook**: https://github.com/google-gemini/cookbook

### Frameworks

#### LangChain
- **Documentation**: https://python.langchain.com/docs/get_started/introduction
- **RAG Tutorial**: https://python.langchain.com/docs/tutorials/rag/
- **Agents Guide**: https://python.langchain.com/docs/concepts/agents/
- **Memory Guide**: https://python.langchain.com/docs/concepts/memory/
- **Expression Language (LCEL)**: https://python.langchain.com/docs/concepts/lcel/
- **API Reference**: https://api.python.langchain.com/

#### LangGraph
- **Documentation**: https://langchain-ai.github.io/langgraph/
- **Tutorials**: https://langchain-ai.github.io/langgraph/tutorials/
- **Multi-Agent**: https://langchain-ai.github.io/langgraph/tutorials/multi_agent/
- **RAG with LangGraph**: https://langchain-ai.github.io/langgraph/tutorials/rag/
- **Concepts**: https://langchain-ai.github.io/langgraph/concepts/
- **GitHub**: https://github.com/langchain-ai/langgraph

#### LlamaIndex
- **Documentation**: https://docs.llamaindex.ai/en/stable/
- **RAG Guide**: https://docs.llamaindex.ai/en/stable/examples/rag/
- **Agentic RAG**: https://docs.llamaindex.ai/en/stable/examples/agentic_rag/
- **GitHub**: https://github.com/run-llama/llama_index

#### AutoGen
- **Documentation**: https://microsoft.github.io/autogen/
- **GitHub**: https://github.com/microsoft/autogen
- **Examples**: https://github.com/microsoft/autogen/tree/main/samples

#### CrewAI
- **Documentation**: https://docs.crewai.com/
- **GitHub**: https://github.com/joaomdmoura/crewAI

### Vector Databases

#### ChromaDB
- **Documentation**: https://docs.trychroma.com/
- **Python Client**: https://docs.trychroma.com/docs/clients/python
- **GitHub**: https://github.com/chroma-core/chroma

#### FAISS
- **Documentation**: https://faiss.ai/
- **GitHub**: https://github.com/facebookresearch/faiss
- **Python Tutorial**: https://github.com/facebookresearch/faiss/wiki

#### Pinecone
- **Documentation**: https://docs.pinecone.io/
- **Python SDK**: https://docs.pinecone.io/docs/python-sdk
- **Hybrid Search**: https://docs.pinecone.io/docs/hybrid-search

#### Weaviate
- **Documentation**: https://weaviate.io/developers/weaviate
- **GraphQL API**: https://weaviate.io/developers/weaviate/api/graphql
- **GitHub**: https://github.com/weaviate/weaviate

#### Qdrant
- **Documentation**: https://qdrant.tech/documentation/
- **Python Client**: https://qdrant.tech/documentation/client/python/
- **GitHub**: https://github.com/qdrant/qdrant

### Evaluation & Observability

#### RAGAS
- **Documentation**: https://docs.ragas.io/
- **GitHub**: https://github.com/explodinggradients/ragas
- **Metrics**: https://docs.ragas.io/en/stable/concepts/metrics/

#### LangSmith
- **Documentation**: https://docs.smith.langchain.com/
- **Tracing**: https://docs.smith.langchain.com/tracing
- **Evaluation**: https://docs.smith.langchain.com/evaluation
- **Datasets**: https://docs.smith.langchain.com/datasets

#### Arize Phoenix
- **Documentation**: https://arize.com/phoenix/
- **GitHub**: https://github.com/Arize-ai/phoenix
- **Evals**: https://github.com/Arize-ai/phoenix/blob/main/docs/evals.md

#### Weights & Biases
- **Documentation**: https://docs.wandb.ai/
- **LLM Monitoring**: https://docs.wandb.ai/guides/models/llm-monitoring
- **GitHub**: https://github.com/wandb/wandb

#### OpenTelemetry
- **Documentation**: https://opentelemetry.io/docs/
- **Python**: https://opentelemetry.io/docs/instrumentation/python/
- **LangChain Instrumentation**: https://github.com/open-telemetry/opentelemetry-python-contrib/tree/main/instrumentation/opentelemetry-instrumentation-langchain

---

## Best Practice Guides

### RAG Best Practices
- **Pinecone RAG Guide**: https://www.pinecone.io/learn/retrieval-augmented-generation/
- **Weaviate RAG**: https://weaviate.io/blog/rag
- **LangChain RAG**: https://blog.langchain.dev/rag-from-scratch/
- **Microsoft RAG**: https://github.com/microsoft/RAG-GPT

### Agent Best Practices
- **LangGraph Patterns**: https://langchain-ai.github.io/langgraph/concepts/patterns/
- **Anthropic Agent Guide**: https://docs.anthropic.com/en/docs/build-with-claude/agents
- **OpenAI Assistants**: https://platform.openai.com/docs/assistants/overview

### Production Deployment
- **FastAPI Deployment**: https://fastapi.tiangolo.com/deployment/
- **Docker Python**: https://docs.docker.com/language/python/
- **Kubernetes LLM**: https://github.com/NVIDIA/k8s-device-plugin
- **MLOps for LLMs**: https://ml-ops.org/content/llmops

### Security
- **OWASP LLM Top 10**: https://owasp.org/www-project-top-10-for-large-language-model-applications/
- **Anthropic Safety**: https://docs.anthropic.com/en/docs/about-claude/safety
- **OpenAI Safety**: https://platform.openai.com/docs/guides/safety-best-practices

---

## Learning Paths

### Beginner to Advanced (Recommended Order)

1. **Foundations** (Weeks 1-2)
   - Karpathy: Micrograd → MLP → RNN → GPT (Zero to Hero)
   - Tutorial 1: Basic LLM Calls
   - Tutorial 2: RAG Basics

2. **Core RAG** (Weeks 3-4)
   - Paper: Lewis et al. (RAG Original)
   - Tutorial 3: Advanced RAG
   - Pinecone/Weaviate RAG guides

3. **Agentic AI** (Weeks 5-6)
   - Paper: Yao et al. (ReAct)
   - Tutorial 4: Agentic AI Fundamentals
   - Tutorial 5: Agentic RAG
   - Paper: Asai et al. (Self-RAG)

4. **Multi-Agent & Production** (Weeks 7-8)
   - Paper: Park et al. (Generative Agents)
   - Tutorial 6: Multi-Agent Systems
   - Tutorial 7: Evaluation
   - Tutorial 8: Production Deployment

5. **Specialization** (Ongoing)
   - Sample Projects: Research Bot, Code Assistant, Document QA
   - LangGraph advanced patterns
   - Custom evaluation metrics

### For Specific Roles

#### ML Engineers
- Focus: Karpathy's llm.c, Chinchilla scaling laws, FAISS optimization
- Tutorials: 3, 7, 8
- Docs: FAISS, Pinecone, OpenTelemetry

#### Backend Engineers
- Focus: FastAPI, Docker, LangGraph, database design
- Tutorials: 4, 5, 6, 8
- Docs: FastAPI, LangGraph, PostgreSQL, Redis

#### AI Researchers
- Focus: All papers in key-papers.md, experimental frameworks
- Tutorials: 2, 3, 5, 7
- Docs: RAGAS, LangSmith, AutoGen

#### Product Engineers
- Focus: RAG patterns, agent workflows, evaluation
- Tutorials: 1, 2, 4, 5
- Docs: LangChain, LangGraph, LLM provider APIs

---

## Community & Updates

### Newsletters
- **The Batch** (DeepLearning.AI): https://www.deeplearning.ai/the-batch/
- **Import AI** (Jack Clark): https://jack-clark.net/
- **TLDR AI**: https://tldr.tech/ai

### Conferences & Talks
- **NeurIPS/ICML/ICLR** proceedings
- **LLM in Production** conference
- **AI Engineer Summit**

### GitHub Repos to Watch
- `langchain-ai/langgraph` - Latest agent patterns
- `microsoft/autogen` - Multi-agent framework
- `explodinggradients/ragas` - Evaluation
- `Arize-ai/phoenix` - Observability
- `karpathy/llm.c` - Training insights

---

## Citation Format

When referencing these resources in your work:

```markdown
**Concept**: [Concept Name]
**Source**: [Author et al., Year] - [Title] - [URL]
**OneStop Tutorial**: [Tutorial Number/Name]
**Application**: [How it's used in OneStop-AI-Suite]
```

Example:
```markdown
**Concept**: Hypothetical Document Embeddings (HyDE)
**Source**: Gao et al., 2022 - "Precise Zero-Shot Dense Retrieval without Relevance Labels" - https://arxiv.org/abs/2212.10496
**OneStop Tutorial**: Tutorial 3 (Advanced RAG), Tutorial 5 (Agentic RAG)
**Application**: Implemented in `HyDERetrieval` class for improved query-document matching
```