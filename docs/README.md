# OneStop-AI-Suite Documentation

Welcome to the comprehensive documentation for OneStop-AI-Suite. This directory contains references, best practices, and architectural guidelines.

## Documentation Index

### References
- [Key Papers](references/key-papers.md) - Foundational research papers
- [Expert Resources](references/expert-resources.md) - Karpathy, official docs, and expert resources
- [API References](references/api-references.md) - LLM provider APIs, vector DBs, frameworks

### Best Practices
- [RAG Best Practices](best-practices/rag.md) - Retrieval-Augmented Generation
- [Agent Best Practices](best-practices/agents.md) - Agentic AI systems
- [Evaluation Best Practices](best-practices/evaluation.md) - Testing and evaluation
- [Production Best Practices](best-practices/production.md) - Deployment and operations
- [Security Best Practices](best-practices/security.md) - Securing AI systems

### Architecture
- [System Architecture](architecture/system.md) - Overall system design
- [Data Flow](architecture/data-flow.md) - Data pipeline diagrams
- [Deployment Architecture](architecture/deployment.md) - Infrastructure and scaling

## Quick Links

### Tutorials
1. [Basic LLM Calls](../tutorials/01_basic_llm_calls/README.md)
2. [RAG Basics](../tutorials/02_rag_basics/README.md)
3. [Advanced RAG](../tutorials/03_advanced_rag/README.md)
4. [Agentic AI Fundamentals](../tutorials/04_agentic_ai/README.md)
5. [Agentic RAG](../tutorials/05_agentic_rag/README.md)
6. [Multi-Agent Systems](../tutorials/06_multi_agent/README.md)
7. [Evaluation & Observability](../tutorials/07_evaluation/README.md)
8. [Production Deployment](../tutorials/08_production/README.md)

### Sample Projects
- [Research Bot](../samples/research_bot/README.md)
- [Code Assistant](../samples/code_assistant/README.md)
- [Document QA](../samples/document_qa/README.md)

## Getting Started

```bash
# Clone the repository
git clone https://github.com/theunrealfusion/onestop-ai-suite.git
cd onestop-ai-suite

# Set up environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env with your keys

# Run first tutorial
cd tutorials/01_basic_llm_calls
python basic_llm_calls.py
```

## Contributing

See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines.

## License

MIT License - See [LICENSE](../LICENSE)