# Sample Projects

This directory contains ready-to-use sample projects built on top of the OneStop-AI-Suite tutorials.

## Projects

### 1. Research Bot (`research_bot/`)
An autonomous research agent that can:
- Search the web for information
- Retrieve from knowledge bases
- Synthesize findings into reports
- Cite sources

### 2. Code Assistant (`code_assistant/`)
An AI-powered coding assistant that can:
- Write, debug, and refactor code
- Write tests
- Explain code
- Generate documentation

### 3. Document QA (`document_qa/`)
A document question-answering system that can:
- Ingest documents (PDF, DOCX, TXT, MD)
- Answer questions with citations
- Support multi-document reasoning
- Provide confidence scores

## Quick Start

Each project has its own README with detailed instructions. Generally:

```bash
cd samples/research_bot
pip install -r requirements.txt
cp .env.example .env  # Add your API keys
python main.py
```

## Architecture

All samples follow the same pattern:
- `main.py` - Entry point
- `config.py` - Configuration
- `services/` - Business logic
- `api/` - FastAPI endpoints (if applicable)
- `tests/` - Unit tests