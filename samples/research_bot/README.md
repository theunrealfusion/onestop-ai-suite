> **Design proposal.** The Python service and commands below describe a future extension. Run the [working local exercise](../README.md) with `node samples/run.mjs 2` from the repository root.

# Research Bot

An autonomous research agent that searches, retrieves, and synthesizes information into comprehensive reports.

## Features

- **Web Search Integration** - Search multiple sources
- **Knowledge Base Retrieval** - Query internal documents
- **Multi-hop Reasoning** - Decompose complex questions
- **Source Citations** - Track and cite all sources
- **Report Generation** - Structured output with executive summary
- **Configurable Depth** - Quick scan vs deep research

## Architecture

```
User Query
    │
    ▼
┌─────────────────┐
│  Planner Agent  │ ──▶ Decompose into sub-questions
└────────┬────────┘
         │
    ┌────┴────┬────────┐
    ▼         ▼        ▼
┌──────┐ ┌──────┐ ┌──────┐
│Search│ │ RAG  │ │ Wiki │
│Agent │ │Agent │ │Agent │
└──┬───┘ └──┬───┘ └──┬───┘
   │        │        │
   └────────┼────────┘
            ▼
    ┌─────────────────┐
    │  Synthesizer    │ ──▶ Combine findings, resolve conflicts
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  Report Writer  │ ──▶ Generate structured report
    └─────────────────┘
```

## Installation

```bash
cd samples/research_bot
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

## Usage

### CLI
```bash
python main.py "What are the latest developments in quantum computing?"
```

### Python API
```python
from research_bot import ResearchBot

bot = ResearchBot()
report = await bot.research("Impact of AI on healthcare")
print(report.markdown)
```

### REST API
```bash
uvicorn api.main:app --reload
```

Then POST to `/research` with:
```json
{
  "query": "Latest developments in renewable energy storage",
  "depth": "deep",
  "max_sources": 20
}
```

## Configuration

See `config.py` for all options:
- `SEARCH_PROVIDERS` - Which search APIs to use
- `MAX_DEPTH` - Research depth (quick/standard/deep)
- `MAX_SOURCES` - Maximum sources to retrieve
- `REPORT_FORMAT` - Output format (markdown/json/pdf)

## Project Structure

```
research_bot/
├── main.py              # CLI entry point
├── config.py            # Configuration
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── research_bot/
│   ├── __init__.py
│   ├── planner.py       # Query decomposition
│   ├── search_agent.py  # Web search
│   ├── rag_agent.py     # Knowledge base retrieval
│   ├── synthesizer.py   # Combine findings
│   ├── report_writer.py # Generate reports
│   └── models.py        # Data models
├── api/
│   └── main.py          # FastAPI endpoints
└── tests/
    └── test_research.py
```

## Example Output

```markdown
# Research Report: Quantum Computing Developments 2024

## Executive Summary
Recent breakthroughs in error correction and qubit coherence...

## Key Findings

### 1. Error Correction Breakthroughs
**Sources**: [Nature 2024], [IBM Research Blog], [arXiv:2401.xxxxx]
- Surface code thresholds improved to 0.1%
- Logical qubits demonstrated with 48 physical qubits

### 2. Commercial Progress
**Sources**: [IBM], [Google], [IonQ], [Rigetti]
- IBM Condor (1,121 qubits) released
- Google's 70-qubit processor shows supremacy

## Detailed Analysis
...

## Sources
1. Nature, "Quantum error correction at scale", 2024
2. IBM Research Blog, "Condor processor announcement", 2024
...
```

## Extending

Add new search providers in `search_agent.py`:
```python
class MySearchProvider(SearchProvider):
    async def search(self, query: str, max_results: int) -> List[SearchResult]:
        # Your implementation
        pass
```

Then register in `config.py`:
```python
SEARCH_PROVIDERS = ["google", "bing", "my_provider"]
```
