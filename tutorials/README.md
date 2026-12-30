# Local Python course

Follow the [installation guide](../README.md#python-labs) once. The browser, CLI and notebooks all call the same lesson functions. Open a notebook with your project interpreter in a Jupyter-compatible editor, then run the cells from top to bottom.

| Guided lab | Source | Notebook |
| --- | --- | --- |
| [1. Basic LLM calls](http://127.0.0.1:4173/#python/1) | [Python](01_basic_llm_calls/basic_llm_calls.py) | [Notebook](01_basic_llm_calls/basic_llm_calls.ipynb) |
| [2. Retrieval-augmented generation](http://127.0.0.1:4173/#python/2) | [Python](02_rag_basics/rag_basics.py) | [Notebook](02_rag_basics/rag_basics.ipynb) |
| [3. Hybrid retrieval](http://127.0.0.1:4173/#python/3) | [Python](03_advanced_rag/advanced_rag.py) | [Notebook](03_advanced_rag/advanced_rag.ipynb) |
| [4. Tool-using agent](http://127.0.0.1:4173/#python/4) | [Python](04_agentic_ai/agentic_ai.py) | [Notebook](04_agentic_ai/agentic_ai.ipynb) |
| [5. Agentic RAG](http://127.0.0.1:4173/#python/5) | [Python](05_agentic_rag/agentic_rag.py) | [Notebook](05_agentic_rag/agentic_rag.ipynb) |
| [6. Multi-agent review](http://127.0.0.1:4173/#python/6) | [Python](06_multi_agent/multi_agent.py) | [Notebook](06_multi_agent/multi_agent.ipynb) |
| [7. Evaluate a RAG system](http://127.0.0.1:4173/#python/7) | [Python](07_evaluation/evaluation.py) | [Notebook](07_evaluation/evaluation.ipynb) |
| [8. Serve and monitor RAG](http://127.0.0.1:4173/#python/8) | [Python](08_production/main.py) | [Notebook](08_production/main.ipynb) |

## What runs

[FLAN-T5 Small](https://huggingface.co/google/flan-t5-small) generates answers with greedy decoding. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) provides 384-dimensional normalized sentence embeddings. The [installer](download_models.py) verifies the quantized ONNX exports and tokenization files. Inspect [inference.py](inference.py) for the decoder loop, English WordPiece tokenizer and pooling. Each browser request starts a fresh process. The displayed Python timer excludes interpreter startup.

[Retrieval](retrieval.py) combines cosine similarity and optional term coverage. Scores are ranking signals. The 0.25 cutoff is a teaching heuristic. Check literal matches against source IDs and independently assess whether the source is true and actually answers the question. Keep questions short, with at most 12 separate English passages, 500 characters and 254 WordPiece tokens per passage. The combined generation prompt must fit 511 input tokens.

Agents can only use a validated calculator or read supplied passages. The multi-agent example reuses one model across independent calls. Its reviewer is deterministic. Compare a wrong answer, an unsupported paraphrase and conflicting sources before relying on a policy.

## Run outside the app

From the repository root, try a document file with one passage per line. The included geography example has two non-empty paragraphs.

```sh
python tutorials/02_rag_basics/rag_basics.py --question "What is the capital of France?" --documents tutorials/02_rag_basics/knowledge_base/france_rag.txt
python tutorials/04_agentic_ai/agentic_ai.py --question "18 * 7"
python tutorials/07_evaluation/evaluation.py --expected "PEACH"
python tutorials/08_production/main.py --serve
```

The optional [local service](08_production/README.md) stores data on disk. In the guided lab it runs against a temporary database. Use the [test commands](../README.md#development) after modifying the examples. Notebook sources are generated from [guide.json](guide.json) by [build_notebooks.py](build_notebooks.py). Regenerating replaces the eight notebooks, so preserve your own experiments separately.
