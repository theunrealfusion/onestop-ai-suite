# Agentic RAG

A retrieval agent searches, generates, then checks whether the answer appears in its evidence. It retries with a different ranking when the first attempt fails. A literal match alone cannot establish correctness.

[Open guided lab 5](http://127.0.0.1:4173/#python/5) · [Notebook](agentic_rag.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/05_agentic_rag/agentic_rag.py --value 2
```

The value controls search budget and accepts integers from 1 to 3. Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Ask about a topic missing from the passages, then add the fact to a new line. Compare stop reasons and search counts.
