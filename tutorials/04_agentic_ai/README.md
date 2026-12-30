# Tool-using agent

An embedding router scores tool descriptions. An exact arithmetic grammar overrides the router when applicable. The host validates arguments and permits one read-only call.

[Open guided lab 4](http://127.0.0.1:4173/#python/4) · [Notebook](agentic_ai.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/04_agentic_ai/agentic_ai.py
```

Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Try 18 * 7, then 5 / 0. Compare both traces with the handbook lookup. What does the model decide and what does code enforce?
