# Basic LLM calls

A language model generates tokens, one decision at a time. This encoder-decoder model reads the instruction once and selects the highest-scoring next token until it reaches an end marker or the budget.

[Open guided lab 1](http://127.0.0.1:4173/#python/1) · [Notebook](basic_llm_calls.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/01_basic_llm_calls/basic_llm_calls.py --value 32
```

The value controls max output tokens and accepts integers from 1 to 48. Use `--question` to change the input.

## Experiment

Lower the budget to 2. Restore it, then try another sentence. Compare truncation with an incorrect translation.
