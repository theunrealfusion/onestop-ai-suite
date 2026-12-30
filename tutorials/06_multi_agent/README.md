# Multi-agent review

A supervisor delegates a different passage to each researcher. Each uses the same model independently. A deterministic reviewer checks literal support and ranks candidates. Shared weights can create correlated mistakes.

[Open guided lab 6](http://127.0.0.1:4173/#python/6) · [Notebook](multi_agent.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/06_multi_agent/multi_agent.py --value 2
```

The value controls researchers and accepts integers from 1 to 3. Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Add a second passage with a conflicting access code. Increase the number of researchers. Inspect the competing answers before trusting a match.
