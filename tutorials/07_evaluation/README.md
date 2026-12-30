# Evaluate a RAG system

Compare the top passages to a labeled source ID and the generated answer to a reference. The first passage is the labeled source for your custom case. Two fixed checks run alongside it.

[Open guided lab 7](http://127.0.0.1:4173/#python/7) · [Notebook](evaluation.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/07_evaluation/evaluation.py --value 1
```

The value controls recall at k and accepts integers from 1 to 3. Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Change the expected answer to a wrong value and rerun. Notice how generator accuracy can fall while retrieval stays correct.
