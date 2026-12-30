# Retrieval-augmented generation

Embed a question and each passage into vectors, rank by cosine similarity, then send the highest-ranked evidence to the generator. Check the retrieved source separately from the answer.

[Open guided lab 2](http://127.0.0.1:4173/#python/2) · [Notebook](rag_basics.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/02_rag_basics/rag_basics.py --value 1
```

The value controls passages to retrieve and accepts integers from 1 to 3. Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Replace Paris with a fictional city in the evidence. Compare the ungrounded and grounded answers. Does either follow your edit?
