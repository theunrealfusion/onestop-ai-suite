# Hybrid retrieval

Dense retrieval captures related meanings. Term coverage rewards literal matches. Here a weighted sum interpolates the two signals. Their scales differ, so tune the weight on validation questions.

[Open guided lab 3](http://127.0.0.1:4173/#python/3) · [Notebook](advanced_rag.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/03_advanced_rag/advanced_rag.py --value 60
```

The value controls semantic weight (%) and accepts integers from 0 to 100. Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Compare 0 and 100 with the query “entry password”. Inspect which passage wins and whether the answer is supported.
