# Serve and monitor RAG

Run a FastAPI application in a test client with a fresh SQLite database. Index passages, query twice, then measure cache hits and inspect a rejected request. No public endpoint is opened by this lab.

[Open guided lab 8](http://127.0.0.1:4173/#python/8) · [Notebook](main.ipynb) · [Setup](../../README.md#python-labs)

Run from the repository root with the virtual environment active.

```sh
python tutorials/08_production/main.py --value 1
```

The value controls retrieved passages and accepts integers from 1 to 3. Use `--question` to change the input. Use `--documents` with a UTF-8 text file containing one passage per line.

## Experiment

Change the evidence, then rerun. Compare cold and cached latency. Why must a document update invalidate the cached answer?

## Standalone service

Run `python tutorials/08_production/main.py --serve` and open [the API explorer](http://127.0.0.1:8080/docs). PUT /documents replaces the local collection. Use a body such as `{"documents":["The access code is MANGO."]}`. POST /query accepts `{"question":"What is the access code?","k":1}`. Repeat the query and inspect GET /metrics and GET /health.

This single-process teaching API binds to loopback and persists the collection in lab.db. It has no authentication or tenant isolation. Keep it local and use sample data. The browser exercise has an independent temporary collection.
