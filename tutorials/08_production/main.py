from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tempfile
from time import perf_counter
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, StringConstraints

import config
from database import Store
from rag_service import cached_answer, query


class IndexRequest(BaseModel):
    documents: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                                     max_length=500)]] = Field(min_length=1, max_length=12)


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    k: int = Field(default=1, ge=1, le=3)


def create_app(path=config.DATABASE):
    api = FastAPI(title="Local RAG lab")
    store = Store(path)
    stats = {"queries": 0, "cache_hits": 0}

    @api.get("/health")
    def health():
        return {"documents": len(store.read()), "status": "ready"}

    @api.put("/documents")
    def replace(body: IndexRequest):
        with store.lock:
            store.replace(body.documents)
            cached_answer.cache_clear()
        return {"indexed": len(body.documents)}

    @api.post("/query")
    def ask(body: Question):
        start = perf_counter()
        try:
            with store.lock:
                result = query(store, body.question, body.k)
                stats["queries"] += 1
                stats["cache_hits"] += int(result["cached"])
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return dict(**result, latency_ms=round(1000*(perf_counter()-start), 3))

    @api.get("/metrics")
    def metrics():
        return stats.copy()

    return api


def run(question, documents, value, expected):
    with tempfile.TemporaryDirectory() as temp:
        with TestClient(create_app(Path(temp) / "example.db")) as client:
            client.put("/documents", json={"documents": documents}).raise_for_status()
            payload = {"question": question, "k": value}
            first = client.post("/query", json=payload)
            if first.status_code == 422:
                raise ValueError(first.json()["detail"])
            cold = first.raise_for_status().json()
            warm = client.post("/query", json=payload).raise_for_status().json()
            rejected = client.post("/query", json={"question": ""}).status_code
            metrics = client.get("/metrics").json()
            return dict(**cold, metrics=metrics, trace=[
                f"Indexed {len(documents)} passages in SQLite",
                f"First query {cold['latency_ms']} ms · cache hit {cold['cached']}",
                f"Repeat query {warm['latency_ms']} ms · cache hit {warm['cached']}",
                f"Empty question returned HTTP {rejected}"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        import uvicorn
        uvicorn.run(create_app(), host=config.HOST, port=config.PORT)
    else:
        cli(8, run)
