from functools import lru_cache

from retrieval import grounded, rank


@lru_cache(maxsize=32)
def cached_answer(question, documents, k):
    hits = rank(question, documents)[:k]
    return dict(**grounded(question, hits), hits=hits)


def query(store, question, k):
    with store.lock:
        documents = tuple(store.read())
        if not documents:
            raise ValueError("Index at least one document first.")
        before = cached_answer.cache_info().hits
        result = cached_answer(question, documents, k)
        return dict(**result, cached=cached_answer.cache_info().hits > before)
