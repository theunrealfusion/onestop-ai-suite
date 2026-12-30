from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from retrieval import grounded, normalize, rank


def run(question, documents, value, expected):
    cases = [(question, documents, 1, expected),
             ("What city is the capital of France?",
              ["The office is closed.", "The capital of France is Paris."], 2, "Paris"),
             ("What is the access code?",
              ["Shipping takes three days.", "The access code is PEACH."], 2, "PEACH")]
    rows = []
    for query, docs, source, gold in cases:
        hits = rank(query, docs)[:value]
        result = grounded(query, hits)
        rows.append(dict(question=query, expected=gold, prediction=result["answer"],
                         retrieved=source in [h["source"] for h in hits],
                         exact=normalize(gold) == normalize(result["answer"])))
    recall = sum(row["retrieved"] for row in rows) / len(rows)
    accuracy = sum(row["exact"] for row in rows) / len(rows)
    return dict(answer=f"Recall@{value} {recall:.0%} · Exact match {accuracy:.0%}",
                cases=rows, trace=[f"{r['question']} → {r['prediction']} (expected {r['expected']})"
                                   for r in rows])


if __name__ == "__main__":
    cli(7, run)
