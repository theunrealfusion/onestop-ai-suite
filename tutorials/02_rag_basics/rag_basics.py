from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from inference import generate
from retrieval import grounded, rank


def run(question, documents, value, expected):
    baseline = generate(question, 16)
    hits = rank(question, documents)
    result = grounded(question, hits[:value])
    return dict(**result, hits=hits, baseline=baseline,
                trace=["Generated without evidence", "Ranked by MiniLM cosine",
                       "Generated with retrieved context"])


if __name__ == "__main__":
    cli(2, run)
