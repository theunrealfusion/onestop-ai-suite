from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from retrieval import grounded, rank


def run(question, documents, value, expected):
    weight = value / 100
    hits = rank(question, documents, weight)
    return dict(**grounded(question, hits[:1]), hits=hits,
                trace=[f"Score = {weight:.2f} × cosine + {1-weight:.2f} × term coverage",
                       "Used the top passage if its score reached 0.25"])


if __name__ == "__main__":
    cli(3, run)
