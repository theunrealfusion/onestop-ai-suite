from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from retrieval import agent


def run(question, documents, value, expected):
    return agent(question, documents)


if __name__ == "__main__":
    cli(4, run)
