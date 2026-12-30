from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from retrieval import grounded, rank


def run(question, documents, value, expected):
    trace, visited, hits = [], set(), []
    for weight in [1, 0.5, 0.2][:value]:
        ranked = rank(question, documents, weight)
        hit = next((h for h in ranked if h["source"] not in visited), None)
        if not hit:
            break
        visited.add(hit["source"])
        hits.append(hit)
        draft = grounded(question, [hit])
        trace.append(f"Weight {weight}, source {hit['source']}, draft: {draft['answer']}")
        if draft["matches"]:
            return dict(**draft, hits=hits, trace=trace + ["Stopped on a literal match"])
    return dict(answer="Insufficient evidence", hits=hits,
                trace=trace + ["No verified span within search budget"])


if __name__ == "__main__":
    cli(5, run)
