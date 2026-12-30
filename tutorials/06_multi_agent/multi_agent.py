from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from retrieval import grounded, normalize, rank


def researcher(question, passage):
    draft = grounded(question, [passage])
    return dict(source=passage["source"], answer=draft["answer"],
                supported=bool(draft["matches"]))


def review(reports):
    answers = {normalize(r["answer"]) for r in reports if r["supported"]}
    if len(answers) > 1:
        return "Conflicting candidates. Review the evidence."
    return next((r["answer"] for r in reports if r["supported"]), "Insufficient evidence")


def run(question, documents, value, expected):
    hits = rank(question, documents)[:value]
    reports = [researcher(question, h) for h in hits]
    trace = [f"Researcher {r['source']}: {r['answer']} · literal support {r['supported']}"
             for r in reports]
    return dict(answer=review(reports), hits=hits, reports=reports,
                trace=trace + ["Reviewer compared supported candidates"])


if __name__ == "__main__":
    cli(6, run)
