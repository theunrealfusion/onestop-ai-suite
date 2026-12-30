"""Shared retrieval, grounded generation and bounded tool selection."""
import re
from decimal import Decimal

from inference import embed, generate


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "the", "is", "what", "a", "of", "in", "and", "how", "does", "for", "to"
    }


def rank(question, documents, weight=1.0):
    """Combine cosine similarity with query term coverage. Neither is a probability."""
    query = embed(question)
    keywords = terms(question)
    hits = []
    for i, text in enumerate(documents, 1):
        dense = float(query @ embed(text))
        lexical = len(terms(text) & keywords) / max(1, len(keywords))
        hits.append(dict(source=i, text=text, cosine=round(dense, 4),
                         coverage=round(lexical, 4),
                         score=round(weight*dense + (1-weight)*lexical, 4)))
    return sorted(hits, key=lambda h: -h["score"])


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def grounded(question, hits, threshold=0.25):
    selected = [h for h in hits if h["score"] >= threshold]
    if not selected:
        return dict(answer="Insufficient evidence", sources=[], matches=[])
    context = " ".join(h["text"] for h in selected)
    answer = generate(f"question: {question} context: {context}")
    phrase = normalize(answer)
    matches = [h["source"] for h in selected
               if phrase and f" {phrase} " in f" {normalize(h['text'])} "]
    return dict(answer=answer, sources=[h["source"] for h in selected], matches=matches)


TOOLS = {
    "calculator": "Calculate arithmetic with two numbers, for example 12 * 4 or 20 + 5",
    "lookup": "Find facts in a handbook about shipping, access codes, countries or locations"
}


def agent(question, docs):
    """Semantic tool routing plus a strict, read-only argument contract."""
    scores = rank(question, list(TOOLS.values()))
    ranking = {list(TOOLS)[h["source"]-1]: h["score"] for h in scores}
    formula = re.fullmatch(r"\s*(-?\d{1,8})\s*([+*/-])\s*(-?\d{1,8})\s*", question)
    # A complete arithmetic expression takes precedence over the learned router.
    choice = "calculator" if formula else next(iter(ranking))
    trace = [f"Router similarities {ranking}", f"Selected {choice}"]
    if choice == "calculator":
        if not formula:
            return dict(answer="Enter two integers and one operator.", trace=trace)
        a, op, b = formula.groups()
        x, y = Decimal(a), Decimal(b)
        if op == "/" and not y:
            return dict(answer="Cannot divide by zero.", trace=trace)
        value = {"+": x.__add__, "-": x.__sub__, "*": x.__mul__, "/": x.__truediv__}[op](y)
        return dict(answer=str(value), trace=trace + ["Validated operands and ran one operation"])
    hits = rank(question, docs)
    return dict(**grounded(question, hits[:1]), hits=hits,
                trace=trace + ["Retrieved one passage", "Checked for a literal answer match"])
