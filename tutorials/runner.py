"""The CLI, notebooks and web app share the same tutorial entry points."""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GUIDE = json.loads((ROOT / "guide.json").read_text(encoding="utf8"))
DEFAULT_DOCS = [
    "The access code is MANGO.",
    "The capital of France is Paris.",
    "Shipping takes three days.",
    "The support desk opens at nine."
]


def inputs(number, values):
    if type(number) is not int or not 1 <= number <= len(GUIDE):
        raise ValueError("Choose tutorial 1 through 8.")
    lesson = GUIDE[number-1]
    question = values.get("question", lesson["question"])
    documents = values.get("documents", DEFAULT_DOCS)
    value = values.get("value", lesson["value"])
    expected = values.get("expected", "MANGO")
    if not isinstance(question, str) or not question.strip() or len(question) > 300:
        raise ValueError("Enter a question of 1 to 300 characters.")
    if not isinstance(documents, list) or not 1 <= len(documents) <= 12 or not all(
            isinstance(d, str) and d.strip() and len(d) <= 500 for d in documents):
        raise ValueError("Use 1 to 12 passages of up to 500 characters each.")
    if type(value) is not int or not lesson["min"] <= value <= lesson["max"]:
        raise ValueError("Parameter outside the tutorial range.")
    if not isinstance(expected, str) or not expected.strip() or len(expected) > 150:
        raise ValueError("Expected answer must be 1 to 150 characters.")
    return question.strip(), documents, value, expected


def execute(number, values):
    args = inputs(number, values)
    path = ROOT / GUIDE[number-1]["file"]
    spec = importlib.util.spec_from_file_location(f"lesson_{number}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    start = time.perf_counter()
    result = module.run(*args)
    result["elapsed_ms"] = round(1000*(time.perf_counter()-start))
    return result


def cli(number, run):
    parser = argparse.ArgumentParser(description=GUIDE[number-1]["title"])
    parser.add_argument("--question")
    parser.add_argument("--documents", type=Path, help="UTF-8 file with one passage per line")
    parser.add_argument("--value", type=int, help=GUIDE[number-1]["label"])
    parser.add_argument("--expected")
    values = {k:v for k,v in vars(parser.parse_args()).items() if v is not None}
    if "documents" in values:
        values["documents"] = [s.strip() for s in values["documents"].read_text(
            encoding="utf8").splitlines() if s.strip()]
    print(json.dumps(run(*inputs(number, values)), indent=2))


if __name__ == "__main__":
    try:
        data = json.loads(sys.stdin.readline())
        if data.get("remote"):
            import inference
            inference.remote = True
        print(json.dumps(execute(data["number"], data)))
    except (KeyError, TypeError, ValueError) as e:
        print(json.dumps({"error": str(e)}))
