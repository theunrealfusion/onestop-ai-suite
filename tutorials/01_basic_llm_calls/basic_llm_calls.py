from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import cli
from inference import generate, tokenizer


def run(question, documents, value, expected):
    answer = generate(question, limit=value)
    return dict(answer=answer, input_tokens=tokenizer().encode(question),
                trace=["FLAN-T5 Small on CPU", f"Greedy decoding, budget {value} tokens"])


if __name__ == "__main__":
    cli(1, run)
