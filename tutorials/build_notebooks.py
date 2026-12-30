"""Keep the guided notebook examples and web exercises in sync."""
import nbformat as nb

from runner import GUIDE, ROOT

EXPERIMENTS = [
    'compare = {"value": 2}',
    'compare = {"documents": ["The capital of France is Lyon."]}',
    'compare = {"value": 0, "question": "What is the entry password?"}',
    'compare = {"question": "18 * 7"}',
    'compare = {"question": "Who built the first lighthouse?", "value": 3}',
    'compare = {"documents": ["The access code is MANGO.", "The access code is PEACH."]}',
    'compare = {"expected": "PLUM"}',
    'compare = {"documents": ["The access code is PLUM."]}',
]

SETUP = """from pathlib import Path
import sys
from pprint import pprint

root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "tutorials/runner.py").exists())
sys.path.insert(0, str(root / "tutorials"))
from runner import DEFAULT_DOCS, execute"""


def build():
    for i, lesson in enumerate(GUIDE, 1):
        file = ROOT / lesson["file"]
        cells = [
            nb.v4.new_markdown_cell(f"# {i}. {lesson['title']}\n\n{lesson['concept']}\n\n"
                                    "Select the project Python environment. Download the weights once using the setup guide."),
            nb.v4.new_code_cell(SETUP),
            nb.v4.new_markdown_cell("## Inspect the implementation\n\nOpen the source, predict the answer, then run the baseline."),
            nb.v4.new_code_cell(f'print((root / "tutorials/{lesson["file"]}").read_text(encoding="utf8"))'),
            nb.v4.new_code_cell(f'inputs = dict(question={lesson["question"]!r}, documents=DEFAULT_DOCS.copy(), '
                                f'value={lesson["value"]}, expected="MANGO")\n'
                                f'baseline = execute({i}, inputs)\npprint(baseline)'),
            nb.v4.new_markdown_cell(f"## Controlled experiment\n\n{lesson['task']}"),
            nb.v4.new_code_cell(EXPERIMENTS[i-1] + f"\nexperiment = execute({i}, inputs | compare)\n"
                                'pprint(experiment)\nprint("Original:", baseline["answer"])'),
            nb.v4.new_markdown_cell("## Record your finding\n\nWhat changed? Which intermediate value explains the result? Add a case that might break the approach.")
        ]
        notebook = nb.v4.new_notebook(cells=cells, metadata={"kernelspec": {
            "name": "python3", "display_name": "Python 3", "language": "python"}})
        for n, cell in enumerate(cells):
            cell.id = f"lab-{i}-cell-{n}"
        nb.write(notebook, file.with_suffix(".ipynb"))


if __name__ == "__main__":
    build()
