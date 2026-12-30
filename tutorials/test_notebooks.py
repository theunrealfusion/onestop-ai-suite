import unittest

import nbformat
from nbclient import NotebookClient

from runner import ROOT, GUIDE


class Notebooks(unittest.TestCase):
    def test_execute(self):
        for lesson in GUIDE:
            path = (ROOT / lesson["file"]).with_suffix(".ipynb")
            with self.subTest(notebook=path.name):
                print(path.name, flush=True)
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                NotebookClient(notebook, timeout=90, kernel_name="python3").execute(cwd=str(path.parent))
                self.assertIn("Original:", str(notebook.cells[-2].outputs))


if __name__ == "__main__":
    unittest.main()
