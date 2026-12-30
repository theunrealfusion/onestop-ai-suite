import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from inference import embed, generate, tokenizer
from retrieval import agent, rank
from runner import execute, inputs, GUIDE, ROOT, DEFAULT_DOCS


class Labs(unittest.TestCase):
    def test_cli_from_another_directory(self):
        for i, lesson in enumerate(GUIDE, 1):
            with self.subTest(lab=i):
                output = subprocess.check_output([sys.executable, str(ROOT / lesson["file"])],
                                                 cwd=ROOT.parent, timeout=60)
                data = json.loads(output)
                self.assertTrue(data["trace"])
                self.assertTrue(data["answer"].strip())

    def test_budget(self):
        question = GUIDE[0]["question"]
        self.assertIn("Haus", generate(question))
        self.assertLessEqual(len(tokenizer().encode(generate(question, 2))), 2)

    def test_embeddings(self):
        vector = embed("This is a test.")
        self.assertEqual(vector.shape, (384,))
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1, places=5)

    def test_rag_reads_new_evidence(self):
        self.assertEqual(execute(2, {})["matches"], [2])
        result = execute(2, {"documents": ["The capital of France is Lyon."]})
        self.assertIn("Lyon", result["answer"])
        self.assertEqual(result["sources"], [1])

    def test_hybrid(self):
        for weight, field in [(0, "coverage"), (1, "cosine")]:
            hits = rank("access code", DEFAULT_DOCS, weight)
            self.assertEqual(hits[0]["source"], 1)
            for h in hits:
                self.assertEqual(h["score"], h[field])

    def test_tools(self):
        self.assertEqual(agent("18 * 7", DEFAULT_DOCS)["answer"], "126")
        self.assertIn("zero", agent("9 / 0", DEFAULT_DOCS)["answer"])
        self.assertEqual(execute(4, {})["matches"], [1])

    def test_budget_and_abstention(self):
        result = execute(5, {"question": "Who built the first lighthouse?", "value": 2})
        self.assertEqual(result["answer"], "Insufficient evidence")
        self.assertEqual(len({h["source"] for h in result["hits"]}), 2)

    def test_conflict(self):
        result = execute(6, {"documents": ["The access code is MANGO.", "The access code is PEACH."]})
        self.assertIn("Conflicting", result["answer"])

    def test_evaluation(self):
        cases = execute(7, {"expected":"WRONG"})["cases"]
        self.assertTrue(all(r["retrieved"] for r in cases))
        self.assertEqual([r["exact"] for r in cases], [False, True, True])

    def test_api(self):
        self.assertEqual(execute(8, {})["metrics"], {"queries":2, "cache_hits":1})
        from main import create_app, TestClient
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "check.db"
            with TestClient(create_app(db)) as client:
                payload = {"question":"What is the access code?"}
                self.assertEqual(client.post("/query", json=payload).status_code, 422)
                for code in ["MANGO", "PEACH"]:
                    client.put("/documents", json={"documents":[f"The access code is {code}."]}).raise_for_status()
                    response = client.post("/query", json=payload).json()
                    self.assertFalse(response["cached"])
                    self.assertIn(code, response["answer"])
                self.assertEqual(client.post("/query", json={"question":" "}).status_code, 422)
            with TestClient(create_app(db)) as reopened:
                self.assertEqual(reopened.get("/health").json()["documents"], 1)

    def test_limits(self):
        for num, data in [(0, {}), (9, {}), (2, {"documents":[]}),
                          (5, {"value":999}), (1, {"question":" "})]:
            with self.assertRaises(ValueError):
                inputs(num, data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
