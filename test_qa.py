import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import Library
from qa_score import score, summary, f1, thresholded
from research import Workflow
from short_qa import grounded


class QARegression(unittest.TestCase):
    def setUp(self):
        self.task = dict(gold="doc1", answers=["Paris"],
                         passages={"doc1": "Paris is in France.", "doc2": "Travel to Paris."})

    def predict(self, answer, source, gate=True):
        row = dict(ids=["doc1", "doc2"], output=dict(answer=answer, source=source))
        return score(self.task, row, gate)

    def test_citation_separate_from_correctness(self):
        result = self.predict("Paris", 2)
        self.assertTrue(result["exact"])
        self.assertFalse(result["gold_source"])
        self.assertFalse(result["supported"])
        self.assertTrue(self.predict("Paris", 1)["supported"])

    def test_reject_missing_span(self):
        self.assertFalse(self.predict("London", 1)["emitted"])
        self.assertTrue(self.predict("London", 1, False)["emitted"])
        self.assertFalse(grounded(dict(answer="Paris", source=True), ["Paris"]))

    def test_no_answer(self):
        self.task["answers"] = []
        rows = [self.predict("", 0), self.predict("Paris", 1)]
        report = summary(rows)
        self.assertEqual(report["false_answer_on_unanswerable"]["rate"], .5)
        self.assertEqual(report["exact_match"]["rate"], .5)
        self.assertIsNone(report["answerable_em"]["rate"])

    def test_reject_zero_source_with_answer(self):
        self.assertFalse(self.predict("Paris", 0)["emitted"])

    def test_cutoff_uses_cited_logit(self):
        row = dict(output=dict(source=2, answer="Paris"))
        self.assertEqual(thresholded(row, [8, 3], 5)["output"]["answer"], "")
        self.assertEqual(thresholded(row, [1, 5], 5), row)

    def test_token_normalization(self):
        self.assertAlmostEqual(f1("the blue sky!", "sky"), 2/3)

    @patch("short_qa.generate", side_effect=ConnectionError())
    def test_outage_is_not_abstention(self, generator):
        with tempfile.TemporaryDirectory() as folder:
            library = Library(Path(folder) / "test.db")
            library.add("capital.md", b"Paris is in France.")
            result = Workflow(library).run(dict(query="France", short_qa=True, model="local-gguf"))
            self.assertTrue(result["hits"])
            self.assertEqual(result["trace"][-1]["status"], "error")
            self.assertIn("llama-server", result["warnings"][0])

    @patch("short_qa.generate")
    def test_product_route(self, generator):
        with tempfile.TemporaryDirectory() as folder:
            library = Library(Path(folder) / "test.db")
            library.add("capital.md", b"Paris is in France.")
            task = dict(short_qa=True, query="France", model="local-gguf", strict_qa=False)
            generator.return_value = dict(source=1, answer="Paris")
            result = Workflow(library).run(task)
            self.assertEqual(result["claims"][0]["claim"], "Paris")
            self.assertEqual([e["tool"] for e in result["trace"]], ["retrieve", "audit", "extract"])
            generator.return_value = dict(source=1, answer="London")
            self.assertFalse(Workflow(library).run(task)["claims"])

    @patch.dict("os.environ", {"PAPERMIND_MODEL": "q3.gguf"})
    @patch("short_qa.generate")
    def test_qwen3_default_checks_english_support(self, generator):
        with tempfile.TemporaryDirectory() as folder:
            library = Library(Path(folder) / "test.db")
            library.add("capital.md", b"Paris is the capital of France.")
            task = dict(short_qa=True, query="What is the capital of France?", model="local-gguf")
            for approved in (True, False):
                with self.subTest(approved=approved):
                    generator.side_effect = [dict(source=1, answer="Paris"), dict(supported=approved)]
                    result = Workflow(library).run(task)
                    self.assertEqual(bool(result["warnings"]), not approved)
                    self.assertEqual(result["trace"][-1]["status"], "ok")
                    self.assertEqual(result["trace"][-1]["tool"], "support")
                    self.assertEqual([c["claim"] for c in result["claims"]], ["Paris"] if approved else [])
