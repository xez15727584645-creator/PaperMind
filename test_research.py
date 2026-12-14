from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

from app import Library
from research import Workflow, evaluate, generate, verified


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.library = Library(Path(folder.name) / "test.db")
        self.library.add("notes.md", Path("demo/notes.md").read_bytes())
        self.task = {"model": "fixture", "query": "FDE"}
        self.item = {"source": 1, "claim": "FDE measures final displacement",
                     "quote": "FDE measures the final displacement"}

    def test_revision_and_quote_gate(self):
        calls = []

        def fake(model, role, instruction, data):
            calls.append(role)
            if role == "Planner":
                return {"queries": ["终点误差"]}
            if role == "Reviewer":
                if calls.count(role) == 1:
                    return {"approved": [], "feedback": "revise"}
                return {"approved": [1]}
            if role == "Writer" and calls.count(role) == 2:
                self.assertEqual(data["feedback"], "revise")
            return {"items": [dict(self.item, quote="invented text"), self.item]}

        result = Workflow(self.library, fake).run(self.task)
        self.assertEqual(calls, ["Planner", "Reader", "Writer", "Reviewer", "Writer", "Reviewer"])
        self.assertEqual(result["claims"], [self.item])
        self.assertEqual([hit["para"] for hit in result["hits"]], [1, 2])

    def test_no_evidence(self):
        result = Workflow(self.library).run({"query": "quantum"})
        self.assertEqual(result["claims"], [])
        self.assertEqual(result["hits"], [])

    def test_quote_ids(self):
        bad = [dict(self.item, source=x) for x in (False, 0, 2, -1)]
        self.assertFalse(verified(bad, [{"text": self.item["quote"]}]))

    def test_model_offline(self):
        def down(*args):
            raise ConnectionError()
        result = Workflow(self.library, down).run(self.task)
        self.assertEqual(result["trace"][0]["status"], "error")
        self.assertTrue(result["hits"])
        self.assertFalse(result["claims"])

    @patch("research.urllib.request.urlopen")
    def test_ollama_adapter(self, opener):
        opener.return_value.__enter__.return_value.read.return_value = b'{"response":"{}"}'
        self.assertEqual(generate("fixture", "Reader", "read", {"x": 1}), {})
        self.assertEqual(opener.call_args.args[0].full_url, "http://127.0.0.1:11434/api/generate")

    @patch("research.crossref")
    def test_opt_in_retry(self, lookup):
        workflow = Workflow(self.library)
        workflow.run({"query": "FDE"})
        lookup.assert_not_called()
        lookup.side_effect = [TimeoutError(), [{"doi": "10.9999/demo"}]]
        result = workflow.run({"query": "FDE", "online": True})
        self.assertEqual([e["status"] for e in result["trace"] if e["tool"] == "crossref"],
                         ["error", "ok"])
        self.assertEqual(result["audit"]["raw_count"], 1)

    def test_mcp_and_contract(self):
        task = json.loads(Path("demo/task.json").read_text(encoding="utf8"))
        spec = json.loads(Path("demo/contract.json").read_text(encoding="utf8"))
        result = Workflow(self.library).run(task)
        self.assertTrue(evaluate(spec, result["trace"])["passed"])
        self.assertEqual(result["experiment"]["comparison"]["delta"]["latency_ms"], -6)
        self.assertEqual(result["audit"]["duplicate_groups"][0]["conflicts"], ["year"])
        task["constraints"]["limit"] = 1
        result = Workflow(self.library).run(task)
        self.assertIsNone(result["experiment"]["winner"])
        self.assertFalse(evaluate(spec, result["trace"])["passed"])

    def test_weights(self):
        task = {"query": "FDE", "signatures": {"target": {"x": [2]}, "checkpoint": {"module.x": [2]}}}
        weights = Workflow(self.library).run(task)["weights"]
        self.assertEqual(weights["matched_keys"], 0)
        self.assertEqual(weights["prefix_preview"]["after"]["matched_keys"], 1)

    def test_rejection_stops(self):
        def reject(model, role, *args):
            if role == "Planner":
                return {"queries": []}
            if role == "Reviewer":
                return {"approved": []}
            return {"items": [self.item]}
        result = Workflow(self.library, reject).run(self.task)
        self.assertEqual(result["claims"], [])
        self.assertEqual(sum(e["tool"] == "reviewer" for e in result["trace"]), 2)
