import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app import Library
from research import Workflow, verified

HAS_DEPS = all(importlib.util.find_spec(name) for name in ("onnxruntime", "tokenizers", "numpy"))
HAS_MODELS = HAS_DEPS and all(Path("reports/models", role, "model_quantized.onnx").exists()
                              for role in ("encoder", "rerank"))


@unittest.skipUnless(HAS_DEPS, "install requirements-neural.txt")
class MetricsTests(unittest.TestCase):
    def test_rrf(self):
        from neural import fuse
        self.assertEqual(fuse([["a", "b"], ["b", "c"]]), ["b", "a", "c"])

    def test_blend(self):
        from neural import blend
        hybrid = list(range(12))
        cross = [1, 0, *range(2, 12)]
        self.assertEqual(blend(hybrid, cross, 0), hybrid)
        self.assertEqual(blend(hybrid, cross, 1), cross)
        self.assertEqual(blend(hybrid, cross, .5), hybrid)
        self.assertEqual(blend([], [], .5), [])

    def test_relevance(self):
        from benchmark import metrics
        self.assertEqual(metrics(["a", "b"], {"a", "b"}), [1, 1, 1, 1])
        self.assertEqual(metrics([], {"a"}), [0] * 4)
        self.assertEqual(metrics(["a", "b"], {"b", "c"})[:3], [0, .5, .5])


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.library = Library(Path(folder.name) / "temp.db")
        self.doc = self.library.add("notes.md", Path("demo/notes.md").read_bytes())["id"]

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            Workflow(self.library).run(dict(query="FDE", retrieval="missing"))

    @unittest.skipUnless(HAS_DEPS, "install requirements-neural.txt")
    def test_fallback(self):
        with patch("neural.retrieve", side_effect=FileNotFoundError("no weights")):
            result = Workflow(self.library).run(dict(query="FDE", retrieval="hybrid"))
        self.assertEqual(result["retrieval"], "bm25")
        self.assertTrue(result["warnings"])
        self.assertEqual(result["hits"][0]["para"], 1)

    @unittest.skipUnless(HAS_MODELS, "download ONNX models")
    def test_cache_scope_and_delete(self):
        from neural import retrieve
        self.library.add("other.md", b"FDE unrelated")
        for strategy in ("hybrid", "rerank"):
            hits = retrieve(self.library, ["What does FDE measure?"], self.doc, strategy)
            self.assertEqual(hits[0]["para"], 1)
            self.assertEqual({h["id"] for h in hits}, {self.doc})
        with self.library.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM minilm_v1").fetchone()[0], 4)
            db.execute("DELETE FROM docs WHERE id=?", (self.doc,))
            self.assertEqual(db.execute("SELECT COUNT(*) FROM minilm_v1").fetchone()[0], 0)

    @unittest.skipUnless(os.getenv("PAPERMIND_LIVE") == "1", "requires llama-server")
    def test_live_roles(self):
        result = Workflow(self.library).run(dict(query="What does FDE measure?",
                                                retrieval="rerank", model="local-gguf"))
        self.assertFalse(result["warnings"])
        self.assertEqual(result["retrieval"], "rerank")
        self.assertTrue(verified(result["claims"], result["hits"]))
        self.assertTrue({"planner", "reader", "writer", "reviewer"} <=
                        {e["tool"] for e in result["trace"] if e["status"] == "ok"})
