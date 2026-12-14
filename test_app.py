import json
import tempfile
import threading
import unittest
import urllib.request
from io import BytesIO
from pathlib import Path
from app import server, validate


class LibraryTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.app = server(Path(tmp.name) / "test.db", 0)
        self.addCleanup(self.app.server_close)
        self.lib = self.app.library

    def test_http(self):
        threading.Thread(target=self.app.serve_forever, daemon=True).start()
        self.addCleanup(self.app.shutdown)
        root = "http://" + self.app.host

        def request(path, data=None):
            req = urllib.request.Request(root + path, data, {"Origin": root})
            with urllib.request.urlopen(req) as res:
                return res.read()

        self.assertIn(b"PaperMind", request("/"))
        doc = json.loads(request("/add/demo.txt", b"alpha beta"))
        self.assertFalse(json.loads(request("/add/b.txt", b"alpha beta"))["added"])
        self.assertEqual(request("/file/" + doc["id"]), b"alpha beta")
        hits = json.loads(request("/search", b'{"query":"alpha"}'))["hits"]
        self.assertEqual(hits[0]["name"], "demo.txt")
        request("/remove", json.dumps(doc).encode())
        self.assertEqual(self.lib.find("alpha"), [])

    def test_page(self):
        from reportlab.pdfgen.canvas import Canvas
        stream = BytesIO()
        pdf = Canvas(stream)
        for text in ("training", "validation"):
            pdf.drawString(50, 400, text)
            pdf.showPage()
        pdf.save()
        self.lib.add("demo.pdf", stream.getvalue())
        self.assertEqual(self.lib.find("validation")[0]["page"], 2)

    def test_scope(self):
        doc = self.lib.add("a.md", "行人过街".encode())
        self.lib.add("b.md", b"hello")
        self.assertFalse(self.lib.find("hello", doc["id"]))
        self.assertEqual(self.lib.find("过街")[0]["name"], "a.md")

    def test_quote(self):
        item = dict(source=1, quote="ground truth", answer="ok")
        self.assertEqual(validate({"items": [item, dict(item, source=2),
                         dict(item, quote="made up")]}, ["ground truth"]), [item])

