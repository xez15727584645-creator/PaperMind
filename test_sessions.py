import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from app import Library
from sessions import Sessions


class SessionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "library.db"
        self.library = Library(self.path)
        self.doc = self.library.add("demo.txt", b"FDE measures the final displacement.")["id"]
        self.calls = []
        self.store = Sessions(self.library, self.model)
        self.task = dict(query="FDE", model="test", project="transport")

    def model(self, model, role, instruction, data):
        self.calls.append((role, data))
        if role == "Planner":
            return {"queries": ["FDE"]}
        if role == "Reviewer":
            return {"approved": [1]}
        return {"items": [dict(source=1, quote="FDE measures the final displacement", claim="Final displacement")]}

    def test_memory_namespace_and_clear(self):
        self.store.remember(dict(self.task, note="Compare metrics"))
        first = self.store.start(self.task)
        self.assertEqual(first["status"], "done")
        fresh = Sessions(Library(self.path), self.model)
        fresh.start(dict(self.task, query="What did it measure?"))
        self.assertEqual(len(self.calls[4][1]["previous"]), 2)
        self.assertFalse(fresh.history(dict(self.task, scope=self.doc))["memory"])
        self.assertFalse(fresh.history(dict(project="other"))["jobs"])
        self.assertRaises(ValueError, fresh.resume, dict(id=first["job"], project="other"))
        fresh.start(dict(self.task, use_memory=False))
        self.assertEqual(len(fresh.history(self.task)["memory"]), 2)
        fresh.remember(dict(self.task, clear=True))
        self.assertFalse(fresh.history(self.task)["memory"])
        self.assertFalse(fresh.history(self.task)["note"])

    def test_failed_writer_retries_only_writer(self):
        def down(*args):
            if args[1] == "Writer":
                raise ConnectionError("offline")
            return self.model(*args)
        result = Sessions(self.library, down).start(self.task)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["next_steps"], ["writer"])
        ref = dict(self.task, id=result["job"])
        done = self.store.resume(ref)
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["claims"], self.store.resume(ref)["claims"])
        self.assertEqual([role for role, _ in self.calls], ["Planner", "Reader", "Writer", "Reviewer"])
        self.assertEqual(len(self.store.history(ref)["memory"]), 1)
        self.store.delete(ref)
        self.assertFalse(self.store.history(ref)["memory"])
        with self.library.connect() as db:
            for table in ("checkpoints", "writes"):
                self.assertEqual(db.execute("SELECT count(*) FROM " + table).fetchone()[0], 0)

    def test_pause_restart_in_another_process(self):
        paused = self.store.start(dict(self.task, pause=True))
        self.assertEqual(paused["next_steps"], ["reader"])
        ref = dict(id=paused["job"], project="transport")
        child = """
import json,sys
from pathlib import Path
from app import Library
from sessions import Sessions
def model(name,role,instruction,data):
    assert role != 'Planner'
    if role == 'Reviewer':
        return {'approved':[1]}
    return {'items':[{'source':1,'claim':'Distance','quote':'final displacement'}]}
result=Sessions(Library(Path(sys.argv[1])),model).resume(json.loads(sys.argv[2]))
print(json.dumps(result))
"""
        raw = subprocess.check_output([sys.executable, "-c", child, str(self.path), json.dumps(ref)], timeout=50)
        done = json.loads(raw)
        self.assertEqual(done["status"], "done")
        self.assertEqual(done["route"], ["planner","retrieve","tools","reader","writer","reviewer","finish"])
        self.assertEqual(done["claims"][0]["claim"], "Distance")

    def test_abrupt_exit(self):
        child = """
import os,sys
from pathlib import Path
from app import Library
from sessions import Sessions
def crash(name,role,instruction,data):
    if role == 'Reader':
        os._exit(71)
    return {"queries":[]}
Sessions(Library(Path(sys.argv[1])),crash).start(dict(query="FDE",model="test",project="transport"))
"""
        child_run = subprocess.run([sys.executable, "-c", child, str(self.path)], timeout=50)
        self.assertEqual(child_run.returncode, 71)
        job = self.store.history(self.task)["jobs"][0]
        done = self.store.resume(dict(self.task, id=job["id"]))
        self.assertEqual(self.calls[0][0], "Reader")
        self.assertEqual(done["status"], "done")

    def test_deleted_document_history(self):
        task = dict(self.task, scope=self.doc)
        job = self.store.start(task)
        with self.library.connect() as db:
            db.execute("DELETE FROM docs WHERE id=?", (self.doc,))
        self.assertEqual(self.store.history(self.task)["archived"], [self.doc])
        self.assertEqual(self.store.resume(dict(task, id=job["job"]))["status"], "done")
        with self.assertRaises(ValueError):
            self.store.start(task)

    def test_exclusive_and_no_hits(self):
        with self.store.exclusive():
            with self.assertRaises(ValueError):
                self.store.start(self.task)
        result = self.store.start(dict(query="nothing"))
        self.assertEqual(result["route"], ["retrieve", "tools", "finish"])
        self.assertEqual(result["status"], "done")
