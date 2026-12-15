"""Regression tests for per-report locking and shared checkpoint storage."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from app import Library
from sessions import Sessions


class ParallelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lib = Library(Path(tmp.name) / "library.db")
        self.lib.add("a.md", b"Evidence for testing.")
        self.sessions = Sessions(self.lib)

    def test_two_reports_share_gate_while_maintenance_waits(self):
        barrier = Barrier(2, timeout=5)

        def run(name):
            with self.sessions.execution(name):
                barrier.wait()
                with self.assertRaises(ValueError):
                    with self.sessions.exclusive():
                        self.fail("maintenance should be excluded")
                barrier.wait()

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run, ["one", "two"]))

    def test_duplicate_resume_runs_reader_once(self):
        calls = []

        def llm(model, role, instruction, data):
            calls.append(role)
            if role == "Planner":
                return {"queries": []}
            if role == "Reviewer":
                return {"approved": [1]}
            return {"items": [dict(source=1, quote="Evidence", claim="Testing")]}

        sessions = Sessions(self.lib, llm)
        paused = sessions.start(dict(model="local", query="Evidence", pause=True))
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(sessions.resume, [dict(id=paused["job"])] * 4))
        self.assertEqual(calls, ["Planner", "Reader", "Writer", "Reviewer"])
        self.assertTrue(all(r["status"] == "done" and r["claims"] for r in results))
        self.assertEqual(len(sessions.history({})["memory"]), 1)

    def test_simultaneous_cold_start(self):
        path = self.lib.path.parent / "cold.db"
        barrier = Barrier(4, timeout=10)

        def open_and_run(i):
            barrier.wait()
            library = Library(path)
            with library.connect() as db:
                self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            return Sessions(library).start(dict(query="empty", project=str(i)))["status"]

        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(open_and_run, range(4))), ["done"] * 4)

    def test_concurrent_distinct_projects(self):
        def run(i):
            data = dict(query="Evidence", project=str(i))
            result = self.sessions.start(data)
            self.assertEqual(result["status"], "done")
            return result["job"]

        with ThreadPoolExecutor(4) as pool:
            ids = list(pool.map(run, range(12)))
        self.assertEqual(len(set(ids)), 12)
        for i, job in enumerate(ids):
            self.assertEqual(self.sessions.history(dict(project=str(i)))["jobs"][0]["id"], job)
