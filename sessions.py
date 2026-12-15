"""Local project memory and resumable LangGraph reports."""
from contextlib import closing, contextmanager
import hashlib
import json
import sqlite3
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver

from research import Workflow, generate
from workflow_graph import build, initial


class Sessions:
    def __init__(self, library, llm=generate):
        self.library = library
        self.llm = llm
        with library.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, scope TEXT NOT NULL,
                    question TEXT NOT NULL, initial TEXT, status TEXT, detail TEXT,
                    created TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS memories (
                    report TEXT PRIMARY KEY REFERENCES reports(id) ON DELETE CASCADE,
                    note TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS preferences (
                    project TEXT, scope TEXT, note TEXT, PRIMARY KEY(project, scope));
            """)

    @contextmanager
    def exclusive(self):
        # A separate SQLite lock file releases automatically on process death.
        # The library remains readable during inference.
        path = str(self.library.path) + ".lock.db"
        lock = sqlite3.connect(path, timeout=0)
        try:
            try:
                lock.execute("BEGIN EXCLUSIVE")
            except sqlite3.OperationalError as exc:
                raise ValueError("另一个研究任务正在运行，请稍后重试。") from exc
            yield
        finally:
            lock.close()

    @contextmanager
    def execution(self, job):
        # Shared read transactions coexist; maintenance takes the exclusive lock.
        with closing(sqlite3.connect(str(self.library.path) + ".lock.db", timeout=0)) as gate:
            try:
                gate.execute("BEGIN")
                gate.execute("SELECT count(*) FROM sqlite_master").fetchone()
            except sqlite3.OperationalError as exc:
                raise ValueError("文献库正在维护，请稍后重试。") from exc
            # A bounded set of stripes serializes identical report IDs across processes.
            stripe = hashlib.sha256(job.encode()).hexdigest()[:2]
            path = str(self.library.path) + ".report-" + stripe + ".db"
            with closing(sqlite3.connect(path, timeout=180)) as lock:
                lock.execute("BEGIN IMMEDIATE")
                yield

    @staticmethod
    def namespace(data):
        project = data.get("project", "").strip() or "默认项目"
        if len(project) > 80:
            raise ValueError("项目名称最多 80 个字符")
        return project, data.get("scope", "")

    def history(self, data):
        namespace = self.namespace(data)
        with self.library.connect() as db:
            db.row_factory = sqlite3.Row
            jobs = db.execute("""SELECT id,question,status,detail,created FROM reports
                WHERE project=? AND scope=? ORDER BY rowid DESC""", namespace).fetchall()
            notes = db.execute("""SELECT note FROM memories JOIN reports ON report=id
                WHERE project=? AND scope=? ORDER BY reports.rowid DESC LIMIT 3""", namespace)
            memory = [row[0] for row in notes]
            pref = db.execute("SELECT note FROM preferences WHERE project=? AND scope=?", namespace).fetchone()
            projects = db.execute("SELECT project FROM reports UNION SELECT project FROM preferences")
            archived = db.execute("""SELECT DISTINCT scope FROM reports
                WHERE project=? AND scope!='' AND scope NOT IN (SELECT id FROM docs)""", (namespace[0],))
            return dict(jobs=[dict(row) for row in jobs], memory=memory,
                        archived=[row[0] for row in archived],
                        note=pref[0] if pref else "", projects=[row[0] for row in projects])

    def remember(self, data):
        namespace = self.namespace(data)
        note = data.get("note", "").strip()
        if len(note) > 800:
            raise ValueError("研究偏好最多 800 个字符")
        with self.exclusive(), self.library.connect() as db:
            if data.get("clear"):
                db.execute("""DELETE FROM memories WHERE report IN
                    (SELECT id FROM reports WHERE project=? AND scope=?)""", namespace)
                db.execute("DELETE FROM preferences WHERE project=? AND scope=?", namespace)
            else:
                db.execute("INSERT OR REPLACE INTO preferences VALUES(?,?,?)", (*namespace, note))
        return self.history(data)

    def start(self, data, dispatch_id=None):
        job = dispatch_id or uuid4().hex
        with self.execution(job):
            project, scope = self.namespace(data)
            if dispatch_id:
                with self.library.connect() as db:
                    existing = db.execute("SELECT status FROM reports WHERE id=?", (dispatch_id,)).fetchone()
                if existing:
                    seed = self.lookup(dict(data, id=dispatch_id))
                    if existing[0] in ("paused", "done", "failed"):
                        with SqliteSaver.from_conn_string(str(self.library.path)) as saver:
                            graph = build(Workflow(self.library, self.llm), saver)
                            snapshot = graph.get_state({"configurable": {"thread_id": dispatch_id}})
                            return dict((snapshot.values or seed)["output"], job=dispatch_id,
                                        status=existing[0], next_steps=list(snapshot.next))
                    return self._advance(dispatch_id, seed, data.get("pause") is True)
            with self.library.connect() as db:
                if scope and not db.execute("SELECT 1 FROM docs WHERE id=?", (scope,)).fetchone():
                    raise ValueError("原文已移除，此范围仅供查看历史任务。")
            memory = []
            if data.get("model") and not data.get("short_qa") and data.get("use_memory", True):
                saved = self.history(data)
                memory = [s for s in [saved["note"], *saved["memory"]] if s]
            state = initial(data, memory)
            with self.library.connect() as db:
                db.execute("""INSERT INTO reports(id,project,scope,question,initial,status,detail)
                            VALUES(?,?,?,?,?,'pending','')""",
                           (job, project, scope, state["output"]["query"], json.dumps(state)))
            return self._advance(job, state, data.get("pause") is True)

    def lookup(self, data):
        with self.library.connect() as db:
            row = db.execute("""SELECT initial FROM reports WHERE id=? AND project=? AND scope=?""",
                             (data["id"], *self.namespace(data))).fetchone()
        if not row:
            raise ValueError("任务不存在或与当前项目、文献范围不符。")
        return json.loads(row[0]) if row[0] else None

    def resume(self, data):
        with self.execution(data["id"]):
            return self._advance(data["id"], self.lookup(data), False)

    def _advance(self, job, seed, pause):
        config = {"configurable": {"thread_id": job}}
        with SqliteSaver.from_conn_string(str(self.library.path)) as saver:
            graph = build(Workflow(self.library, self.llm), saver)
            snapshot = graph.get_state(config)
            if snapshot.values and not snapshot.next and seed is None:
                return dict(snapshot.values["output"], job=job, status="done")
            if not snapshot.values and seed is None:
                raise ValueError("找不到任务检查点")
            try:
                if not snapshot.values or snapshot.next:
                    graph.invoke(None if snapshot.values else seed, config,
                                 interrupt_after=["tools"] if pause else None, durability="sync")
                snapshot = graph.get_state(config)
                status = "paused" if snapshot.next else "done"
                detail = ""
            except Exception as exc:
                snapshot = graph.get_state(config)
                status, detail = "failed", str(exc)[:300]
            state = snapshot.values or seed
            output = state["output"]
            next_step = list(snapshot.next)
            with self.library.connect() as db:
                db.execute("""UPDATE reports SET status=?,detail=?,
                    initial=CASE WHEN ?='done' THEN NULL ELSE initial END WHERE id=?""",
                           (status, detail, status, job))
                if (status == "done" and output["claims"] and not state["short"]
                        and state["data"].get("use_memory", True)):
                    note = output["query"][:160] + " → " + output["claims"][0]["claim"][:280]
                    db.execute("INSERT OR IGNORE INTO memories VALUES(?,?)", (job, note))
            return dict(output, status=status, job=job, detail=detail, next_steps=next_step)

    def delete(self, data):
        with self.exclusive():
            self.lookup(data)
            with SqliteSaver.from_conn_string(str(self.library.path)) as saver:
                saver.delete_thread(data["id"])
            with self.library.connect() as db:
                db.execute("DELETE FROM reports WHERE id=?", (data["id"],))
        return self.history(data)
