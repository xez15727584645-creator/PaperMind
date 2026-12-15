"""ASGI entry point for the browser and asynchronous research API."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import tempfile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app import DB, LIMIT, ROOT, Library, ask
from jobs import HEARTBEAT, STREAM, URL, WORKERS, job_key, submit
from research import Workflow
from sessions import Sessions
from workflow_graph import initial


@asynccontextmanager
async def lifespan(app):
    app.state.sessions = Sessions(Library(DB))
    app.state.redis = Redis.from_url(URL, decode_responses=True, socket_connect_timeout=3,
                                     socket_timeout=5)
    yield
    await app.state.redis.aclose()


api = FastAPI(title="PaperMind", docs_url="/api/docs", redoc_url=None, lifespan=lifespan)
api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@api.middleware("http")
async def local_browser(request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
        return JSONResponse({"error": "Cross-origin request blocked"}, 403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@api.exception_handler(RedisError)
async def unavailable(request, exc):
    return JSONResponse({"error": "Redis unavailable"}, 503)


@api.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse({"error": str(exc)}, 400)


async def body(request, raw=False):
    value = bytearray()
    async for chunk in request.stream():
        if len(value) + len(chunk) > LIMIT:
            raise HTTPException(413, "32 MiB limit")
        value.extend(chunk)
    if raw:
        return bytes(value)
    data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    for key in ("query", "project", "model", "scope", "id"):
        if key in data and not isinstance(data[key], str):
            raise ValueError(f"Invalid {key}")
    return data


@api.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@api.get("/health")
async def health(request: Request):
    client = request.app.state.redis
    slots = await client.mget([f"{HEARTBEAT}:{i}" for i in range(WORKERS)])
    live = sum(bool(s) for s in slots)
    state = "busy" if "busy" in slots else "idle" if live else None
    return JSONResponse(dict(worker=state, workers=live, configured=WORKERS, slots=slots,
                             outstanding=await client.xlen(STREAM)), 200 if live else 503)


@api.get("/docs")
def documents(request: Request):
    with request.app.state.sessions.library.connect() as db:
        return [dict(id=i, name=n) for i, n in db.execute("SELECT id,name FROM docs ORDER BY rowid DESC")]


@api.get("/file/{ident}")
def file(request: Request, ident: str):
    with request.app.state.sessions.library.connect() as db:
        row = db.execute("SELECT name,body FROM docs WHERE id=?", (ident,)).fetchone()
    if not row:
        raise HTTPException(404)
    return Response(row[1], media_type="application/pdf" if row[0].lower().endswith(".pdf") else "text/plain")


@api.post("/add/{name}")
async def upload(request: Request, name: str):
    raw = await body(request, raw=True)
    return await asyncio.to_thread(request.app.state.sessions.library.add, Path(name).name, raw)


def demo():
    with tempfile.TemporaryDirectory() as folder:
        lib = Library(Path(folder) / "demo.db")
        lib.add("notes.md", (ROOT / "demo/notes.md").read_bytes())
        return Workflow(lib).run(json.loads((ROOT / "demo/task.json").read_text(encoding="utf8")))


@api.post("/demo")
async def example():
    return await asyncio.to_thread(demo)


@api.post("/search")
async def search(request: Request):
    data = await body(request)
    lib = request.app.state.sessions.library
    hits = await asyncio.to_thread(lib.find, data.get("query", ""), data.get("scope", ""))
    result = dict(hits=hits)
    if hits and data.get("model"):
        try:
            result["items"] = await asyncio.to_thread(ask, data["query"], hits, data["model"])
        except Exception:
            result["warning"] = "模型不可用，已保留检索结果"
    return result


@api.post("/research", status_code=202)
@api.post("/resume", status_code=202)
async def enqueue(request: Request):
    data = await body(request)
    sessions = request.app.state.sessions
    action = request.url.path[1:]
    sessions.namespace(data)
    if action == "resume":
        if not data.get("id"):
            raise ValueError("Missing report ID")
        await asyncio.to_thread(sessions.lookup, data)
    else:
        if not data.get("query"):
            raise ValueError("Missing query")
        initial(data)
    job, status = await submit(request.app.state.redis, action, data, request.headers.get("Idempotency-Key"))
    if status == "full":
        return JSONResponse({"error": "任务队列已满，请稍后重试"}, 429, {"Retry-After": "2"})
    if status == "conflict":
        return JSONResponse({"error": "Idempotency-Key reused with different input"}, 409)
    return {"ticket": job, "poll": "/jobs/" + job}


@api.get("/jobs/{ticket}")
async def status(request: Request, ticket: str):
    if not re.fullmatch(r"[a-f0-9]{32,64}", ticket):
        raise HTTPException(404)
    row = await request.app.state.redis.hgetall(job_key(ticket))
    if not row:
        raise HTTPException(404, "Task expired or unknown")
    output = dict(ticket=ticket, status=row["status"], consumer=row.get("consumer"))
    if "result" in row:
        output.update(result=json.loads(row["result"]),
                      queue_ms=1000 * (float(row["started"]) - float(row["queued"])),
                      work_ms=1000 * (float(row["finished"]) - float(row["started"])))
    return output


@api.post("/history")
@api.post("/memory")
@api.post("/delete-report")
@api.post("/remove")
async def manage(request: Request):
    data = await body(request)
    sessions = request.app.state.sessions
    if request.url.path in ("/remove", "/delete-report") and not data.get("id"):
        raise ValueError("Missing ID")

    def remove(data):
        with sessions.exclusive(), sessions.library.connect() as db:
            db.execute("DELETE FROM docs WHERE id=?", (data["id"],))
        return {}

    actions = {"/history": sessions.history, "/memory": sessions.remember,
               "/delete-report": sessions.delete, "/remove": remove}
    return await asyncio.to_thread(actions[request.url.path], data)
