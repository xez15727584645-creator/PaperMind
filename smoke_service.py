"""Run against an isolated deployment. No external LLM needed."""
import json
import sys
import time
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from uuid import uuid4

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765"


def api(path, data=None, token=None):
    headers = {"Idempotency-Key": token} if token else {}
    if isinstance(data, dict):
        data = json.dumps(data).encode()
    with urlopen(Request(base + path, data=data, headers=headers), timeout=10) as response:
        return json.load(response)


def wait(ticket):
    for _ in range(200):
        state = api(ticket["poll"])
        if "result" in state:
            return state["result"]
        time.sleep(.1)
    raise TimeoutError(ticket)


if __name__ == "__main__":
    assert api("/health")["worker"]
    project = uuid4().hex
    ident = api("/add/example.txt", b"Reliable transport evidence.")["id"]
    data = dict(project=project, scope=ident, query="transport", pause=True)
    assert api("/search", data)["hits"]
    ticket = api("/research", data, project)
    assert ticket == api("/research", data, project)
    try:
        api("/research", dict(data, query="changed"), project)
        raise AssertionError("Expected 409")
    except HTTPError as error:
        assert error.code == 409
    paused = wait(ticket)
    assert paused["status"] == "paused", paused
    ref = dict(id=paused["job"], project=project, scope=ident)
    report = wait(api("/resume", ref))
    assert report["status"] == "done" and "Reliable transport" in report["markdown"]
    assert len(api("/history", ref)["jobs"]) == 1
    assert not api("/delete-report", ref)["jobs"]
    print("FastAPI, Redis, worker, checkpoint resume and deduplication passed.")
