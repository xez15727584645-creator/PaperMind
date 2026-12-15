"""Isolated real-Redis fault tests. Run as a separate process, never against a live worker."""
import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

import redis
from redis.asyncio import Redis

from app import Library
import jobs
from sessions import Sessions


async def check():
    stream = "test:" + uuid4().hex
    jobs.STREAM = stream
    jobs.MAX_JOBS = 1
    client = Redis.from_url(jobs.URL, decode_responses=True)
    worker = redis.Redis.from_url(jobs.URL, decode_responses=True)
    try:
        jobs.ensure_group(worker)
        task = dict(query="evidence", pause=True)
        token = uuid4().hex
        tickets = await asyncio.gather(*(jobs.submit(client, "research", task, token) for _ in range(12)))
        assert len(set(ticket for ticket, _ in tickets)) == 1
        assert sum(status == "accepted" for _, status in tickets) == 1
        assert (await jobs.submit(client, "research", task))[1] == "full"
        assert (await jobs.submit(client, "research", dict(query="other"), token))[1] == "conflict"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.db"
            store = Sessions(Library(path))
            store.library.add("a.txt", b"evidence under test")
            child = """
import json, os, redis, sys
from pathlib import Path
from app import Library
from sessions import Sessions
import jobs
jobs.STREAM = sys.argv[1]
worker = redis.Redis.from_url(jobs.URL, decode_responses=True)
_, fields = jobs.receive(worker)
_, data = json.loads(fields["body"])
Sessions(Library(Path(sys.argv[2]))).start(data, dispatch_id=fields["dispatch"])
os._exit(72)
"""
            result = subprocess.run([sys.executable, "-c", child, stream, str(path)], timeout=45)
            assert result.returncode == 72
            assert worker.xpending(stream, jobs.GROUP)["pending"] == 1
            jobs.process(worker, store, jobs.receive(worker))
            assert worker.xlen(stream) == 0 and worker.xpending(stream, jobs.GROUP)["pending"] == 0
            assert len(store.history(task)["jobs"]) == 1
            assert worker.hget(jobs.job_key(tickets[0][0]), "status") == "paused"
            assert worker.ttl(jobs.job_key(tickets[0][0])) > 0
            # An active slot cannot lose a message, even if it has been busy for a long time.
            extra, status = await jobs.submit(client, "research", task)
            assert status == "accepted"
            with jobs.slot_lock(path, 3) as lock:
                message = jobs.receive(worker, consumer=jobs.consumer_name(3))
                assert message[1]["job"] == extra
                jobs.recover_retired(worker, path, 3)
                assert worker.xpending_range(stream, jobs.GROUP, "-", "+", 1)[0]["consumer"] == "worker-3"
            lock.close()
            jobs.recover_retired(worker, path, 3)
            recovered = jobs.receive(worker)
            assert recovered[0] == message[0]
            jobs.process(worker, store, recovered)
            assert worker.xpending(stream, jobs.GROUP)["pending"] == 0
            print("PASS active ownership and retired worker recovery")
            print("PASS concurrent dedup, conflict, capacity, pre-ACK crash recovery, TTL")
    finally:
        for key in worker.scan_iter(match=stream + "*"):
            worker.delete(key)
        worker.close()
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(check())
