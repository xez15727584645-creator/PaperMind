"""Bounded Redis Stream with atomic submission, acknowledgement and result retention."""
import argparse
from contextlib import closing
import hashlib
import threading
import json
import os
import sqlite3
import time
from uuid import uuid4

import redis
from redis.asyncio import Redis

URL = os.getenv("PAPERMIND_REDIS", "redis://127.0.0.1:6379/0")
STREAM = "papermind:v1:jobs"
GROUP = "reports"
CONSUMER = "single"  # Preserve the original consumer name for slot zero.
MAX_WORKERS = 16
WORKERS = int(os.getenv("PAPERMIND_WORKERS", "4"))
if not 1 <= WORKERS <= MAX_WORKERS:
    raise ValueError("PAPERMIND_WORKERS must be between 1 and 16")
MAX_JOBS = int(os.getenv("PAPERMIND_QUEUE_LIMIT", "256"))
TTL = int(os.getenv("PAPERMIND_RESULT_TTL", "3600"))
HEARTBEAT = STREAM + ":worker"

SUBMIT = """
local old = redis.call('HGET', KEYS[2], 'digest')
if old then
    if old ~= ARGV[1] then return 'conflict' end
    return 'existing'
end
if redis.call('XLEN', KEYS[1]) >= tonumber(ARGV[4]) then return 'full' end
redis.call('XADD', KEYS[1], '*', 'job', ARGV[2], 'body', ARGV[3], 'dispatch', ARGV[6])
redis.call('HSET', KEYS[2], 'digest', ARGV[1], 'status', 'queued', 'queued', ARGV[5])
return 'accepted'
"""


def job_key(job):
    return STREAM + ":" + job


async def submit(client: Redis, action, data, token=None):
    if token and len(token) > 128:
        raise ValueError("Idempotency-Key too long")
    job = hashlib.sha256(token.encode()).hexdigest() if token else uuid4().hex
    body = json.dumps([action, data], sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(body.encode()).hexdigest()
    status = await client.eval(SUBMIT, 2, STREAM, job_key(job), digest, job, body, MAX_JOBS, time.time(), uuid4().hex)
    return job, status


def ensure_group(client):
    try:
        client.xgroup_create(STREAM, GROUP, id="0", mkstream=True)
    except redis.ResponseError as error:
        if "BUSYGROUP" not in str(error):
            raise


def receive(client, timeout=1000, consumer=CONSUMER):
    for cursor in ("0", ">"):
        streams = client.xreadgroup(GROUP, consumer, {STREAM: cursor}, count=1,
                                    block=timeout if cursor == ">" else None)
        if streams and streams[0][1]:
            return streams[0][1][0]


def process(client, sessions, message, consumer=CONSUMER):
    entry, fields = message
    job = fields["job"]
    key = job_key(job)
    started = time.time()
    client.hset(key, mapping={"consumer": consumer, "started": started, "status": "running"})
    action, data = json.loads(fields["body"])
    try:
        if action == "resume":
            result = sessions.resume(data)
        elif data.get("short_qa"):
            from research import Workflow
            result = Workflow(sessions.library).run(data)
        else:
            result = sessions.start(data, dispatch_id=fields['dispatch'])
        payload = json.dumps(result, allow_nan=False)
        status = result.get("status", "done")
    except Exception as exc:
        status = "failed"
        payload = json.dumps({"error": str(exc)[:300]})
    with client.pipeline(transaction=True) as pipe:
        pipe.hset(key, mapping={"status": status, "result": payload, "finished": time.time()})
        pipe.expire(key, TTL)
        pipe.xack(STREAM, GROUP, entry)
        pipe.xdel(STREAM, entry)
        pipe.execute()


def consumer_name(slot):
    return f"worker-{slot}" if slot else CONSUMER


def slot_lock(db, slot):
    suffix = ".worker.db" if not slot else f".worker-{slot}.db"
    lock = sqlite3.connect(str(db) + suffix, timeout=0)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError:
        lock.close()
        raise
    return lock


def recover_retired(client, db, slot):
    # Only claim when the previous owner has actually released its local lock.
    try:
        lock = slot_lock(db, slot)
    except sqlite3.OperationalError:
        return
    with closing(lock):
        pending = client.xpending_range(STREAM, GROUP, "-", "+", MAX_JOBS,
                                        consumername=consumer_name(slot))
        if pending:
            client.xclaim(STREAM, GROUP, CONSUMER, min_idle_time=0,
                          message_ids=[row["message_id"] for row in pending])


def worker(slot):
    from app import DB, Library
    from sessions import Sessions
    if not 0 <= slot < WORKERS:
        raise ValueError("Worker slot is outside the configured pool")
    sessions = Sessions(Library(DB))
    client = redis.Redis.from_url(URL, decode_responses=True, socket_connect_timeout=3,
                                  socket_timeout=8)
    consumer = consumer_name(slot)
    heartbeat = f"{HEARTBEAT}:{slot}"
    stop = threading.Event()
    busy = threading.Event()

    def refresh():
        while not stop.wait(3):
            try:
                client.set(heartbeat, "busy" if busy.is_set() else "idle", ex=12)
            except redis.RedisError:
                continue

    with closing(slot_lock(DB, slot)):
        ensure_group(client)
        client.set(heartbeat, "idle", ex=12)
        thread = threading.Thread(target=refresh, daemon=True)
        thread.start()
        next_scan = 0
        try:
            while True:
                if slot == 0 and time.monotonic() >= next_scan:
                    for owner in client.xinfo_consumers(STREAM, GROUP):
                        name = owner["name"]
                        if owner["pending"] and name.startswith("worker-") and name[7:].isdigit():
                            retired = int(name[7:])
                            if WORKERS <= retired < MAX_WORKERS:
                                recover_retired(client, DB, retired)
                    next_scan = time.monotonic() + 5
                message = receive(client, consumer=consumer)
                if message:
                    busy.set()
                    client.set(heartbeat, "busy", ex=12)
                    process(client, sessions, message, consumer)
                    busy.clear()
                    client.set(heartbeat, "idle", ex=12)
        finally:
            stop.set()
            thread.join(timeout=10)
            client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, default=0)
    worker(parser.parse_args().slot)
