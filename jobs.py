"""Bounded Redis Stream with atomic submission, acknowledgement and result retention."""
import hashlib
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
CONSUMER = "single"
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


def receive(client, timeout=1000):
    for cursor in ("0", ">"):
        streams = client.xreadgroup(GROUP, CONSUMER, {STREAM: cursor}, count=1,
                                    block=timeout if cursor == ">" else None)
        if streams and streams[0][1]:
            return streams[0][1][0]


def process(client, sessions, message):
    entry, fields = message
    job = fields["job"]
    key = job_key(job)
    started = time.time()
    client.hset(key, mapping={"started": started, "status": "running"})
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


def worker():
    from app import DB, Library
    from sessions import Sessions
    sessions = Sessions(Library(DB))
    client = redis.Redis.from_url(URL, decode_responses=True, socket_connect_timeout=3)
    # A single consumer owns this library. An interrupted delivery remains pending.
    lock = sqlite3.connect(str(DB) + ".worker.db", timeout=0)
    try:
        lock.execute("BEGIN IMMEDIATE")
        ensure_group(client)
        while True:
            client.set(HEARTBEAT, "idle", ex=15)
            message = receive(client)
            if message:
                client.set(HEARTBEAT, "busy", ex=1800)
                process(client, sessions, message)
    finally:
        lock.close()
        client.close()


if __name__ == "__main__":
    worker()
