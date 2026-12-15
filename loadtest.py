"""Closed-loop test against a dedicated PaperMind test instance."""
import argparse
import asyncio
import json
import math
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {f"p{p}": round(ordered[math.ceil(p / 100 * len(ordered)) - 1], 2)
            for p in (50, 95, 99)}


async def task(client, data):
    start = perf_counter()
    response = await client.post("/research", json=data)
    submitted = perf_counter()
    response.raise_for_status()
    assert response.status_code == 202
    ticket = response.json()
    while perf_counter() - start < 180:
        state = (await client.get(ticket["poll"])).raise_for_status().json()
        if "result" in state:
            result = state["result"]
            if state["status"] != "done" or not result.get("hits"):
                raise RuntimeError(str(result.get("error") or result.get("detail") or state["status"]))
            if data["model"] and not result.get("claims"):
                raise RuntimeError("No reviewed claim")
            return dict(consumer=state.get("consumer"), ticket=ticket["ticket"], submit_ms=1000 * (submitted - start),
                        queue_ms=state["queue_ms"], work_ms=state["work_ms"],
                        total_ms=1000 * (perf_counter() - start))
        await asyncio.sleep(.05)
    raise TimeoutError("No result within 180 s")


async def bench(client, data, concurrency, count):
    semaphore = asyncio.Semaphore(concurrency)

    async def request():
        async with semaphore:
            try:
                return await task(client, data)
            except Exception as exc:
                return {"error": str(exc)[:150]}

    start = perf_counter()
    rows = await asyncio.gather(*(request() for _ in range(count)))
    elapsed = perf_counter() - start
    ok = [row for row in rows if "error" not in row]
    if len({row["ticket"] for row in ok}) != len(ok):
        raise ValueError("Duplicate results")
    result = dict(concurrency=concurrency, requests=count, successful=len(ok),
                  elapsed_s=round(elapsed, 3), completed_per_s=round(len(ok) / elapsed, 3))
    for field in ("submit_ms", "queue_ms", "work_ms", "total_ms"):
        result[field] = distribution([row[field] for row in ok])
    result["consumers"] = sorted({row["consumer"] for row in ok if row["consumer"]})
    result["errors"] = [r["error"] for r in rows if "error" in r]
    print(json.dumps(result), flush=True)
    return result


async def main(args):
    async with httpx.AsyncClient(base_url=args.url, timeout=30, trust_env=False) as client:
        (await client.get("/health")).raise_for_status()
        doc = await client.post("/add/bench.md", content=Path("demo/notes.md").read_bytes())
        data = dict(query="What does FDE measure?", scope=doc.raise_for_status().json()["id"],
                    project="benchmark-" + uuid4().hex, use_memory=False,
                    model="local-gguf" if args.live else "")
        await task(client, data)
        results = [await bench(client, data, n, args.count) for n in args.concurrency]
        output = dict(mode="qwen3" if args.live else "bm25", runs=results)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf8")
        if any(row["errors"] for row in results):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if min(options.concurrency) < 1 or options.count < max(options.concurrency):
        parser.error("Use 1 <= concurrency <= count")
    asyncio.run(main(options))
