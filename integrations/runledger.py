"""Read-only experiment tools over MCP stdio, one JSON-RPC message per line."""
import argparse
import json
import math
from pathlib import Path
import sys
import time


def tool(name, description, fields):
    return dict(name=name, description=description, inputSchema=dict(
        type="object", properties=fields, required=list(fields), additionalProperties=False))


STRING = {"type": "string", "minLength": 1}
TOOLS = [
    tool("list_runs", "List run IDs and metrics with units as encoded in names.", {}),
    tool("compare_runs", "Return candidate minus baseline on shared metrics.",
         {"baseline": STRING, "candidate": STRING}),
    tool("best_under", "Maximize score subject to cost <= limit. Ties prefer lower cost.",
         {"score": STRING, "cost": STRING, "limit": {"type": "number"}}),
]


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def load(path):
    runs = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(runs, dict) or not runs:
        raise ValueError("Expected a nonempty JSON object keyed by run ID")
    for key, metrics in runs.items():
        if not key or not isinstance(metrics, dict) or not metrics or not all(
            k and number(v) for k, v in metrics.items()
        ):
            raise ValueError(f"Invalid metrics for {key}")
    return runs


def execute(runs, name, args):
    schema = next((t["inputSchema"] for t in TOOLS if t["name"] == name), None)
    if not schema or not isinstance(args, dict) or set(args) != set(schema["required"]):
        raise ValueError("Unknown tool or unexpected arguments; check tools/list")
    for key, value in args.items():
        if key == "limit":
            if not number(value):
                raise ValueError("limit must be finite")
        elif not isinstance(value, str) or not value:
            raise ValueError(f"Expected a string for {key}")
    if name == "list_runs":
        return runs
    if name == "compare_runs":
        a, b = runs[args["baseline"]], runs[args["candidate"]]
        return {"delta": {k: b[k] - a[k] for k in sorted(a.keys() & b.keys())},
                "unpaired": sorted(a.keys() ^ b.keys())}
    score, cost = args["score"], args["cost"]
    valid = [k for k, v in runs.items() if score in v and cost in v]
    if not valid:
        raise ValueError("No run has both requested metrics")
    feasible = [k for k in valid if runs[k][cost] <= args["limit"]]
    order = sorted(feasible, key=lambda k: (-runs[k][score], runs[k][cost], k))
    return {"winner": order[0] if order else None, "eligible": order,
            "missing_metrics": sorted(runs.keys() - set(valid))}


def handle(req, runs, trace):
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
    if "id" not in req:
        return
    reply = {"id": req["id"], "jsonrpc": "2.0"}
    method = req["method"]
    params = req.get("params", {})
    if not isinstance(params, dict):
        reply["error"] = {"code": -32602, "message": "Expected object params"}
    elif method == "initialize":
        reply["result"] = dict(protocolVersion="2025-06-18", capabilities={"tools": {}},
                               serverInfo={"name": "runledger", "version": "0.1.0"})
    elif method == "ping":
        reply["result"] = {}
    elif method == "tools/list":
        reply["result"] = {"tools": TOOLS}
    elif method == "tools/call":
        name, args = params.get("name"), params.get("arguments", {})
        start = time.perf_counter()
        try:
            text = json.dumps(execute(runs, name, args), allow_nan=False)
            status = "ok"
        except (ValueError, KeyError, OverflowError) as exc:
            text, status = str(exc), "error"
        reply["result"] = {"content": [{"type": "text", "text": text}], "isError": status != "ok"}
        if trace:
            event = dict(tool=name, args=args, status=status,
                         ms=round((time.perf_counter() - start) * 1000, 4))
            with trace.open("a", encoding="utf8") as stream:
                print(json.dumps(event), file=stream)
    else:
        reply["error"] = {"code": -32601, "message": "Method not found"}
    return reply


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.trace and args.runs.resolve() == args.trace.resolve():
        parser.error("Use separate paths for metrics and trace")
    runs = load(args.runs)
    sys.stdin.reconfigure(encoding="utf8")
    for line in sys.stdin:
        try:
            reply = handle(json.loads(line), runs, args.trace)
        except json.JSONDecodeError:
            reply = {"id": None, "jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}}
        if reply:
            print(json.dumps(reply), flush=True)
