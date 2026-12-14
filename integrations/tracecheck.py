"""Check a single agent task trace against an ordered tool contract."""
import argparse
import json
import math
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def signature(event):
    if not isinstance(event, dict) or not isinstance(event.get("tool"), str) or not event["tool"]:
        raise ValueError("expected nonempty tool name")
    if not isinstance(event.get("args"), dict):
        raise ValueError("args must be an object")
    return event["tool"], canonical(event["args"])


def duration(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("expected nonnegative finite milliseconds")
    return value


def evaluate(spec, events):
    if not isinstance(spec, dict) or not isinstance(spec.get("steps"), list) or not spec["steps"]:
        raise ValueError("expected nonempty steps")
    steps = [signature(step) for step in spec["steps"]]
    retries = spec.get("max_retries", 0)
    if type(retries) is not int or retries < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    limit = duration(spec["max_ms"])
    issues, times = [], []
    current = errors = recovered = attempts = 0
    for line, event in enumerate(events, 1):
        actual = signature(event)
        times.append(duration(event["ms"]))
        if event["status"] not in ("ok", "error"):
            raise ValueError(f"invalid status at line {line}")
        if current == len(steps):
            issues.append(f"line {line}: extra tool call")
            continue
        name, args = steps[current]
        if actual[0] != name:
            issues.append(f"line {line}: expected {name}, got {actual[0]}")
            continue
        if actual[1] != args:
            issues.append(f"line {line}: wrong arguments for {name}")
            continue
        if event["status"] == "error":
            errors += 1
            attempts += 1
            if attempts > retries:
                issues.append(f"line {line}: retry allowance exceeded for {name}")
        else:
            recovered += int(attempts > 0)
            attempts = 0
            current += 1
    if current < len(steps):
        issues.append(f"unfinished step {current + 1}: {steps[current][0]}")
    elapsed = math.fsum(times)
    if elapsed > limit:
        issues.append(f"tool duration exceeds {limit} ms")
    p95 = sorted(times)[math.ceil(.95 * len(times)) - 1] if times else None
    return dict(passed=not issues, steps_completed=current, steps_required=len(steps),
                calls=len(times), matched_errors=errors, recovered_steps=recovered,
                total_ms=elapsed, p95_call_ms=p95, issues=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    opts = parser.parse_args()
    reports = []
    try:
        spec = json.loads(opts.contract.read_text(encoding="utf-8-sig"))
        for path in opts.traces:
            with path.open(encoding="utf-8-sig") as stream:
                result = evaluate(spec, (json.loads(line) for line in stream if line.strip()))
            reports.append(dict(file=str(path), **result))
    except (KeyError, OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(str(error))
    passed = sum(r["passed"] for r in reports)
    print(json.dumps(dict(passed=passed, tasks=len(reports), reports=reports), indent=2))
    return int(passed != len(reports))


if __name__ == "__main__":
    raise SystemExit(main())
