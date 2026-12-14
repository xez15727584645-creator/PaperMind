"""Compare model tensor signatures without loading checkpoint weights."""
import argparse
import json
import math

import sys
from pathlib import Path


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def read_shapes(path):
    with path.open("rb") as stream:
        if path.suffix == ".safetensors":
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 64 * 1024 * 1024:
                raise ValueError("invalid or oversized safetensors header")
            raw = stream.read(length)
            if len(raw) != length:
                raise ValueError("truncated header")
        elif path.suffix == ".json":
            raw = stream.read()
        else:
            raise ValueError("expected .json or .safetensors")
    data = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("expected an object")
    if path.suffix == ".safetensors":
        data.pop("__metadata__", None)
        data = {k: v.get("shape") if isinstance(v, dict) else None
                for k, v in data.items()}
    if not data:
        raise ValueError("empty tensor signature")
    for name, shape in data.items():
        if not name or not isinstance(shape, list) or any(
            type(dim) is not int or dim < 0 for dim in shape
        ):
            raise ValueError(f"invalid tensor signature: {name!r}")
    return data


def compare(expected, actual):
    common = expected.keys() & actual.keys()
    matched = {k for k in common if expected[k] == actual[k]}
    mismatches = {
        k: {"expected": expected[k], "actual": actual[k]}
        for k in sorted(common - matched)
    }
    return {
        "matched_keys": len(matched),
        "expected_keys": len(expected),
        "matched_elements": sum(math.prod(expected[k]) for k in matched),
        "expected_elements": sum(math.prod(v) for v in expected.values()),
        "missing": sorted(expected.keys() - actual.keys()),
        "unexpected": sorted(actual.keys() - expected.keys()),
        "shape_mismatch": mismatches,
    }


def audit(expected, actual):
    report = compare(expected, actual)
    for prefix in ("module.", "_orig_mod.", "model."):
        for side, keys, other in (("checkpoint", actual, expected),
                                  ("target", expected, actual)):
            if not all(k.startswith(prefix) for k in keys):
                continue
            stripped = {k[len(prefix):]: v for k, v in keys.items()}
            trial = compare(other, stripped) if side == "checkpoint" else compare(stripped, other)
            if trial["matched_keys"] > report["matched_keys"]:
                report["prefix_preview"] = {
                    "strip_from": side, "prefix": prefix, "after": trial
                }
                return report
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = audit(read_shapes(args.target), read_shapes(args.checkpoint))
    except (ValueError, OSError, RecursionError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Matched {report['matched_keys']}/{report['expected_keys']} tensors, "
              f"{report['matched_elements']}/{report['expected_elements']} target elements")
        for field in ("missing", "unexpected", "shape_mismatch"):
            if report[field]:
                print(field, json.dumps(report[field]))
        if "prefix_preview" in report:
            preview = report["prefix_preview"]
            print(f"Preview only: strip {preview['prefix']} from {preview['strip_from']}")
            print(json.dumps(preview["after"], indent=2))
    return int(any(report[k] for k in ("missing", "unexpected", "shape_mismatch")))


if __name__ == "__main__":
    sys.exit(main())
