"""Publish compact outputs and replay all bilingual scores against frozen candidates."""
import argparse
import hashlib
import json
from pathlib import Path

from compare_qa import cases, read, decision
from qa_score import summary

OUT = Path("docs/paired-outputs.json")
TOTALS = Path("docs/paired-results.json")


def pack():
    records = {}
    for split in ("dev", "eval", "english"):
        records[split] = {}
        for model in ("small", "large"):
            policies = ["evidence", "precise"]
            if model == "large" and split != "english":
                policies.extend(["anchor", "anchor-precise"])
            for policy in policies:
                path = Path(f"reports/paired-{model}-{policy}-{split}.jsonl")
                entries = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
                anchored = policy.startswith("anchor")
                checks = {}
                if policy.endswith("precise"):
                    prefix = "verified-anchor" if anchored else "verified"
                    checks = read(f"reports/{prefix}-{model}-{split}.json")
                tasks = list(cases(split, anchored))
                if len(tasks) != len(entries):
                    raise ValueError("Incomplete run")
                values = {}
                for (task, ids), row in zip(tasks, entries):
                    passages = [task["passages"][key] for key in ids]
                    digest = hashlib.sha256(json.dumps([task["query"], passages]).encode()).hexdigest()
                    if row["id"] != task["id"] or row["ids"] != ids or row["fingerprint"] != digest:
                        raise ValueError("Context mismatch")
                    output = row["output"].copy()
                    if policy.endswith("precise"):
                        output["verified"] = checks[row["id"]]
                    values[row["id"]] = output
                records[split][model + "/" + policy] = values
    return records


def replay(records):
    totals = {}
    for split, runs in records.items():
        totals[split] = {}
        ordinary = list(cases(split))
        anchored = list(cases(split, True)) if split != "english" else []
        for name, results in runs.items():
            tasks = anchored if "/anchor" in name else ordinary
            if set(results) != {t["id"] for t, _ in tasks}:
                raise ValueError("Missing or unexpected item")
            for verify in ([False, True] if name.endswith("precise") else [False]):
                items = []
                for task, ids in tasks:
                    output = results[task["id"]]
                    if verify and not output["verified"]:
                        output = dict(answer="", source=0)
                    items.append(decision(task, dict(ids=ids, output=output)))
                metrics = summary(items)
                metrics.pop("literal_in_citation")
                key = name + ("+check" if verify else "")
                totals[split][key] = metrics
                print(split, key, *(str(m["numerator"]) + "/" + str(m["denominator"])
                                   for m in metrics.values()))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    records = pack() if args.publish else read(OUT)
    totals = replay(records)
    if args.publish:
        OUT.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf8")
        TOTALS.write_text(json.dumps(totals, indent=2), encoding="utf8")
    elif totals != read(TOTALS):
        raise ValueError("Metric replay failed")
