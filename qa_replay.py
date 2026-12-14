"""Re-score published model outputs against the original annotated passages."""
import json
from pathlib import Path

from qa_dataset import dataset
from qa_score import score, summary, thresholded


def replay(records, tasks):
    by_id = {row["id"]: row for row in records}
    if len(records) != len(tasks) or set(by_id) != {t["id"] for t in tasks}:
        raise ValueError("Incomplete or duplicate evaluation IDs")
    groups = {key: [] for key in ("raw", "gated", "exploratory", "evidence_first")}
    for task in tasks:
        record = by_id[task["id"]]
        ids = record["candidates"]
        if len(set(ids)) != 2 or record["gold"] != task["gold"]:
            raise ValueError(f"Bad passage references for {task['id']}")
        first = dict(ids=ids, output=record["initial"])
        second = dict(ids=ids, output=record["revised"])
        filtered = thresholded(first, record["relevance"], 5)
        for key, row in [("raw", first), ("gated", first), ("exploratory", filtered),
                         ("evidence_first", second)]:
            result = score(task, row, key != "raw")
            if result != record["decisions"][key]:
                raise ValueError(f"Inconsistent {key} decision for {task['id']}")
            groups[key].append(result)
    return {name: summary(rows) for name, rows in groups.items()}


if __name__ == "__main__":
    records = json.loads(Path("docs/qa-decisions.json").read_text(encoding="utf8"))
    actual = replay(records, list(dataset("eval")))
    if actual != json.loads(Path("docs/qa-metrics.json").read_text()):
        raise ValueError("Published metrics disagree with replay")
    print(f"Verified {len(records)} tasks across {len(actual)} policies")
