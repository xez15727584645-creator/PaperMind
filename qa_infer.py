"""Run only the local model. Labels are never passed into the model prompt."""
import json
import argparse
from pathlib import Path

from neural import blend
from qa_dataset import dataset
from short_qa import extract_answer

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true")
    args = parser.parse_args()
    weight = json.loads(Path("reports/qa-tune.json").read_text())["weight"]
    rows = {r["id"]: r for r in map(json.loads, Path("reports/qa-ranks.jsonl").read_text().splitlines())}
    tasks = list(dataset("eval"))
    if set(rows) != {t["id"] for t in tasks}:
        raise ValueError("Incomplete rankings")
    path = Path("reports/qa-answers.jsonl" if args.legacy else "reports/qa-evidence.jsonl")
    saved = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf8").splitlines())} if path.exists() else {}
    with path.open("a", encoding="utf8") as stream:
        for i, task in enumerate(tasks, 1):
            row = rows[task["id"]]
            ids = blend(row["hybrid"], row["cross"], weight)[:2]
            if task["id"] in saved:
                if saved[task["id"]]["ids"] != ids:
                    raise ValueError("Ranking changed; use a fresh output file")
                continue
            output = extract_answer(task["query"], [task["passages"][key] for key in ids], legacy=args.legacy)
            print(json.dumps(dict(id=task["id"], ids=ids, output=output)), file=stream, flush=True)
            if i % 10 == 0:
                print(i, flush=True)
