"""Export auditable per-query decisions without redistributing Wikipedia passages."""
import json
from pathlib import Path
from qa_dataset import dataset
from qa_score import load_predictions, score, thresholded


def export():
    tasks = list(dataset("eval"))
    initial = load_predictions(Path("reports/qa-answers.jsonl"), tasks)
    revised = load_predictions(Path("reports/qa-evidence.jsonl"), tasks)
    logits = json.loads(Path("reports/qa-relevance.json").read_text())
    threshold = json.loads(Path("reports/qa-threshold.json").read_text())["threshold"]
    rows = []
    for task in tasks:
        qid = task["id"]
        first, second = initial[qid], revised[qid]
        if first["ids"] != second["ids"]:
            raise ValueError("Mismatched candidates")
        record = dict(id=qid, gold=task["gold"], candidates=first["ids"],
                      relevance=logits[qid], initial=first["output"], revised=second["output"])
        record["decisions"] = {
            "raw": score(task, first, False),
            "gated": score(task, first, True),
            "exploratory": score(task, thresholded(first, logits[qid], threshold), True),
            "evidence_first": score(task, second, True),
        }
        rows.append(record)
    return rows


if __name__ == "__main__":
    records = [json.dumps(row, ensure_ascii=False) for row in export()]
    Path("docs/qa-decisions.json").write_text("[\n" + ",\n".join(records) + "\n]\n", encoding="utf8")
