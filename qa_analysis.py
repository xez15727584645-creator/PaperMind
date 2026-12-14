"""Replay the locked ranking policy without downloading text into the repo."""
import json
from pathlib import Path
from collections import defaultdict
from zipfile import ZipFile

import numpy as np

from benchmark import ARCHIVE, metrics
from neural import blend


def summarize(rows):
    values = defaultdict(list)
    for hybrid, cross, gold in rows:
        for key, order in [("hybrid", hybrid), ("old", cross), ("blended", blend(hybrid, cross, .5))]:
            values[key].append(metrics(order, gold))
    values = {k: np.array(v) for k, v in values.items()}
    diff = values["blended"][:, 3] - values["old"][:, 3]
    rng = np.random.default_rng(42)
    indices = rng.integers(0, len(diff), size=(10000, len(diff)))
    lo, hi = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
    return dict(count=len(diff), metrics={k: dict(zip(["Hit@1", "Recall@10", "MRR@10", "nDCG@10"],
                v.mean(axis=0).round(6).tolist())) for k, v in values.items()},
                delta_ndcg=dict(mean=float(diff.mean()), ci=[float(lo), float(hi)],
                                wins=int(sum(diff > 0)), losses=int(sum(diff < 0))))


def scifact():
    qrels = defaultdict(set)
    with ZipFile(ARCHIVE) as archive:
        for line in archive.read("scifact/qrels/test.tsv").decode().splitlines()[1:]:
            qid, key, score = line.split()
            if int(score) > 0:
                qrels[qid].add(key)
    for row in map(json.loads, Path("docs/scifact-rankings.jsonl").read_text().splitlines()):
        runs = row["rankings"]
        yield runs["Hybrid"], runs["Hybrid+Rerank"], qrels[row["id"]]


def squad():
    from qa_dataset import dataset
    tasks = {task["id"]: task for task in dataset("eval")}
    for row in map(json.loads, Path("reports/qa-ranks.jsonl").read_text().splitlines()):
        task = tasks[row["id"]]
        if task["answers"]:
            yield row["hybrid"], row["cross"], {task["gold"]}


if __name__ == "__main__":
    output = json.dumps({"SciFact": summarize(scifact()), "SQuAD": summarize(squad())}, indent=2)
    Path("reports/qa-ranking-metrics.json").write_text(output, encoding="utf8")
    print(output)
