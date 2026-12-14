"""Paired query-level comparison from saved top-10 IDs and official qrels."""
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from benchmark import ARCHIVE, metrics


def compare(path):
    with ZipFile(ARCHIVE) as archive:
        data = archive.read("scifact/qrels/test.tsv").decode()
    relevant = defaultdict(set)
    for qid, doc, score in list(csv.reader(io.StringIO(data), delimiter="\t"))[1:]:
        if int(score) > 0:
            relevant[qid].add(doc)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(relevant) or {row["id"] for row in rows} != set(relevant):
        raise ValueError("Expected one result per test query")
    scores = defaultdict(list)
    for row in rows:
        for name, ids in row["rankings"].items():
            if len(set(ids)) != len(ids):
                raise ValueError("Duplicate document in ranking")
            scores[name].append(metrics(ids, relevant[row["id"]]))
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(rows), size=(10000, len(rows)))
    for baseline, method in [("BM25", "Hybrid"), ("Hybrid", "Hybrid+Rerank")]:
        diff = np.array(scores[method]) - np.array(scores[baseline])
        print(method, "minus", baseline)
        for index, key in enumerate(["Hit@1", "Recall@10", "MRR@10", "nDCG@10"]):
            d = diff[:, index]
            low, high = np.percentile(d[draws].mean(axis=1), [2.5, 97.5])
            print(f"{key} {d.mean():+.5f} [{low:+.5f}, {high:+.5f}] "
                  f"wins={sum(d > 0)} ties={sum(d == 0)} losses={sum(d < 0)}")


if __name__ == "__main__":
    compare(Path("reports/rankings.jsonl"))
