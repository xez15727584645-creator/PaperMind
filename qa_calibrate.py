"""Exploratory abstention calibration using only the ten tuning articles."""
import json
from pathlib import Path
import random

import numpy as np

from neural import model
from qa_dataset import dataset


def logits(pairs):
    return np.concatenate([model("rerank").forward(pairs[i:i+8]) for i in range(0, len(pairs), 8)])


def tune():
    tasks = list(dataset("tune"))
    positives = [(t["query"], t["passages"][t["gold"]]) for t in tasks]
    from qa_dataset import ARCHIVE
    articles = json.loads(ARCHIVE.read_bytes())["data"][:10]
    rng = random.Random(42)
    negatives = []
    for article in articles:
        pool = [(qa["question"], p["context"]) for p in article["paragraphs"]
                for qa in p["qas"] if qa["is_impossible"]]
        negatives.extend(rng.sample(pool, 8))
    yes, no = logits(positives), logits(negatives)
    scores = {t: float(((yes >= t).mean() + (no < t).mean()) / 2) for t in range(-10, 11)}
    return max(scores, key=scores.get), scores


if __name__ == "__main__":
    threshold, scores = tune()
    print(threshold, scores, flush=True)
    Path("reports/qa-threshold.json").write_text(json.dumps({"threshold": threshold, "scores": scores}))
    tasks = {t["id"]: t for t in dataset("eval")}
    rows = [json.loads(line) for line in Path("reports/qa-ranks.jsonl").read_text().splitlines()]
    from neural import blend
    pairs = [(tasks[r["id"]]["query"], tasks[r["id"]]["passages"][key])
             for r in rows for key in blend(r["hybrid"], r["cross"], .5)[:2]]
    # Match interactive execution: one cited pair per inference.
    values = [float(model("rerank").forward([pair])[0]) for pair in pairs]
    Path("reports/qa-relevance.json").write_text(json.dumps(
        {r["id"]: values[2*i:2*i+2] for i,r in enumerate(rows)}))
