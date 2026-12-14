"""Select reciprocal rank blending weights using tuning articles only."""
import json
from pathlib import Path
import numpy as np
from neural import encode, fuse, rerank, blend
from search import rank, tokens
from qa_dataset import dataset


def rankings(split):
    tasks = list(dataset(split))
    passages = {k: text for task in tasks for k, text in task["passages"].items()}
    vectors = dict(zip(passages, encode(list(passages.values()))))
    queries = encode([task["query"] for task in tasks])
    for task, vector in zip(tasks, queries):
        texts = task["passages"]
        chunks = [(k, text, tokens(text)) for k, text in texts.items()]
        bm25 = [k for _, k, _ in rank(chunks, task["query"])]
        dense = sorted(texts, key=lambda k: float(vectors[k] @ vector), reverse=True)
        hybrid = fuse([bm25, dense])
        cross = rerank(task["query"], hybrid, texts.get)
        yield dict(id=task["id"], hybrid=hybrid, cross=cross, gold=task["gold"])


if __name__ == "__main__":
    rows = list(rankings("tune"))
    scores = {}
    for weight in (0, .25, .5, .75, 1):
        positions = [blend(r["hybrid"], r["cross"], weight).index(r["gold"]) + 1 for r in rows]
        scores[weight] = float(np.mean([1 / p if p <= 10 else 0 for p in positions]))
    best = max(scores, key=scores.get)
    if best != .5:
        raise ValueError("Calibration drifted from the released weight; inspect model versions and batch settings")
    print(scores, best, flush=True)
    Path("reports/qa-tune.json").write_text(json.dumps(dict(scores=scores, weight=best)))
    with Path("reports/qa-ranks.jsonl").open("w") as stream:
        for row in rankings("eval"):
            print(json.dumps(row), file=stream, flush=True)
