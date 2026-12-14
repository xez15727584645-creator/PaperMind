"""Evaluate on BEIR SciFact official test qrels with a frozen retrieval protocol."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np

from neural import encode, fuse, rerank
from search import rank, tokens

ARCHIVE = Path("reports/scifact.zip")
DIGEST = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"


def metrics(order, positive):
    ranks = [r for r, doc in enumerate(order[:10], 1) if doc in positive]
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(10, len(positive)) + 1))
    return [float(bool(ranks and ranks[0] == 1)), len(ranks) / len(positive),
            1 / ranks[0] if ranks else 0, sum(1 / math.log2(r + 1) for r in ranks) / ideal]


def main():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        sys.exit("Unexpected SciFact archive checksum")
    with ZipFile(ARCHIVE) as archive:
        def rows(name):
            return [json.loads(line) for line in archive.read("scifact/" + name).splitlines()]
        corpus = {row["_id"]: row["title"] + " " + row["text"] for row in rows("corpus.jsonl")}
        questions = {row["_id"]: row["text"] for row in rows("queries.jsonl")}
        qrels = {}
        for q, doc, score in list(csv.reader(io.StringIO(
                archive.read("scifact/qrels/test.tsv").decode()), delimiter="\t"))[1:]:
            if int(score) > 0:
                qrels.setdefault(q, set()).add(doc)
    print(len(corpus), len(qrels), flush=True)
    keys = list(corpus)
    chunks = [(key, text, tokens(text)) for key, text in corpus.items()]
    started = time.monotonic()
    vectors = encode(list(corpus.values()))
    queries = encode([questions[q] for q in qrels])
    similarities = queries @ vectors.T
    print("Embedding complete", time.monotonic() - started, flush=True)
    scores = {name: [] for name in ["BM25", "Dense", "Hybrid", "Hybrid+Rerank"]}
    with Path("reports/rankings.jsonl").open("w", encoding="utf8") as log:
        for i, (qid, relevant) in enumerate(qrels.items()):
            query = questions[qid]
            lexical = [key for _, key, _ in rank(chunks, query)[:50]]
            dense = [keys[j] for j in np.argsort(-similarities[i], kind="stable")[:50]]
            hybrid = fuse([lexical, dense])
            final = rerank(query, hybrid, corpus.get)
            runs = dict(zip(scores, [lexical, dense, hybrid, final]))
            for name, order in runs.items():
                scores[name].append(metrics(order, relevant))
            print(json.dumps({"id": qid, "rankings": {k: v[:10] for k,v in runs.items()}}), file=log)
            if (i + 1) % 50 == 0:
                print(i + 1, flush=True)
    summary = {"dataset": "BEIR/SciFact test", "documents": len(keys), "queries": len(qrels),
               "metrics": {name: dict(zip(["Hit@1", "Recall@10", "MRR@10", "nDCG@10"],
                                          np.mean(values, axis=0).round(6).tolist()))
                           for name, values in scores.items()}}
    text = json.dumps(summary, indent=2)
    print(text)
    Path("reports/metrics.json").write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()
