"""Deterministic SQuAD 2.0 passage packs with article-disjoint tuning."""
import hashlib
import json
from pathlib import Path
import random

from search import rank, tokens

ARCHIVE = Path("reports/squad.json")
DIGEST = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"


def dataset(split):
    if split not in ("tune", "eval"):
        raise ValueError("Unknown partition")
    raw = ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected SQuAD 2.0 checksum")
    articles = json.loads(raw)["data"]
    articles = articles[:10] if split == "tune" else articles[10:]
    corpus = {}
    tasks = []
    rng = random.Random(42)
    for article in articles:
        pools = {False: [], True: []}
        for i, para in enumerate(article["paragraphs"]):
            key = f"{article['title']}:{i}"
            corpus[key] = para["context"]
            for qa in para["qas"]:
                pools[qa["is_impossible"]].append((key, qa))
        tasks.extend(rng.sample(pools[False], 8 if split == "tune" else 3))
        if split == "eval":
            tasks.extend(rng.sample(pools[True], 2))
    chunks = [(key, text, tokens(text)) for key, text in corpus.items()]
    for key, qa in tasks:
        others = [c for c in chunks if c[0].rsplit(":", 1)[0] != key.rsplit(":", 1)[0]]
        ordered = [k for _, k, _ in rank(others, qa["question"])]
        seen = set(ordered)
        pool = [key] + (ordered + [c[0] for c in others if c[0] not in seen])[:19]
        rng.shuffle(pool)
        yield dict(id=qa["id"], query=qa["question"], gold=key,
                   answers=[a["text"] for a in qa["answers"]],
                   passages={k: corpus[k] for k in pool})
