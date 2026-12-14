"""Local MiniLM retrieval and pairwise reranking. No implicit downloads."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent / "reports/models"


class Neural:
    def __init__(self, role):
        folder = ROOT / role
        if not (folder / "model_quantized.onnx").exists():
            raise FileNotFoundError("Run python fetch_models.py first")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_padding()
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                            options, providers=["CPUExecutionProvider"])

    def forward(self, inputs):
        batch = self.tokenizer.encode_batch(inputs)
        feed = {key: np.asarray([getattr(row, attr) for row in batch], dtype=np.int64)
                for key, attr in [("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                  ("token_type_ids", "type_ids")]}
        output = self.session.run(None, feed)[0]
        if output.ndim == 2:
            return output[:, 0]
        pooled = (output * feed["attention_mask"][:, :, None].astype(np.float32)).sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9)


@lru_cache(maxsize=2)
def model(role):
    return Neural(role)


def encode(texts):
    return np.concatenate([model("encoder").forward(texts[i:i+16]) for i in range(0, len(texts), 16)])


def fuse(rankings, depth=50):
    totals = {}
    for ordering in rankings:
        for rank, key in enumerate(ordering[:depth], 1):
            totals[key] = totals.get(key, 0) + 1 / (60 + rank)
    return sorted(totals, key=totals.get, reverse=True)


def rerank(query, candidates, text, limit=10):
    top = candidates[:limit]
    if not top:
        return []
    logits = model("rerank").forward([(query, text(key)) for key in top])
    return [top[i] for i in np.argsort(-logits, kind="stable")] + candidates[limit:]



def corpus_vectors(library, chunks):
    """Cache vectors by immutable document and chunk position, cascade on deletion."""
    with library.connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS minilm_v1(
            doc TEXT REFERENCES docs(id) ON DELETE CASCADE,
            page INTEGER, para INTEGER, pos INTEGER, vector BLOB,
            PRIMARY KEY(doc,page,para,pos))""")
        documents = {key[0] for key, _, _ in chunks}
        cache = {}
        for doc in documents:
            for page, para, pos, blob in db.execute(
                    "SELECT page,para,pos,vector FROM minilm_v1 WHERE doc=?", (doc,)):
                cache[doc, page, para, pos] = np.frombuffer(blob, dtype=np.float32)
    keys = [(i, page, para, pos) for (i, _, page, para, pos), _, _ in chunks]
    missing = [i for i, key in enumerate(keys) if key not in cache]
    if missing:
        vectors = encode([chunks[i][1] for i in missing])
        for i, vector in zip(missing, vectors):
            cache[keys[i]] = vector
        with library.connect() as db:
            db.executemany("""INSERT OR IGNORE INTO minilm_v1
                SELECT ?,?,?,?,? WHERE EXISTS (SELECT 1 FROM docs WHERE id=?)""",
                [(*keys[i], cache[keys[i]].tobytes(), keys[i][0]) for i in missing])
    return np.stack([cache[key] for key in keys])


def retrieve(library, queries, scope, strategy):
    from search import rank
    chunks = library.chunks(scope)
    if not chunks:
        return []
    vectors = corpus_vectors(library, chunks)
    texts = {key: text for key, text, _ in chunks}
    rankings = []
    for query, vector in zip(queries, encode(queries)):
        lexical = [key for _, key, _ in rank(chunks, query)]
        dense = [chunks[i][0] for i in np.argsort(-(vectors @ vector), kind="stable")[:50]]
        rankings.extend([lexical, dense])
    candidates = fuse(rankings)
    if strategy in ("rerank", "cross", "anchored"):
        cross = rerank(queries[0], candidates, texts.get)
        candidates = blend(candidates, cross, .5) if strategy != "cross" else cross
        if strategy == "anchored" and rankings[0]:
            # Protect the strongest Chinese lexical match from English-only neural models.
            first = rankings[0][0]
            candidates = [first] + [key for key in candidates if key != first]
    return [dict(id=i, name=n, page=p, para=a, offset=o, text=texts[i,n,p,a,o],
                 method="排名", score=position)
            for position, (i,n,p,a,o) in enumerate(candidates[:8], 1)]


def blend(hybrid, cross, weight, limit=10):
    """Fuse within the shared shortlist, preserving the hybrid tail."""
    head = hybrid[:limit]
    positions = {key: i for i, key in enumerate(cross[:limit], 1)}
    scores = {key: (1 - weight) / (10 + i) + weight / (10 + positions[key])
              for i, key in enumerate(head, 1)}
    return sorted(head, key=scores.get, reverse=True) + hybrid[limit:]
