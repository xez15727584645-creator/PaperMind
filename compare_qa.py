"""Local bilingual QA comparison. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import unicodedata
from urllib.request import urlopen

from qa_score import summary, score
from short_qa import extract_answer, grounded, verify_support

PAPERS = Path("docs/traffic-qa-zh.json")
SOURCES = {"small": "qwen.gguf", "large": "q3.gguf"}
POLICIES = ("evidence", "precise", "anchor", "anchor-precise")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def chinese(split):
    papers = [p for p in read(PAPERS) if p["split"] == split]
    context = {p["id"]: p["title"] + "。" + p["text"] for p in papers}
    for p in papers:
        for i, item in enumerate(p["questions"], 1):
            answer = item["answer"]
            if answer is not None and answer not in p["text"]:
                raise ValueError(f"Missing answer in {p['id']}: {answer}")
            yield dict(id=f"{p['id']}-{i}", gold=p["id"], passages=context,
                       query=item["q"], answers=[answer] if answer is not None else [])


def prepare(anchored=False):
    from app import Library
    from neural import retrieve
    records = {}
    for split in ("dev", "eval"):
        tasks = list(chinese(split))
        with tempfile.TemporaryDirectory() as folder:
            lib = Library(Path(folder) / "evidence.db")
            for key, text in tasks[0]["passages"].items():
                lib.add(key + ".txt", text.encode())
            for t in tasks:
                hits = retrieve(lib, [t["query"]], "", "anchored" if anchored else "rerank")
                records[t["id"]] = [Path(h["name"]).stem for h in hits[:2]]
        positive = [t for t in tasks if t["answers"]]
        print(split, "top-2", sum(t["gold"] in records[t["id"]] for t in positive), len(positive))
    Path("docs/traffic-anchored.json" if anchored else "docs/traffic-top2.json").write_text(json.dumps(records, indent=2))


def cases(split, anchored=False):
    if split == "english":
        from qa_dataset import dataset
        pairs = {r["id"]: r["candidates"] for r in read("docs/qa-decisions.json")}
        tasks = dataset("eval")
    else:
        pairs = read("docs/traffic-anchored.json" if anchored else "docs/traffic-top2.json")
        tasks = chinese(split)
    for task in tasks:
        yield task, pairs[task["id"]]


def normalize_zh(s):
    return "".join(unicodedata.normalize("NFKC", s).casefold().split()).strip("。，；")


def decision(task, row):
    if not task["id"].startswith("T"):
        return score(task, row, True)
    result = row["output"]
    passages = [task["passages"][key] for key in row["ids"]]
    emitted = grounded(result, passages)
    gold = task["answers"]
    correct = (emitted and normalize_zh(result["answer"]) in {normalize_zh(a) for a in gold}
               if gold else not emitted)
    cited = emitted and bool(gold) and row["ids"][result["source"] - 1] == task["gold"]
    return dict(answerable=bool(gold), emitted=emitted, exact=correct,
                verbatim=emitted, gold_source=cited, supported=correct and cited)


def report(split, rows, anchored=False):
    tasks = list(cases(split, anchored))
    if len(rows) != len(tasks):
        raise ValueError("Incomplete predictions")
    results = []
    for (task, ids), row in zip(tasks, rows):
        if row["id"] != task["id"] or row["ids"] != ids:
            raise ValueError("Different questions or candidate order")
        results.append(decision(task, row))
    metrics = summary(results)
    return {key: value for key, value in metrics.items() if key != "literal_in_citation"}


def infer(model, policy, split):
    anchored = policy.startswith("anchor")
    if anchored and split == "english":
        return
    with urlopen("http://127.0.0.1:18765/v1/models", timeout=5) as response:
        loaded = json.load(response)["data"][0]["id"]
    if Path(loaded).name != SOURCES[model]:
        raise ValueError(f"Expected {SOURCES[model]}, got {loaded}")
    path = Path(f"reports/paired-{model}-{policy}-{split}.jsonl")
    rows = list(map(json.loads, path.read_text(encoding="utf8").splitlines())) if path.exists() else []
    with path.open("a", encoding="utf8") as stream:
        for i, (task, ids) in enumerate(cases(split, anchored)):
            passages = [task["passages"][key] for key in ids]
            fingerprint = hashlib.sha256(json.dumps([task["query"], passages]).encode()).hexdigest()
            if i < len(rows):
                if rows[i]["fingerprint"] != fingerprint:
                    raise ValueError("Context changed. Archive this log before rerunning.")
                continue
            output = extract_answer(task["query"], passages, precise=policy in ("precise", "anchor-precise"))
            row = dict(id=task["id"], ids=ids, output=output, fingerprint=fingerprint)
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            rows.append(row)
            if len(rows) % 25 == 0:
                print(split, len(rows), flush=True)
    if policy in ("precise", "anchor-precise"):
        checks = Path(f"reports/verified-{model}-{split}.json" if not anchored else f"reports/verified-anchor-{model}-{split}.json")
        results = {}
        for (task, ids), row in zip(cases(split, anchored), rows):
            passages = [task["passages"][key] for key in ids]
            results[task["id"]] = verify_support(task["query"], passages, row["output"])
        checks.write_text(json.dumps(results), encoding="utf8")
    metrics = report(split, rows, anchored)
    print(model, policy, split, {k: v["rate"] for k, v in metrics.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "small", "large"])
    parser.add_argument("--policy", choices=POLICIES, default="evidence")
    parser.add_argument("--splits", nargs="+", choices=["dev", "eval", "english"], default=["dev"])
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare()
        prepare(True)
    else:
        for split in args.splits:
            infer(args.mode, args.policy, split)
