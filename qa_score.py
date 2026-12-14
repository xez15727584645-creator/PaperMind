"""Evaluate the raw model and the exact-span gate against human annotations."""
from collections import Counter
import json
from pathlib import Path
import re
import string

from qa_dataset import dataset
from short_qa import grounded


def normalize(text):
    lower = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", lower).split())


def f1(prediction, answer):
    p, a = normalize(prediction).split(), normalize(answer).split()
    if not p or not a:
        return float(p == a)
    shared = sum((Counter(p) & Counter(a)).values())
    return 2 * shared / (len(p) + len(a))


def score(task, row, gate):
    result = row["output"]
    contexts = [task["passages"][key] for key in row["ids"]]
    verbatim = grounded(result, contexts)
    answer = result["answer"].strip() if verbatim or not gate else ""
    source = result["source"]
    gold = task["answers"]
    emitted = bool(answer)
    right_doc = (type(source) is int and 1 <= source <= len(contexts)
                 and row["ids"][source - 1] == task["gold"])
    em = any(normalize(answer) == normalize(a) for a in gold) if gold else not emitted
    overlap = max(f1(answer, a) for a in gold) if gold else float(not emitted)
    return dict(answerable=bool(gold), emitted=emitted, exact=em, f1=overlap,
                verbatim=emitted and verbatim, gold_source=emitted and bool(gold) and right_doc,
                supported=emitted and em and right_doc and verbatim)


def summary(rows):
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    outputs = [r for r in rows if r["emitted"]]

    def ratio(group, key):
        return dict(numerator=round(sum(r[key] for r in group), 6), denominator=len(group),
                    rate=round(sum(r[key] for r in group) / len(group), 6) if group else None)

    stats = {"exact_match": ratio(rows, "exact")}
    if rows and "f1" in rows[0]:
        stats["token_f1"] = ratio(rows, "f1")
    return {**stats,
            "answerable_em": ratio(yes, "exact"), "coverage": ratio(rows, "emitted"),
            "answerable_coverage": ratio(yes, "emitted"),
            "citation_gold_passage": ratio(outputs, "gold_source"),
            "citation_and_exact_span": ratio(outputs, "supported"),
            "literal_in_citation": ratio(outputs, "verbatim"),
            "false_answer_on_unanswerable": ratio(no, "emitted")}


def thresholded(row, logits, threshold):
    source = row["output"]["source"]
    if type(source) is int and 1 <= source <= len(logits) and logits[source - 1] >= threshold:
        return row
    return dict(row, output=dict(answer="", source=0))


def load_predictions(path, tasks):
    lines = path.read_text(encoding="utf8").splitlines()
    rows = {r["id"]: r for r in map(json.loads, lines)}
    if len(lines) != len(tasks) or set(rows) != {t["id"] for t in tasks}:
        raise ValueError("Missing or duplicate predictions")
    return rows


if __name__ == "__main__":
    tasks = list(dataset("eval"))
    rows = load_predictions(Path("reports/qa-answers.jsonl"), tasks)
    report = {}
    for name, enabled in (("raw", False), ("gated", True)):
        report[name] = summary([score(t, rows[t["id"]], enabled) for t in tasks])
    relevance = json.loads(Path("reports/qa-relevance.json").read_text())
    threshold = json.loads(Path("reports/qa-threshold.json").read_text())["threshold"]
    report["exploratory"] = summary([
        score(t, thresholded(rows[t["id"]], relevance[t["id"]], threshold), True)
        for t in tasks])
    revised = load_predictions(Path("reports/qa-evidence.jsonl"), tasks)
    if any(revised[k]["ids"] != row["ids"] for k, row in rows.items()):
        raise ValueError("Models must see the same passages")
    report["evidence_first"] = summary([score(t, revised[t["id"]], True) for t in tasks])
    output = json.dumps(report, indent=2)
    Path("reports/qa-metrics.json").write_text(output, encoding="utf8")
    print(output)
