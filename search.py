import argparse
import math
import re
from collections import Counter
from pathlib import Path


def tokens(text):
    words = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower())
    return Counter(term for word in words for term in (
        [word] if word.isascii() or len(word) == 1 else
        [word[i:i + 2] for i in range(len(word) - 1)]))


def search(folder, query):
    chunks = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            for index, paragraph in enumerate(re.split(r"\n\s*\n", path.read_text(encoding="utf8")), 1):
                counts = tokens(paragraph)
                if counts:
                    chunks.append((f"{path.relative_to(folder)}#{index}", paragraph, counts))
    if not chunks:
        raise ValueError("No text paragraphs found")
    return rank(chunks, query)


def rank(chunks, query):
    if not chunks:
        return []
    size = len(chunks)
    df = Counter(term for _, _, counts in chunks for term in counts)
    average = sum(sum(c.values()) for _, _, c in chunks) / size
    terms = tokens(query)
    results = []
    for source, paragraph, counts in chunks:
        norm = 1.2 * (0.25 + 0.75 * sum(counts.values()) / average)
        score = sum(math.log((size + 1) / (df[t] + 0.5)) * counts[t] * 2.2 /
                    (counts[t] + norm) for t in terms if counts.get(t))
        if score:
            results.append((score, source, paragraph))
    return sorted(results, reverse=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("query")
    args = parser.parse_args()
    hits = search(args.folder, args.query)
    if not hits:
        print("No matching evidence")
    for score, source, paragraph in hits[:3]:
        print(f"[{source}] {score:.3f} {paragraph}")
