"""Offline provenance audit for raw search_papers records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import unicodedata


def normalize_doi(value):
    value = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip().lower())
    return value if re.fullmatch(r"10\.\d{4,9}/\S+", value) else ""


def audit(records):
    if not isinstance(records, list):
        raise ValueError("Expected an array of paper objects")
    groups = defaultdict(list)
    titles = defaultdict(set)
    invalid = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Invalid record at index {index}")
        raw = str(record.get("doi") or "").strip()
        doi = normalize_doi(raw)
        if raw and not doi:
            invalid.append(index)
        key = doi or f"row:{index}"
        title = unicodedata.normalize("NFKC", str(record.get("title") or "")).casefold()
        title = " ".join(title.split())
        if title:
            titles[title].add(key)
        year = re.match(r"\d{4}", str(record.get("published_date") or ""))
        groups[key].append(dict(index=index, source=record.get("source"),
                                paper_id=record.get("paper_id"), title=title,
                                year=year.group() if year else ""))
    duplicates = []
    for doi, rows in groups.items():
        if len(rows) < 2:
            continue
        conflicts = [field for field in ("title", "year")
                     if len({r[field] for r in rows if r[field]}) > 1]
        duplicates.append(dict(doi=doi, records=rows, conflicts=conflicts))
    return dict(raw_count=len(records), groups_by_doi=len(groups),
                duplicate_groups=duplicates, invalid_doi_rows=invalid,
                review_titles={t: sorted(keys) for t, keys in titles.items() if len(keys) > 1})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(json.loads(args.records.read_text(encoding="utf-8-sig"))),
                         indent=2, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
