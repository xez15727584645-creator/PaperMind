from pathlib import Path
from search import search

queries = ["终点误差", "average displacement ADE", "视频划分", "rare events", "quantum optics"]
folder = Path(__file__).parent / "demo"
for index, query in enumerate(queries, 1):
    results = search(folder, query)
    expected = f"notes.md#{index}" if index <= 4 else None
    actual = results[0][1] if results else None
    print(query, actual)
    if actual != expected:
        raise AssertionError(expected)
