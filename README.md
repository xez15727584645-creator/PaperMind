# PaperMind

A local BM25 retrieval component for RAG. Search UTF-8 Markdown and text folders with English tokens and Chinese character bigrams. Results point to one-based paragraph numbers. Run `python search.py demo 终点误差` to inspect evidence. The five smoke cases below check direct matches and abstention on zero overlap. Semantic paraphrases can be missed.

## Run with Python 3.10+

```sh
python evaluate.py
```

## Example output

```text
终点误差 notes.md#1
average displacement ADE notes.md#2
视频划分 notes.md#3
rare events notes.md#4
quantum optics None
```
