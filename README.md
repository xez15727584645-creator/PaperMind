# PaperMind | 本地论文证据库

导入 PDF、Markdown、TXT → 双语 BM25 检索 → 查看原文页码 → 导出 Markdown 证据。可选用本机 Ollama 生成带逐字引文的回答。

## Quick start · Python 3.10+

    python -m pip install -r requirements.txt
    python app.py

打开 http://127.0.0.1:8765 ，导入 demo/notes.md，搜索「终点误差」或「视频划分」。导入带文本层的 PDF 后，点击结果可在浏览器中定位到原文件物理页。单文件 32 MiB 以内，使用可信文件。扫描件需先 OCR。SQLite 存在用户目录 .papermind/library.db，删除库中文献也会删除对应索引。

可在问答栏填写本机已安装的 Ollama 模型名。查询和前五条片段交给 localhost:11434，服务不可用时保留原文。仅展示编号有效且引文为原文子串的模型条目，仍需人工核查语义。留空即纯检索。

## Design and verification

SHA-256 deduplication and transactional SQLite writes. Page-local 800-character chunks carry 80 characters of preceding context. English terms and Chinese bigrams are cached per chunk. BM25 scans the scoped corpus per query, suitable for small personal libraries. PDF text order depends on extraction; a keyword match alone does not establish relevance.

    python search.py demo 终点误差
    python evaluate.py
    python -m pip install reportlab
    python -m unittest -v

Five small retrieval smoke cases and integration checks for page provenance, deduplication, scope, deletion and citation filtering. No model or cloud account required for tests.
