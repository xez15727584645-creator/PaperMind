# PaperMind · Retrieval evaluation

This page records the original cross-encoder baseline. See [QA and blend evaluation](QA.md) for the updated reranker.

## Protocol

[BEIR SciFact](https://github.com/beir-cellar/beir) / [source archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip). The official test relevance labels cover **300 English claims** against **5,183 scientific documents**. Each record uses title plus abstract. Query metadata is excluded. All positive test judgments are binary. No training, query expansion, generation or manual removal of failures. This is a retrieval benchmark; the UI additionally chunks uploaded files, merges multiple queries and shows at most eight passages.

| Method | Hit@1 | Recall@10 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|
| PaperMind BM25 | 0.5333 | 0.7876 | 0.6270 | 0.6605 |
| MiniLM dense | 0.5200 | 0.7867 | 0.6115 | 0.6505 |
| RRF hybrid | 0.5567 | **0.8339** | **0.6576** | **0.6957** |
| Hybrid + cross-encoder | **0.5600** | **0.8339** | 0.6531 | 0.6911 |

- PaperMind BM25 uses k1=1.2 and b=0.75. Dense search uses quantized [all-MiniLM-L6-v2](https://huggingface.co/Xenova/all-MiniLM-L6-v2), masked pooling, normalized 384-dimensional vectors and exact dot products. Each path supplies its top 50 to reciprocal rank fusion (k=60).
- The quantized [MS MARCO cross-encoder](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2) reorders only the first 10 fused documents. Recall@10 therefore cannot change at this step. Both neural models truncate to 256 tokens. CPU ONNX Runtime, batch size 16 for embeddings. Quantization and batching can affect close ties.
- Metrics are query means. Paired bootstrap resamples 300 queries with replacement 10,000 times (seed 42, percentile 95% intervals). No multiple-comparison correction. Hybrid minus BM25: Recall@10 **+0.04628 [0.01650, 0.07689]**, nDCG@10 **+0.03520 [0.01411, 0.05636]**. On nDCG, hybrid wins 69 queries, ties 202 and loses 29.
- Rerank minus hybrid: nDCG@10 **−0.00460 [−0.02751, 0.01759]**, 46 wins / 193 ties / 61 losses. Hit@1 improves on 29 and regresses on 28. We recommend hybrid for this corpus based on this exploratory test comparison. Effects on Chinese papers, citation correctness and other corpora require independent evaluation.

## Reproduce from the repository root

    python -m pip install -r requirements-neural.txt
    python fetch_models.py --scifact
    python benchmark.py
    python compare_runs.py

[Aggregate metrics](scifact.json) · [Top-10 IDs per query](scifact-rankings.jsonl). To recompute paired differences from the saved rankings after downloading the archive:

    python -c "from pathlib import Path; from compare_runs import compare; compare(Path('docs/scifact-rankings.jsonl'))"

Raw corpus, weights and relevance labels are fetched locally. Cite [SciFact](https://aclanthology.org/2020.emnlp-main.609/) and [BEIR](https://arxiv.org/abs/2104.08663) when reusing the benchmark.

## Generation smoke checks

The local Qwen2.5-1.5B-Instruct Q4_K_M model ran Planner, Reader, Writer and Reviewer with structured outputs through llama.cpp b13171. Both English and Chinese FDE prompts returned quotes present in demo/notes.md. One browser run also included the related ADE definition. Quotation matching does not guarantee focus or entailment. These checks verify execution only. See the [captured UI](live.png).
