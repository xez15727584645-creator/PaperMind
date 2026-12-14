# Evidence QA · SQuAD 2.0 and reranker audit

This evaluation covers PaperMind's **证据短答** route. Generation uses a single constrained local Qwen2.5-1.5B-Instruct Q4_K_M call, not the four-role long-form report. It measures English extractive QA. It does not establish Chinese, PDF parsing, free-form scientific writing or long-form citation quality.

## Data and boundaries

[Stanford SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) · [Rajpurkar et al., 2018](https://aclanthology.org/P18-2124/) · [source JSON](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json). The source is the public development set with human answers and deliberately unanswerable questions. This is a custom subset, not an official leaderboard score.

- Frozen article split by archive order, Python seed 42. Articles 1–10 supply 80 answerable ranking examples. Articles 11–35 supply 125 evaluation questions (3 answerable + 2 unanswerable per article). No training on these passages. SHA-256 and sampling logic are in [qa_dataset.py](../qa_dataset.py).
- Each pack contains the annotated context and 19 BM25 distractors from other articles within the same partition, shuffled before ranking. This is an easier retrieval task than open corpus search. Questions labeled impossible are impossible relative to the annotated passage. An unrelated distractor could coincidentally offer an answer. The model receives only a question and two ranked passages. Candidate packs preserve whole source paragraphs; the web library may split long documents.
- Two prompt runs share the same model, candidates, temperature 0 and seed 42. The initial prompt requested an answer before the citation. The revised prompt first chooses a source, using 0 for insufficient evidence, and includes a contrastive opening/closing example. For both, the gate requires a nonempty verbatim answer in the selected passage. Failures to run the model are errors, not valid abstentions.
- The evidence-first prompt and relevance threshold were explored **after** inspecting initial predictions. These comparisons are exploratory. The rerank weight was selected before the held-out runs. The SciFact results reuse a previously examined benchmark.

## Answer quality

| Policy | EM | F1 | EM on answerable | Coverage | Citation accuracy | Joint | False answer on impossible |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial raw | 23.20% | 32.45% | 38.67% | 100.00% | 56.00% | 22.40% | 100.00% |
| Initial + span gate | 35.20% | 42.28% | 37.33% | 71.20% | 60.67% | 31.46% | 68.00% |
| Initial + gate + cutoff | 43.20% | 48.10% | 22.67% | 35.20% | 68.18% | 38.64% | 26.00% |
| Evidence first + span gate (UI) | 49.60% | 53.43% | 34.67% | 44.80% | 71.43% | 46.43% | 28.00% |

The deployed short-answer configuration answers 56/125 questions and 42/75 answerable questions. EM 62/125, correct source 40/56, joint 26/56, false answers 14/50. All scores use the same top-two retrieval contexts. See [machine-readable denominators](qa-metrics.json).

Exact match (EM) normalizes case, ASCII punctuation, English articles and whitespace, taking the best human answer. Token F1 measures overlap. Correct abstentions count toward overall EM and F1. Always abstaining gives 40% EM on this split. Coverage means nonempty outputs divided by all questions.

Citation accuracy uses all emitted answers as denominator. A citation must point to the annotated passage on an answerable question. The stricter joint measure also requires a literal match inside that passage and correct EM. Neither metric reviews semantic entailment by a human. Literal checks alone cannot detect a plausible but irrelevant excerpt. The hallucination proxy here is **nonempty answers to the 50 impossible questions / 50**. It does not measure the proportion of fabricated statements in a report.

A separate exploratory policy applies a cross-encoder threshold to the initial gated outputs. It maximizes balanced accuracy across 80 answerable and 80 unanswerable question/context pairs from the ten tuning articles, searching integer cutoffs −10 through 10. The selected logit cutoff 5 reached only 54.375% balanced accuracy there. This policy stays offline because it discards many correct answers.

## Rerank

For the existing shortlist of ten, rank each document by (1−w)/(10+hybrid_rank) + w/(10+cross_rank). Ties retain the hybrid order. The tuning grid w = 0, .25, .5, .75, 1 achieved MRR@10 = .9875, .99375, 1, 1, 1. The earliest maximizing weight, .5, was frozen. The existing cross-encoder is unchanged. The short-answer UI uses the blend; report mode also exposes the old ordering under cross.

| Corpus | Strategy | Hit@1 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| SciFact 300 | Hybrid | .5567 | .8339 | .6576 | .6957 |
| SciFact 300 | Cross only | .5600 | .8339 | .6531 | .6911 |
| SciFact 300 | Blend | .5733 | .8339 | .6704 | .7057 |
| SQuAD 75 answerable | Hybrid | .9333 | .9867 | .9550 | .9628 |
| SQuAD 75 answerable | Cross only | .9733 | .9867 | .9778 | .9800 |
| SQuAD 75 answerable | Blend | .9467 | .9867 | .9622 | .9682 |

SciFact uses saved top-10 IDs, not a new embedding run. Blend minus cross nDCG@10 is +.01467 (query-paired bootstrap, 10,000 draws, seed 42, 95% interval −.00061 to +.03015). There are 56 gains, 33 losses and 211 ties. On SQuAD, 3 questions regress and 72 tie. This is not a consistent gain across domains. Recall@10 is identical by construction.

## Reproduction

From the repository root with Python 3.12 and llama-server on port 18765 as described in the [README](../README.md):

    python -m pip install -r requirements-neural.txt
    python fetch_models.py --squad --scifact --qwen
    python qa_rank.py
    python qa_calibrate.py
    python qa_infer.py --legacy
    python qa_infer.py
    python qa_score.py
    python qa_analysis.py
    python qa_export.py

Use a fresh checkout for a new benchmark. The inference commands resume their own prediction logs. Move previous reports/qa-answers.jsonl and reports/qa-evidence.jsonl aside before changing model, prompts or retrieval. ONNX int8 batching and llama.cpp builds may affect close decisions. For a CPU-only audit of published outputs without a running model, use python qa_replay.py after downloading the SQuAD archive.

[Per-question records](qa-decisions.json) · [QA totals](qa-metrics.json) · [Ranking totals](qa-ranking-metrics.json). The derived SQuAD evaluation records, including model-extracted fragments, are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) with attribution to the SQuAD authors and Wikipedia contributors. Article titles and question IDs identify original passages. Modifications include sampling, adding distractors, ranking, generating model predictions and computing metrics. The original article texts and model files remain outside the repository.
