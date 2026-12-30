# rag-eval-kit

![CI](https://github.com/hariommy22-bit/rag-eval-kit/actions/workflows/ci.yml/badge.svg)

Measure the quality of a RAG pipeline with a small, dependency-free Python toolkit.

`rag-eval-kit` answers two questions about your system:

1. **Retrieval:** does the retriever put the right passages in the top k?
2. **Answers:** is the written answer grounded in the retrieved passages?

## Metrics

| Metric | What it measures |
| --- | --- |
| `recall@k` | Share of relevant passages found in the top k results |
| `precision@k` | Share of top k results that are relevant |
| `mrr` | Mean reciprocal rank: 1 / rank of the first relevant result |
| `ndcg@k` | Rank quality with discount for lower positions |
| `groundedness` | Share of answer words that appear in the retrieved passages |
| `token_f1` | Word overlap F1 between a prediction and a reference answer |

## Quickstart

Requires Python 3.10 or newer. There is nothing to install.

```bash
python -m rag_eval data/sample_eval.jsonl --k 3
python -m rag_eval data/sample_eval.jsonl --k 3 --json
python -m rag_eval data/sample_eval.jsonl --k 3 --min-recall 0.8 --min-mrr 0.8 --min-groundedness 0.8
```

The command prints a markdown table and a mean row. If you set `--min-*`
thresholds, it exits with code 1 when a mean is below its minimum. That makes it
easy to use as a CI gate:

```yaml
- name: RAG quality gate
  run: python -m rag_eval data/sample_eval.jsonl --k 3 --min-recall 0.8 --min-groundedness 0.8
```

## Data format

One JSON object per line:

```json
{
  "id": "q1",
  "question": "What is reciprocal rank fusion?",
  "relevant_ids": ["rrf"],
  "retrieved": [
    {"id": "bm25", "text": "BM25 scores a chunk by term frequency."},
    {"id": "rrf", "text": "Reciprocal rank fusion merges ranked lists by rank."}
  ],
  "answer": "Reciprocal rank fusion merges ranked lists by rank [rrf]."
}
```

- `retrieved` is the ordered list your pipeline returned. The top `k` items are used.
- `relevant_ids` are the passage ids that contain the answer.
- `groundedness` compares the answer with the top k retrieved texts.

## Use it as a library

```python
from rag_eval import evaluate_record, summarize

rows = [evaluate_record(record, k=3) for record in records]
summary = summarize(rows)
print(f"recall@3 = {summary['recall@k']:.3f}")
```

## Project layout

```
rag_eval/
  metrics.py   retrieval and answer metrics
  report.py    markdown table and threshold checks
  cli.py       command line interface
data/          sample evaluation set (5 RAG questions)
tests/         unit tests
```

## License

MIT
