"""Retrieval and answer-quality metrics for RAG pipelines."""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "will", "with", "what", "which", "who", "how", "why", "when", "where",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def recall_at_k(retrieved_ids: list[str], relevant_ids, k: int) -> float:
    """Share of relevant ids that appear in the top k retrieved ids."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    return len(set(retrieved_ids[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved_ids: list[str], relevant_ids, k: int) -> float:
    """Share of the top k retrieved ids that are relevant."""
    top = retrieved_ids[:k]
    if not top:
        return 0.0
    return len(set(top) & set(relevant_ids)) / len(top)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids) -> float:
    """1 / rank of the first relevant id, or 0.0 if none is found."""
    relevant = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids, k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(retrieved_ids[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal


def token_f1(prediction: str, reference: str) -> float:
    """F1 over content-word multisets (precision and recall of shared words)."""
    pred = Counter(tokenize(prediction))
    ref = Counter(tokenize(reference))
    if not pred or not ref:
        return 0.0
    shared = sum((pred & ref).values())
    if shared == 0:
        return 0.0
    precision = shared / sum(pred.values())
    recall = shared / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def groundedness(answer: str, contexts: list[str]) -> float:
    """Share of the answer's content words that appear in the contexts."""
    answer_terms = set(tokenize(answer))
    if not answer_terms:
        return 0.0
    context_terms = set()
    for context in contexts:
        context_terms.update(tokenize(context))
    return len(answer_terms & context_terms) / len(answer_terms)


def evaluate_record(record: dict, k: int = 3) -> dict:
    """Compute every metric for one evaluation record."""
    retrieved = record.get("retrieved", [])
    ids = [item["id"] for item in retrieved]
    relevant = record.get("relevant_ids", [])
    contexts = [item.get("text", "") for item in retrieved[:k]]
    return {
        "id": record.get("id", ""),
        "recall@k": recall_at_k(ids, relevant, k),
        "precision@k": precision_at_k(ids, relevant, k),
        "mrr": reciprocal_rank(ids, relevant),
        "ndcg@k": ndcg_at_k(ids, relevant, k),
        "groundedness": groundedness(record.get("answer", ""), contexts),
    }


def summarize(rows: list[dict]) -> dict:
    """Average every numeric metric across all rows."""
    if not rows:
        return {}
    keys = [key for key in rows[0] if key != "id"]
    return {key: sum(row[key] for row in rows) / len(rows) for key in keys}
