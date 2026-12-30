"""rag-eval-kit: dependency-free evaluation metrics for RAG pipelines."""

from .metrics import evaluate_record, groundedness, summarize, token_f1

__all__ = ["evaluate_record", "groundedness", "summarize", "token_f1"]
__version__ = "1.0.0"
