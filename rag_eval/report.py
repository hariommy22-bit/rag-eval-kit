"""Markdown report formatting and threshold checks."""
from __future__ import annotations

import math

_COLUMNS = ["recall@k", "precision@k", "mrr", "ndcg@k", "groundedness"]


def format_table(rows: list[dict], summary: dict) -> str:
    lines = [
        "| id | " + " | ".join(_COLUMNS) + " |",
        "| --- | " + " | ".join(["---"] * len(_COLUMNS)) + " |",
    ]
    for row in rows:
        cells = " | ".join(f"{row[col]:.3f}" for col in _COLUMNS)
        lines.append(f"| {row['id']} | {cells} |")
    means = " | ".join(f"{summary[col]:.3f}" for col in _COLUMNS)
    lines.append(f"| **mean** | {means} |")
    return "\n".join(lines)


def check_thresholds(summary: dict, minimums: dict[str, float]) -> list[str]:
    """Return a message for every metric below its minimum."""
    failures = []
    for metric, minimum in minimums.items():
        if metric not in summary:
            continue
        value = summary[metric]
        if math.isnan(value) or value < minimum:
            failures.append(f"{metric} {value:.3f} is below the minimum {minimum:.3f}")
    return failures
