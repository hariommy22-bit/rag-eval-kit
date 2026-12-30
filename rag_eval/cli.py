"""Command line interface: python -m rag_eval run data/sample_eval.jsonl."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import evaluate_record, summarize
from .report import check_thresholds, format_table

METRIC_FLAGS = {
    "min_recall": "recall@k",
    "min_precision": "precision@k",
    "min_mrr": "mrr",
    "min_ndcg": "ndcg@k",
    "min_groundedness": "groundedness",
}


def load_records(path: str | Path) -> list[dict]:
    records = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_eval", description="Evaluate RAG retrieval and answers.")
    parser.add_argument("path", nargs="?", default=None, help="Path to a JSONL evaluation file.")
    parser.add_argument("command", nargs="?", default="run", choices=["run"], help="Command to run (default: run).")
    parser.add_argument("--k", type=int, default=3, help="Cut-off for recall@k, precision@k and nDCG@k.")
    parser.add_argument("--json", action="store_true", help="Print per-record metrics as JSON.")
    for flag, metric in METRIC_FLAGS.items():
        parser.add_argument(f"--{flag.replace('_', '-')}", type=float, default=None, help=f"Fail if mean {metric} is below this value.")
    args = parser.parse_args(argv)

    if args.path is None:
        parser.error("the path to an evaluation JSONL file is required")
    if args.k < 1:
        parser.error("--k must be 1 or more")

    try:
        records = load_records(args.path)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    if not records:
        print(f"error: no records found in {args.path}")
        return 2

    rows = [evaluate_record(record, k=args.k) for record in records]
    summary = summarize(rows)
    minimums = {
        METRIC_FLAGS[flag]: value
        for flag, value in ((flag, getattr(args, flag)) for flag in METRIC_FLAGS)
        if value is not None
    }
    failures = check_thresholds(summary, minimums)

    if args.json:
        print(json.dumps({"k": args.k, "records": rows, "summary": summary, "failures": failures}, indent=2))
    else:
        print(format_table(rows, summary))
        print()
        if failures:
            for failure in failures:
                print(f"FAIL: {failure}")
        elif minimums:
            print("PASS: all thresholds met")
        else:
            print("Done. No thresholds set.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
