import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_eval.cli import load_records, main
from rag_eval.metrics import (
    evaluate_record,
    groundedness,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize,
    token_f1,
)
from rag_eval.report import check_thresholds


class RetrievalMetricTest(unittest.TestCase):
    def test_recall_at_k(self):
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], ["a", "c"], 2), 0.5)
        self.assertAlmostEqual(recall_at_k(["a", "b", "c"], ["a", "c"], 3), 1.0)

    def test_precision_at_k(self):
        self.assertAlmostEqual(precision_at_k(["a", "b", "c"], ["a", "c"], 2), 0.5)
        self.assertEqual(precision_at_k([], ["a"], 3), 0.0)

    def test_reciprocal_rank(self):
        self.assertAlmostEqual(reciprocal_rank(["b", "a"], ["a"]), 0.5)
        self.assertEqual(reciprocal_rank(["b", "c"], ["a"]), 0.0)

    def test_ndcg(self):
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], ["a"], 2), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], ["a"], 2), 1.0 / 1.584962500721156)


class AnswerMetricTest(unittest.TestCase):
    def test_token_f1(self):
        self.assertAlmostEqual(token_f1("the cat sat", "cat sat down"), 2 * 1.0 * (2 / 3) / (1.0 + 2 / 3))
        self.assertEqual(token_f1("", "cat"), 0.0)

    def test_groundedness(self):
        self.assertAlmostEqual(groundedness("The cat sat on Mars", ["A cat is here"]), 1 / 3)
        self.assertEqual(groundedness("cat", []), 0.0)


class RecordTest(unittest.TestCase):
    def test_evaluate_record_and_summarize(self):
        record = {
            "id": "q1",
            "relevant_ids": ["d1"],
            "retrieved": [{"id": "d2", "text": "nothing"}, {"id": "d1", "text": "the answer is forty two"}],
            "answer": "The answer is forty two",
        }
        row = evaluate_record(record, k=2)
        self.assertAlmostEqual(row["recall@k"], 1.0)
        self.assertAlmostEqual(row["mrr"], 0.5)
        self.assertAlmostEqual(row["groundedness"], 1.0)
        summary = summarize([row])
        self.assertAlmostEqual(summary["ndcg@k"], row["ndcg@k"])

    def test_threshold_check(self):
        failures = check_thresholds({"recall@k": 0.5, "mrr": 0.9}, {"recall@k": 0.8, "mrr": 0.8})
        self.assertEqual(len(failures), 1)
        self.assertIn("recall@k", failures[0])


class CliTest(unittest.TestCase):
    SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_eval.jsonl"

    def test_sample_dataset_passes_thresholds(self):
        self.assertGreaterEqual(len(load_records(self.SAMPLE)), 5)
        self.assertEqual(main([str(self.SAMPLE), "--k", "3"]), 0)

    def test_impossible_threshold_fails(self):
        self.assertEqual(main([str(self.SAMPLE), "--k", "3", "--min-mrr", "1.01"]), 1)

    def test_missing_file(self):
        self.assertEqual(main(["does-not-exist.jsonl"]), 2)

    def test_json_output(self):
        import contextlib
        import io

        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main([str(self.SAMPLE), "--json", "--min-recall", "0.8"])
        self.assertEqual(code, 0)
        payload = json.loads(buffer.getvalue())
        self.assertIn("summary", payload)
        self.assertGreaterEqual(payload["summary"]["recall@k"], 0.8)


if __name__ == "__main__":
    unittest.main()
