import tempfile
import unittest
from dataclasses import asdict

from cv_agent.core.contracts import Prediction, Sample
from cv_agent.evaluation.demo import demo
from cv_agent.evaluation.metrics import evaluate, matches


class TestEvaluation(unittest.TestCase):
    def test_duplicate(self):
        b = (0, 0, 10, 10)
        self.assertEqual(matches([b, b], [b]), 1)

    def test_reassignment(self):
        self.assertEqual(
            matches([(3, 0, 13, 10), (0, 0, 10, 10)], [(0, 0, 10, 10), (6, 0, 16, 10)]), 2
        )

    def test_threshold(self):
        self.assertEqual(matches([(0, 0, 5, 10)], [(0, 0, 10, 10)]), 1)

    def test_absent(self):
        self.assertEqual(matches([], []), 0)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            evaluate({"a": {}}, {}, {})

    def test_synthetic(self):
        with tempfile.TemporaryDirectory() as folder:
            r = demo(folder)
        self.assertEqual(
            [r[k] for k in ("tp", "fp", "fn", "f1", "mae", "exact")], [3, 3, 1, 0.6, 0.5, 0.5]
        )

    def test_error_rows_never_scored(self):
        sample = Sample("1", "test.png", 100, 50, "riders")
        failed = Prediction("1", "agent", [], status="error")
        with self.assertRaisesRegex(ValueError, "failed sample"):
            evaluate(
                {"1": asdict(sample)}, {"1": {"sample_id": "1", "boxes": []}}, {"1": asdict(failed)}
            )
