import unittest

from cv_agent.core.contracts import Sample, Usage
from cv_agent.core.geometry import from_crop, from_normalized, validate, xywh


class TestCore(unittest.TestCase):
    def test_provider(self):
        self.assertEqual(from_normalized((100, 200, 500, 900), 800, 400), (80, 80, 400, 360))

    def test_d3(self):
        self.assertEqual(xywh([5, 6, 10, 20], 30, 30), (5, 6, 15, 26))

    def test_crop(self):
        self.assertEqual(
            from_crop((0, 10, 100, 80), (10, 20, 210, 100), 200, 160), (10, 25, 110, 60)
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            validate((1, 1, 1, 2), 3, 3)

    def test_bad_sample(self):
        with self.assertRaises(ValueError):
            Sample("id", "path", -1, 50, "query")
        with self.assertRaises(TypeError):
            Sample("id", "path", 100, 50, "query", boxes=[])

    def test_usage_validation(self):
        for n in (-1, float("nan"), True):
            with self.assertRaises(ValueError):
                Usage(cost_cny=n)
            with self.assertRaises(ValueError):
                Usage(vlm_calls=n)
