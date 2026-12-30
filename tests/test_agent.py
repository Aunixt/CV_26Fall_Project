import json
import unittest
from dataclasses import asdict
from unittest.mock import Mock

from cv_agent.agent.controller import Controller
from cv_agent.core.contracts import Candidate
from cv_agent.core.io import dump
from cv_agent.core.trace import Prefix
from cv_agent.simulation import FakeSAM, FakeTools
from tests.fixtures import BOX, SAMPLE, Script


class TestAgent(unittest.TestCase):
    def setUp(self):
        self.sam = Mock(wraps=FakeSAM())
        self.vlm = Script()
        self.agent = Controller(self.sam, self.vlm, FakeTools())

    def test_empty_candidates(self):
        self.sam.segment.return_value = []
        result = self.agent.predict(SAMPLE)
        self.assertEqual(
            (result.stop_reason, result.usage.vlm_calls, result.usage.tool_calls),
            ("no_candidates", 1, 1),
        )

    def test_confident_verification(self):
        self.vlm.data["verify"] = dict(keep=["c02", "c01"], reject=[], uncertain=[])
        result = self.agent.predict(SAMPLE)
        self.assertEqual(result.stop_reason, "verified")
        self.assertEqual(result.usage.vlm_calls, 2)
        self.assertEqual(result.boxes[1], BOX)

    def test_shared_prefix_and_disk_roundtrip(self):
        prefix = self.agent.prepare(SAMPLE)
        restored = Prefix.from_dict(json.loads(dump(asdict(prefix))))
        self.assertEqual(prefix, restored)
        a, b = self.agent.finish(prefix, True), self.agent.finish(restored, False)
        self.assertEqual((a.boxes, b.boxes), ([BOX], []))
        self.assertEqual(
            (a.usage.tool_calls, b.usage.tool_calls, prefix.usage.tool_calls), (3, 2, 2)
        )
        self.assertEqual(self.sam.segment.call_count, 1)
        self.assertEqual([c[2] for c in self.vlm.calls], ["plan", "verify", "review", "review"])
        self.assertEqual(self.vlm.calls[2][1], self.vlm.calls[3][1])
        self.assertEqual(self.vlm.calls[2][0][:2], self.vlm.calls[3][0])

    def test_duplicate_missing_or_unknown_ids(self):
        for keep in (["c02", "c02"], ["c03"], [], [1]):
            self.vlm.data["verify"] = dict(keep=keep, reject=["c01"], uncertain=[])
            self.assertEqual(self.agent.predict(SAMPLE).status, "error")

    def test_invalid_view_stops_before_next_vlm_call(self):
        for stage, path, calls in (
            ("overlay", SAMPLE.image_path, 1),
            ("crop", "numbered.png", 2),
            ("crop", " ", 2),
        ):
            with self.subTest(stage=stage, path=path):
                tools = Mock(wraps=FakeTools())
                getattr(tools, stage).return_value = path
                vlm = Script()
                result = Controller(self.sam, vlm, tools).predict(SAMPLE)
                self.assertEqual(
                    (result.status, result.stop_reason), ("error", stage + "/ValueError")
                )
                self.assertEqual(len(vlm.calls), calls)

    def test_bad_candidates(self):
        for bad in (
            Candidate("c01", BOX, 0.5),
            Candidate("", BOX, 0.3),
            Candidate("c04", BOX, float("nan")),
            Candidate("x", (0, 0, 101, 50), 1),
        ):
            self.sam.segment.return_value = [Candidate("c01", BOX, 0.9), bad]
            self.assertEqual(self.agent.predict(SAMPLE).status, "error")

    def test_budget_and_redaction(self):
        prefix = self.agent.prepare(SAMPLE)
        prefix.usage.vlm_calls = 3
        self.assertEqual(self.agent.finish(prefix, False).status, "error")
        self.assertEqual(len(self.vlm.calls), 2)
        broken = Mock()
        broken.ask.side_effect = RuntimeError("private credentials")
        result = Controller(self.sam, broken, FakeTools()).predict(SAMPLE)
        self.assertEqual(result.status, "error")
        self.assertNotIn("private", dump(asdict(result)))
        self.assertIsNone(result.usage.cost_cny)
