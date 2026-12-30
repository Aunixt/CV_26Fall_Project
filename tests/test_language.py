import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from cv_agent.core.contracts import Sample
from cv_agent.language.direct import DIRECT_PROMPT, Direct
from cv_agent.language.qwen import Qwen
from tests.fixtures import SAMPLE, Script


class TestLanguage(unittest.TestCase):
    def setUp(self):
        self.vlm = Script()

    def test_direct_uses_only_original(self):
        self.vlm.data["direct"] = {"boxes": [[100, 200, 500, 900]]}
        result = Direct(self.vlm).predict(SAMPLE)
        self.assertEqual(result.boxes, [(10, 10, 50, 45)])
        self.assertEqual(self.vlm.calls, [(["test.png"], SAMPLE.query, "direct")])

    def test_direct_bad_payload(self):
        for bad in ({"boxes": [[0, 0, 1010, 800]]}, {"boxes": [], "count": 0}, {}, {"boxes": "[]"}):
            self.vlm.data["direct"] = bad
            result = Direct(self.vlm).predict(SAMPLE)
            self.assertEqual(result.status, "error")
            self.assertEqual(result.usage.input_tokens, 10)

    def test_mocked_provider_no_network(self):
        client = Qwen(
            "test",
            "https://example.invalid/v1/chat/completions",
            "private",
            prompts={"direct": DIRECT_PROMPT},
        )
        with TemporaryDirectory() as folder:
            image = Path(folder) / "test.png"
            image.write_bytes(b"placeholder")
            sample = Sample("1", str(image), 100, 50, "test")
            for content, expected in [
                ('{"boxes":[]}', "ok"),
                ('{"boxes":[],"boxes":[]}', "error"),
                ("not json", "error"),
            ]:
                choice = dict(finish_reason="stop", message=dict(content=content))
                client._post = Mock(
                    return_value=dict(
                        choices=[choice], usage=dict(prompt_tokens=20, completion_tokens=6)
                    )
                )
                result = Direct(client).predict(sample)
                self.assertEqual(result.status, expected)
                self.assertIsNone(result.usage.cost_cny)
                self.assertEqual(result.usage.input_tokens, 20)
                self.assertEqual(client._post.call_count, 1)
