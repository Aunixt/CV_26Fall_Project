"""Configuration tests must never need D3, weights, a network or credentials."""

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from cv_agent.app.live import main as live
from cv_agent.dataset.d3 import main as prepare

ROOT = Path(__file__).resolve().parents[1]


class TestPresets(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "no-output"
        self.args = ["missing.jsonl", str(self.out), "--config", str(ROOT / "configs/pilot.json")]

    def test_cli_overrides_and_preview(self):
        with redirect_stdout(StringIO()) as output, patch("cv_agent.app.live.load_inputs") as read:
            live(self.args + ["--dry-run", "--confidence", "0", "--method", "sam_raw"])
        read.assert_not_called()
        self.assertFalse(self.out.exists())
        preview = json.loads(output.getvalue())
        self.assertFalse(preview["requires_upload"])
        self.assertNotIn("model", preview["config"])
        self.assertEqual(preview["config"]["confidence"], 0.0)
        self.assertEqual(preview["config"]["nms"], 0.5)

    def test_data_preset(self):
        with redirect_stdout(StringIO()) as output:
            prepare(
                [
                    "images",
                    "labels",
                    str(self.out),
                    "--version",
                    "demo",
                    "--config",
                    str(ROOT / "configs/d3.json"),
                    "--dry-run",
                    "--dev",
                    "2",
                ]
            )
        preview = json.loads(output.getvalue())
        self.assertEqual((preview["dev"], preview["test"], preview["seed"]), (6, 150, 42))
        self.assertFalse(self.out.exists())

    def test_reject_unknown_duplicate_or_invalid(self):
        custom = self.out.parent / "bad.json"
        for content in (
            '{"confidence":true}',
            '{"nms":1.1}',
            '{"model":" "}',
            '{"nms":NaN}',
            '{"allow_upload":true}',
            '{"temperature":2,"temperature":1}',
            "[]",
            '{"api_key":"do-not-print"}',
        ):
            with self.subTest(content=content), redirect_stderr(StringIO()) as err:
                custom.write_text(content, encoding="utf8")
                with self.assertRaises(SystemExit):
                    live(
                        [
                            "inputs",
                            str(self.out),
                            "--config",
                            str(custom),
                            "--method",
                            "direct",
                            "--model",
                            "mock",
                            "--dry-run",
                        ]
                    )
                self.assertNotIn("do-not-print", err.getvalue())
        self.assertFalse(self.out.exists())

    def test_preset_cannot_authorize_upload(self):
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            live(self.args + ["--revision", "test"])
        self.assertIn("--allow-upload", err.getvalue())
        self.assertFalse(self.out.exists())
