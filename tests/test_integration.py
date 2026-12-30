import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from cv_agent.agent.controller import Controller
from cv_agent.app.live import main as live
from cv_agent.app.runner import run_baseline
from cv_agent.app.wiring import agent_settings, run
from cv_agent.core.io import digest, dump, read
from cv_agent.evaluation.compare import compare
from cv_agent.language.direct import Direct
from cv_agent.language.qwen import Qwen
from cv_agent.simulation import FakeSAM, FakeTools
from cv_agent.vision.baseline import SamRaw
from tests.fixtures import BOX, SAMPLE, Script


class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.sam = Mock(wraps=FakeSAM())
        self.vlm = Script()

    def test_independent_baselines(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            inputs = path / "inputs.jsonl"
            inputs.write_text(dump(asdict(SAMPLE)), encoding="utf8")
            for name, predictor in (("sam_raw", SamRaw(self.sam)), ("direct", Direct(self.vlm))):
                run_baseline(inputs, path / name, predictor, config={"mode": "simulation"})
                row = read(path / name / "predictions.jsonl")["1"]
                self.assertEqual((row["method"], row["status"]), (name, "ok"))
            self.assertEqual((self.sam.segment.call_count, len(self.vlm.calls)), (1, 1))

    def test_only_supply_the_selected_backend(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            inputs = path / "inputs.jsonl"
            inputs.write_text(dump(asdict(SAMPLE)), encoding="utf8")
            run(inputs, path / "a", sam=self.sam, method="sam_raw", config={})
            run(inputs, path / "b", vlm=self.vlm, method="direct", config={})
            self.assertEqual(read(path / "a/predictions.jsonl")["1"]["status"], "ok")
            self.assertEqual(read(path / "b/predictions.jsonl")["1"]["status"], "ok")
            with self.assertRaisesRegex(ValueError, "missing visual tools"):
                run(inputs, path / "c", self.sam, self.vlm, method="agent", config={})
            self.assertFalse((path / "c").exists())

    def test_four_way_summary_and_freeze(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            inp, gt, out = path / "inputs.jsonl", path / "truth.jsonl", path / "out"
            inp.write_text(dump(asdict(SAMPLE)), encoding="utf8")
            gt.write_text(dump(dict(sample_id="1", boxes=[BOX])), encoding="utf8")
            meta = dict(split="dev", inputs_sha256=digest(inp), truth_sha256=digest(gt))
            (path / "split_metadata.json").write_text(dump(meta), encoding="utf8")
            run(inp, out, self.sam, self.vlm, FakeTools(), config={"mode": "simulation"})
            report = compare(inp, gt, out)
            self.assertEqual(report["physical_usage"]["vlm_calls"], 5)
            self.assertEqual(report["physical_usage"]["sam_calls"], 2)
            self.assertAlmostEqual(report["physical_usage"]["cost_cny"], 0.5)
            self.assertEqual(report["crop_wins"], ["1"])
            self.assertEqual(report["methods"]["agent"]["perfect_detection"], 1.0)
            traces = out / "traces.jsonl"
            old = traces.read_text(encoding="utf8")
            row = json.loads(old)
            row["agent_no_crop"]["images"][1] = "different.png"
            traces.write_text(dump(row), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "different review context"):
                compare(inp, gt, out)
            traces.write_text(old, encoding="utf8")
            self.assertEqual(report["both_baselines_failed"], ["1"])
            self.assertEqual((report["removed_fp"], report["lost_tp"]), (1, 0))
            with self.assertRaises(FileExistsError):
                run(inp, out, self.sam, self.vlm, FakeTools(), config={})
            gt.write_text(dump(dict(sample_id="1", boxes=[])), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "truth changed"):
                compare(inp, gt, out)

    def test_live_selection_with_mocked_backends(self):
        self.sam.peaks = []
        with (
            TemporaryDirectory() as folder,
            patch.dict(
                "os.environ",
                QWEN_ENDPOINT="https://example.invalid/v1/chat/completions",
                DASHSCOPE_API_KEY="never-log-this-value",
            ),
            patch("cv_agent.app.live.image_for"),
            patch("cv_agent.vision.sam3_backend.Sam3", return_value=self.sam) as load_sam,
            patch("cv_agent.language.qwen.Qwen", return_value=self.vlm) as load_vlm,
            patch("cv_agent.vision.tools.NumberedViews", return_value=FakeTools()),
        ):
            path = Path(folder)
            inputs = path / "inputs.jsonl"
            inputs.write_text(dump(asdict(SAMPLE)), encoding="utf8")
            checkpoint = path / "fake.pt"
            checkpoint.touch()
            vision = ["--checkpoint", str(checkpoint), "--confidence", "0.4", "--nms", "0.5"]
            language = ["--model", "mock", "--allow-upload"]
            for method, args, schemas in (
                ("sam_raw", vision, set()),
                ("direct", language, {"direct"}),
                ("agent", vision + language, {"plan", "verify", "review"}),
                ("all", vision + language, {"direct", "plan", "verify", "review"}),
            ):
                load_sam.reset_mock()
                load_vlm.reset_mock()
                out = path / method
                live([str(inputs), str(out), "--method", method, "--revision", "test", *args])
                self.assertEqual(load_sam.called, method != "direct")
                self.assertEqual(load_vlm.called, method != "sam_raw")
                config = (out / "config.json").read_text(encoding="utf8")
                self.assertNotIn("never-log-this-value", config)
                self.assertEqual(set(json.loads(config)["config"].get("prompts", {})), schemas)
                if load_vlm.called:
                    self.assertEqual(set(load_vlm.call_args.kwargs["prompts"]), schemas)

    def test_qwen_wire_text_and_shared_review_in_both_policies(self):
        for version in ("v1", "v2"):
            with (
                self.subTest(version=version),
                patch("cv_agent.language.qwen.encode_image", side_effect=lambda path: path),
            ):
                prompts = agent_settings("agent", version)["prompts"]
                client = Qwen(
                    "mock", "https://example.invalid/chat/completions", "fake", prompts=prompts
                )
                replies = [
                    self.vlm.data["plan"],
                    self.vlm.data["verify"],
                    dict(keep=["c02"], reject=[]),
                    dict(keep=[], reject=["c02"]),
                ]
                client._post = Mock(
                    side_effect=[
                        dict(
                            choices=[dict(finish_reason="stop", message=dict(content=dump(reply)))],
                            usage=dict(prompt_tokens=10, completion_tokens=2),
                        )
                        for reply in replies
                    ]
                )
                agent = Controller(self.sam, client, FakeTools(), policy=version)
                pair, trace = agent.predict_pair(SAMPLE)
                self.assertEqual([p.boxes for p in pair], [[BOX], []])
                calls = [
                    call.args[0]["messages"][0]["content"] for call in client._post.call_args_list
                ]
                self.assertEqual(len(calls), 4)
                self.assertEqual(calls[2][:-1], calls[3][:-1] + ["detail.png"])
                self.assertEqual(calls[2][-1], calls[3][-1])
                tasks = {**trace["instructions"], "review": trace["agent"]["instruction"]}
                for content, stage in zip(calls, ("plan", "verify", "review", "review")):
                    text = content[-1]["text"]
                    self.assertTrue(text.startswith(prompts[stage]))
                    self.assertTrue(text.endswith("Query: " + tasks[stage]))
