"""Paired regression cases for the complete offline path, including saved reports."""

import json
import shutil
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from cv_agent.app.replay import main as replay
from cv_agent.core.io import digest, dump, read
from cv_agent.evaluation.compare import compare
from cv_agent.evaluation.compare import main as score

FIXTURES = Path(__file__).resolve().parents[1] / "examples" / "agent_eval"


class TestAgentEval(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.inputs = root / "inputs.jsonl"
        self.truth = FIXTURES / "truth.jsonl"
        self.out = root / "out"
        # Keep truth outside the workspace supplied to the inference CLI.
        shutil.copyfile(FIXTURES / "inputs.jsonl", self.inputs)
        shutil.copyfile(FIXTURES / "responses.jsonl", root / "responses.jsonl")
        replay([str(self.out), "--fixtures", str(root)])

    def test_offline_report(self):
        with redirect_stdout(StringIO()):
            score([str(self.inputs), str(self.truth), str(self.out)])
        report = json.loads((self.out / "summary.json").read_text(encoding="utf8"))
        cases = read(self.out / "cases.jsonl")
        meta = report["config"]["config"]
        self.assertEqual(meta["mode"], "simulation")
        self.assertEqual(meta["agent_policy"], "v2")
        self.assertEqual(set(meta["prompts"]), {"plan", "verify", "review"})
        self.assertEqual(meta["responses_sha256"], digest(FIXTURES / "responses.jsonl"))
        self.assertEqual(cases.keys(), read(self.inputs).keys())
        self.assertEqual(
            {k: c["crop_outcome"] for k, c in cases.items()},
            {
                "empty": "not_triggered",
                "filter": "not_triggered",
                "multi": "both_correct",
                "zoom-win": "win",
                "zoom-loss": "regression",
                "miss": "both_incorrect",
            },
        )
        self.assertEqual(cases["empty"]["stop_reason"], "no_candidates")
        self.assertEqual(cases["filter"]["removed_fp"], 1)
        self.assertEqual(cases["multi"]["detections"]["agent"]["tp"], 2)
        self.assertEqual(cases["zoom-loss"]["lost_tp"], 1)
        self.assertEqual(cases["miss"]["detections"]["agent"], dict(tp=0, fp=1, fn=1))
        self.assertEqual(report["review_instructions_checked"], 4)
        self.assertEqual(report["review_rate"], 4 / 6)
        self.assertEqual(report["crop_wins"], ["zoom-win"])
        self.assertEqual(report["crop_regressions"], ["zoom-loss"])
        self.assertEqual(report["both_baselines_failed"], ["zoom-win"])
        self.assertEqual((report["removed_fp"], report["lost_tp"]), (2, 1))
        self.assertEqual(report["stage_changes"]["verify"], dict(removed_fp=2, lost_tp=0))
        self.assertEqual(report["stage_changes"]["review_crop"], dict(removed_fp=0, lost_tp=1))
        self.assertEqual(report["stage_changes"]["review_full"], dict(removed_fp=0, lost_tp=1))
        self.assertEqual(cases["zoom-win"]["stage_changes"]["review_full"]["lost_tp"], 1)
        self.assertEqual(cases["zoom-win"]["stage_changes"]["review_crop"]["lost_tp"], 0)
        self.assertEqual(cases["zoom-loss"]["stage_changes"]["review_crop"]["lost_tp"], 1)
        self.assertEqual(cases["miss"]["detections"]["candidate_only"]["fn"], 1)
        self.assertEqual(report["physical_usage"]["vlm_calls"], 25)
        self.assertEqual(report["physical_usage"]["sam_calls"], 12)
        agent = report["methods"]["agent"]
        self.assertEqual(agent["f1"], report["methods"]["agent_no_crop"]["f1"])
        self.assertEqual((agent["exact"], agent["perfect_detection"]), (5 / 6, 4 / 6))

    def test_mismatched_instruction_and_duplicate_crop(self):
        path = self.out / "traces.jsonl"
        rows = read(path)
        row = rows["zoom-win"]
        row["agent_no_crop"]["instruction"] = "changed"
        self.assert_invalid(path, rows, "different review instruction")
        row["agent_no_crop"]["instruction"] = row["agent"]["instruction"]
        row["agent"]["images"][2] = row["agent"]["images"][0]
        self.assert_invalid(path, rows, "invalid crop view")

    def test_mixed_policy_is_not_a_single_experiment(self):
        path = self.out / "traces.jsonl"
        rows = read(path)
        rows["empty"]["agent_policy"] = "v1"
        self.assert_invalid(path, rows, "inconsistent agent policy")

    def test_invalid_usage_and_stop_reason(self):
        path = self.out / "agent_no_crop" / "predictions.jsonl"
        rows = read(path)
        rows["zoom-loss"]["usage"]["tool_calls"] = 3
        self.assert_invalid(path, rows, "call counts")
        rows["zoom-loss"]["usage"]["tool_calls"] = 2
        rows["filter"]["stop_reason"] = "review_full"
        self.assert_invalid(path, rows, "stop reason")

    def test_legacy_traces_do_not_claim_instruction_checks(self):
        path = self.out / "traces.jsonl"
        rows = read(path)
        for trace in rows.values():
            for name in ("agent", "agent_no_crop"):
                trace[name].pop("instruction", None)
        self.assert_invalid(path, rows, "different review instruction")
        config = self.out / "config.json"
        meta = json.loads(config.read_text(encoding="utf8"))
        del meta["config"]["agent_policy"]
        config.write_text(dump(meta), encoding="utf8")
        for trace in rows.values():
            del trace["agent_policy"], trace["instructions"]
        path.write_text("\n".join(map(dump, rows.values())), encoding="utf8")
        report = compare(self.inputs, self.truth, self.out)
        self.assertEqual(report["review_instructions_checked"], 0)
        self.assertEqual(report["crop_wins"], ["zoom-win"])

    def assert_invalid(self, path, rows, reason):
        path.write_text("\n".join(map(dump, rows.values())), encoding="utf8")
        with self.assertRaisesRegex(ValueError, reason):
            compare(self.inputs, self.truth, self.out)
