"""Check ownership boundaries and run the CLI with peer modules physically absent."""

import ast
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "cv_agent"
DOMAINS = ("vision", "language", "agent", "dataset", "evaluation")


class TestBoundaries(unittest.TestCase):
    def test_business_modules_import_only_themselves_and_core(self):
        for owner in ("core", *DOMAINS):
            for source in (PACKAGE / owner).rglob("*.py"):
                tree = ast.parse(source.read_text(encoding="utf8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        names = [n.name for n in node.names]
                    elif isinstance(node, ast.ImportFrom):
                        # Relative imports confined to this package are also fine.
                        if node.level:
                            depth = len(source.relative_to(PACKAGE).parts) - 1
                            self.assertLessEqual(node.level, depth, source)
                            continue
                        names = [node.module]
                        if node.module == "cv_agent":
                            names = ["cv_agent." + n.name for n in node.names]
                    else:
                        continue
                    for name in names:
                        if name.startswith("cv_agent."):
                            self.assertIn(
                                name.split(".")[1],
                                {owner, "core"},
                                f"{source.name}:{node.lineno} imports {name}",
                            )

    def test_standalone_commands_without_other_domains(self):
        commands = {
            "vision": ["replay", "out", "--method", "sam_raw"],
            "language": ["replay", "out", "--method", "direct"],
            "agent": ["replay", "out", "--method", "agent"],
            "dataset": ["prepare", "--help"],
            "evaluation": [
                "evaluate",
                "data/demo_inputs.jsonl",
                "data/demo_truth.jsonl",
                "data/demo_pred.jsonl",
            ],
        }
        for domain, args in commands.items():
            with self.subTest(domain=domain), TemporaryDirectory() as folder:
                work = Path(folder)
                for part in ("", "core", "app", domain):
                    target = work / "cv_agent" / part
                    target.mkdir(parents=True, exist_ok=True)
                    for source in (PACKAGE / part).glob("*.py"):
                        shutil.copyfile(source, target / source.name)
                (work / "data").mkdir()
                for source in (ROOT / "data").glob("demo_*.jsonl"):
                    shutil.copyfile(source, work / "data" / source.name)
                # Ignore PYTHONPATH and third-party packages in the parent environment.
                result = subprocess.run(
                    [sys.executable, "-E", "-S", "-B", "-m", "cv_agent", *args],
                    cwd=work,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                if args[0] == "replay":
                    rows = (
                        (work / "out" / "predictions.jsonl").read_text(encoding="utf8").splitlines()
                    )
                    self.assertEqual(len(rows), 4)
                    for line in rows:
                        row = json.loads(line)
                        self.assertEqual((row["method"], row["status"]), (args[-1], "ok"))
