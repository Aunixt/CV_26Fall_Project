"""Synthetic boxes only. No images, real model calls, or benchmark estimates."""

import json
from dataclasses import asdict
from pathlib import Path

from cv_agent.core.contracts import Prediction, Sample
from cv_agent.core.io import read
from cv_agent.evaluation.metrics import evaluate


def demo(base=None):
    base = Path(base) if base else Path(__file__).resolve().parents[2] / "data"
    base.mkdir(exist_ok=True)
    a = (0, 0, 20, 20)
    b = (60, 10, 90, 40)
    cases = [([a], [a]), ([a, b], [a, b, a]), ([], [b]), ([a], [b])]
    rows = [[], [], []]
    for i, (gt, pred) in enumerate(cases, 1):
        k = f"synthetic-{i}"
        rows[0].append(asdict(Sample(k, "unused.png", 100, 50, "synthetic check")))
        rows[1].append(dict(sample_id=k, boxes=gt))
        rows[2].append(asdict(Prediction(k, "synthetic", pred)))
    paths = [base / (name + ".jsonl") for name in ["demo_inputs", "demo_truth", "demo_pred"]]
    for path, lines in zip(paths, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf8", newline="\n")
    return evaluate(*map(read, paths))


def main(argv=None, *, prog=None):
    import argparse

    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("directory", nargs="?", help="folder for synthetic scoring inputs")
    args = parser.parse_args(argv)
    print(json.dumps(demo(args.directory), indent=2))
