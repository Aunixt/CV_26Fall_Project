"""Offline simulation on symbolic paths. No cloud client or model required."""

import argparse
from dataclasses import asdict
from pathlib import Path

from cv_agent.app.wiring import run
from cv_agent.core.contracts import METHODS, Sample
from cv_agent.core.io import dump
from cv_agent.simulation import FakeSAM, FakeTools, FakeVLM


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, help="fresh run directory")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    args = parser.parse_args(argv)
    if args.out:
        inputs = Path("data/demo_inputs.jsonl")
        if not inputs.is_file():
            parser.error("missing data/demo_inputs.jsonl, run 'python -m cv_agent demo' first")
        run(
            inputs,
            args.out,
            FakeSAM(),
            FakeVLM(),
            FakeTools(),
            method=args.method,
            config={"mode": "simulation", "backend": "scripted-v1"},
        )
        return

    if args.method != "all":
        parser.error("supply an output directory for a single method")
    from cv_agent.agent.controller import Controller

    sample = Sample("simulated-01", "image.png", 100, 50, "Riders without helmets")
    predictions, _ = Controller(FakeSAM(), FakeVLM(), FakeTools()).predict_pair(sample)
    for pred in predictions:
        print(dump(asdict(pred)))
