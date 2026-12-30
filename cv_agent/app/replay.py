"""Offline simulation on symbolic paths. No cloud client or model required."""

import argparse
from dataclasses import asdict
from pathlib import Path

from cv_agent.app.wiring import AGENT_POLICIES, agent_settings, run
from cv_agent.core.contracts import METHODS, Sample
from cv_agent.core.io import digest, dump, read
from cv_agent.simulation import FakeSAM, FakeTools, FakeVLM, ScriptedBackend


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("out", nargs="?", type=Path, help="fresh run directory")
    parser.add_argument("--method", choices=(*METHODS, "all"), default="all")
    parser.add_argument("--agent-policy", choices=AGENT_POLICIES)
    parser.add_argument(
        "--fixtures", type=Path, help="directory with inputs.jsonl and responses.jsonl"
    )
    args = parser.parse_args(argv)
    if args.out:
        config = {"mode": "simulation", "backend": "scripted-v1"}
        config.update(agent_settings(args.method, args.agent_policy))
        if args.fixtures:
            inputs = args.fixtures / "inputs.jsonl"
            responses = args.fixtures / "responses.jsonl"
            sam = vlm = ScriptedBackend(read(inputs), read(responses))
            config.update(backend="fixtures-v1", responses_sha256=digest(responses))
        else:
            inputs = Path("data/demo_inputs.jsonl")
            if not inputs.is_file():
                parser.error("missing data/demo_inputs.jsonl, run 'python -m cv_agent demo' first")
            sam, vlm = FakeSAM(), FakeVLM()
        run(inputs, args.out, sam, vlm, FakeTools(), method=args.method, config=config)
        return

    if args.fixtures:
        parser.error("--fixtures requires an output directory")
    if args.method != "all":
        parser.error("supply an output directory for a single method")
    from cv_agent.agent.controller import Controller
    from cv_agent.agent.prompts import DEFAULT_POLICY

    sample = Sample("simulated-01", "image.png", 100, 50, "Riders without helmets")
    agent = Controller(
        FakeSAM(), FakeVLM(), FakeTools(), policy=args.agent_policy or DEFAULT_POLICY
    )
    predictions, _ = agent.predict_pair(sample)
    for pred in predictions:
        print(dump(asdict(pred)))
