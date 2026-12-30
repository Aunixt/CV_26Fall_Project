"""File-based experiment runner. Predictors are supplied by the caller."""

import subprocess
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from platform import python_version

from cv_agent.core.contracts import (
    MAX_TOOL_CALLS,
    MAX_VLM_CALLS,
    METHODS,
    PairedPredictor,
    Predictor,
)
from cv_agent.core.io import dump, load_inputs


def source_info():
    """Record the checkout that contains this code, never an unrelated working directory."""
    root = Path(__file__).resolve().parents[2]
    meta = dict(python=python_version(), git_commit=None, git_dirty=None)
    if not (root / ".git").exists():
        return meta

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, check=True, capture_output=True, timeout=5
        ).stdout.strip()

    try:
        meta["git_commit"] = git("rev-parse", "--verify", "HEAD").decode("ascii")
        meta["git_dirty"] = bool(git("status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        pass
    return meta


def _start(inputs, out, config, **extra):
    info, samples = load_inputs(inputs)
    source = source_info()
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(config=config, source=source, **info, **extra)
    (folder / "config.json").write_text(dump(meta), encoding="utf8")
    return folder, samples


def run_baseline(inputs, out, predictor: Predictor, *, config):
    """Run any individual predictor, without importing its implementation."""
    folder, samples = _start(inputs, out, config)
    with (folder / "predictions.jsonl").open("x", encoding="utf8", buffering=1) as f:
        for sample in samples:
            pred = predictor.predict(sample)
            if pred.sample_id != sample.sample_id:
                raise ValueError("wrong prediction sample ID")
            print(dump(asdict(pred)), file=f)


def run_suite(inputs, out, raw: Predictor, direct: Predictor, agent: PairedPredictor, *, config):
    folder, samples = _start(
        inputs,
        out,
        config,
        shared_prefix=True,
        max_agent_vlm=MAX_VLM_CALLS,
        max_agent_tools=MAX_TOOL_CALLS,
    )
    with ExitStack() as stack:

        def writer(relative):
            path = folder / relative
            path.parent.mkdir(exist_ok=True)
            return stack.enter_context(path.open("x", encoding="utf8", buffering=1))

        files = {name: writer(name + "/predictions.jsonl") for name in METHODS}
        traces = writer("traces.jsonl")
        failures = writer("failures.jsonl")
        for index, sample in enumerate(samples):
            outputs = [raw.predict(sample), direct.predict(sample)]
            # Alternate order to reduce systematic latency bias.
            pair, trace = agent.predict_pair(sample, crop_first=index % 2 == 0)
            outputs.extend(pair)
            if (
                len(outputs) != len(METHODS)
                or {p.method for p in outputs} != set(METHODS)
                or trace["sample_id"] != sample.sample_id
                or any(p.sample_id != sample.sample_id for p in outputs)
            ):
                raise ValueError("inconsistent predictor outputs for " + sample.sample_id)
            print(dump(trace), file=traces)
            for pred in outputs:
                print(dump(asdict(pred)), file=files[pred.method])
                if pred.status != "ok":
                    print(
                        dump(
                            dict(
                                sample_id=sample.sample_id,
                                method=pred.method,
                                reason=pred.stop_reason,
                            )
                        ),
                        file=failures,
                    )
