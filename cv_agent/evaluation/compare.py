"""Recompute a unified summary from saved predictions only. Never call a model."""

import argparse
import json
from pathlib import Path

from cv_agent.core.contracts import METHODS
from cv_agent.core.io import digest, read
from cv_agent.core.trace import Prefix, partition
from cv_agent.evaluation.metrics import evaluate, matches


def check_pair(trace, results, key):
    state = Prefix.from_dict(trace["prefix"])
    for name in ("agent", "agent_no_crop"):
        branch = trace[name]
        keep = set(state.keep)
        if state.uncertain:
            images = branch["images"]
            if len(images) != (3 if name == "agent" else 2) or images[:2] != [
                state.sample.image_path,
                state.overlay,
            ]:
                raise ValueError("different review context: " + key)
            partition(branch["review"], ("keep", "reject"), state.uncertain)
            keep.update(branch["review"]["keep"])
        elif branch:
            raise ValueError("unexpected review: " + key)
        expected = [list(c.box) for c in state.candidates if c.id in keep]
        if results[name][key]["boxes"] != expected:
            raise ValueError("predictions inconsistent with trace: " + key)
    return [c.box for c in state.candidates]


def compare(inputs_file, truth_file, run_dir):
    folder = Path(run_dir)
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if not config["shared_prefix"] or config["inputs_sha256"] != digest(inputs_file):
        raise ValueError("run does not match input manifest")
    if "truth_sha256" in config and config["truth_sha256"] != digest(truth_file):
        raise ValueError("truth changed after split")
    inputs, truth = read(inputs_file), read(truth_file)
    traces = read(folder / "traces.jsonl")
    if inputs.keys() != traces.keys():
        raise ValueError("incomplete traces")
    results, scores = {}, {}
    for name in METHODS:
        rows = read(folder / name / "predictions.jsonl")
        scores[name] = evaluate(inputs, truth, rows)
        if scores[name]["method"] != name:
            raise ValueError("wrong method in " + name)
        results[name] = rows

    candidates = {}
    perfect_counts = dict.fromkeys(METHODS, 0)
    triggered, wins, regressions, rescues = [], [], [], []
    actual = dict(
        vlm_calls=0, tool_calls=0, sam_calls=0, input_tokens=0, output_tokens=0, cost_cny=0
    )
    for key, sample in inputs.items():
        prefix = traces[key]["prefix"]
        if prefix["error"] or prefix["sample"] != sample:
            raise ValueError("invalid prefix for " + key)
        boxes = check_pair(traces[key], results, key)
        candidates[key] = dict(
            sample_id=key, boxes=boxes, method="candidate_only", status="ok", usage={}
        )
        # Logical per-method totals include the prefix twice. Physical execution ran it once.
        for field in actual:
            values = [results[name][key]["usage"][field] for name in METHODS]
            shared = prefix["usage"][field]
            if actual[field] is None or None in values or shared is None:
                actual[field] = None
            else:
                actual[field] += sum(values) - shared

        def perfect(method):
            pred, gt = results[method][key]["boxes"], truth[key]["boxes"]
            return len(pred) == len(gt) == matches(pred, gt)

        correct = {name: perfect(name) for name in METHODS}
        for name in METHODS:
            perfect_counts[name] += int(correct[name])
        full, control = correct["agent"], correct["agent_no_crop"]
        if full and not correct["sam_raw"] and not correct["direct"]:
            rescues.append(key)
        if prefix["uncertain"]:
            triggered.append(key)
            if full and not control:
                wins.append(key)
            if control and not full:
                regressions.append(key)

    for name, count in perfect_counts.items():
        scores[name]["perfect_detection"] = count / len(inputs)
    before = evaluate(inputs, truth, candidates)
    del before["mean_usage"]  # a diagnostic, no separate inference
    after = scores["agent"]
    return dict(
        config=config,
        truth_sha256=digest(truth_file),
        methods=scores,
        candidate_only=before,
        removed_fp=before["fp"] - after["fp"],
        lost_tp=before["tp"] - after["tp"],
        triggered=triggered,
        crop_wins=wins,
        crop_regressions=regressions,
        both_baselines_failed=rescues,
        physical_usage=actual,
    )


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("inputs")
    parser.add_argument("truth")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    report = compare(args.inputs, args.truth, args.run_dir)
    (args.run_dir / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    print("mode:", report["config"]["config"].get("mode", "custom"))
    print("method\tn\tP\tR\tF1\tMAE\tzero_rej\tVLM\ttools\tms\tCNY")
    for name, r in report["methods"].items():
        values = [r[k] for k in ("precision", "recall", "f1", "mae", "zero_rejection")]
        values += [
            r["mean_usage"][k] for k in ("vlm_calls", "tool_calls", "latency_ms", "cost_cny")
        ]
        print(name, r["n"], *["-" if x is None else f"{x:.3f}" for x in values], sep="\t")
    print(
        "reviews:",
        len(report["triggered"]),
        "FP removed:",
        report["removed_fp"],
        "TP lost:",
        report["lost_tp"],
    )
