"""Write summary.json and cases.jsonl from saved outputs without model calls."""

import argparse
import json
from pathlib import Path

from cv_agent.core.contracts import METHODS
from cv_agent.core.io import digest, dump, read
from cv_agent.core.trace import Prefix, partition
from cv_agent.evaluation.metrics import evaluate_with_counts


def _check_calls(usage, vlm, tools, key):
    if (usage["vlm_calls"], usage["tool_calls"], usage["sam_calls"]) != (vlm, tools, 1):
        raise ValueError("inconsistent agent call counts: " + key)


def check_pair(trace, results, key):
    state = Prefix.from_dict(trace["prefix"])
    steps = 2 if state.candidates else 1
    _check_calls(trace["prefix"]["usage"], steps, steps, key)
    if state.candidates and (
        not isinstance(state.overlay, str)
        or not state.overlay.strip()
        or state.overlay == state.sample.image_path
    ):
        raise ValueError("invalid numbered overview: " + key)
    versioned = "agent_policy" in trace
    if versioned:
        tasks = trace.get("instructions")
        expected = {"plan", "verify"} if state.candidates else {"plan"}
        if (
            not isinstance(tasks, dict)
            or set(tasks) != expected
            or not all(isinstance(task, str) and task.strip() for task in tasks.values())
        ):
            raise ValueError("incomplete agent instructions: " + key)
    # Only legacy traces may omit both review instructions.
    if state.uncertain and (
        versioned or any("instruction" in trace[m] for m in ("agent", "agent_no_crop"))
    ):
        task = trace["agent"].get("instruction")
        if (
            not isinstance(task, str)
            or not task.strip()
            or task != trace["agent_no_crop"].get("instruction")
        ):
            raise ValueError("different review instruction: " + key)
    for name in ("agent", "agent_no_crop"):
        branch = trace[name]
        result = results[name][key]
        reason = "verified" if state.candidates else "no_candidates"
        keep = set(state.keep)
        if state.uncertain:
            reason = "review_crop" if name == "agent" else "review_full"
            images = branch["images"]
            if len(images) != (3 if name == "agent" else 2) or images[:2] != [
                state.sample.image_path,
                state.overlay,
            ]:
                raise ValueError("different review context: " + key)
            if name == "agent" and (
                not isinstance(images[2], str) or not images[2].strip() or images[2] in images[:2]
            ):
                raise ValueError("invalid crop view: " + key)
            partition(branch["review"], ("keep", "reject"), state.uncertain)
            keep.update(branch["review"]["keep"])
        elif branch:
            raise ValueError("unexpected review: " + key)
        _check_calls(
            result["usage"], steps + bool(state.uncertain), steps + (reason == "review_crop"), key
        )
        if result["stop_reason"] != reason:
            raise ValueError("inconsistent agent stop reason: " + key)
        expected = [list(c.box) for c in state.candidates if c.id in keep]
        if result["boxes"] != expected:
            raise ValueError("predictions inconsistent with trace: " + key)
    return state


def compare(inputs_file, truth_file, run_dir):
    summary, _ = compare_with_cases(inputs_file, truth_file, run_dir)
    return summary


def _stage_changes(counts):
    """Re-match each subset. Deferring an ID to review is not yet a rejection."""

    def change(before, after):
        return dict(removed_fp=before["fp"] - after["fp"], lost_tp=before["tp"] - after["tp"])

    remaining = counts["after_verify"]
    return dict(
        verify=change(counts["candidate_only"], remaining),
        review_crop=change(remaining, counts["agent"]),
        review_full=change(remaining, counts["agent_no_crop"]),
    )


def _describe_case(key, n_gt, stop_reason, detections):
    correct = {name: d["fp"] == d["fn"] == 0 for name, d in detections.items()}
    outcome = "not_triggered"
    if stop_reason == "review_crop":
        outcome = {
            (True, False): "win",
            (False, True): "regression",
            (True, True): "both_correct",
            (False, False): "both_incorrect",
        }[correct["agent"], correct["agent_no_crop"]]
    initial, final = detections["candidate_only"], detections["agent"]
    return dict(
        sample_id=key,
        group="zero" if not n_gt else "single" if n_gt == 1 else "multi",
        n_gt=n_gt,
        stop_reason=stop_reason,
        detections=detections,
        stage_changes=_stage_changes(detections),
        removed_fp=initial["fp"] - final["fp"],
        lost_tp=initial["tp"] - final["tp"],
        crop_outcome=outcome,
        agent_rescue=correct["agent"] and not correct["sam_raw"] and not correct["direct"],
    )


def compare_with_cases(inputs_file, truth_file, run_dir):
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
    results, scores, counts = {}, {}, {}
    for name in METHODS:
        rows = read(folder / name / "predictions.jsonl")
        scores[name], counts[name] = evaluate_with_counts(inputs, truth, rows)
        if scores[name]["method"] != name:
            raise ValueError("wrong method in " + name)
        results[name] = rows

    stages = {"candidate_only": {}, "after_verify": {}}
    policy = config["config"].get("agent_policy")
    actual = dict(
        vlm_calls=0, tool_calls=0, sam_calls=0, input_tokens=0, output_tokens=0, cost_cny=0
    )
    for key, sample in inputs.items():
        prefix = traces[key]["prefix"]
        if prefix["error"] or prefix["sample"] != sample:
            raise ValueError("invalid prefix for " + key)
        if policy is not None and policy != traces[key].get("agent_policy"):
            raise ValueError("inconsistent agent policy: " + key)
        state = check_pair(traces[key], results, key)
        retained = set(state.keep + state.uncertain)
        for stage, rows in stages.items():
            boxes = [
                c.box for c in state.candidates if stage == "candidate_only" or c.id in retained
            ]
            rows[key] = dict(sample_id=key, boxes=boxes, method=stage, status="ok", usage={})
        # Logical per-method totals include the prefix twice. Physical execution ran it once.
        for field in actual:
            values = [results[name][key]["usage"][field] for name in METHODS]
            shared = prefix["usage"][field]
            if actual[field] is None or None in values or shared is None:
                actual[field] = None
            else:
                actual[field] += sum(values) - shared

    diagnostics = {}
    for stage, rows in stages.items():
        diagnostics[stage], counts[stage] = evaluate_with_counts(inputs, truth, rows)
        del diagnostics[stage]["mean_usage"]  # no additional inference
    cases = [
        _describe_case(
            key,
            len(truth[key]["boxes"]),
            results["agent"][key]["stop_reason"],
            {name: rows[key] for name, rows in counts.items()},
        )
        for key in inputs
    ]
    triggered = [c["sample_id"] for c in cases if c["crop_outcome"] != "not_triggered"]
    summary = dict(
        config=config,
        truth_sha256=digest(truth_file),
        methods=scores,
        **diagnostics,
        stage_changes=_stage_changes({**scores, **diagnostics}),
        removed_fp=sum(c["removed_fp"] for c in cases),
        lost_tp=sum(c["lost_tp"] for c in cases),
        triggered=triggered,
        review_rate=len(triggered) / len(inputs),
        review_instructions_checked=sum("instruction" in traces[k]["agent"] for k in triggered),
        crop_wins=[c["sample_id"] for c in cases if c["crop_outcome"] == "win"],
        crop_regressions=[c["sample_id"] for c in cases if c["crop_outcome"] == "regression"],
        both_baselines_failed=[c["sample_id"] for c in cases if c["agent_rescue"]],
        physical_usage=actual,
    )
    return summary, cases


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("inputs")
    parser.add_argument("truth")
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    report, cases = compare_with_cases(args.inputs, args.truth, args.run_dir)
    (args.run_dir / "cases.jsonl").write_text(
        "".join(dump(row) + "\n" for row in cases), encoding="utf8"
    )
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
        "crop wins:",
        len(report["crop_wins"]),
        "regressions:",
        len(report["crop_regressions"]),
        "FP removed:",
        report["removed_fp"],
        "TP lost:",
        report["lost_tp"],
    )
    for stage, delta in report["stage_changes"].items():
        print(stage, "FP removed:", delta["removed_fp"], "TP lost:", delta["lost_tp"])
