"""Usage: python evaluate.py inputs.jsonl truth.jsonl predictions.jsonl"""

import argparse
import json
from dataclasses import asdict
from math import sqrt

from cv_agent.core.contracts import Sample, Usage
from cv_agent.core.geometry import iou, validate
from cv_agent.core.io import read


def matches(pred, gt):
    # Maximum-cardinality bipartite matching by augmenting paths.
    edges = [[j for j, g in enumerate(gt) if iou(p, g) >= 0.5] for p in pred]
    owner = {}

    def add(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or add(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(add(i, set()) for i in range(len(pred)))


def evaluate(inputs, truth, output):
    summary, _ = evaluate_with_counts(inputs, truth, output)
    return summary


def evaluate_with_counts(inputs, truth, output):
    """Use the same one-to-one matches for aggregate and per-sample metrics."""
    if not inputs or inputs.keys() != truth.keys() or inputs.keys() != output.keys():
        raise ValueError("empty or mismatched sample IDs")
    methods = {r["method"] for r in output.values()}
    if len(methods) != 1:
        raise ValueError("mixed methods")
    tp = fp = fn = 0
    err = []
    negatives = rejects = zero_fp = multi_tp = multi_gt = 0
    usage = []
    counts = {}
    for k, s in inputs.items():
        sample = Sample(**s)
        row = output[k]
        if (
            any(r["sample_id"] != k or not isinstance(r["boxes"], list) for r in (truth[k], row))
            or sample.sample_id != k
        ):
            raise ValueError("invalid row: " + k)
        if row["status"] != "ok":
            raise ValueError("retry failed sample before scoring: " + k)
        usage.append(Usage(**row["usage"]))
        gt, pred = (
            [validate(b, sample.width, sample.height) for b in r["boxes"]] for r in (truth[k], row)
        )
        hit = matches(pred, gt)
        counts[k] = dict(tp=hit, fp=len(pred) - hit, fn=len(gt) - hit)
        tp += hit
        fp += len(pred) - hit
        fn += len(gt) - hit
        err.append(len(pred) - len(gt))
        if not gt:
            negatives += 1
            rejects += int(not pred)
            zero_fp += len(pred)
        elif len(gt) > 1:
            multi_tp += hit
            multi_gt += len(gt)
    n = len(err)

    def div(a, b):
        return a / b if b else None

    avg = {
        name: sum(getattr(u, name) for u in usage) / n
        if all(getattr(u, name) is not None for u in usage)
        else None
        for name in asdict(usage[0])
    }
    summary = dict(
        method=methods.pop(),
        n=n,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=div(tp, tp + fp),
        recall=div(tp, tp + fn),
        f1=div(2 * tp, 2 * tp + fp + fn),
        mae=sum(map(abs, err)) / n,
        rmse=sqrt(sum(d * d for d in err) / n),
        exact=err.count(0) / n,
        perfect_detection=sum(d["fp"] == d["fn"] == 0 for d in counts.values()) / n,
        zero_rejection=div(rejects, negatives),
        zero_fp=zero_fp,
        multi_recall=div(multi_tp, multi_gt),
        mean_usage=avg,
    )
    return summary, counts


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Score a single predictions file.")
    parser.add_argument("inputs")
    parser.add_argument("truth")
    parser.add_argument("predictions")
    args = parser.parse_args(argv)
    scores = evaluate(read(args.inputs), read(args.truth), read(args.predictions))
    print(json.dumps(scores, indent=2, allow_nan=False))
