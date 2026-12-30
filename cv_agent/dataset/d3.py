"""Build disjoint, equal-quota dev/test manifests using the official D3 toolkit."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random

from cv_agent.core.config import SPLIT_FIELDS, apply_preset
from cv_agent.core.contracts import Sample
from cv_agent.core.geometry import xywh
from cv_agent.core.images import image_for
from cv_agent.core.io import digest, dump


def bbox_values(box):
    if hasattr(box, "tolist"):
        box = box.tolist()
    if len(box) == 1:
        box = box[0]
        if hasattr(box, "tolist"):
            box = box.tolist()
    return box


def is_crowd(annotation):
    value = annotation.get("iscrowd", 0)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return any(value)
    return bool(value)


def image_pairs(data, image, image_root):
    iid, group = image["id"], image["group_id"]
    ids = set(image["anno_id"])
    annotations = [data["annotations"][a] for a in sorted(ids)]
    if any(a["image_id"] != iid or not a["sent_id"] for a in annotations):
        raise ValueError("invalid annotation linkage")
    if any(is_crowd(a) for a in annotations):
        raise ValueError("crowd")
    file = Path(image_root) / image["file_name"]
    if not file.resolve().is_relative_to(Path(image_root).resolve()):
        raise ValueError("invalid image path")
    pairs = []
    # Image-level sent_ids only cover present instances and would discard negatives.
    for sid in sorted(set(data["groups"][group]["inner_sent_id"])):
        sent = data["sentences"][sid]
        sample = Sample(
            f"d3-{iid}-{sid}",
            file.as_posix(),
            int(image["width"]),
            int(image["height"]),
            sent["raw_sent"],
        )
        boxes = [
            xywh(bbox_values(a["bbox"]), sample.width, sample.height)
            for a in annotations
            if sid in a["sent_id"]
        ]
        pairs.append(
            (
                sample,
                boxes,
                dict(
                    image_id=int(iid),
                    group_id=int(group),
                    sent_id=int(sid),
                    is_negative=bool(sent["is_negative"]),
                ),
            )
        )
    if not pairs:
        raise ValueError("no valid group descriptions")
    return pairs


def split(pairs, dev=10, test=50, seed=42):
    if min(dev, test) < 1:
        raise ValueError("quotas must be positive")
    rng = Random(seed)
    pools = [{}, {}, {}]
    for row in pairs:
        key = row[2]["image_id"]
        pools[min(len(row[1]), 2)].setdefault(key, []).append(row)
    # Draw images, then descriptions. Reassign an image when strata compete for it.
    order = [sorted(pool) for pool in pools]
    for images in order:
        rng.shuffle(images)
    owners = {}

    def assign(layer, seen):
        for key in order[layer]:
            if key not in owners:
                owners[key] = layer
                return True
        for key in order[layer]:
            if key not in seen and owners[key] != layer:
                seen.add(key)
                if assign(owners[key], seen):
                    owners[key] = layer
                    return True
        return False

    for layer in sorted(range(3), key=lambda k: len(pools[k])):
        for _ in range(dev + test):
            if not assign(layer, set()):
                raise ValueError("not enough distinct images, reduce quotas before inference")
    result = {"dev": [], "test": []}
    paths = set()
    for layer in range(3):
        rows = [rng.choice(pools[layer][key]) for key, k in owners.items() if k == layer]
        rng.shuffle(rows)
        for i, row in enumerate(rows):
            path = Path(row[0].image_path).resolve()
            if path in paths:
                raise ValueError("same image file under different IDs")
            paths.add(path)
            result["dev" if i < dev else "test"].append(row)
    for rows in result.values():
        rng.shuffle(rows)
    return result


def export(data, root, out, version, dev, test, seed):
    pairs, excluded = [], Counter()
    for iid in sorted(data["images"]):
        try:
            rows = image_pairs(data, data["images"][iid], root)
            image_for(rows[0][0])
            pairs.extend(rows)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            excluded[reason] += 1
    print("eligible pairs:", len(pairs), "excluded images:", dict(excluded))
    groups = split(pairs, dev, test, seed)
    # A, B and C share the same three smoke-test images, all from dev.
    groups["pilot"] = [
        next(row for row in groups["dev"] if min(len(row[1]), 2) == layer) for layer in range(3)
    ]
    Random(seed).shuffle(groups["pilot"])
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in groups.items():
        folder = out / name
        folder.mkdir()
        inputs, truth = folder / "inputs.jsonl", folder / "truth.jsonl"
        inputs.write_text(
            "".join(dump(asdict(s)) + "\n" for s, _, _ in rows), encoding="utf8", newline="\n"
        )
        truth.write_text(
            "".join(dump(dict(sample_id=s.sample_id, boxes=b)) + "\n" for s, b, _ in rows),
            encoding="utf8",
            newline="\n",
        )
        meta = dict(
            source="shikras/d-cube",
            version=version,
            seed=seed,
            dev_per_stratum=dev,
            test_per_stratum=test,
            split=name,
            inputs_sha256=digest(inputs),
            truth_sha256=digest(truth),
            n=len(rows),
            excluded_images=excluded,
            records={s.sample_id: m for s, _, m in rows},
        )
        (folder / "split_metadata.json").write_text(dump(meta), encoding="utf8")


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("annotations", type=Path, help="trusted official PKL directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--config", type=Path, help="JSON split defaults")
    parser.add_argument("--dry-run", action="store_true", help="show quotas without opening data")
    parser.add_argument("--dev", type=int, help="per stratum")
    parser.add_argument("--test", type=int, help="per stratum")
    parser.add_argument("--seed", type=int)
    args = apply_preset(
        parser, parser.parse_args(argv), SPLIT_FIELDS, {"dev": 10, "test": 50, "seed": 42}
    )
    if args.dry_run:
        print(
            dump(
                dict(
                    dry_run=True,
                    seed=args.seed,
                    dev=args.dev * 3,
                    test=args.test * 3,
                    pilot_from_dev=3,
                )
            )
        )
        return
    from d_cube import D3

    dataset = D3(str(args.images), str(args.annotations))
    export(dataset.data, args.images, args.out, args.version, args.dev, args.test, args.seed)
