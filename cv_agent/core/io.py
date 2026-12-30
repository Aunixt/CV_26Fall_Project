"""JSONL and frozen manifests. No dependency on models, evaluation or datasets."""

import json
from hashlib import sha256
from pathlib import Path

from cv_agent.core.contracts import Sample


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def dump(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False)


def manifest_info(inputs):
    checksum = digest(inputs)
    path = Path(inputs).with_name("split_metadata.json")
    if not path.exists():
        return dict(inputs_sha256=checksum)
    meta = json.loads(path.read_text(encoding="utf8"))
    if meta["inputs_sha256"] != checksum:
        raise ValueError("inputs changed after split")
    return dict(inputs_sha256=checksum, truth_sha256=meta["truth_sha256"], split=meta["split"])


def read(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["sample_id"]
            if key in out:
                raise ValueError("duplicate " + key)
            out[key] = row
    return out


def load_inputs(inputs):
    info = manifest_info(inputs)
    samples = [Sample(**row) for row in read(inputs).values()]
    if not samples:
        raise ValueError("empty input")
    return info, samples
