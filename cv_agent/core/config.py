"""Strict JSON defaults for CLI flags. No credentials or side effects in a preset."""

import json
from pathlib import Path


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate configuration key")
    return result


def _probability(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _count(value):
    return type(value) is int and value > 0


SPLIT_FIELDS = {"seed": lambda x: type(x) is int, "dev": _count, "test": _count}


def run_fields(methods):
    return {
        "method": lambda x: x in methods,
        "model": lambda x: isinstance(x, str) and bool(x.strip()),
        "confidence": _probability,
        "nms": _probability,
        "temperature": lambda x: type(x) in (int, float) and 0 <= x <= 2,
    }


def apply_preset(parser, args, fields, defaults=None):
    """Explicit CLI flags > preset > built-in defaults. Validate all supplied values."""
    values = {}
    if args.config is not None:
        try:
            values = json.loads(
                Path(args.config).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique
            )
        except (OSError, ValueError) as exc:
            parser.error(f"cannot read preset: {exc}")
        if not isinstance(values, dict):
            parser.error("configuration must be a JSON object")
        unknown = values.keys() - fields.keys()
        if unknown:
            parser.error("unsupported configuration keys: " + ", ".join(sorted(unknown)))
    for key, validate in fields.items():
        if key in values and not validate(values[key]):
            parser.error(f"invalid preset field: {key}")
        value = getattr(args, key)
        if value is None:
            value = values.get(key, (defaults or {}).get(key))
        if value is not None and not validate(value):
            parser.error(f"invalid option: --{key}")
        setattr(args, key, value)
    return args
