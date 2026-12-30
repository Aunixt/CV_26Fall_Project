"""Coordinates are half-open xyxy in original-image pixels unless stated otherwise."""

from math import isfinite


def validate(box, width, height):
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or not all(type(x) in (int, float) and isfinite(x) for x in box)
    ):
        raise ValueError("bad coordinate")
    x, y, r, b = box
    if not (0 <= x < r <= width and 0 <= y < b <= height):
        raise ValueError("invalid xyxy box")
    return tuple(box)


def xywh(box, width, height):
    if len(box) != 4 or not all(type(v) in (int, float) for v in box):
        raise ValueError("invalid xywh")
    x, y, w, h = box
    return validate((x, y, x + w, y + h), width, height)


def from_normalized(box, width, height, scale=1000):
    x, y, r, b = validate(box, scale, scale)
    return validate(
        (x * width / scale, y * height / scale, r * width / scale, b * height / scale),
        width,
        height,
    )


def from_crop(box, roi, view_w, view_h):
    x, y, r, b = validate(box, view_w, view_h)
    left, top, right, bottom = validate(roi, float("inf"), float("inf"))
    sx, sy = (right - left) / view_w, (bottom - top) / view_h
    return left + x * sx, top + y * sy, left + r * sx, top + b * sy


def checked_candidates(sample, candidates):
    if not isinstance(candidates, list):
        raise ValueError("expected a list of candidates")
    seen = set()
    for c in candidates:
        if not isinstance(c.id, str) or not c.id.strip() or c.id in seen:
            raise ValueError("invalid or duplicate candidate ID")
        seen.add(c.id)
        validate(c.box, sample.width, sample.height)
        if type(c.score) not in (int, float) or not 0 <= c.score <= 1:
            raise ValueError("invalid confidence")
    return candidates


def iou(a, b):
    def area(c):
        return (c[2] - c[0]) * (c[3] - c[1])

    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / (area(a) + area(b) - w * h)
