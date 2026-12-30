"""Local numbered views. Pillow is optional for protocol-only tests."""

import json
from math import ceil, floor
from pathlib import Path

from cv_agent.core.images import image_for, stem


def crop_roi(sample, candidates, ids):
    subset = [c.box for c in candidates if c.id in ids]
    if not ids or len(set(ids)) != len(ids) or len(subset) != len(ids):
        raise ValueError("invalid crop IDs")
    left, top = min(b[0] for b in subset), min(b[1] for b in subset)
    right, bottom = max(b[2] for b in subset), max(b[3] for b in subset)
    dx, dy = 0.15 * (right - left), 0.15 * (bottom - top)
    return (
        max(0, floor(left - dx)),
        max(0, floor(top - dy)),
        min(sample.width, ceil(right + dx)),
        min(sample.height, ceil(bottom + dy)),
    )


class NumberedViews:
    def __init__(self, folder):
        self.folder = Path(folder)

    @staticmethod
    def _draw(image, candidates, offset=(0, 0), scale=1):
        from PIL import ImageDraw, ImageFont

        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=max(12, round(image.width / 70)))
        for c in candidates:
            x, y, right, bottom = [(v - offset[i % 2]) * scale for i, v in enumerate(c.box)]
            draw.rectangle(
                (floor(x), floor(y), ceil(right) - 1, ceil(bottom) - 1),
                outline="#00eacf",
                width=max(2, image.width // 500),
            )
            left, top, right, bottom = draw.textbbox((0, 0), c.id, font=font)
            w, h = right - left + 6, bottom - top + 6
            px = max(0, min(floor(x), image.width - w))
            py = max(0, min(floor(y) - h if y >= h else floor(y), image.height - h))
            draw.rectangle((px, py, px + w - 1, py + h - 1), fill="#062345")
            draw.text((px + 3 - left, py + 3 - top), c.id, font=font, fill="white")

    def overlay(self, sample, candidates):
        image = image_for(sample)
        self._draw(image, candidates)
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / (stem(sample) + "-overview.png")
        image.save(path)
        return str(path)

    def crop(self, sample, candidates, ids):
        roi = crop_roi(sample, candidates, ids)
        image = image_for(sample).crop(roi)
        image = image.resize((image.width * 2, image.height * 2))
        self._draw(image, [c for c in candidates if c.id in ids], roi[:2], 2)
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / (stem(sample) + "-detail.png")
        image.save(path)
        path.with_suffix(".json").write_text(
            json.dumps(dict(ids=ids, roi=roi, scale=2)), encoding="utf8"
        )
        return str(path)
