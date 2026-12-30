import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from PIL import Image
except ImportError:
    Image = None

from cv_agent.core.io import read
from cv_agent.dataset.d3 import export, image_pairs, split


def fixture():
    images = {
        i: dict(
            id=i,
            group_id=1,
            file_name=f"{i}.png",
            width=120,
            height=60,
            anno_id=[i * 2, i * 2, i * 2 + 1],
        )
        for i in range(6)
    }
    ann = {}
    for i in images:
        ann[2 * i] = dict(image_id=i, sent_id=[1, 2], bbox=[[5, 6, 10, 20]], iscrowd=[0])
        ann[2 * i + 1] = dict(image_id=i, sent_id=[2], bbox=[50, 0, 70, 60])
    sentences = {i: dict(raw_sent=f"query {i}", is_negative=i == 1) for i in (1, 2, 3)}
    return dict(
        images=images,
        annotations=ann,
        groups={1: dict(inner_sent_id=[1, 2, 3])},
        sentences=sentences,
    )


class TestData(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.pairs = [
            r for i in self.data["images"].values() for r in image_pairs(self.data, i, ".")
        ]

    def test_negative_expression_is_not_empty(self):
        self.assertEqual([len(b) for _, b, _ in self.pairs[:3]], [1, 2, 0])
        self.assertTrue(self.pairs[0][2]["is_negative"])
        self.assertEqual(self.pairs[0][1], [(5, 6, 15, 26)])

    def test_split(self):
        result = split(self.pairs, 1, 1)
        self.assertEqual(result, split(self.pairs, 1, 1))
        for rows in result.values():
            self.assertEqual(sorted(len(b) for _, b, _ in rows), [0, 1, 2])
        self.assertEqual(len({r[2]["image_id"] for rows in result.values() for r in rows}), 6)
        with self.assertRaises(ValueError):
            split(self.pairs, 1, 2)

    def test_invalid_annotation(self):
        del self.data["annotations"][0]
        with self.assertRaises(KeyError):
            image_pairs(self.data, self.data["images"][0], ".")

    @unittest.skipUnless(Image, "install Pillow to check images")
    def test_export(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            data = fixture()
            for i in data["images"]:
                Image.new("RGB", (120, 60), "white").save(root / f"{i}.png")
            export(data, root, root / "split", "fixture", 1, 1, 42)
            inp = read(root / "split/dev/inputs.jsonl")
            self.assertEqual(len(inp), 3)
            pilot = read(root / "split/pilot/inputs.jsonl")
            test = read(root / "split/test/inputs.jsonl")
            self.assertLessEqual(pilot.keys(), inp.keys())
            self.assertTrue(
                {r["image_path"] for r in pilot.values()}.isdisjoint(
                    r["image_path"] for r in test.values()
                )
            )
            self.assertEqual(
                sorted(len(r["boxes"]) for r in read(root / "split/pilot/truth.jsonl").values()),
                [0, 1, 2],
            )
