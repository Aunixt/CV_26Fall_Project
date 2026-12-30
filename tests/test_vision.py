import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from PIL import Image
except ImportError:
    Image = None

from unittest.mock import Mock

from cv_agent.core.contracts import Candidate, Sample
from cv_agent.simulation import FakeSAM
from cv_agent.vision.baseline import SamRaw
from cv_agent.vision.sam3_backend import select_masks
from cv_agent.vision.tools import NumberedViews, crop_roi
from tests.fixtures import SAMPLE


class TestVision(unittest.TestCase):
    def setUp(self):
        self.sam = Mock(wraps=FakeSAM())

    def test_raw_prompt_and_no_tools(self):
        result = SamRaw(self.sam).predict(SAMPLE)
        self.sam.segment.assert_called_once_with(SAMPLE, SAMPLE.query)
        self.assertEqual(
            (result.usage.sam_calls, result.usage.tool_calls, result.usage.cost_cny), (1, 0, 0)
        )

    def test_roi(self):
        sample = Sample("id", "path", 120, 60, "query")
        items = [Candidate("c01", (0, 0, 30, 30), 0.8), Candidate("c02", (80, 20, 120, 40), 0.7)]
        self.assertEqual(crop_roi(sample, items, ["c02"]), (74, 17, 120, 43))
        self.assertEqual(crop_roi(sample, items, ["c01", "c02"]), (0, 0, 120, 46))
        with self.assertRaises(ValueError):
            crop_roi(sample, items, ["c03"])


@unittest.skipUnless(Image, "install Pillow for pixel tests")
class TestPixels(unittest.TestCase):
    def test_mask_to_box_and_nms(self):
        first = Image.new("L", (120, 60))
        first.paste(255, (0, 0, 10, 10))
        last = Image.new("L", (120, 60))
        last.putpixel((119, 59), 255)
        result = select_masks([first, first, last], [0.7, 0.9, 0.7], 0.5)
        self.assertEqual(
            [(b, score) for b, score, _ in result],
            [((0, 0, 10, 10), 0.9), ((119, 59, 120, 60), 0.7)],
        )

    def test_numbered_views(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = root / "test.png"
            Image.new("RGB", (120, 60), "white").save(image)
            sample = Sample("s", str(image), 120, 60, "test")
            views = NumberedViews(root / "views")
            candidates = [Candidate("c02", (80, 20, 120, 40), 0.9)]
            raw = Path(sample.image_path).read_bytes()
            with Image.open(views.overlay(sample, candidates)) as overlay:
                self.assertEqual(overlay.size, (120, 60))
                self.assertNotEqual(overlay.getpixel((80, 39)), (255, 255, 255))
            with Image.open(views.crop(sample, candidates, ["c02"])) as detail:
                self.assertEqual(detail.size, (92, 52))
            self.assertEqual(Path(sample.image_path).read_bytes(), raw)
