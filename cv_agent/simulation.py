"""Deterministic, offline implementations of the backend protocols."""

from cv_agent.core.contracts import Candidate, Reply


class FakeSAM:
    def segment(self, sample, prompt, roi=None):
        return [Candidate("c01", (2, 3, 26, 40), 0.9), Candidate("c02", (43, 1, 70, 48), 0.8)]


class FakeTools:
    def overlay(self, sample, candidates):
        return "numbered.png"

    def crop(self, sample, candidates, ids):
        return "detail.png"


class FakeVLM:
    def ask(self, images, instruction, schema):
        print("SIMULATION", schema, images)
        payload = {
            "direct": {"boxes": [[20, 60, 260, 800]]},
            "plan": {"prompt": "rider"},
            "verify": {"keep": [], "reject": ["c01"], "uncertain": ["c02"]},
            "review": {"keep": ["c02"], "reject": []},
        }[schema]
        return Reply(payload, 0, 0, 0.0)


class ScriptedBackend:
    """Replay SAM and VLM responses without using labels or relying on call order."""

    def __init__(self, inputs, responses):
        if not inputs or inputs.keys() != responses.keys():
            raise ValueError("mismatched fixture IDs")
        self.by_image = {row["image_path"]: responses[key] for key, row in inputs.items()}
        if len(self.by_image) != len(inputs):
            raise ValueError("use a unique symbolic image path per fixture")

    def segment(self, sample, prompt, roi=None):
        boxes = self.by_image[sample.image_path]["sam"][prompt]
        return [Candidate(f"c{i:02}", tuple(box), 1.0) for i, box in enumerate(boxes, 1)]

    def ask(self, images, instruction, schema):
        if schema == "review":
            schema = {2: "review_full", 3: "review_crop"}[len(images)]
        return Reply(self.by_image[images[0]][schema], 0, 0, 0.0)
