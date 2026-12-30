"""Task 2 uses only the raw image and query. No agent prompt or vision tools."""

from cv_agent.core.contracts import VLM
from cv_agent.core.geometry import from_normalized
from cv_agent.core.inference import Pass

DIRECT_PROMPT = (
    'Detect every matching instance. Return {"boxes":[[x1,y1,x2,y2], ...]} or '
    '{"boxes":[]}. Use xyxy, origin top left. Normalize x by image width and '
    "y by height to 0..1000. One tight box per instance."
)


class Direct:
    def __init__(self, vlm: VLM):
        self.vlm = vlm

    def predict(self, sample):
        run = Pass(sample)
        try:
            data = run.ask(self.vlm, [sample.image_path], sample.query, "direct")
            if (
                not isinstance(data, dict)
                or set(data) != {"boxes"}
                or not isinstance(data["boxes"], list)
            ):
                raise ValueError("bad direct schema")
            boxes = [from_normalized(b, sample.width, sample.height) for b in data["boxes"]]
            return run.result("direct", boxes)
        except Exception as exc:
            return run.failure("direct", exc)
