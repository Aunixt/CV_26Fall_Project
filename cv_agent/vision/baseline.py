"""Task 1 uses the unmodified query. One SAM pass, no agent tools or API."""

from cv_agent.core.contracts import SAM
from cv_agent.core.geometry import checked_candidates
from cv_agent.core.inference import Pass


class SamRaw:
    def __init__(self, sam: SAM):
        self.sam = sam

    def predict(self, sample):
        run = Pass(sample)
        run.stage = "sam_raw"
        run.usage.sam_calls = 1
        try:
            candidates = checked_candidates(sample, self.sam.segment(sample, sample.query))
            return run.result("sam_raw", [c.box for c in candidates])
        except Exception as exc:
            return run.failure("sam_raw", exc)
