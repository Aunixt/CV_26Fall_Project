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
