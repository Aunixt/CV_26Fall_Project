"""Turn a detection query and a shared decision state into stateless VLM tasks."""

import json

from cv_agent.agent.prompts import DEFAULT_POLICY, MAX_CONCEPT_WORDS, PROMPT_SETS
from cv_agent.core.contracts import Sample
from cv_agent.core.trace import Prefix


def _task(query, **context):
    # JSON keeps newlines, punctuation and ID-like strings inside the query field.
    return json.dumps(dict(query=query, **context), ensure_ascii=False, separators=(",", ":"))


def _boxes(candidates):
    return {c.id: c.box for c in candidates}


class AgentPolicy:
    def __init__(self, version=DEFAULT_POLICY):
        if version not in PROMPT_SETS:
            raise ValueError("unknown agent policy")
        self.version = version

    @property
    def prompts(self):
        return PROMPT_SETS[self.version].copy()

    def plan(self, sample: Sample):
        return sample.query if self.version == "v1" else _task(sample.query)

    def concept(self, result):
        if not isinstance(result, dict) or set(result) != {"prompt"}:
            raise ValueError("bad plan")
        phrase = result["prompt"]
        if not isinstance(phrase, str) or not phrase.strip():
            raise ValueError("bad prompt")
        phrase = phrase.strip()
        if self.version == "v1":
            return phrase
        if (
            not phrase.isprintable()
            or len(phrase.split()) > MAX_CONCEPT_WORDS
            or not any(c.isalpha() for c in phrase)
            or any(c in phrase for c in "{}[]`")
        ):
            raise ValueError("expected a short plain object phrase")
        return " ".join(phrase.split())

    def verify(self, sample: Sample, candidates):
        if self.version == "v1":
            return sample.query + "\nCandidate IDs: " + ", ".join(c.id for c in candidates)
        return _task(
            sample.query,
            image_wh=[sample.width, sample.height],
            candidates=_boxes(candidates),
        )

    def review(self, state: Prefix):
        sample = state.sample
        if self.version == "v1":
            return sample.query + "\nReview only IDs: " + ", ".join(state.uncertain)
        pending, locked = set(state.uncertain), set(state.keep)
        return _task(
            sample.query,
            image_wh=[sample.width, sample.height],
            candidates=_boxes(c for c in state.candidates if c.id in pending),
            locked_keep=_boxes(c for c in state.candidates if c.id in locked),
        )
