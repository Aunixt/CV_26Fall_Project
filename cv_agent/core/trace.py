"""Serializable shared prefix and decision validation for inference and offline scoring."""

from dataclasses import dataclass

from cv_agent.core.contracts import Candidate, Sample, Usage
from cv_agent.core.geometry import checked_candidates


@dataclass(frozen=True)
class Prefix:
    sample: Sample
    usage: Usage
    prompt: str = ""
    candidates: tuple[Candidate, ...] = ()
    overlay: str | None = None
    keep: tuple[str, ...] = ()
    uncertain: tuple[str, ...] = ()
    error: str | None = None

    @property
    def rejected(self):
        return [c.id for c in self.candidates if c.id not in self.keep + self.uncertain]

    @classmethod
    def from_dict(cls, row):
        sample = Sample(**row["sample"])
        candidates = [Candidate(**{**c, "box": tuple(c["box"])}) for c in row["candidates"]]
        checked_candidates(sample, candidates)
        state = cls(
            sample,
            Usage(**row["usage"]),
            row["prompt"],
            tuple(candidates),
            row["overlay"],
            tuple(row["keep"]),
            tuple(row["uncertain"]),
            row["error"],
        )
        partition(
            dict(keep=row["keep"], reject=state.rejected, uncertain=row["uncertain"]),
            ("keep", "reject", "uncertain"),
            [c.id for c in candidates],
        )
        return state


def partition(payload, fields, allowed):
    if not isinstance(payload, dict) or set(payload) != set(fields):
        raise ValueError("unexpected response fields")
    if any(not isinstance(payload[f], list) for f in fields):
        raise ValueError("expected lists")
    ids = [i for f in fields for i in payload[f]]
    if (
        not all(isinstance(i, str) for i in ids)
        or len(ids) != len(set(ids))
        or set(ids) != set(allowed)
    ):
        raise ValueError("invalid partition")
