"""Shared contract v1.1. Public samples never include ground truth."""

from dataclasses import dataclass, field
from math import isfinite
from typing import Literal, Protocol

METHODS = ("sam_raw", "direct", "agent", "agent_no_crop")
MAX_VLM_CALLS = 3
MAX_TOOL_CALLS = 3

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image_path: str
    width: int
    height: int
    query: str

    def __post_init__(self):
        if not all(
            isinstance(x, str) and x.strip() for x in (self.sample_id, self.image_path, self.query)
        ):
            raise ValueError("empty sample field")
        if not all(type(x) is int and x > 0 for x in (self.width, self.height)):
            raise ValueError("invalid image dimensions")


@dataclass(frozen=True)
class Candidate:
    id: str
    box: Box  # xyxy on original image
    score: float
    mask_path: str | None = None


@dataclass
class Usage:
    vlm_calls: int = 0
    tool_calls: int = 0
    sam_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_cny: float | None = None
    latency_ms: float = 0.0

    def __post_init__(self):
        for n in (
            self.vlm_calls,
            self.tool_calls,
            self.sam_calls,
            self.input_tokens,
            self.output_tokens,
        ):
            if type(n) is not int or n < 0:
                raise ValueError("invalid counter")
        for x in (self.latency_ms, self.cost_cny):
            if x is not None and (type(x) not in (int, float) or not isfinite(x) or x < 0):
                raise ValueError("invalid usage")
        if self.latency_ms is None:
            raise ValueError("missing latency")


@dataclass
class Prediction:
    sample_id: str
    method: str
    boxes: list[Box]
    status: Literal["ok", "error"] = "ok"
    stop_reason: str = "done"
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True)
class Reply:
    payload: dict
    input_tokens: int
    output_tokens: int
    cost_cny: float | None

    def __post_init__(self):
        Usage(
            input_tokens=self.input_tokens, output_tokens=self.output_tokens, cost_cny=self.cost_cny
        )


class SAM(Protocol):
    def segment(self, sample: Sample, prompt: str, roi: Box | None = None) -> list[Candidate]: ...


class VLM(Protocol):
    def ask(self, images: list[str], instruction: str, schema: str) -> Reply: ...


class VisualTools(Protocol):
    def overlay(self, sample: Sample, candidates: list[Candidate]) -> str: ...
    def crop(self, sample: Sample, candidates: list[Candidate], ids: list[str]) -> str: ...


class Predictor(Protocol):
    def predict(self, sample: Sample) -> Prediction: ...


class PairedPredictor(Protocol):
    def predict_pair(
        self, sample: Sample, *, crop_first: bool
    ) -> tuple[list[Prediction], dict]: ...
