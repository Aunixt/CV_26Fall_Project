"""One pass through a predictor. Count attempts and keep only safe error labels."""

from dataclasses import replace
from time import perf_counter

from cv_agent.core.contracts import MAX_TOOL_CALLS, MAX_VLM_CALLS, Prediction, Usage


class Pass:
    def __init__(self, sample, usage=None):
        self.sample = sample
        self.usage = replace(usage) if usage else Usage(cost_cny=0.0)
        self.stage = "start"
        self.start = perf_counter()

    def snapshot(self):
        elapsed = (perf_counter() - self.start) * 1000
        return replace(self.usage, latency_ms=self.usage.latency_ms + elapsed)

    def ask(self, vlm, images, instruction, schema):
        self.stage = schema
        u = self.usage
        if u.vlm_calls >= MAX_VLM_CALLS:
            raise RuntimeError("vlm_budget")
        u.vlm_calls += 1
        # A failed network call may still be billed.
        previous, u.cost_cny = u.cost_cny, None
        reply = vlm.ask(images, instruction, schema)
        u.input_tokens += reply.input_tokens
        u.output_tokens += reply.output_tokens
        if previous is not None and reply.cost_cny is not None:
            u.cost_cny = previous + reply.cost_cny
        return reply.payload

    def tool(self, name, func, *args):
        self.stage = name
        if self.usage.tool_calls >= MAX_TOOL_CALLS:
            raise RuntimeError("tool_budget")
        self.usage.tool_calls += 1
        self.usage.sam_calls += int(name == "segment")
        return func(*args)

    def result(self, method, boxes, reason="done", status="ok"):
        return Prediction(self.sample.sample_id, method, boxes, status, reason, self.snapshot())

    def failure(self, method, exc):
        # Provider exceptions can contain keys, request bodies or signed URLs.
        return self.result(method, [], self.stage + "/" + type(exc).__name__, "error")
