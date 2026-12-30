"""Run plan, SAM and verification once, then branch from the same candidate set."""

from dataclasses import asdict

from cv_agent.agent.policy import AgentPolicy
from cv_agent.agent.prompts import DEFAULT_POLICY
from cv_agent.core.contracts import SAM, VLM, Prediction, Sample, VisualTools
from cv_agent.core.geometry import checked_candidates
from cv_agent.core.inference import Pass
from cv_agent.core.trace import Prefix, partition


class Controller:
    def __init__(
        self, sam: SAM, vlm: VLM, tools: VisualTools, allow_crop=True, *, policy=DEFAULT_POLICY
    ):
        self.sam, self.vlm, self.tools = sam, vlm, tools
        self.allow_crop = allow_crop
        self.policy = AgentPolicy(policy)

    def prepare(self, sample: Sample, *, instructions=None) -> Prefix:
        run = Pass(sample)
        prompt, candidates, overlay = "", (), None
        try:
            task = self.policy.plan(sample)
            if instructions is not None:
                instructions["plan"] = task
            plan = run.ask(self.vlm, [sample.image_path], task, "plan")
            prompt = self.policy.concept(plan)
            raw = run.tool("segment", self.sam.segment, sample, prompt)
            candidates = tuple(checked_candidates(sample, raw))
            if not candidates:
                return Prefix(sample, run.snapshot(), prompt)
            overlay = run.tool("overlay", self.tools.overlay, sample, list(candidates))
            if not isinstance(overlay, str) or not overlay.strip() or overlay == sample.image_path:
                raise ValueError("invalid numbered overview")
            ids = [c.id for c in candidates]
            task = self.policy.verify(sample, candidates)
            if instructions is not None:
                instructions["verify"] = task
            decision = run.ask(self.vlm, [sample.image_path, overlay], task, "verify")
            partition(decision, ("keep", "reject", "uncertain"), ids)
            return Prefix(
                sample,
                run.snapshot(),
                prompt,
                candidates,
                overlay,
                tuple(decision["keep"]),
                tuple(decision["uncertain"]),
            )
        except Exception as exc:
            failed = run.failure("agent", exc)
            return Prefix(
                sample, failed.usage, prompt, candidates, overlay, error=failed.stop_reason
            )

    def finish(self, state: Prefix, allow_crop: bool, trace=None) -> Prediction:
        method = "agent" if allow_crop else "agent_no_crop"
        sample = state.sample
        run = Pass(sample, state.usage)
        if state.error:
            return run.result(method, [], state.error, "error")
        if not state.candidates:
            return run.result(method, [], "no_candidates")
        keep = set(state.keep)
        reason = "verified"
        try:
            if state.uncertain:
                ids = list(state.uncertain)
                task = self.policy.review(state)
                views = [sample.image_path, state.overlay]
                if allow_crop:
                    detail = run.tool("crop", self.tools.crop, sample, list(state.candidates), ids)
                    if not isinstance(detail, str) or not detail.strip() or detail in views:
                        raise ValueError("invalid crop view")
                    views.append(detail)
                if trace is not None:
                    trace["images"] = views.copy()
                    trace["instruction"] = task
                decision = run.ask(self.vlm, views, task, "review")
                partition(decision, ("keep", "reject"), state.uncertain)
                if trace is not None:
                    trace["review"] = decision
                keep.update(decision["keep"])
                reason = "review_crop" if allow_crop else "review_full"
            boxes = [c.box for c in state.candidates if c.id in keep]
            return run.result(method, boxes, reason)
        except Exception as exc:
            return run.failure(method, exc)

    def predict(self, sample: Sample) -> Prediction:
        return self.finish(self.prepare(sample), self.allow_crop)

    def predict_pair(self, sample: Sample, *, crop_first=True):
        """Return the two predictions plus their shared serializable trace."""
        instructions = {}
        prefix = self.prepare(sample, instructions=instructions)
        trace = dict(
            sample_id=sample.sample_id,
            agent_policy=self.policy.version,
            instructions=instructions,
            prefix=asdict(prefix),
            agent={},
            agent_no_crop={},
        )
        predictions = []
        for crop in (crop_first, not crop_first):
            name = "agent" if crop else "agent_no_crop"
            predictions.append(self.finish(prefix, crop, trace[name]))
        return predictions, trace
