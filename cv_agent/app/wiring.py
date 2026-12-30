"""Compose only the components needed for the selected experiment."""

from cv_agent.app.runner import run_baseline, run_suite
from cv_agent.core.contracts import METHODS, SAM, VLM, VisualTools

AGENT_POLICIES = ("v1", "v2")


def agent_settings(method, version=None):
    """Resolve only agent templates, keeping the standalone baselines independent."""
    if method in ("sam_raw", "direct"):
        return {}
    from cv_agent.agent.policy import AgentPolicy

    policy = AgentPolicy() if version is None else AgentPolicy(version)
    return dict(agent_policy=policy.version, prompts=policy.prompts)


def run(
    inputs,
    out,
    sam: SAM | None = None,
    vlm: VLM | None = None,
    tools: VisualTools | None = None,
    *,
    config,
    method="all",
):
    if method not in (*METHODS, "all"):
        raise ValueError("unknown method")
    if method != "direct" and sam is None:
        raise ValueError("missing SAM backend")
    if method != "sam_raw" and vlm is None:
        raise ValueError("missing VLM backend")

    if method in ("sam_raw", "all"):
        from cv_agent.vision.baseline import SamRaw

        raw = SamRaw(sam)
        if method == "sam_raw":
            return run_baseline(inputs, out, raw, config=config)

    if method in ("direct", "all"):
        from cv_agent.language.direct import Direct

        direct = Direct(vlm)
        if method == "direct":
            return run_baseline(inputs, out, direct, config=config)

    if tools is None:
        raise ValueError("missing visual tools")
    from cv_agent.agent.controller import Controller
    from cv_agent.agent.prompts import DEFAULT_POLICY

    config = {"agent_policy": DEFAULT_POLICY, **config}
    agent = Controller(
        sam, vlm, tools, allow_crop=method != "agent_no_crop", policy=config["agent_policy"]
    )
    if method == "all":
        return run_suite(inputs, out, raw, direct, agent, config=config)
    return run_baseline(inputs, out, agent, config=config)
