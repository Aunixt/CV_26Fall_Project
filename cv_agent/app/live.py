"""Explicit opt-in runner for a local SAM 3 checkpoint and a remote Qwen endpoint."""

import argparse
import json
import os
from pathlib import Path

from cv_agent.app.wiring import AGENT_POLICIES, agent_settings, run
from cv_agent.core.config import apply_preset, run_fields
from cv_agent.core.contracts import METHODS
from cv_agent.core.images import image_for
from cv_agent.core.io import load_inputs


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", choices=(*METHODS, "all"))
    parser.add_argument("--agent-policy", choices=AGENT_POLICIES)
    parser.add_argument("--config", type=Path, help="JSON experiment defaults")
    parser.add_argument("--dry-run", action="store_true", help="print resolved parameters only")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--nms", type=float)
    parser.add_argument("--revision", help="project and SAM revisions or version tag")
    parser.add_argument(
        "--allow-upload", action="store_true", help="send images to QWEN_ENDPOINT and incur charges"
    )
    fields = run_fields((*METHODS, "all"))
    fields["agent_policy"] = lambda x: x in AGENT_POLICIES
    args = apply_preset(parser, parser.parse_args(argv), fields, {"temperature": 0})
    if args.method is None:
        parser.error("specify --method or set method in the preset")
    need_sam = args.method != "direct"
    need_vlm = args.method != "sam_raw"
    if need_vlm and not args.model:
        parser.error("specify --model or set model in the preset")
    if need_sam and (args.confidence is None or args.nms is None):
        parser.error("specify confidence and nms by preset or CLI")
    config = dict(mode="live", method=args.method, revision=args.revision)
    config.update(agent_settings(args.method, args.agent_policy))
    if need_vlm:
        config.update(model=args.model, temperature=args.temperature, thinking=False)
        if args.method in ("direct", "all"):
            from cv_agent.language.direct import DIRECT_PROMPT

            config.setdefault("prompts", {})["direct"] = DIRECT_PROMPT
    if need_sam:
        config.update(
            sam_checkpoint=args.checkpoint.name if args.checkpoint else None,
            confidence=args.confidence,
            nms=args.nms,
        )
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    dry_run=True,
                    config=config,
                    requires_upload=need_vlm,
                    inputs=str(args.inputs),
                    out=str(args.out),
                ),
                indent=2,
            )
        )
        return
    if need_vlm and not args.allow_upload:
        parser.error("remote inference requires --allow-upload")
    if not args.revision:
        parser.error("specify --revision to record the experiment version")
    if need_sam and (not args.checkpoint or not args.checkpoint.is_file()):
        parser.error("specify a valid local --checkpoint")
    if args.out.exists():
        parser.error("use a fresh output directory")
    _, samples = load_inputs(args.inputs)
    for sample in samples:
        image_for(sample)
    vlm = sam = tools = None
    if need_vlm:
        from cv_agent.language.qwen import Qwen

        vlm = Qwen(
            args.model,
            os.environ["QWEN_ENDPOINT"],
            os.environ["DASHSCOPE_API_KEY"],
            prompts=config["prompts"],
            temperature=args.temperature,
        )
    if need_sam:
        from cv_agent.vision.sam3_backend import Sam3

        sam = Sam3(args.checkpoint, args.out / "masks", args.confidence, args.nms)
    if need_sam and need_vlm:
        from cv_agent.vision.tools import NumberedViews

        tools = NumberedViews(args.out / "views")
    run(args.inputs, args.out, sam, vlm, tools, config=config, method=args.method)
    if need_sam:
        (args.out / "gpu_peaks.json").write_text(json.dumps(sam.peaks, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
