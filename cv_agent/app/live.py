"""Explicit opt-in runner for a local SAM 3 checkpoint and a remote Qwen endpoint."""

import argparse
import json
import os
from pathlib import Path

from cv_agent.app.wiring import run
from cv_agent.core.contracts import METHODS
from cv_agent.core.images import image_for
from cv_agent.core.io import load_inputs


def main(argv=None, *, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--method", choices=(*METHODS, "all"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--nms", type=float)
    parser.add_argument(
        "--revision", required=True, help="project and SAM revisions or version tag"
    )
    parser.add_argument(
        "--allow-upload", action="store_true", help="send images to QWEN_ENDPOINT and incur charges"
    )
    args = parser.parse_args(argv)
    need_sam = args.method != "direct"
    need_vlm = args.method != "sam_raw"
    if need_vlm and not (args.allow_upload and args.model):
        parser.error("remote inference requires --allow-upload and --model")
    if need_sam and (
        not args.checkpoint
        or not args.checkpoint.is_file()
        or args.confidence is None
        or args.nms is None
    ):
        parser.error("specify --checkpoint, --confidence and --nms")
    if args.out.exists():
        parser.error("use a fresh output directory")
    _, samples = load_inputs(args.inputs)
    for sample in samples:
        image_for(sample)
    config = dict(mode="live", method=args.method, revision=args.revision)
    vlm = sam = tools = None
    if need_vlm:
        from cv_agent.language.qwen import Qwen

        prompts = {}
        if args.method in ("direct", "all"):
            from cv_agent.language.direct import DIRECT_PROMPT

            prompts["direct"] = DIRECT_PROMPT
        if args.method != "direct":
            from cv_agent.agent.prompts import AGENT_PROMPTS

            prompts.update(AGENT_PROMPTS)

        vlm = Qwen(
            args.model,
            os.environ["QWEN_ENDPOINT"],
            os.environ["DASHSCOPE_API_KEY"],
            prompts=prompts,
        )
        config.update(model=args.model, temperature=0, thinking=False, prompts=prompts)
    if need_sam:
        from cv_agent.vision.sam3_backend import Sam3

        sam = Sam3(args.checkpoint, args.out / "masks", args.confidence, args.nms)
        config.update(sam_checkpoint=args.checkpoint.name, confidence=args.confidence, nms=args.nms)
    if need_sam and need_vlm:
        from cv_agent.vision.tools import NumberedViews

        tools = NumberedViews(args.out / "views")
    run(args.inputs, args.out, sam, vlm, tools, config=config, method=args.method)
    if need_sam:
        (args.out / "gpu_peaks.json").write_text(json.dumps(sam.peaks, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
