"""Shared CLI. Only the selected command is imported."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "prepare": "cv_agent.dataset.d3",
    "run": "cv_agent.app.live",
    "evaluate": "cv_agent.evaluation.metrics",
    "compare": "cv_agent.evaluation.compare",
    "demo": "cv_agent.evaluation.demo",
    "replay": "cv_agent.app.replay",
}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog="python -m cv_agent",
        description="Prepare D3, run live or offline inference, or score existing predictions.",
        epilog="Use python -m cv_agent <command> --help for command-specific arguments.",
    )
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv[:1])
    import_module(COMMANDS[args.command]).main(argv[1:], prog=f"{parser.prog} {args.command}")


if __name__ == "__main__":
    main()
