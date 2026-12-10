"""Unified command-line entry point for DOS-LLM."""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dosllm",
        description="DOS-LLM: train, run, and manage local language models.",
    )
    parser.add_argument(
        "command",
        choices=("train", "generate", "export", "pack", "models", "desktop", "version"),
        help="operation to run",
    )
    args, remainder = parser.parse_known_args()

    if args.command == "version":
        from dosllm import __version__
        print(f"DOS-LLM {__version__}")
        return

    if args.command == "desktop":
        from dosllm.desktop import main as run
        run()
        return

    if args.command == "models":
        from dosllm.models_cli import main as run
        run(remainder)
        return

    if args.command == "pack":
        from dosllm.container_format import main as run
        sys.argv = [f"dosllm {args.command}", *remainder]
        run()
        return

    if args.command == "train":
        from dosllm.train import main as run
    elif args.command == "generate":
        from dosllm.generate import main as run
    else:
        from dosllm.export import main as run

    sys.argv = [f"dosllm {args.command}", *remainder]
    run()


if __name__ == "__main__":
    main()
