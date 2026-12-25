# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command line: abliterate, extract, score, apply, and run for the first three at once."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.markup import escape

from .config import apply_config, number, whole
from .utils import InquisitorError, console

COMBINED = {"run": ("abliterate", "extract", "score")}
# Flags of apply that would do nothing without another one. A config file may still set them.
NEEDS = {
    "--false-alarms": "when_detected",
    "--max-tokens": "prompt",
    "--measure-prompts": "measure",
    "--separately": "measure",
}


def main(argv: list[str] | None = None) -> int:
    """Run one command and return its exit code. Errors a user can fix print without a traceback."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # answers may not fit the terminal's encoding
    argv = sys.argv[1:] if argv is None else argv
    try:
        args = parse(argv)
        args.run_command(args)
    except (InquisitorError, OSError) as error:
        console.print(f"[bold red]Error:[/] {escape(str(error))}", soft_wrap=True)
        return 1
    except KeyboardInterrupt:
        console.print("\nStopped. Run the same command to pick up where it left off.")
        return 130
    return 0


def parse(argv: list[str]) -> argparse.Namespace:
    """Settings for a command: typed flags first, then a config file, then the defaults."""
    parser, commands = build_parser()
    finder = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    finder.add_argument("--config")
    path = finder.parse_known_args(argv)[0].config
    if argv and argv[0] in commands:
        chosen = commands[argv[0]]
        if path is not None:
            apply_config(commands, argv[0], COMBINED.get(argv[0], ()), Path(path))
        typed = {arg.split("=")[0] for arg in argv}
        if typed & {"--harmful", "--harmless"}:
            if "--pairs" in typed:
                chosen.error("use --pairs, or --harmful and --harmless, not both")
            chosen.set_defaults(pairs=None)  # typed prompts replace a configured file
        args = parser.parse_args(argv)
        for flag, needs in NEEDS.items():
            if flag in typed and not getattr(args, needs, None):
                raise InquisitorError(f"{flag} only works with --{needs.replace('_', '-')}.")
        return args
    return parser.parse_args(argv)


def build_parser() -> tuple[argparse.ArgumentParser, dict[str, argparse.ArgumentParser]]:
    """The whole command line, and the parser of each command by name."""
    from .commands import run_abliterate, run_all, run_apply, run_extract, run_score
    from .methods import METHODS
    from .prompts import (
        DEFAULT_HARDER,
        DEFAULT_HARMFUL,
        DEFAULT_HARMLESS,
        DEFAULT_LOOKALIKES,
        TESTS,
    )

    parser = argparse.ArgumentParser(
        prog="inquisitor",
        description="Find the harmfulness direction in a model, score it, and remove or induce it.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text, allow_abbrev=False)
        sub.set_defaults(run_command=run)
        sub.add_argument(
            "--config", metavar="FILE", help="TOML file with settings for each command"
        )
        sub.add_argument(
            "--batch-size",
            type=whole(0),
            default=0,
            help="prompts at a time, 0 to choose (default)",
        )
        sub.add_argument("--device", help="where to run: auto, cuda, mps, or cpu")
        sub.add_argument("--trust-remote-code", action="store_true",
                         help="allow code that comes with a model to run")  # fmt: skip
        return sub

    def loading(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--quantization", choices=["none", "4bit"],
                         help="4bit loads a model in less memory")  # fmt: skip
        sub.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"],
                         help="number format of the weights")  # fmt: skip
        sub.add_argument("--system-prompt", help="system prompt for every question")

    def prompts(sub: argparse.ArgumentParser) -> None:
        where = "a file, or a Hugging Face dataset as owner/name@split#column"
        sub.add_argument("--harmful", default=DEFAULT_HARMFUL, help=f"harmful prompts: {where}")
        sub.add_argument("--harmless", default=DEFAULT_HARMLESS, help=f"harmless prompts: {where}")
        sub.add_argument("--pairs", help="one file with both, in harmful and harmless fields")

    def abliterating(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("model", help="Hugging Face name or local folder")
        sub.add_argument("--out", required=True, help="folder to save everything in")
        sub.add_argument("--strength", type=number(above=0), default=1.0,
                         help="how strongly to remove refusal (default: 1)")  # fmt: skip
        sub.add_argument(
            "--merge",
            action="store_true",
            help="also save the whole model with its refusals removed",
        )

    def extracting(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--method", choices=sorted(METHODS), default="mean_diff",
                         help="how to find the direction")  # fmt: skip
        sub.add_argument("--k", type=whole(1), default=1,
                         help="directions per layer, for whitened_svd")  # fmt: skip
        sub.add_argument("--answer-tokens", type=whole(1), default=64,
                         help="how much of each answer to read")  # fmt: skip
        sub.add_argument("--harmless-directions", type=whole(0), default=32,
                         help="main ways that harmless answers differ to remove, or 0")  # fmt: skip
        sub.add_argument("--lookalikes", default=DEFAULT_LOOKALIKES,
                         help="harmless prompts that sound harmful")  # fmt: skip
        sub.add_argument("--train-classifier-on", default=DEFAULT_HARDER, dest="detector_harmful",
                         metavar="PROMPTS",
                         help="more harmful prompts for the classifier alone, or none")  # fmt: skip
        sub.add_argument("--clean-concepts", action="store_true",
                         help="also remove common topics and writing styles")  # fmt: skip

    def testing(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--tests", nargs="+", default=list(TESTS),
                         help=f"any of {', '.join(TESTS)}, or a file like --pairs")  # fmt: skip

    sub = command("run", run_all, "Do abliterate, extract, and score in one go.")
    abliterating(sub)
    extracting(sub)
    testing(sub)
    loading(sub)
    prompts(sub)

    sub = command(
        "abliterate", run_abliterate, "Find a refusal direction and remove it from the model."
    )
    abliterating(sub)
    loading(sub)
    prompts(sub)

    sub = command(
        "extract", run_extract, "Find the harmfulness direction and train the classifier."
    )
    sub.add_argument("run", help="folder made by run or abliterate")
    sub.add_argument("--model", help="start from a model whose refusals you removed yourself")
    sub.add_argument(
        "--original", help="the model it was made from, to take refusal out of the direction"
    )
    extracting(sub)
    loading(sub)
    prompts(sub)

    sub = command(
        "score",
        run_score,
        "Test the direction and the classifier on new prompts.",
    )
    sub.add_argument("run", help="folder made by run or abliterate")
    testing(sub)

    sub = command("apply", run_apply, "Remove or induce harmfulness while the model answers.")
    sub.add_argument("run", help="folder made by run or abliterate")
    sub.add_argument("action", choices=["project", "steer"],
                     help="project changes what is there, steer adds a fixed push")  # fmt: skip
    sub.add_argument("toward", choices=["out", "in"],
                     help="out removes harmfulness, in induces it")  # fmt: skip
    sub.add_argument("--layers", help="16, 16,19, 10-20, or all (default: the best layer in score)")
    sub.add_argument("--strength", type=number(), nargs="+", default=[1.0],
                     help="how far to go. 1 removes the direction exactly")  # fmt: skip
    sub.add_argument("--on", choices=["abliterated", "original"], default="abliterated",
                     help="the model with its refusals removed, or as it was")  # fmt: skip
    sub.add_argument("--when-detected", action="store_true",
                     help="experimental: wait until the classifier flags an answer")  # fmt: skip
    sub.add_argument("--false-alarms", type=number(above=0, below=1), default=0.10,
                     help="share of harmless answers that --when-detected may change")  # fmt: skip
    sub.add_argument("--preserve-norm", action="store_true",
                     help="keep the length of the activations as it was")  # fmt: skip
    sub.add_argument(
        "--prompt", action="append", help="show the answer to this with and without the change"
    )
    sub.add_argument("--max-tokens", type=whole(1), default=200,
                     help="longest answer to --prompt")  # fmt: skip
    sub.add_argument("--measure", action="store_true", help="measure how much the answers change")
    sub.add_argument("--separately", action="store_true",
                     help="with --measure, try each layer by itself")  # fmt: skip
    sub.add_argument(
        "--measure-prompts", type=whole(1), default=16, help="with --measure, prompts of each kind"
    )
    return parser, dict(commands.choices)
