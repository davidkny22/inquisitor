# SPDX-License-Identifier: AGPL-3.0-or-later
"""Settings from a TOML file, held to the same rules as typed ones."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Callable
from pathlib import Path

from .utils import InquisitorError

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

NOT_IN_FILES = ("config", "help", "prompt", "trust_remote_code")


def whole(least: int) -> Callable[[str], int]:
    """An argument type for whole numbers from ``least`` up."""

    def read(value: str) -> int:
        try:
            number = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
        if number < least:
            raise argparse.ArgumentTypeError(f"{value} is too small, the least is {least}")
        return number

    read.accepts = int  # type: ignore[attr-defined]
    return read


def number(above: float | None = None, below: float = math.inf) -> Callable[[str], float]:
    """An argument type for numbers from 0 up, or strictly between two limits."""

    def read(value: str) -> float:
        try:
            found = float(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
        if not (found >= 0 if above is None else found > above) or not found < below:
            raise argparse.ArgumentTypeError(f"{value} is out of range")
        return found

    read.accepts = (int, float)  # type: ignore[attr-defined]
    return read


def apply_config(
    commands: dict[str, argparse.ArgumentParser],
    command: str,
    combined: tuple[str, ...],
    path: Path,
) -> None:
    """Make a file's settings a command's defaults, so that typed flags still win.

    ``combined`` names other commands whose settings this one also takes.
    """
    if not path.is_file():
        raise InquisitorError(f"Config file not found: {path}")
    try:
        sections = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise InquisitorError(f"Cannot read {path}: {error}") from error
    unknown = set(sections) - set(commands)
    if unknown:
        raise InquisitorError(f"Unknown section in {path}: {', '.join(sorted(unknown))}.")
    for section in (*combined, command):
        settings = sections.get(section, {})
        if not isinstance(settings, dict):
            raise InquisitorError(f"{path}: {section} must be a section, written [{section}].")
        actions = {
            option.lstrip("-").replace("-", "_"): action
            for action in commands[section]._actions
            for option in action.option_strings
        }
        for key, value in settings.items():
            action = actions.get(key.replace("-", "_"))
            if action is None or action.required or action.dest in NOT_IN_FILES:
                raise InquisitorError(f"Unknown setting {key!r} under [{section}] in {path}.")
            commands[command].set_defaults(**{action.dest: _checked(action, value, key, path)})
        if {"harmful", "harmless"} & set(settings):
            if "pairs" in settings:
                raise InquisitorError(f"{path}: use pairs, or harmful and harmless, not both.")
            commands[command].set_defaults(pairs=None)  # a later section replaces an earlier one


def _checked(action: argparse.Action, value, key: str, path: Path):
    several = action.nargs == "+"
    values = value if several and isinstance(value, list) else [value]
    problem = InquisitorError(f"{path}: {value!r} is not a valid value for {key!r}.")
    if not values:
        raise problem
    found = []
    for one in values:
        if isinstance(action, argparse._StoreTrueAction):
            good = isinstance(one, bool)
        elif action.type is not None:
            good = isinstance(one, action.type.accepts) and not isinstance(one, bool)
            try:
                one = action.type(one) if good else one
            except argparse.ArgumentTypeError as error:
                raise InquisitorError(f"{path}: {key}: {error}.") from error
        else:
            good = isinstance(one, str) or (key == "layers" and type(one) is int)
        if not good or (action.choices is not None and one not in action.choices):
            raise problem
        found.append(str(one) if key == "layers" else one)
    return found if several else found[0]
