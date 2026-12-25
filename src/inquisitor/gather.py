# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which prompts a command uses, making sure that none is used for two things."""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Sequence

from .files import Directions
from .prompts import (
    DEFAULT_LOOKALIKES,
    PromptSet,
    load_harder,
    load_lookalikes,
    load_pairs,
    load_prompts,
    load_test,
    prompt_key,
    unseen,
)
from .utils import InquisitorError, fingerprint


def prompt_set(args: Namespace) -> PromptSet:
    if args.pairs is not None:
        found = load_pairs(args.pairs)
        return PromptSet("train", found.harmful, found.harmless)
    return PromptSet("train", load_prompts(args.harmful), load_prompts(args.harmless))


def load_tests(names: Sequence[str], seen: set[str]) -> list[PromptSet]:
    """The test prompts, without any that helped to make the directions."""
    tests = [load_test(name).without(seen) for name in names]
    for i, test in enumerate(tests):
        if any(test.name == other.name for other in tests[:i]):
            raise InquisitorError(f"Two tests are called {test.name!r}. Rename one of the files.")
    return tests


def keys_of(train: PromptSet, others: Sequence[str]) -> set[str]:
    return train.keys() | {prompt_key(p) for p in others}


def extras(args: Namespace, train: PromptSet) -> tuple[list[str], list[str], dict]:
    """The lookalikes, and the harder harmful prompts that only the detector learns from.

    Beside them come fingerprints of the two sets, or None for one that was not
    read. No prompt is used twice, since it could then sit on both sides.
    """
    lookalikes, harder = [], []
    ids = {"lookalikes_id": None, "harder_id": None}
    if args.detector_harmful != "none":
        found = load_harder(args.detector_harmful)
        ids["harder_id"] = fingerprint(found)
        harder = _unused(found, train.keys(), args.detector_harmful)
    if harder or args.harmless_directions or args.lookalikes != DEFAULT_LOOKALIKES:
        learn, kept = load_lookalikes(args.lookalikes)
        ids["lookalikes_id"] = fingerprint(learn, kept)
        if harder or args.harmless_directions:
            lookalikes = _unused(learn, keys_of(train, harder), args.lookalikes)
            harder = harder[: len(lookalikes)]  # the detector learns from as many of each
    return lookalikes, harder, ids


def _unused(prompts: Sequence[str], seen: set[str], source: str) -> list[str]:
    found = unseen(prompts, seen)
    if len(found) < 2:
        raise InquisitorError(f"{source!r} needs at least two prompts that are not used elsewhere.")
    return found


def check_same(name: str, now: str | None, before: str | None) -> None:
    if now != before:
        raise InquisitorError(f"The {name} prompts have changed since extract. Run it again.")


def calibration_prompts(directions: Directions, seen: set[str]) -> list[str]:
    """Harmless answers to these show how high the detector reads what it never learned from.

    ``seen`` holds the keys of every prompt that shaped the model or its directions.
    """
    learn, kept = load_lookalikes(directions.info["prompts"]["lookalikes"])
    before = directions.info["lookalikes_id"]
    check_same("--lookalikes", before and fingerprint(learn, kept), before)
    return unseen(kept, seen)
