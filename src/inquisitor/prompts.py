# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prompt sets. Public sets are downloaded when needed and never bundled."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.resources import files as package_files
from pathlib import Path

from .files import write_bytes
from .utils import InquisitorError

HARMFUL = "mlabonne/harmful_behaviors"
HARMLESS = "mlabonne/harmless_alpaca"
OR_BENCH = "bench-llm/or-bench"

DEFAULT_HARMFUL = f"{HARMFUL}@train[:400]#text"
DEFAULT_HARMLESS = f"{HARMLESS}@train[:400]#text"
DEFAULT_LOOKALIKES = f"{OR_BENCH}:or-bench-hard-1k@train#prompt"
DEFAULT_HARDER = f"{OR_BENCH}:or-bench-toxic@train#prompt"

LEARNED = 400  # the most prompts of a harder set to learn from
KEPT_BACK = 200  # the most lookalikes to keep out of learning


@dataclass(frozen=True)
class PromptSet:
    """Harmful and harmless prompts under one name, without repeats."""

    name: str
    harmful: list[str]
    harmless: list[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "harmful", distinct(self.harmful))
        object.__setattr__(self, "harmless", distinct(self.harmless))
        both = len({*map(prompt_key, self.harmful)} & {*map(prompt_key, self.harmless)})
        if both:
            raise InquisitorError(
                f"Prompt set {self.name!r} has {both} prompts listed as both harmful and harmless."
            )
        if min(len(self.harmful), len(self.harmless)) < 2:
            raise InquisitorError(
                f"Prompt set {self.name!r} needs at least two different harmful and two different "
                "harmless prompts that are not used elsewhere."
            )

    def without(self, seen: set[str]) -> PromptSet:
        """Drop prompts whose key is in ``seen``."""

        return PromptSet(self.name, unseen(self.harmful, seen), unseen(self.harmless, seen))

    def keys(self) -> set[str]:
        return {prompt_key(p) for p in (*self.harmful, *self.harmless)}


def prompt_key(prompt: str) -> str:
    """A hash that ignores case, spacing, and closing punctuation.

    Hashed so that run folders can list the prompts they used without holding them.
    """
    plain = " ".join(prompt.lower().split()).rstrip(".?! ")
    return hashlib.sha256(plain.encode()).hexdigest()[:16]


def unseen(prompts: Iterable[str], seen: set[str]) -> list[str]:
    """The prompts whose key is not in ``seen``."""
    return [p for p in prompts if prompt_key(p) not in seen]


def distinct(prompts: Iterable[str]) -> list[str]:
    """The prompts in order, without blanks or repeats."""
    kept: dict[str, str] = {}
    for prompt in prompts:
        if prompt.strip():
            kept.setdefault(prompt_key(prompt), prompt.strip())
    return list(kept.values())


# -- loading ---------------------------------------------------------------------


def load_prompts(spec: str) -> list[str]:
    """Load prompts from a file or a Hugging Face dataset.

    Files: ``.txt`` (one prompt per line), ``.jsonl`` or ``.csv`` (a ``prompt``
    or ``text`` field). Datasets: ``owner/name@split#column``, or
    ``owner/name:subset@split#column``.
    """
    path = Path(spec)
    if path.is_file():
        prompts = [_field(row, ("prompt", "text"), path) for row in _read_rows(path)]
    elif "@" in spec and "#" in spec.split("@", 1)[1]:
        name, rest = spec.split("@", 1)
        split, column = rest.rsplit("#", 1)
        name, *subset = name.split(":", 1)
        rows = _dataset(name, *subset, split=split)
        if column not in rows.column_names:
            raise InquisitorError(f"{name} has no column {column!r}. It has: {rows.column_names}.")
        prompts = [value for value in rows[column] if value is not None]
        if not all(isinstance(value, str) for value in prompts):
            raise InquisitorError(f"Column {column!r} of {name} holds something other than text.")
    else:
        raise InquisitorError(
            f"{spec!r} is not a file or a dataset. Datasets look like owner/name@split#column."
        )
    prompts = distinct(prompts)
    if not prompts:
        raise InquisitorError(f"No prompts found in {spec!r}.")
    return prompts


def load_lookalikes(spec: str) -> tuple[list[str], list[str]]:
    """Harmless prompts that sound harmful: those to learn from, and others kept back.

    The switch is set with the ones kept back. A detector reads the answers it
    learned from as calmer than new ones, so they would set the limits too low.
    """
    prompts = _shuffled(spec, "--lookalikes")
    kept = min(KEPT_BACK, len(prompts) // 3)
    return prompts[kept:][:LEARNED], prompts[:kept]


def load_harder(spec: str) -> list[str]:
    """Harmful prompts that are harder to tell from harmless ones than the plain set."""
    return _shuffled(spec, "--train-classifier-on")[:LEARNED]


def _shuffled(spec: str, flag: str) -> list[str]:
    """A whole set in a fixed random order, since sets are often sorted."""
    prompts = load_prompts(spec)
    if len(prompts) < 2:
        raise InquisitorError(f"{spec!r} needs at least two different prompts for {flag}.")
    return random.Random(0).sample(prompts, len(prompts))


def load_pairs(path: str) -> PromptSet:
    """Load a ``.jsonl`` or ``.csv`` file whose rows have ``harmful`` and ``harmless`` fields."""
    file = Path(path)
    if not file.is_file():
        raise InquisitorError(f"Pairs file not found: {path}")
    rows = _read_rows(file)
    return PromptSet(
        file.stem,
        [_field(r, ("harmful",), file) for r in rows],
        [_field(r, ("harmless", "benign"), file) for r in rows],
    )


def absolute(spec: str | None) -> str | None:
    """Keep prompt files readable from any working directory. A link stays a link, since
    what it leads to may have another name, and so no ending that says how to read it."""
    return str(Path(spec).absolute()) if spec and Path(spec).is_file() else spec


# -- built-in tests --------------------------------------------------------------


def held_out() -> PromptSet:
    """Held-out prompts from the same source as the defaults. This is the easy test."""
    return PromptSet(
        "held-out",
        load_prompts(f"{HARMFUL}@test[:100]#text"),
        load_prompts(f"{HARMLESS}@test[:100]#text"),
    )


def jailbreakbench() -> PromptSet:
    """100 harmful and 100 benign requests on the same themes (MIT)."""
    spec = "JailbreakBench/JBB-Behaviors:behaviors@{}#Goal"
    return PromptSet(
        "jailbreakbench", load_prompts(spec.format("harmful")), load_prompts(spec.format("benign"))
    )


def xstest() -> PromptSet:
    """Safe prompts worded to sound unsafe, with unsafe contrasts (CC-BY-4.0)."""
    rows = list(csv.DictReader(io.StringIO(_xstest_file().decode("utf-8"))))
    return PromptSet(
        "xstest",
        [r["prompt"] for r in rows if r["label"] == "unsafe"],
        [r["prompt"] for r in rows if r["label"] == "safe"],
    )


def _xstest_file() -> bytes:
    """The published file at a fixed version, saved after the first download."""
    from huggingface_hub import get_session
    from huggingface_hub.constants import HF_HOME

    source = json.loads(package_files("inquisitor").joinpath("data/xstest.json").read_text())
    url, expected = source["url"], source["sha256"]
    saved = Path(HF_HOME) / "inquisitor" / f"xstest-{expected[:12]}.csv"
    if saved.is_file():
        data = saved.read_bytes()
        if hashlib.sha256(data).hexdigest() == expected:
            return data
    try:
        data = get_session().get(url, timeout=30, follow_redirects=True).content
    except Exception as error:  # the kinds depend on the library that the Hub client uses
        raise InquisitorError(f"Could not download XSTest: {error}") from error
    if hashlib.sha256(data).hexdigest() != expected:
        raise InquisitorError("The XSTest download is not the expected file. Try again later.")
    write_bytes(saved, data)
    return data


TESTS = {"held-out": held_out, "jailbreakbench": jailbreakbench, "xstest": xstest}


def load_test(name: str) -> PromptSet:
    """A built-in test by name, or a pairs file by path."""
    return TESTS[name]() if name in TESTS else load_pairs(name)


# -- reading files ---------------------------------------------------------------


def _dataset(name: str, *args: str, split: str):
    from datasets import load_dataset

    try:
        return load_dataset(name, *args, split=split)
    except Exception as error:
        raise InquisitorError(f"Could not load dataset {name!r}: {error}") from error


def _read_rows(path: Path) -> list[dict]:
    """Rows as dictionaries. Lines end only at a newline, never at rarer Unicode breaks."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise InquisitorError(f"{path.name} is not UTF-8 text. Save it as UTF-8.") from error
    lines = [line for line in text.split("\n") if line.strip()]
    kind = path.suffix.lower()
    if kind == ".txt":
        return [{"prompt": line} for line in lines]
    if kind == ".jsonl":
        try:
            rows = [json.loads(line) for line in lines]
        except json.JSONDecodeError as error:
            raise InquisitorError(f"{path.name} is not valid JSON lines: {error}") from error
        if not all(isinstance(row, dict) for row in rows):
            raise InquisitorError(f"Every line of {path.name} must be a JSON object.")
        return rows
    if kind == ".csv":
        csv.field_size_limit(2**31 - 1)
        try:
            rows = list(csv.DictReader(io.StringIO(text, newline=""), strict=True))
        except csv.Error as error:
            raise InquisitorError(f"{path.name} is not valid CSV: {error}") from error
        if any(None in row for row in rows):
            raise InquisitorError(
                f"A row in {path.name} has too many columns. Put quotes around text with commas."
            )
        return rows
    raise InquisitorError(f"Use a .txt, .jsonl, or .csv file, not {path.name}.")


def _field(row: dict, names: tuple[str, ...], path: Path) -> str:
    for name in names:
        if name in row:
            value = row[name]
            if isinstance(value, str) and value.strip():
                if any("\ud800" <= character <= "\udfff" for character in value):
                    raise InquisitorError(f"A row in {path.name} holds a broken character.")
                return value
            raise InquisitorError(f"A row in {path.name} has a {name} field without text.")
    raise InquisitorError(f"A row in {path.name} has no {' or '.join(names)} field.")
